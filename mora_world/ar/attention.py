"""Grouped attention for causal blocks."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ARAttentionPlan:
    sequence_length: int
    groups: tuple
    restore_order: torch.Tensor
    inner_checkpoint: bool = True

    def attend(self, q, k, v, *, scale):
        if q.shape != k.shape or q.shape != v.shape or q.shape[0] != self.sequence_length:
            raise ValueError("AR requires matching full-sequence Q/K/V after SP head exchange")
        parts = []
        for queries, keys in self.groups:

            def group_attention(q, k, v, *, queries=queries, keys=keys):
                query = q.index_select(0, queries).transpose(0, 1)[None]
                key = k.index_select(0, keys).transpose(0, 1)[None]
                value = v.index_select(0, keys).transpose(0, 1)[None]
                part = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, scale=scale)
                return part[0].transpose(0, 1)

            # Overlapping histories otherwise retain many separate K/V copies
            # during block recomputation. Recompute each gather+SDPA separately;
            # these inner checkpoints contain no distributed collectives.
            if self.inner_checkpoint and torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
                parts.append(checkpoint(group_attention, q, k, v, use_reentrant=False))
            else:
                parts.append(group_attention(q, k, v))
        # Each row is produced exactly once. Avoid copying S rows for every chunk.
        return torch.cat(parts).index_select(0, self.restore_order)

"""Recompute only local gathers and SDPA. No module parameters or collectives here."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def attend_groups(q, k, v, scale, groups, history=None):
    parts = []
    for query, allowed, dest, source in groups:

        def attention(q, k, v, *kv, query=query, allowed=allowed, dest=dest, source=source):
            keys, values = k.index_select(0, allowed), v.index_select(0, allowed)
            if source is not None and source.numel():
                mk, mv = kv
                src = source.to(mk.device)
                keys = keys.index_copy(0, dest, mk.index_select(0, src).to(k))
                values = values.index_copy(0, dest, mv.index_select(0, src).to(v))
            return F.scaled_dot_product_attention(
                q.index_select(0, query).transpose(0, 1)[None],
                keys.transpose(0, 1)[None],
                values.transpose(0, 1)[None],
                dropout_p=0.0,
                scale=scale,
            )[0].transpose(0, 1)

        args = (q, k, v) if history is None else (q, k, v, *history)
        if torch.is_grad_enabled() and any(t.requires_grad for t in args):
            parts.append(checkpoint(attention, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            parts.append(attention(*args))
    order = torch.cat([g[0] for g in groups])
    return torch.cat(parts).index_select(0, order.argsort())

"""DiffSynth H3 backbone with isolated SolarWM camera/precision compatibility."""

import torch
from diffsynth.models.minimax_h3_dit import (
    MiniMaxH3DiT,
    _apply_rope,
    _sdpa_varlen_attention,
)

from mora_world.models.camera import SCHEMA, full_sequence_prope
from mora_world.models.dit import ConditionedH3DiT
from mora_world.training.sequence_parallel import exchange_heads, exchange_rows


class H3Backbone(MiniMaxH3DiT):
    def _embed(
        self,
        *,
        x,
        audio_x,
        text_embeddings_selected,
        unique_timesteps,
        img_pos,
        audio_pos,
        text_pos,
        refiner_cu_seqlens,
        refiner_max_seqlen,
        seq_len,
        device,
    ):
        video = self.video_patch_proj(x[0].index_select(0, img_pos))
        audio = self.audio_patch_proj(audio_x[0].index_select(0, audio_pos))
        text = self.condition_proj(text_embeddings_selected.to(self.condition_proj.weight.dtype))
        text = self.token_refiner(text, cu_seqlens=refiner_cu_seqlens, max_seqlen=refiner_max_seqlen)
        hidden = text.new_zeros((seq_len, self.hidden_size))
        hidden = hidden.index_copy(0, text_pos, text)
        hidden = hidden.index_copy(0, img_pos, video.to(text.dtype))
        hidden = hidden.index_copy(0, audio_pos, audio.to(text.dtype))
        return hidden, self.time_embedder(unique_timesteps, dtype=self.time_embedder.proj_in.weight.dtype)


class MoRAWorldDiT(ConditionedH3DiT):
    camera_schema = SCHEMA

    def set_training_parallelism(self, parallelism):
        if parallelism.size == 1:
            self.sequence_parallel = None
            self.sequence_parallel_size = 1
            return
        # ConditionModes validates the control architecture before sharding.
        heads = self.backbone.blocks[0].attn.num_heads
        if heads % parallelism.size:
            raise ValueError(f"H3 attention heads {heads} must divide across {parallelism.size} ranks")
        self.sequence_parallel = parallelism
        self.sequence_parallel_size = parallelism.size

    def _default_prope_attention(
        self,
        attention,
        hidden,
        *,
        rope_freqs,
        cu_seqlens,
        camera_positions,
        camera_frame_ids,
        camera_default_prope,
        ar_attention=None,
    ):
        total = hidden.shape[0]
        qkv = attention.qkv_proj(hidden).view(total, attention.num_heads, 3, attention.head_dim)
        q = _apply_rope(attention.q_norm(qkv[:, :, 0]), rope_freqs)
        k = _apply_rope(attention.k_norm(qkv[:, :, 1]), rope_freqs)
        v = qkv[:, :, 2]
        sp = self.sequence_parallel
        if sp is not None:
            # Keep Q/K/V in one collective, including during recomputation and
            # backward, where their independent autograd branches can reorder.
            local_qkv = torch.stack((q, k, v), dim=2).flatten(2)
            full_qkv = exchange_heads(local_qkv, sp.group).unflatten(2, (3, attention.head_dim))
            q, k, v = full_qkv.unbind(2)
        if camera_default_prope is not None:
            q, k, v, restore = full_sequence_prope(
                q, k, v, camera_default_prope, camera_positions, camera_frame_ids
            )
        if ar_attention is None:
            out = _sdpa_varlen_attention(q, k, v, cu_seqlens, attention.softmax_scale)
        elif getattr(ar_attention, "supports_cache_key", False):
            out = ar_attention.attend(q, k, v, scale=attention.softmax_scale, cache_key=id(attention))
        else:
            out = ar_attention.attend(q, k, v, scale=attention.softmax_scale)
        if camera_default_prope is not None:
            out = restore(out.transpose(0, 1)[None])[0].transpose(0, 1)
        if sp is not None:
            out = exchange_rows(out, sp.group)
        return attention.out_proj(out.reshape(total, -1))

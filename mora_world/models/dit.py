# SPDX-License-Identifier: Apache-2.0
# This file has been modified by the MoRA-World team.
# Adapted from DiffSynth-Studio's diffsynth/models/minimax_h3_dit.py at e988384.

"""MiniMax-H3 wrapper with configurable, target-video-only conditions."""

from __future__ import annotations

import torch
from diffsynth.core.gradient import gradient_checkpoint_forward
from diffsynth.models.minimax_h3_dit import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    _modulate_gate,
    _modulate_scale_shift,
)
from torch import nn

from mora_world.models import row_groups
from mora_world.models.action_adaln_default import (
    action_default_contract,
    action_modulation_indices,
    add_six_way_modulation,
)
from mora_world.models.conditioning import ConditionModes, H3ConditionFusionAdapter


def _memory_scale_rows(value, shift, scale, positions, indices, chunk_rows):
    if isinstance(indices, tuple):
        return row_groups.apply(value, positions, indices, shift, scale, gate=False)
    if not chunk_rows or len(positions) <= chunk_rows:
        return _modulate_scale_shift(value.index_select(0, positions), shift, scale, indices)
    return torch.cat(
        [
            _modulate_scale_shift(
                value.index_select(0, positions[i : i + chunk_rows]),
                shift,
                scale,
                indices[i : i + chunk_rows],
            )
            for i in range(0, len(positions), chunk_rows)
        ]
    )


def _memory_gate_rows(value, gate, other, positions, indices, chunk_rows):
    if isinstance(indices, tuple):
        return row_groups.apply(value, positions, indices, gate, other, gate=True)
    if not chunk_rows or len(positions) <= chunk_rows:
        return _modulate_gate(
            value.index_select(0, positions), gate, other.index_select(0, positions), indices
        )
    return torch.cat(
        [
            _modulate_gate(
                value.index_select(0, positions[i : i + chunk_rows]),
                gate,
                other.index_select(0, positions[i : i + chunk_rows]),
                indices[i : i + chunk_rows],
            )
            for i in range(0, len(positions), chunk_rows)
        ]
    )


class CheckpointScope(nn.Module):
    def forward(self, value, *, scope_fn):
        return scope_fn(value)


class ConditionedH3DiT(nn.Module):
    """Reference H3 transformer with causal and bidirectional attention.

    Conditions are never added to text, audio, keyframe, or padding rows. The
    target-video rows remain contiguous in the FL2VA layout, which is also the
    global row contract future Ulysses/SP code must shard.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        modes: ConditionModes,
        height: int,
        width: int,
        distillation: bool = False,
        action_adaln_default: dict | None = None,
    ):
        super().__init__()
        if backbone is None:
            raise ValueError("MiniMax-H3 transformer is required")
        self.backbone = backbone
        self.ar_checkpoint_scopes = (
            nn.ModuleList(CheckpointScope() for _ in backbone.blocks) if distillation else None
        )
        self.cache_time_projection = distillation
        self.group_action_rows = distillation
        self.modes = modes
        self.condition_adapter = H3ConditionFusionAdapter(
            int(backbone.hidden_size),
            len(backbone.blocks),
            modes,
            action_adaln_default=action_adaln_default,
        )
        self.sequence_parallel_size = 1
        self.sequence_parallel = None
        self.action_condition_contract = action_default_contract(action_adaln_default)
        self.height, self.width = int(height), int(width)
        self.patch_h, self.patch_w = self.height // 32, self.width // 32
        if min(self.patch_h, self.patch_w) < 1:
            raise ValueError("Invalid H3 camera patch grid")

    @property
    def hidden_size(self) -> int:
        return int(self.backbone.hidden_size)

    @property
    def blocks(self):
        return self.backbone.blocks

    @property
    def final_layer(self):
        return self.backbone.final_layer

    def freeze_unused_audio_output(self) -> None:
        self.backbone.final_layer.audio_out.requires_grad_(False)

    def _forward_conditioned_block(
        self,
        block: nn.Module,
        layer_index: int,
        hidden: torch.Tensor,
        *,
        t_emb: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_freqs: torch.Tensor,
        cu_seqlens: torch.Tensor,
        target_img_pos: torch.Tensor,
        mobact_conditions: dict,
        camera_positions: torch.Tensor | None,
        camera_frame_ids: torch.Tensor | None,
        action_indices: torch.Tensor | None = None,
        default_action_encoded: tuple | None = None,
        fixed_adaln=None,
        ar_attention=None,
    ) -> torch.Tensor:
        """Apply action modulation only to target video rows."""
        memory_chunk_rows = int(mobact_conditions.get("memory_modulation_chunk_rows", 0))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.adaln_proj(t_emb) if fixed_adaln is None else fixed_adaln
        )
        # Run each independent projection inside its checkpointed block.
        default_affine = self.condition_adapter.action_default.project(default_action_encoded, layer_index)
        action_params = add_six_way_modulation(
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp),
            default_affine,
            modalities=MINIMAX_H3_ADALN_MODALITY_NUM,
        )
        residual = hidden
        h = block.norm1(hidden)
        normalized = h
        h = _modulate_scale_shift(h, shift_msa, scale_msa, combined_indices)
        video = _memory_scale_rows(
            normalized,
            action_params[0],
            action_params[1],
            target_img_pos,
            action_indices,
            memory_chunk_rows,
        )
        h = h.index_copy(0, target_img_pos, video)
        if mobact_conditions.get("camera_valid", True) and camera_positions is None:
            raise ValueError("H3 PRoPE requires aligned camera positions")
        attn_output = self._default_prope_attention(
            block.attn,
            h,
            rope_freqs=rope_freqs,
            cu_seqlens=cu_seqlens,
            camera_positions=camera_positions,
            camera_frame_ids=camera_frame_ids,
            camera_default_prope=mobact_conditions.get("camera_default_prope"),
            ar_attention=ar_attention,
        )
        hidden = _modulate_gate(residual, gate_msa, attn_output, combined_indices)
        video = _memory_gate_rows(
            residual, action_params[2], attn_output, target_img_pos, action_indices, memory_chunk_rows
        )
        hidden = hidden.index_copy(0, target_img_pos, video)
        residual = hidden
        h = block.norm2(hidden)
        normalized = h
        h = _modulate_scale_shift(h, shift_mlp, scale_mlp, combined_indices)
        video = _memory_scale_rows(
            normalized,
            action_params[3],
            action_params[4],
            target_img_pos,
            action_indices,
            memory_chunk_rows,
        )
        h = h.index_copy(0, target_img_pos, video)
        if getattr(self, "shared_mlp_checkpoint", False) and torch.is_grad_enabled():
            mlp_output = gradient_checkpoint_forward(
                block.mlp, True, getattr(self, "offload_inner_mlp", True), h
            )
        else:
            mlp_output = block.mlp(h)
        hidden = _modulate_gate(residual, gate_mlp, mlp_output, combined_indices)
        video = _memory_gate_rows(
            residual, action_params[5], mlp_output, target_img_pos, action_indices, memory_chunk_rows
        )
        hidden = hidden.index_copy(0, target_img_pos, video)
        return hidden

    def forward(
        self,
        x,
        audio_x,
        img_position_ids,
        unique_timesteps,
        inverse_indices,
        update_mask,
        token_tags,
        prompt_embeds,
        img_pos_info,
        audio_pos_info,
        text_pos_info,
        img_pos_for_infer_output_info,
        packed_seq_params,
        refiner_packed_seq_params,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        update_audio_mask=None,
        skip_mask_out_condition=False,
        mobact_conditions=None,
        ar_attention=None,
        ar_video_copies=1,
        memory_pos_info=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        backbone = self.backbone
        if getattr(self, "ar_required", False) and ar_attention is None:
            raise ValueError("AR student requires causal attention")
        inverse_indices = inverse_indices.view(-1).to(torch.long)
        token_tags = token_tags.view(-1).to(torch.long)
        img_pos = img_pos_info["position_ids"].view(-1).to(torch.long)
        audio_pos = audio_pos_info["position_ids"].view(-1).to(torch.long)
        text_pos = text_pos_info["position_ids"].view(-1).to(torch.long)
        infer_out_pos = img_pos_for_infer_output_info["position_ids"].view(-1).to(torch.long)
        cu_seqlens = packed_seq_params["cu_seqlens_q"].to(torch.int32)
        refiner_cu = refiner_packed_seq_params["cu_seqlens_q"].to(torch.int32)
        refiner_max = int(refiner_packed_seq_params["max_seqlen_q"])
        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError(f"x must be [1,S,C], got {list(x.shape)}")
        if mobact_conditions is None:
            raise KeyError("MoRA-World requires mobact_conditions")

        seq_len = int(x.shape[1])
        device = x.device
        rope_freqs = backbone.rope(img_position_ids).to(device)
        decoder_input, t_emb = backbone._embed(
            x=x,
            audio_x=audio_x,
            text_embeddings_selected=prompt_embeds,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos.to(device),
            audio_pos=audio_pos.to(device),
            text_pos=text_pos.to(device),
            refiner_cu_seqlens=refiner_cu.to(device),
            refiner_max_seqlen=refiner_max,
            seq_len=seq_len,
            device=device,
        )

        latent_shape = mobact_conditions.get("latent_shape")
        if not isinstance(latent_shape, (tuple, list)) or len(latent_shape) != 3:
            raise ValueError("mobact_conditions.latent_shape=(T,H,W) is required")
        latent_t, latent_h, latent_w = (int(item) for item in latent_shape)
        tokens_per_frame = int(mobact_conditions["tokens_per_frame"])
        if ar_video_copies not in (1, 2):
            raise ValueError("AR expects one or two video streams")
        if ar_video_copies == 2 and ar_attention is None:
            raise ValueError("Teacher forcing requires causal attention")
        if ar_attention is not None and self.modes.action_map_uses_sparse_reference:
            raise ValueError("AR requires a control for every video group")
        stream_tokens = latent_t * tokens_per_frame
        expected_tokens = stream_tokens * ar_video_copies
        if tokens_per_frame != (latent_h // 2) * (latent_w // 2):
            raise ValueError("tokens_per_frame does not match H3 video patch grid")
        if expected_tokens > img_pos.numel():
            raise ValueError(
                f"target condition rows={expected_tokens} exceed image positions={img_pos.numel()}"
            )
        target_img_pos = img_pos[-expected_tokens:].to(device)
        memory_pos = (
            img_pos.new_empty(0)
            if memory_pos_info is None
            else memory_pos_info["position_ids"].to(device=device, dtype=torch.long)
        )
        if memory_pos.numel():
            if self.ar_checkpoint_scopes is None and ar_video_copies != 1:
                raise ValueError("AR memory requires a single target stream")
            if ar_attention is None:
                raise ValueError("Memory requires causal attention")
            if (
                memory_pos.unique().numel() != memory_pos.numel()
                or not torch.isin(memory_pos, img_pos[:-expected_tokens]).all()
            ):
                raise ValueError("Memory rows must be unique conditioning image rows")
        base_img_pos = img_pos[~torch.isin(img_pos, memory_pos)] if memory_pos.numel() else img_pos
        reference_count = base_img_pos.numel() - expected_tokens
        frame_ids = mobact_conditions.get("visual_reference_frame_ids")
        if frame_ids is None or reference_count < tokens_per_frame or reference_count % tokens_per_frame:
            raise ValueError("Action map references require an anchor and complete reference frames")
        reference_frames = torch.as_tensor(frame_ids, device=device)
        if reference_frames.shape != (reference_count,):
            raise ValueError("Action map reference frame IDs must match the packed reference rows")
        if self.modes.uses_conv3d:
            if ar_video_copies != 1 or reference_count != tokens_per_frame or reference_frames.any():
                raise ValueError("Conv3D requires only the first-frame anchor")
            residual = self.condition_adapter.action_map_dense_convadapter(
                mobact_conditions["action_map_groups"], latent_shape
            )
            decoder_input = decoder_input.index_add(0, target_img_pos, residual.to(decoder_input))
        elif reference_count < 2 * tokens_per_frame:
            raise ValueError("Missing action map references")
        elif self.modes.action_map_uses_sparse_reference:
            if reference_frames.dtype != torch.long:
                raise ValueError("Sparse action map reference frame IDs must be int64")
            groups = reference_frames.reshape(-1, tokens_per_frame)
            selected = groups[1:, 0]
            aligned = (
                (groups == groups[:, :1]).all()
                & (groups[0, 0] == 0)
                & (selected[0] >= 0)
                & (selected[-1] < latent_t)
                & (selected[1:] > selected[:-1]).all()
            )
            if not aligned:
                raise ValueError("Invalid sparse action map reference frame IDs")
        else:
            expected_frames = torch.cat(
                (
                    torch.zeros(tokens_per_frame, dtype=torch.long, device=device),
                    torch.arange(latent_t, device=device).repeat_interleave(tokens_per_frame),
                )
            )
            if not torch.equal(reference_frames, expected_frames):
                raise ValueError("Action map references require one reference per target frame")
            reference_frames = reference_frames.to(dtype=torch.long)
        camera_default_prope = mobact_conditions.get("camera_default_prope")
        camera_missing = mobact_conditions.get("camera_valid", True) is False
        if camera_missing and (camera_default_prope is not None or memory_pos.numel()):
            raise ValueError("Camera-free samples cannot provide camera tracks or geometric Memory")
        camera_positions = None
        camera_frame_ids = None
        if camera_default_prope is not None:
            if camera_default_prope.get("schema") != self.camera_schema:
                raise ValueError("Unsupported default_prope camera schema")
            viewmats = torch.as_tensor(
                camera_default_prope.get("viewmats"), device=device, dtype=torch.float32
            )
            intrinsic = torch.as_tensor(
                camera_default_prope.get("intrinsic"), device=device, dtype=torch.float32
            )
            frame_track = torch.as_tensor(
                camera_default_prope.get("frame_ids"), device=device, dtype=torch.long
            )
            camera_ids = camera_default_prope.get("visual_camera_track_ids")
            track_len = latent_t if camera_ids is None else 3 * latent_t
            if tuple(viewmats.shape) != (track_len, 4, 4) or tuple(intrinsic.shape) != (track_len, 3, 3):
                raise ValueError("Bad default_prope camera track shapes")
            if not torch.equal(frame_track, torch.arange(track_len, device=device)):
                raise ValueError("default_prope frame_ids must be the explicit latent camera track")
            anchor_rows = int(camera_default_prope.get("anchor_rows", tokens_per_frame))
            if anchor_rows != tokens_per_frame:
                raise ValueError("default_prope anchor_rows must match one H3 image frame")
            # Aligned proxy rows use their target frame's camera, just as they
            # share that frame's native RoPE coordinates in SolarRenderer.
            camera_positions = base_img_pos.to(device)
            camera_frame_ids = torch.cat(
                (
                    reference_frames,
                    torch.arange(latent_t, device=device)
                    .repeat_interleave(tokens_per_frame)
                    .repeat(ar_video_copies),
                )
            )
            if camera_ids is not None:
                track_ids = torch.as_tensor(camera_ids, device=device)
                if ar_video_copies == 2:
                    track_ids = torch.cat((track_ids, track_ids[-stream_tokens:]))
                if (
                    track_ids.shape != camera_frame_ids.shape
                    or track_ids.dtype != torch.long
                    or (track_ids < 0).any()
                    or (track_ids >= track_len).any()
                    or not torch.equal(track_ids.remainder(latent_t), camera_frame_ids)
                ):
                    raise ValueError("Per-view PRoPE camera IDs must match the visual token times")
                camera_frame_ids = track_ids
            # Cropping recent history must not move the real anchor camera.
            extra_views = []
            extra_K = []
            offset = track_len
            anchor_override = mobact_conditions.get("memory_anchor_camera")
            if anchor_override is not None:
                av = anchor_override["viewmats"].to(viewmats)
                ak = anchor_override["intrinsic"].to(intrinsic)
                if av.shape != (tokens_per_frame, 4, 4) or ak.shape != (tokens_per_frame, 3, 3):
                    raise ValueError("Memory anchor camera must align with anchor patches")
                camera_frame_ids = camera_frame_ids.clone()
                camera_frame_ids[:tokens_per_frame] = torch.arange(
                    offset, offset + tokens_per_frame, device=device
                )
                extra_views.append(av)
                extra_K.append(ak)
                offset += tokens_per_frame
            if memory_pos.numel():
                memory = mobact_conditions["memory_camera"]
                mv = memory["viewmats"].to(viewmats)
                mk = memory["intrinsic"].to(intrinsic)
                if mv.shape != (memory_pos.numel(), 4, 4) or mk.shape != (memory_pos.numel(), 3, 3):
                    raise ValueError("Memory PRoPE rows/cameras must align")
                camera_positions = torch.cat((camera_positions, memory_pos))
                camera_frame_ids = torch.cat(
                    (camera_frame_ids, torch.arange(offset, offset + len(mv), device=device))
                )
                extra_views.append(mv)
                extra_K.append(mk)
                offset += len(mv)
            if extra_views:
                camera_default_prope = {
                    **camera_default_prope,
                    "viewmats": torch.cat((viewmats, *extra_views)),
                    "intrinsic": torch.cat((intrinsic, *extra_K)),
                    "frame_ids": torch.arange(offset, device=device),
                }
                mobact_conditions = {**mobact_conditions, "camera_default_prope": camera_default_prope}

        combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags.clamp(min=0)).to(
            device
        )
        inverse_indices = inverse_indices.to(device)

        default_action_encoded = self.condition_adapter.action_default_embeddings(mobact_conditions)
        if tuple(default_action_encoded[0].shape) != (
            latent_t,
            self.hidden_size,
        ):
            raise ValueError("adaln_default embeddings must match H3 latent frames and hidden width")

        def stream_indices(indices, modalities):
            return torch.cat(
                [
                    action_modulation_indices(
                        part, frames=latent_t, tokens_per_frame=tokens_per_frame, modalities=modalities
                    )
                    for part in indices.split(stream_tokens)
                ]
            )

        action_indices = stream_indices(
            combined_indices.index_select(0, target_img_pos), MINIMAX_H3_ADALN_MODALITY_NUM
        )
        # Only the current target changes between denoising evaluations.
        # Keep native RoPE, camera and action coordinates when compacting rows.
        if getattr(ar_attention, "video_only", False):
            if torch.is_grad_enabled() or ar_video_copies != 1:
                raise ValueError("Video-only fast path is rollout-only")
            decoder_input = decoder_input.index_select(0, target_img_pos)
            combined_indices = combined_indices.index_select(0, target_img_pos)
            inverse_indices = inverse_indices.index_select(0, target_img_pos)
            rope_freqs = rope_freqs.index_select(0, target_img_pos)
            seq_len = expected_tokens
            if not camera_missing:
                camera_frame_ids = camera_frame_ids[reference_count : reference_count + seq_len]
            target_img_pos = torch.arange(seq_len, device=device)
            infer_out_pos = target_img_pos
            camera_positions = None if camera_missing else target_img_pos
            audio_pos = audio_pos[:0]
        hidden = decoder_input
        cu_seqlens = cu_seqlens.to(device)
        sp = self.sequence_parallel
        if sp is not None:
            if camera_default_prope is None and not camera_missing:
                raise ValueError("H3 mixed-training SP requires a packed H3 PRoPE camera track")
            start, stop = sp.bounds(seq_len)
            hidden = hidden[start:stop]
            combined_indices = combined_indices[start:stop]
            inverse_indices = inverse_indices[start:stop]
            rope_freqs = rope_freqs[start:stop]
            local_target = (target_img_pos >= start) & (target_img_pos < stop)
            target_img_pos = target_img_pos[local_target] - start
            action_indices = action_indices[local_target]
        if getattr(self, "group_action_rows", False):
            action_indices = row_groups.plan(action_indices)
        for layer_index, block in enumerate(backbone.blocks):
            # Frozen time projections are shared by original and recomputed forward.
            # Bind per-block values in the closure, never store batch-specific data on modules.
            projection = None
            frozen = getattr(ar_attention, "frozen_projection", None)
            if self.cache_time_projection and frozen is not None:
                if torch.is_grad_enabled() or t_emb.requires_grad:
                    raise ValueError("Sampling projections are local to one no-grad rollout")
                if layer_index not in frozen:
                    if any(p.requires_grad for p in block.adaln_proj.parameters()):
                        raise ValueError("Cannot reuse trainable time projection")
                    frozen[layer_index] = block.adaln_proj(t_emb)
                projection = frozen[layer_index]
            elif getattr(self, "cache_time_projection", False) and use_gradient_checkpointing:
                if t_emb.requires_grad or any(p.requires_grad for p in block.adaln_proj.parameters()):
                    raise ValueError("Only frozen time projections are eligible")
                with torch.no_grad():
                    projection = block.adaln_proj(t_emb)

            def conditioned_forward(value, *, _block=block, _layer_index=layer_index, _fixed=projection):
                return self._forward_conditioned_block(
                    _block,
                    _layer_index,
                    value,
                    t_emb=t_emb,
                    combined_indices=combined_indices,
                    rope_freqs=rope_freqs,
                    cu_seqlens=cu_seqlens,
                    target_img_pos=target_img_pos,
                    mobact_conditions=mobact_conditions,
                    camera_positions=camera_positions,
                    camera_frame_ids=camera_frame_ids,
                    action_indices=action_indices,
                    default_action_encoded=default_action_encoded,
                    fixed_adaln=_fixed,
                    ar_attention=ar_attention,
                )

            if self.ar_checkpoint_scopes is None:
                hidden = gradient_checkpoint_forward(
                    conditioned_forward,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    hidden,
                )
                continue
            hidden = gradient_checkpoint_forward(
                self.ar_checkpoint_scopes[layer_index],
                use_gradient_checkpointing,
                use_gradient_checkpointing_offload,
                hidden,
                scope_fn=conditioned_forward,
            )

        video_logits, audio_logits = backbone.final_layer(
            hidden, t_emb=t_emb, inverse_indices=inverse_indices
        )
        if sp is not None:
            from mora_world.training.sequence_parallel import gather_rows

            video_logits = gather_rows(video_logits, sp.group)
            audio_logits = gather_rows(audio_logits, sp.group)
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device))
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(
                    f"update_mask length mismatch: {update_mask.shape[0]} != {video_logits.shape[0]}"
                )
            video_logits = video_logits * update_mask.unsqueeze(-1)
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits

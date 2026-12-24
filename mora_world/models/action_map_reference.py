"""SolarRenderer-style action maps: native H3 visual rows with aligned RoPE.

No new projection or type embedding is introduced. The frozen video VAE maps
RGB action maps to H3's 24-channel latents; H3's native video patch projection
and self attention read them alongside the anchor and target video.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from mora_world.data.temporal import h3_temporal_groups


def reference_frame_indices(num_frames: int, source_fps: float, reference_fps: int) -> list[int]:
    """Keep each H3 group containing a sample on the reference time grid."""
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Expected positive finite source FPS, got {source_fps}")
    if reference_fps <= 0:
        raise ValueError(f"Expected positive reference FPS, got {reference_fps}")
    frame_stride = source_fps / reference_fps
    last_sample = (num_frames - 1) / frame_stride
    selected = []
    for frame_id, (start, end) in enumerate(h3_temporal_groups(num_frames)):
        sample = math.ceil(start / frame_stride)
        if sample <= last_sample and sample * frame_stride < end:
            selected.append(frame_id)
    return selected


@torch.no_grad()
def encode_action_map(pipe, rgb, *, model, target_shape):
    """Encode one [3,F,H,W] map in [-1,1], matching Stage-1 VAE scaling."""
    from mora_world.models.bundles import resolve_model_bundle
    from mora_world.models.pipeline import load_h3_pipeline_components

    rgb = torch.as_tensor(rgb, dtype=torch.float32, device=pipe.device)
    if rgb.ndim != 4 or rgb.shape[0] != 3:
        raise ValueError("action_map RGB must be [3,F,H,W]")
    if not torch.isfinite(rgb).all() or rgb.min() < -1.0001 or rgb.max() > 1.0001:
        raise ValueError("action_map RGB must be finite and in [-1,1]")
    # Load once, on the same device as the assembler. Also works with the
    # lightweight SolarWM packed_pipe, which initially has no encoder.
    if getattr(pipe, "video_vae", None) is None:
        loaded = load_h3_pipeline_components(
            resolve_model_bundle(model["model_id"]),
            model_base=model["model_base"],
            components=("video_vae",),
            device=pipe.device,
            with_processor=False,
        )
        pipe.video_vae = loaded.video_vae
    pipe.video_vae.eval().requires_grad_(False)
    pipe.video_vae.to(pipe.device)
    # encode_video expects [0,1], just like preprocess_video(min_value=0).
    try:
        latents = pipe.video_vae.encode_video(((rgb + 1.0) * 0.5).unsqueeze(0), dtype=pipe.torch_dtype)
    finally:
        # The encoder is unused by the denoiser/backward. Retain its weights
        # on CPU between samples rather than reserving training GPU memory.
        if model.get("action_map_reference", {}).get("offload_vae", True):
            pipe.video_vae.to("cpu")
    if tuple(latents.shape) != tuple(target_shape):
        raise ValueError(f"action_map VAE shape {tuple(latents.shape)} != target {tuple(target_shape)}")
    if not torch.isfinite(latents).all():
        raise ValueError("Non-finite action_map VAE latents")
    return latents.detach().to(dtype=pipe.torch_dtype)


def pack_reference(
    pipe,
    *,
    prompt_embeds,
    text_token_tags,
    video_latents,
    audio_latents,
    keyframe_anchor,
    map_latents,
    map_frame_ids: Sequence[int] | None = None,
):
    """Return aligned packed metadata, combined reference rows and frame IDs.

    Physical order: text | first-frame anchor | action-map video | audio |
    noisy target | padding. Only rotary coordinates are shared; token contents
    and diffusion times remain separate.
    """
    from diffsynth.models.minimax_h3_dit import patchify_video
    from diffsynth.pipelines.minimax_h3_audio_video import (
        MiniMaxH3Unit_PackedSequenceBuilder,
    )

    if map_latents is not None and tuple(map_latents.shape) != tuple(video_latents.shape):
        raise ValueError("action_map and target latent grids must match exactly")
    _, channels, frames, height, width = video_latents.shape
    if channels != 24 or height % 2 or width % 2:
        raise ValueError("Expected H3 [1,24,T,even_H,even_W] latent grid")
    per_frame = (height // 2) * (width // 2)
    if tuple(keyframe_anchor.shape) != (per_frame, 96):
        raise ValueError("Reference path requires one H3 first-frame anchor")
    selected = None
    anchor = keyframe_anchor
    if map_latents is None:
        if map_frame_ids is not None:
            raise ValueError("Conv3D uses the first-frame anchor without reference indices")
    else:
        if map_frame_ids is not None:
            ids = list(map_frame_ids)
            if not ids or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= frames:
                raise ValueError("Action map frame IDs must be unique, increasing and within the target grid")
            selected = torch.tensor(ids, device=map_latents.device, dtype=torch.long)
            map_latents = map_latents.index_select(2, selected)
        rows = patchify_video(map_latents)
        anchor = torch.cat((keyframe_anchor.to(rows), rows), dim=0)
    # Reuse native FL2VA packing for the anchor and the retained proxy frames.
    packed = MiniMaxH3Unit_PackedSequenceBuilder().process(
        pipe,
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        video_latents=video_latents,
        audio_latents=audio_latents,
        keyframe_cond_anchor=anchor,
        keyframe_indices=[0] * (len(anchor) // per_frame),
        ref_blocks=None,
    )["packed"]
    img = packed["img_pos"]
    if map_latents is None:
        return packed, anchor, img.new_zeros(per_frame)
    proxy_pos = img[per_frame : len(anchor)]
    target_pos = img[len(anchor) :]
    if selected is None:
        selected = torch.arange(frames, device=img.device)
    else:
        selected = selected.to(img.device)
        target_pos = target_pos.view(frames, per_frame).index_select(0, selected).flatten()
    positions = packed["img_position_ids"].clone()
    positions[0, proxy_pos] = positions[0, target_pos]
    packed["img_position_ids"] = positions
    reference_frames = torch.cat(
        (torch.zeros(per_frame, device=img.device, dtype=torch.long), selected.repeat_interleave(per_frame))
    )
    return packed, anchor, reference_frames

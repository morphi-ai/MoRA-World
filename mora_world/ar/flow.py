"""Current-block FM and causal generation; Memory and history remain clean inputs."""

import torch
from diffsynth.models.minimax_h3_dit import unpatchify_video

from mora_world.ar.causal_attention import build_attention
from mora_world.models.flow import model_kwargs, schedule

OBJECTIVE = "ref2va_memory_w6_m5_single_target_fm_v1"


def native_kwargs(inputs, video, times, *, audio, audio_t, checkpoint=False, offload=False):
    p = inputs["packed"]
    t, h, w = video.shape[2:]
    r = inputs["mobact_conditions"]["tokens_per_frame"]
    if times.shape != (t,):
        raise ValueError("Times must align with all history/target latent frames")
    kw = model_kwargs(inputs, video, audio, 1.0, audio_t, checkpoint=checkpoint, offload=offload)
    row_times = torch.ones(p["seq_len"], device=video.device, dtype=torch.float32)
    row_times[p["audio_pos"]] = audio_t
    ref = len(inputs["mobact_conditions"]["visual_reference_frame_ids"])
    row_times[p["img_pos"][:ref]] = 0.999
    row_times[p["img_pos"][-t * r :]] = times.repeat_interleave(r)
    unique, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
    kw.update(
        unique_timesteps=unique,
        inverse_indices=inverse,
        ar_attention=build_attention(inputs),
        ar_video_copies=1,
        memory_pos_info={"position_ids": p.get("memory_pos", p["img_pos"].new_empty(0))},
        img_pos_for_infer_output_info={"position_ids": p["img_pos"][-5 * r :]},
    )
    return kw


def training_loss(
    model,
    inputs,
    generator,
    *,
    offload=True,
    replay,
    scene=None,
    optimizer_step=0,
    sp=None,
):
    clean = inputs["input_latents"].float()
    frames = clean.shape[2]
    if frames % 5 or not 5 <= frames <= 30:
        raise ValueError("Expected complete W6 history/target blocks")
    audio_clean = inputs["silent_audio_latents"].float()
    an = torch.randn(audio_clean.shape, device=clean.device, generator=generator)
    sigma = torch.rand((), device=clean.device, generator=generator)
    at = 1 - 3 * sigma / (1 + 2 * sigma)
    audio = at * audio_clean + (1 - at) * an
    sigma = torch.rand((), device=clean.device, generator=generator)
    tv = 1 - 12 * sigma / (1 + 11 * sigma)
    target = clean[:, :, -5:]
    noise = torch.randn(target.shape, device=clean.device, generator=generator)
    conditions = inputs["mobact_conditions"]
    if conditions.get("camera_valid", True) is False:
        layout = "magpie"
    else:
        camera = conditions["camera_default_prope"]
        layout = "multiview" if camera.get("visual_camera_track_ids") is not None else "head"
    target_state, supervision, history, replay_info = replay.prepare(
        target, noise, clean[:, :, :-5], tv, scene=scene, layout=layout, optimizer_step=optimizer_step
    )
    video = torch.cat((history, target_state), dim=2)
    times = torch.ones(frames, device=clean.device)
    times[-5:] = tv
    out, _ = model(
        **native_kwargs(inputs, video, times, audio=audio, audio_t=at, checkpoint=True, offload=offload)
    )
    pred = unpatchify_video(out, 5, *video.shape[3:]).float()
    loss = (pred - supervision).square().mean()
    replay_info["collected_this_target"] = replay.collect(
        pred, supervision, tv, scene=scene, layout=layout, sp=sp
    )
    replay_info["bank_bytes_after"] = replay.bytes
    return loss, dict(
        objective=OBJECTIVE,
        video_t=float(tv),
        audio_t=float(at),
        error_replay=replay_info,
        supervised_latents=5,
        history_latents=frames - 5,
        memory_images=len(inputs["packed"].get("memory_pos", []))
        // inputs["mobact_conditions"]["tokens_per_frame"],
    )


@torch.no_grad()
def generate_chunk(model, inputs, history, *, seed=42, nfe=29):
    if "input_latents" in inputs:
        raise ValueError("Inference inputs must not contain target GT")
    t, h, w = inputs["mobact_conditions"]["latent_shape"]
    if history.shape != (1, 24, t - 5, h, w) or nfe < 1:
        raise ValueError("Wrong history or NFE")
    generator = torch.Generator(device=history.device).manual_seed(seed)
    current = torch.randn((1, 24, 5, h, w), device=history.device, generator=generator)
    ac = inputs["silent_audio_latents"].float()
    an = torch.randn(ac.shape, device=history.device, generator=generator)
    sigmas, times = schedule(nfe + 1, 12.0)
    _, audio_times = schedule(nfe + 1, 3.0)
    for i, tv in enumerate(times):
        ts = torch.ones(t, device=history.device)
        ts[-5:] = float(tv)
        at = float(audio_times[i])
        out, _ = model(
            **native_kwargs(
                inputs, torch.cat((history, current), 2), ts, audio=at * ac + (1 - at) * an, audio_t=at
            )
        )
        pred = unpatchify_video(out, 5, h, w).float()
        ratio = float(sigmas[i + 1] / sigmas[i])
        current = ratio * current + (1 - ratio) * (current + (1 - float(tv)) * pred)
        if not torch.isfinite(current).all():
            raise FloatingPointError("Nonfinite generated Memory chunk")
    return current

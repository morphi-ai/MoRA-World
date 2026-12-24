"""Stage0.5 data-ward FM and exact upstream shifted grid on cached 73-frame windows."""

import numpy as np
import torch
from diffsynth.models.minimax_h3_dit import pack_audio, patchify_video, unpatchify_video


def schedule(points=50, shift=12.0):
    base = np.linspace(1.0, 0.0, points, dtype=np.float32)
    sigma = shift * base / (1.0 + (shift - 1.0) * base)
    return sigma, 1.0 - sigma[:-1]


def model_kwargs(
    inputs, video, audio, video_t, audio_t, *, checkpoint=False, offload=False, dtype=torch.float32
):
    packed = inputs["packed"]
    device = video.device
    img, aud, text = [packed[k] for k in ("img_pos", "audio_pos", "text_pos")]
    anchor = inputs.get("ref_visual_anchor", inputs["keyframe_cond_anchor"]).to(dtype)
    n = len(anchor)
    sequence = int(packed["seq_len"])
    x = torch.zeros(1, sequence, 96, device=device, dtype=dtype)
    x[0].index_copy_(0, img[:n], anchor)
    x[0].index_copy_(0, img[n:], patchify_video(video.to(dtype)))
    ax = torch.zeros(1, sequence, 32, device=device, dtype=dtype)
    ax[0].index_copy_(0, aud, pack_audio(audio.to(dtype)))
    row_times = torch.zeros(sequence, device=device, dtype=torch.float32)
    row_times[text] = video_t
    row_times[img[n:]] = video_t
    row_times[aud] = audio_t
    row_times[img[:n]] = 0.999
    times, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
    return dict(
        x=x,
        audio_x=ax,
        img_position_ids=packed["img_position_ids"],
        unique_timesteps=times,
        inverse_indices=inverse,
        update_mask=None,
        token_tags=packed["token_tags"],
        prompt_embeds=inputs["prompt_embeds"],
        img_pos_info={"position_ids": img},
        audio_pos_info={"position_ids": aud},
        text_pos_info={"position_ids": text},
        img_pos_for_infer_output_info={"position_ids": img[n:]},
        packed_seq_params={
            "cu_seqlens_q": packed["cu_seqlens"],
            "max_seqlen_q": int(packed["cu_seqlens"][1]),
        },
        refiner_packed_seq_params={
            "cu_seqlens_q": torch.tensor([0, len(text), len(text)], device=device, dtype=torch.int32),
            "max_seqlen_q": len(text),
        },
        skip_mask_out_condition=True,
        use_gradient_checkpointing=checkpoint,
        use_gradient_checkpointing_offload=offload,
        mobact_conditions=inputs["mobact_conditions"],
    )


def velocity(model, inputs, video, audio, video_t, audio_t, *, checkpoint=False, offload=False):
    rows, _ = model(
        **model_kwargs(inputs, video, audio, video_t, audio_t, checkpoint=checkpoint, offload=offload)
    )
    return unpatchify_video(rows, *video.shape[2:]).float()


@torch.no_grad()
def generate(model, inputs, *, seed=42, points=50, progress=None):
    device = inputs["keyframe_cond_anchor"].device
    generator = torch.Generator(device=device).manual_seed(seed)
    # No target values are used. Only geometry from the model contract is needed.
    t, h, w = inputs["mobact_conditions"]["latent_shape"]
    audio_clean = inputs["silent_audio_latents"].float()
    audio_noise = torch.randn(audio_clean.shape, device=device, dtype=torch.float32, generator=generator)
    current = torch.randn((1, 24, t, h, w), device=device, dtype=torch.float32, generator=generator)
    sigmas, times = schedule(points, 12.0)
    _, audio_times = schedule(points, 3.0)
    for i, (tv, ta) in enumerate(zip(times, audio_times)):
        audio = float(ta) * audio_clean + (1.0 - float(ta)) * audio_noise
        pred = velocity(model, inputs, current, audio, float(tv), float(ta))
        # Same arithmetic expression as upstream's Stage0.5 sampler.
        denoised = current + (1.0 - float(tv)) * pred
        ratio = float(sigmas[i + 1] / sigmas[i])
        current = ratio * current + (1.0 - ratio) * denoised
        if not torch.isfinite(current).all():
            raise FloatingPointError(f"Non-finite sampling step {i}")
        if progress:
            progress(i + 1, len(times))
    return current


def training_loss(model, inputs, generator, *, offload=True):
    clean = inputs["input_latents"].float()
    device = clean.device

    def noise(x):
        return torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)

    audio_clean = inputs["silent_audio_latents"].float()
    audio_noise = noise(audio_clean)
    video_noise = noise(clean)

    def time(shift):
        sigma = torch.rand((), device=device, generator=generator, dtype=torch.float32)
        return 1.0 - shift * sigma / (1.0 + (shift - 1.0) * sigma)

    tv, ta = time(12.0), time(3.0)
    noisy = tv * clean + (1.0 - tv) * video_noise
    audio = ta * audio_clean + (1.0 - ta) * audio_noise
    pred = velocity(model, inputs, noisy, audio, tv, ta, checkpoint=True, offload=offload)
    loss = torch.nn.functional.mse_loss(pred, clean - video_noise)
    return loss, dict(video_t=float(tv), audio_t=float(ta))

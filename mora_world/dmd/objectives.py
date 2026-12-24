"""H3 flow objectives with explicit SolarWM SGF and CF++ rollout contracts."""

from dataclasses import dataclass

import torch
from diffsynth.models.minimax_h3_dit import unpatchify_video

from mora_world.models.flow import model_kwargs


def shifted_sigma(raw, shift=12.0):
    return shift * raw / (1.0 + (shift - 1.0) * raw)


def grid(evaluations, device, shift=12.0):
    return 1.0 - shifted_sigma(torch.linspace(1.0, 0.0, evaluations + 1, device=device), shift)


def noise_like(x, rng):
    return torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=rng)


def check_finite(x, name):
    if not torch.isfinite(x).all():
        raise FloatingPointError(name)
    return x


def independent_audio(inputs, rng, shift):
    """BI/Galaxea AR training distribution: independent U[0,1) audio sigma.

    This is a conditioning sample, not a predicted audio trajectory. Do not
    clip it to the DMD video-score interval or resample it within a CM pair.
    """
    clean = inputs["silent_audio_latents"].float()
    noise = noise_like(clean, rng)
    raw = torch.rand((), device=clean.device, dtype=torch.float32, generator=rng)
    time = 1.0 - shifted_sigma(raw, shift)
    return time * clean + (1.0 - time) * noise, time, raw


def prepare_student_inputs(inputs, rng, c):
    if "input_latents" in inputs:
        raise ValueError("Generator must not receive GT video")
    audio = inputs["silent_audio_latents"].float()
    raw = torch.rand((), device=audio.device, generator=rng)
    time = 1.0 - shifted_sigma(raw, c["audio_shift"])
    audio = time * audio + (1.0 - time) * noise_like(audio, rng)
    return {**inputs, "distill_audio": audio, "distill_audio_time": time}


def bidirectional_velocity(model, inputs, noisy, time, *, audio=None, audio_time=1.0, grad=False):
    if audio is None:
        audio = inputs["silent_audio_latents"].float()
    rows, _ = model(**model_kwargs(inputs, noisy, audio, time, audio_time, checkpoint=grad, offload=grad))
    return unpatchify_video(rows, *noisy.shape[2:]).float()


@dataclass
class Rollout:
    clean: torch.Tensor
    noisy_exit: torch.Tensor
    time: torch.Tensor
    exit_index: int
    forward_calls: int
    inputs: dict
    supervision_frames: int | None = None
    implementation: str = "prefix_recompute"
    clean_history_latents: list | None = None
    context: torch.Tensor | None = None


def choose_exit(device, rng, c, exit_index):
    n = c["num_denoising_evaluations"]
    if exit_index is None:
        value = torch.randint(0, n, (), device=device, generator=rng)
        if not c["per_rank_exit"] and torch.distributed.is_initialized():
            torch.distributed.broadcast(value, src=0)
        exit_index = int(value)
    if not 0 <= exit_index < n:
        raise ValueError("Invalid exit")
    return exit_index


@dataclass
class ScoreInputs:
    noisy: torch.Tensor
    noise: torch.Tensor
    time: torch.Tensor
    audio: torch.Tensor
    audio_time: torch.Tensor
    raw: torch.Tensor
    audio_raw: torch.Tensor | None = None
    noise_sigma: torch.Tensor | None = None


def score_inputs(clean, inputs, rng, c):
    raw = torch.randint(0, 1000, (), device=clean.device, generator=rng).float() / 1000.0

    def time(shift):
        return 1.0 - shifted_sigma(raw, shift).clamp(c["score_min_sigma"], c["score_max_sigma"])

    t = time(c["flow_shift"])
    noise = noise_like(clean, rng)
    audio, ta, audio_raw = independent_audio(inputs, rng, c["audio_shift"])
    sigma = 1.0 - t
    if c.get("reference_score_lookup", False):
        from mora_world.dmd.reference_schedule import lookup_sigma

        sigma = lookup_sigma(sigma, c["flow_shift"])
    return ScoreInputs((1.0 - sigma) * clean + sigma * noise, noise, t, audio, ta, raw, audio_raw, sigma)


def score(model, inputs, s, *, grad=False):
    observed = inputs.get("observed_prefix")
    if observed is not None:
        # Condition the BI teacher and critic on identical clean observations.
        # Only the generated suffix is noised, scored and passed to DMD/FM loss.
        if observed.size(2) != 25 or s.noisy.size(2) != 15:
            raise ValueError("Invalid Revisit score span")
        full = torch.cat((observed.detach().to(s.noisy), s.noisy), dim=2)
        kw = model_kwargs(inputs, full, s.audio, s.time, s.audio_time, checkpoint=grad, offload=grad)
        target = kw["img_pos_for_infer_output_info"]["position_ids"]
        times = kw["unique_timesteps"][kw["inverse_indices"]]
        times[target[: 25 * inputs["mobact_conditions"]["tokens_per_frame"]]] = 1.0
        ts, inv = torch.unique(times, sorted=True, return_inverse=True)
        kw.update(unique_timesteps=ts, inverse_indices=inv)
        rows, _ = model(**kw)
        return unpatchify_video(rows, *full.shape[2:])[:, :, 25:].float()
    return bidirectional_velocity(
        model, inputs, s.noisy, s.time, audio=s.audio, audio_time=s.audio_time, grad=grad
    )


def dmd_gradient(fake, real, generated):
    check_finite(fake, "fake score")
    check_finite(real, "real score")
    z = (generated.float() - real.float()).abs().mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-8)
    return check_finite((fake.float() - real.float()) / z, "DMD gradient")


def surrogate(output, gradient):
    # Match SGF+ reference surrogate arithmetic, preserving the parameter dtype.
    x = output.double()
    return 0.5 * (x - (x - gradient.detach().double()).detach()).square().mean()


def replay_metrics(a, b):
    rms = float((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-6))
    chunks = [
        float(
            (a[:, :, s:e] - b[:, :, s:e]).square().mean().sqrt()
            / b[:, :, s:e].square().mean().sqrt().clamp_min(1e-6)
        )
        for s, e in ((s, min(s + 5, b.shape[2])) for s in range(0, b.shape[2], 5))
    ]
    return {"relative_rms": rms, "per_chunk_relative_rms": chunks, "max_abs": float((a - b).abs().max())}

"""Shared student: one incremental rollout and one packed, differentiable replay."""

import torch
from diffsynth.models.minimax_h3_dit import unpatchify_video

from mora_world.dmd import objectives as obj
from mora_world.dmd.h3_cost import block_flops
from mora_world.dmd.m5_attention import ChunkKV, ReplayPlan
from mora_world.dmd.m5_packing import double_stream_packed
from mora_world.dmd.reference_schedule import lookup_sigma
from mora_world.memory.packing import slice_inputs
from mora_world.memory.sgf import attach, bank_for_window
from mora_world.models.flow import model_kwargs


class _CPUHistory(dict):
    """Store both control and video K/V on CPU, fetching only the active layer."""

    def __init__(self, device):
        super().__init__()
        self.device = device

    def __setitem__(self, key, pairs):
        super().__setitem__(key, tuple(tuple(t.cpu() for t in side) for side in pairs))

    def get(self, key, default=None):
        if key not in self:
            return default
        return tuple(tuple(t.to(self.device) for t in side) for side in self[key])


def call(student, x, video, video_time, attention, *, copies=1, grad=False):
    p = x["packed"]
    t, h, w = x["mobact_conditions"]["latent_shape"]
    rows = x["mobact_conditions"]["tokens_per_frame"]
    kw = model_kwargs(
        x, video, x["distill_audio"], 1.0, x["distill_audio_time"], checkpoint=grad, offload=grad
    )
    times = video.new_ones(p["seq_len"], dtype=torch.float32)
    times[p["audio_pos"]] = x["distill_audio_time"]
    ref = len(x["mobact_conditions"]["visual_reference_frame_ids"])
    times[p["img_pos"][:ref]] = 0.999
    target = p["img_pos"][-t * rows :]
    times[target] = video_time
    unique, inverse = torch.unique(times, sorted=True, return_inverse=True)
    kw.update(
        unique_timesteps=unique,
        inverse_indices=inverse,
        ar_attention=attention,
        ar_video_copies=copies,
        memory_pos_info={"position_ids": p.get("memory_pos", target[:0])},
        img_pos_for_infer_output_info={"position_ids": target},
    )
    output, _ = student(**kw)
    return unpatchify_video(output, t, h, w).float()


@torch.no_grad()
def write_history(student, base, context, reader, projection=None):
    """One separate clean pass, using the original pre-retrieval layout."""
    reader.prefix_kv.clear()
    writer = ChunkKV(base, reader.cache, reader.previous, write=True)
    if projection is not None:
        writer.frozen_projection = projection
    call(student, base, context, 1.0, writer)
    return writer


@torch.no_grad()
def rollout(student, inputs, rng, *, config, exit_index=None, progress=None):
    inputs = obj.prepare_student_inputs(inputs, rng, config)
    frames, h, w = inputs["mobact_conditions"]["latent_shape"]
    device = inputs["keyframe_cond_anchor"].device
    if exit_index is None:
        if config.get("_inference"):
            exit_index = 3
        elif "_update_exit" in config:
            exit_index = config["_update_exit"]
            # Retain the old RNG position for the initial noise and score draw.
            torch.randint(0, 4, (), device=device, generator=rng)
        else:
            raise ValueError("Training rollout needs an update-scoped exit")
    exit_index = obj.choose_exit(device, rng, config, exit_index)
    steps = 4 if config.get("complete_rollout_steps", False) else exit_index + 1
    schedule = obj.grid(4, device, config["flow_shift"])
    observed = inputs.get("observed_prefix")
    offset = 0 if observed is None else observed.shape[2]
    if observed is not None and (frames != 40 or observed.shape != (1, 24, 25, h, w)):
        raise ValueError("Expected a complete 25+15 Revisit window")
    initial = torch.randn((1, 24, frames - offset, h, w), device=device, generator=rng)
    sigma = (
        lookup_sigma(torch.zeros((), device=device), config["flow_shift"])
        if (config.get("reference_context_lookup") and not config.get("_inference"))
        else 0.0
    )
    bank = bank_for_window(inputs, config)
    inputs = {
        k: v for k, v in inputs.items() if k not in ("observed_catalog", "revisit_catalog", "observed_prefix")
    }
    cache = _CPUHistory(device) if config.get("_offload_kv") else {}
    projections = [{} for _ in range(5)]
    outputs = []
    exits = []
    history = []
    groups = []
    sizes = []
    flops = tokens = calls = 0
    for chunk, start in enumerate(range(0, frames, 5)):
        end = min(start + 5, frames)
        base = slice_inputs(inputs, list(range(start, end)), include_target=False)
        if start < offset:
            # The five observed chunks prefill only clean W6, with no M5.
            context = observed[:, :, start:end].detach().float()
            writer = ChunkKV(base, cache, min(start, 25), write=True)
            call(student, base, context, 1.0, writer)
            groups.append(None)
            history.append(context)
            sizes.append(end)
            flops += writer.flops
            tokens += writer.tokens
            calls += 1
            if progress:
                progress(chunk + 1, calls)
            continue
        current = initial[:, :, start - offset : end - offset]
        m = bank.read(chunk) if bank is not None else None
        groups.append(m)
        sub = attach(base, [m])
        plan = ChunkKV(sub, cache, min(start, 25))
        plan.reuse = config.get("cache_chunk_conditions", True)
        for k in range(steps):
            plan.video_only = plan.reuse and k > 0
            if plan.reuse:
                plan.frozen_projection = projections[k]
            time = schedule[k]
            velocity = call(student, sub, current, time, plan)
            clean = current + (1 - time) * velocity
            if k == exit_index:
                exits.append(current.detach())
                outputs.append(clean)
            if k + 1 < steps:
                current = schedule[k + 1] * clean + (1 - schedule[k + 1]) * obj.noise_like(clean, rng)
        # Advance only the cheap RNG stream for omitted transitions. This
        # preserves context, later chunk noise and DMD timesteps for a fixed exit.
        for _ in range(steps, 4):
            obj.noise_like(clean, rng)
        x0 = obj.check_finite(outputs[-1], "M5 student exit")
        context = (1 - sigma) * x0 + sigma * obj.noise_like(x0, rng)
        history.append(context)
        writer = write_history(student, base, context, plan, projections[4] if plan.reuse else None)
        if bank is not None and not offset:
            bank.commit(chunk, x0)
        sizes.append(min(end, 25))
        flops += plan.flops + (steps - 1) * (plan.video_flops if plan.reuse else plan.flops) + writer.flops
        tokens += (
            plan.tokens + (steps - 1) * (plan.video_tokens if plan.reuse else plan.tokens) + writer.tokens
        )
        calls += steps + 1
        if progress:
            progress(chunk + 1, calls)
    cache.clear()
    replay_inputs = attach(inputs, groups)
    replay_inputs.update(
        denoising_steps=steps,
        observed_latents=offset,
        memory_trace=bank.records if bank is not None else [],
        rollout_flops=flops,
        rollout_tokens=tokens,
    )
    return obj.Rollout(
        torch.cat(outputs, 2),
        torch.cat(exits, 2),
        schedule[exit_index],
        exit_index,
        calls,
        replay_inputs,
        frames - offset,
        "packed_m5_sgf_kv_first_v2",
        sizes,
        torch.cat(history, 2),
    )


def replay(student, sample, *, config, grad):
    x = sample.inputs
    t, h, w = x["mobact_conditions"]["latent_shape"]
    packed = double_stream_packed(x["packed"], t, (h // 2) * (w // 2), len(x["ref_visual_anchor"]))
    full = dict(x, packed=packed)
    plan = ReplayPlan(full)
    x["replay_flops"] = block_flops(plan.tokens, plan.pairs, backward=grad)
    # Clean and noisy rows use identical native RoPE. Only clean past K/V is
    # readable by a noisy query. Generated samples are fixed, K/V stays live.
    # Keep paired streams aligned. Dummy prefix outputs are never supervised
    # and cannot feed any later chunk (only clean history is readable).
    offset = x.get("observed_latents", 0)
    noisy = sample.noisy_exit.detach()
    if offset:
        noisy = torch.cat((torch.zeros_like(sample.context[:, :, :offset]), noisy), 2)
    video = torch.cat((sample.context.detach(), noisy), 2)
    with torch.set_grad_enabled(grad):
        velocity = call(student, full, video, sample.time, plan, copies=2, grad=grad)[:, :, offset:]
        return sample.noisy_exit.detach() + (1 - sample.time) * velocity

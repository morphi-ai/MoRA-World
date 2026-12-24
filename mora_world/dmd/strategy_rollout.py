"""Shared M5 SGF runner with paired, causal replay."""

import torch

from mora_world.dmd import objectives as obj
from mora_world.dmd.h3_cost import VERSION, block_flops
from mora_world.dmd.m5_sgf import replay, rollout


def generate(student, inputs, rng, config, grad, stats):
    from mora_world.dmd.runtime import log

    strategy = config["strategy"]
    phase = "student" if grad else "critic"
    sample = rollout(student, inputs, rng, config=config)
    nfe = sample.inputs["denoising_steps"]
    if nfe != config["_update_exit"] + 1:
        raise RuntimeError("Denoising exit disagrees with global update")
    stats[phase + "_nfe"] = nfe
    stats[phase + "_total_rollout_calls"] = (
        stats.get(phase + "_total_rollout_calls", 0) + sample.forward_calls
    )
    output = replay(student, sample, config=config, grad=grad)
    replay_calls = 1
    metrics = obj.replay_metrics(output.detach(), sample.clean)
    worst = replay_diagnostics(metrics, config, output.device)
    phase = "student" if grad else "critic"
    traces = sample.inputs["memory_trace"]
    stats[phase + "_m5"] = dict(
        sizes=sample.inputs["memory_sizes"],
        observed=sum(e["source"] == "observed" for record in traces for e in record["hits"]),
        generated=sum(e["source"] == "generated" for record in traces for e in record["hits"]),
    )
    stats["flop_version"] = VERSION
    stats.setdefault(phase + "_layout", []).append(
        dict(
            text=len(inputs["packed"]["text_pos"]),
            audio=len(inputs["packed"]["audio_pos"]),
            rows=inputs["mobact_conditions"]["tokens_per_frame"],
            hits=sample.inputs["memory_sizes"],
            cached=config["cache_chunk_conditions"],
            observed=sample.inputs.get("observed_latents", 0),
            nfe=nfe,
        )
    )
    score_n = int(inputs["packed"]["cu_seqlens"][1])
    stats[phase + "_flops_per_block"] = stats.get(phase + "_flops_per_block", 0) + (
        sample.inputs["rollout_flops"]
        + sample.inputs["replay_flops"]
        + (2 if grad else 1) * block_flops(score_n, score_n**2, backward=not grad)
    )
    stats.update(
        {
            phase + "_observed_latents": sample.inputs.get("observed_latents", 0),
            phase + "_exit": sample.exit_index,
            phase + "_replay": metrics,
            phase + "_replay_max_all_ranks": worst,
            phase + "_rollout_forward_calls": sample.forward_calls,
            phase + "_replay_forward_calls": replay_calls,
            phase + "_clean_history_latents": sample.clean_history_latents,
            phase + "_supervised_latents": sample.clean.shape[2],
        }
    )
    log(
        "replay_diagnostics",
        strategy=strategy,
        phase=phase,
        mismatch_policy=config["replay_mismatch_policy"],
        **metrics,
    )
    return output, sample.exit_index


def replay_diagnostics(metrics, config, device):
    """Record finite numerical differences; do not invent a quality cutoff.

    Nonfinite outputs still fail collectively before the next ZeRO forward.
    Optional warn/error policies are explicit diagnostic overrides only.
    """
    values = torch.tensor(
        [metrics["relative_rms"], *metrics["per_chunk_relative_rms"], metrics["max_abs"]],
        device=device,
        dtype=torch.float32,
    )
    worst = values[:-1].max()
    if not bool(torch.isfinite(values).all()):
        worst = values.new_tensor(float("inf"))
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(worst, op=torch.distributed.ReduceOp.MAX)
    details = dict(worst_all_ranks=float(worst), local=metrics)
    if not bool(torch.isfinite(worst)):
        raise FloatingPointError("Nonfinite rollout/replay output: " + str(details))
    policy = config["replay_mismatch_policy"]
    limit = config["replay_max_relative_rms"]
    if policy != "log" and float(worst) > limit:
        if policy == "error":
            raise RuntimeError("Rollout/replay diagnostic limit: " + str(details))
        from mora_world.dmd.runtime import log

        log("replay_difference_warning", **details)
    return float(worst)


def run_step(**kwargs):
    from mora_world.dmd.dmd_step import run_dmd_step

    return run_dmd_step(generate=generate, **kwargs)

"""Versioned, effective distillation recipes; no implicit SGF fallback."""

import hashlib
import math

from mora_world.data.source_selection import normalize_sources

VERSION = 2


def normalize_recipe(raw):
    c = dict(raw)
    if c.get("stage") != "cfpp_dmd" or c.get("strategy") != "sgf":
        raise ValueError("This release provides shared SGF distillation with DMD scoring.")
    defaults = dict(
        algorithm_version=VERSION,
        flow_shift=12.0,
        audio_shift=3.0,
        num_denoising_evaluations=4,
        score_guidance=1.0,
        score_min_sigma=0.02,
        score_max_sigma=0.98,
        critic_updates_per_student=5,
        critic_warmup_steps=5,
        student_audio_policy="fixed_noised_silence",
        score_audio_policy="independent_noised_silence",
        per_rank_exit=False,
        complete_rollout_steps=False,
        freeze_condition_adapter=False,
        ema_decay=0.99,
        ema_start_student_update=0,
        ema_start_outer_step=200,
        sgf_rollout_impl="m5_chunk_kv",
        sgf_tail_condition_policy="short_chunk",
        export_ema=True,
        replay_max_relative_rms=None,
        replay_mismatch_policy="log",
        verify_replay_exits=True,
        bf16_reduced_precision_reduction=True,
        gradient_accumulation_steps=2,
        student_lr=2e-6,
        critic_lr=4e-7,
        weight_decay=0.01,
        save_optimizer=True,
        skip_save=False,
        validation_passes=["live", "ema"],
    )
    for k, v in defaults.items():
        c.setdefault(k, v)
    if "train_sources" in c:
        c["train_sources"] = normalize_sources(c["train_sources"])
    from mora_world.dmd.exit_schedule import POLICY

    if c["sgf_rollout_impl"] != "m5_chunk_kv" or c["sgf_tail_condition_policy"] != "short_chunk":
        raise ValueError("Expected M5 KV rollout with a short final chunk")
    if (
        c.get("exit_policy") != POLICY
        or c["per_rank_exit"]
        or c["complete_rollout_steps"]
        or c["num_denoising_evaluations"] != 4
    ):
        raise ValueError("M5 training requires shared, balanced exits on a four-step grid")
    if c["algorithm_version"] != VERSION:
        raise ValueError("Unsupported algorithm_version")
    for key in ("flow_shift", "audio_shift", "student_lr", "critic_lr"):
        if c[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in (
        "num_denoising_evaluations",
        "critic_updates_per_student",
        "gradient_accumulation_steps",
    ):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"Invalid {key}")
    if c["score_guidance"] != 1.0:
        raise ValueError("Only standard CFG1 is implemented; refusing an ignored CFG value")
    if not 0 < c["score_min_sigma"] < c["score_max_sigma"] < 1:
        raise ValueError("Invalid score bounds")
    if c["replay_mismatch_policy"] not in ("log", "warn", "error"):
        raise ValueError("Unknown replay mismatch policy")
    limit = c["replay_max_relative_rms"]
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Optional replay RMS threshold must be finite and positive")
    if c["replay_mismatch_policy"] != "log" and limit is None:
        raise ValueError("warn/error replay policies require an explicit threshold")
    if c["critic_warmup_steps"] < 0:
        raise ValueError("Negative critic warmup")
    if not 0 <= c["ema_decay"] < 1:
        raise ValueError("Invalid EMA decay")
    if (
        c["student_audio_policy"] != "fixed_noised_silence"
        or c["score_audio_policy"] != "independent_noised_silence"
    ):
        raise ValueError("Expected fixed student audio and independent score audio")
    if not c["memory"]["enabled"] or c["memory"]["policy"] != "fov_time":
        raise ValueError("DMD requires the M5 reference memory policy")
    if any(v not in ("live", "ema") for v in c["validation_passes"]):
        raise ValueError("Unknown validation weights")
    return c


def student_due(step, c):
    return (
        step >= c["critic_warmup_steps"]
        and (step - c["critic_warmup_steps"]) % c["critic_updates_per_student"] == 0
    )


def contract(c):
    keys = (
        "stage",
        "algorithm_version",
        "flow_shift",
        "audio_shift",
        "num_denoising_evaluations",
        "score_guidance",
        "score_min_sigma",
        "score_max_sigma",
        "critic_updates_per_student",
        "critic_warmup_steps",
        "student_audio_policy",
        "score_audio_policy",
        "per_rank_exit",
        "complete_rollout_steps",
        "freeze_condition_adapter",
        "ema_decay",
        "ema_start_student_update",
        "ema_start_outer_step",
        "world_size",
        "gradient_accumulation_steps",
        "student_lr",
        "critic_lr",
        "weight_decay",
        "student",
        "teacher",
        "train_metadata",
        "train_sources",
        "seed",
        "sgf_rollout_impl",
        "sgf_tail_condition_policy",
    )
    keys += (
        "dmd_rollout_impl",
        "history_latents",
        "position_mode",
        "training_frames",
        "training_latents",
        "gradient_path",
        "anchor_camera_policy",
        "keyframe_augmentation",
        "alignment_profile",
    )
    keys += (
        "strategy",
        "replay_impl",
        "bf16_reduced_precision_reduction",
        "conditioning_tags_policy",
        "replay_max_relative_rms",
        "replay_mismatch_policy",
    )
    keys += (
        "exit_policy",
        "sampling_policy",
        "max_steps",
        "interface",
        "offload_inner_mlp",
        "memory",
        "sequence_parallel_size",
        "group_action_rows",
        "cache_time_projection",
        "cache_chunk_conditions",
        "offload_optimizer",
        "offload_param",
        "manifest_hashes",
        "video_sink_latents",
        "inference_position_mode",
        "memory_cache_mode",
        "match_context",
        "reference_context_lookup",
        "reference_score_lookup",
        "surrogate_precision",
    )
    values = {k: c[k] for k in keys if k in c}
    values.setdefault("gradient_path", "cached_rollout_exit")
    # Bind resumes to actual source as well as numerical settings.
    from pathlib import Path

    folder = Path(__file__).parent
    values["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.py"))
    }
    if c.get("dmd_rollout_impl") == "fixed_w6_clean_kv_v1":
        root = folder.parents[1]
        paths = [
            p
            for name in ("mora_world", "configs")
            for p in (root / name).rglob("*")
            if p.suffix in {".py", ".json"}
        ]
        values["code_source_sha256"] = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
        }
    return values


def validate_resume(state, c):
    if state.get("algorithm_contract") != contract(c):
        raise ValueError(
            "Full-state resume algorithm/source/config differs; initialize a new run from portable weights"
        )

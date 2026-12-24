"""Grouped, multiline startup information for the bidirectional training entry point."""

import os
from pathlib import Path

from mora_world.data.action_normalization import action_normalization_rows


def print_sections(title, sections, *, prefix="TRAIN_INFO"):
    """Build the entire block before printing, with one field per line."""
    rule = "=" * 72
    lines = ["", rule, f"[{prefix}] {title}", rule]
    for number, (heading, rows) in enumerate(sections, 1):
        lines.extend(["", f"[{number}/{len(sections)}] {heading}"])
        for label, value in rows:
            value = str(value)
            if value.startswith("/"):
                lines.extend([f"  {label}:", f"    {value}"])
            else:
                lines.append(f"  {label:<28}: {value}")
    lines.extend(["", rule, ""])
    print("\n".join(lines), flush=True)


def print_startup_info(
    config, *, config_path, resume, plan, world_size, gpu_name, conditions, wandb, environ=None
):
    """Rank zero only, after tracker initialization; use the actual torchrun topology."""
    env = os.environ if environ is None else environ
    training, model, solar = config["training"], config["model"], config["backbone"]
    local_world = int(env.get("LOCAL_WORLD_SIZE", world_size))
    sp_size = training.get("sequence_parallel_size", 1)
    resume_path = str(Path(resume).resolve()) if resume else "none"
    kind = training.get("initialization_mode", "deepspeed" if resume else "ema")
    resume_mode = {
        "deepspeed": "full-state resume requested; confirmation follows loading",
        "weights": "initialize from checkpoint weights",
        "ema": "initialize from camera EMA",
    }[kind]
    state_mode = (
        "restore from training checkpoint" if kind == "deepspeed" else "fresh; training starts at step 0"
    )
    source_rows = (
        [("Source checkpoint step", f"{training['source_checkpoint_step']:,} (previous run)")]
        if kind == "weights"
        else [
            ("Camera EMA checkpoint", solar["ema_checkpoint"]),
            ("Camera EMA stage", solar["stage"]),
            ("Camera EMA step", f"{solar['ema_step']:,} (source model updates)"),
        ]
    )
    print_sections(
        "Training configuration",
        [
            (
                "Checkpoint initialization and resume",
                [
                    ("Start mode", resume_mode),
                    ("Base checkpoint", solar["base_transformer"]),
                    *source_rows,
                    ("Resume checkpoint", resume_path),
                    ("Optimizer / step / RNG", state_mode),
                ],
            ),
            (
                "Hardware and distributed training",
                [
                    ("Nodes", world_size // local_world),
                    ("GPUs per node", local_world),
                    ("Total GPUs", world_size),
                    ("GPU model (rank 0)", gpu_name),
                    ("Data parallel size (DP)", world_size // sp_size),
                    ("Sequence parallel size (SP)", sp_size),
                    ("Distributed strategy", "DeepSpeed ZeRO-3"),
                ],
            ),
            (
                "Trainable scope and conditions",
                [
                    ("Train scope", training["train_scope"]),
                    ("Action condition", f"{conditions['action']} ({conditions['action_mode']})"),
                    ("Action map condition", f"{conditions['action_map']} ({conditions['action_map_mode']})"),
                    ("Camera condition", f"{conditions['camera']} ({conditions['camera_mode']})"),
                    (
                        "Prompt source",
                        config.get("data", {}).get("prompt_input_contract") or "window_real_text",
                    ),
                    ("H3 base parameters", "frozen"),
                    ("Camera LoRA parameters", "frozen" if solar.get("freeze_lora", True) else "trainable"),
                ],
            ),
            (
                "Training schedule and optimizer",
                [
                    ("Epochs", plan.max_epochs),
                    ("Steps per epoch", f"{plan.steps_per_epoch:,}"),
                    (
                        "Additional step limit",
                        f"{plan.max_steps:,}"
                        if plan.max_steps is not None
                        else "none (stop at epoch target)",
                    ),
                    ("Target optimizer steps", f"{plan.total_steps:,}"),
                    ("Micro batch per GPU", 1),
                    ("Gradient accumulation steps", 1),
                    ("Global batch size", world_size // sp_size),
                    (
                        "Configured learning rate",
                        f"{training['learning_rate']:g} (effective LR follows loading)",
                    ),
                    ("Weight decay", f"{training['weight_decay']:g}"),
                    ("Optimizer", "AdamW"),
                    ("Precision", "BF16"),
                    ("Parameter CPU offload", "enabled"),
                    (
                        "Optimizer CPU offload",
                        "enabled" if training.get("offload_optimizer", False) else "disabled",
                    ),
                    ("Random seed", training["seed"]),
                ],
            ),
            (
                "Dataset and output",
                [
                    ("Config file", str(Path(config_path).resolve())),
                    ("Metadata file", config["stage2"]["metadata"]),
                    (
                        "Selected sources",
                        ", ".join(training["sources"]) if training.get("sources") else "all",
                    ),
                    *[
                        (f"Windows: {source}", f"{count:,}")
                        for source, count in training.get("source_counts", {}).items()
                    ],
                    ("Training windows", f"{plan.dataset_size:,}"),
                    ("Padding windows per epoch", plan.as_dict()["padded_windows_per_epoch"]),
                    ("Frames per video", model["num_frames"]),
                    *action_normalization_rows(config),
                    ("Video size (H x W)", f"{model['height']} x {model['width']}"),
                    ("Output directory", training["output_dir"]),
                    (
                        "Save checkpoint every",
                        f"{training.get('save_ckpt_steps', 200)} optimizer steps"
                        if training.get("save_ckpt_steps", 200)
                        else "disabled (final save only)",
                    ),
                    ("Final checkpoint", "always at training completion"),
                    (
                        "DeepSpeed checkpoint",
                        "enabled (optimizer and RNG included)"
                        if training.get("save_deepspeed_checkpoint", False)
                        else "disabled (weights only)",
                    ),
                ],
            ),
            (
                "Optional training validation",
                [
                    (
                        "Parameter update audit",
                        "enabled (start/end weight hashes)"
                        if training.get("validate_parameter_updates", False)
                        else "disabled",
                    ),
                ],
            ),
            (
                "Weights & Biases",
                [
                    ("Entity", wandb["entity"]),
                    ("Project", wandb["project"]),
                    ("Run name", wandb["name"]),
                    ("Mode", wandb["mode"]),
                ],
            ),
        ],
    )


def print_training_ready(
    *, checkpoint, completed, plan, learning_rates, trainable_groups, initialization=None
):
    """Confirmed state after DeepSpeed initialization and resume succeed."""
    kind = (initialization or {}).get("kind", "deepspeed" if checkpoint else "ema")
    load_result = {
        "deepspeed": "training checkpoint restored successfully",
        "weights": "checkpoint weights loaded; fresh optimizer/step/RNG",
        "ema": "EMA initialized successfully",
    }[kind]
    source_rows = (
        [("Source checkpoint step", f"{initialization['step']:,} (previous run)")]
        if kind == "weights"
        else []
    )
    print_sections(
        "Model loaded: effective training state",
        [
            (
                "Loaded state and progress",
                [
                    ("Load result", load_result),
                    ("Loaded resume checkpoint", checkpoint or "none (new training run)"),
                    *source_rows,
                    ("Completed optimizer steps", f"{completed:,}"),
                    ("Target optimizer steps", f"{plan.total_steps:,}"),
                    ("Remaining optimizer steps", f"{plan.total_steps - completed:,}"),
                    ("Completed epochs", f"{completed / plan.steps_per_epoch:.6f}"),
                    ("Target epochs", plan.max_epochs),
                    *[
                        (f"Effective LR (group {index})", f"{value:g}")
                        for index, value in enumerate(learning_rates)
                    ],
                ],
            ),
            (
                "Trainable parameter counts",
                [
                    ("Action", f"{trainable_groups['action']:,}"),
                    ("Action map", f"{trainable_groups['action_map']:,}"),
                    ("Camera LoRA", f"{trainable_groups['camera']:,}"),
                    ("Total", f"{sum(trainable_groups.values()):,}"),
                ],
            ),
        ],
        prefix="TRAIN_READY",
    )

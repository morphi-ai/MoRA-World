"""Distinguish full-state resume from portable weight initialization."""

from dataclasses import replace
from pathlib import Path

from mora_world.checkpoints.bundle import load_checkpoint, resolve_checkpoint
from mora_world.config import normalize_config
from mora_world.models.conditioning import resolve_condition_modes
from mora_world.models.lora import configure_training


def checkpoint_bool(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("1", "true", "yes"):
        return True
    if str(value).lower() in ("0", "false", "no"):
        return False
    raise ValueError("save_deepspeed_checkpoint must be true/false or 1/0")


def resolve_save_deepspeed(config, override=None):
    return checkpoint_bool(
        config["training"].get("save_deepspeed_checkpoint", False) if override is None else override
    )


def resolve_training_checkpoint(path):
    if not path:
        return dict(kind="ema", path=None)
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir() and (path / "latest").is_file():
        return dict(kind="deepspeed", path=str(path))
    manifest_path, manifest = resolve_checkpoint(path)
    return dict(kind="weights", path=str(manifest_path), step=int(manifest["step"]))


def validate_warm_start_config(current, saved):
    current, saved = normalize_config(current), normalize_config(saved)
    if current["training"].get("train_scope") != saved["training"].get("train_scope"):
        raise ValueError("Weight checkpoint train_scope mismatch; keep the saved scope")
    if current["model"].get("action_adaln_default") != saved["model"].get("action_adaln_default"):
        raise ValueError("Action rank/architecture differs from checkpoint")
    for key in ("height", "width"):
        if current.get("model", {}).get(key) != saved.get("model", {}).get(key):
            raise ValueError("Weight checkpoint model configuration mismatch: " + key)
    current_modes = resolve_condition_modes(current, scope="training")
    saved_modes = resolve_condition_modes(saved, scope="training")
    density_only = (
        current["training"].get("allow_reference_density_migration", False)
        and current_modes.action_map == "actionmap_reference"
        and saved_modes.action_map == "actionmap_reference_2fps"
        and replace(current_modes, action_map=saved_modes.action_map) == saved_modes
    )
    if current_modes != saved_modes and not density_only:
        raise ValueError("Weight checkpoint condition architecture/modes mismatch")
    for key in ("lora_rank", "lora_alpha"):
        if current["backbone"].get(key) != saved["backbone"].get(key):
            raise ValueError("Weight checkpoint LoRA configuration mismatch: " + key)
    if (
        Path(current["backbone"]["base_transformer"]).resolve()
        != Path(saved["backbone"]["base_transformer"]).resolve()
    ):
        raise ValueError("Weight checkpoint references a different frozen base")


def ensure_new_weight_run(output):
    output = Path(output)
    if any(
        (output / name).exists()
        for name in (
            "training_report.json",
            "wandb_run.json",
            "inference_checkpoint.json",
            "checkpoints",
            "deepspeed",
        )
    ) or any(output.glob("metrics_rank*.jsonl")):
        raise FileExistsError("Weight initialization starts a new run; choose a new OUTPUT_DIR")


def load_training_weights(path, config):
    _, manifest = resolve_checkpoint(path)
    validate_warm_start_config(config, manifest["config"])
    model, _, receipt = load_checkpoint(path, device="cpu")
    # The inference loader freezes everything. Re-enable exactly the new run's policy.
    model.initialization_report["training_policy"] = configure_training(model, config)
    modes = resolve_condition_modes(config, scope="training")
    if model.modes != modes:
        previous = model.modes.as_dict()
        model.modes = modes
        model.condition_adapter.modes = modes
        model.initialization_report["reference_density_migration"] = {
            "from": previous,
            "to": modes.as_dict(),
            "parameter_shapes_unchanged": True,
        }
    model.train()
    return model, receipt

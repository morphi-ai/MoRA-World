"""Read action normalization from experiment config without rewriting checkpoints."""

import math
from copy import deepcopy
from numbers import Real
from pathlib import Path

import yaml

DEFAULT_INFERENCE_CONFIG = "checkpoint"


def action_normalization_values(config):
    """Validate the same scalar-or-20D contract used by UnifiedRobotDataset."""
    data = config.get("data", {})
    result = {
        key: deepcopy(data.get(key, default)) for key, default in (("action_mean", 0.0), ("action_std", 1.0))
    }
    for key, value in result.items():
        values = [value] if isinstance(value, Real) else value
        if not isinstance(values, (list, tuple)) or len(values) not in (1, 20):
            raise ValueError(f"data.{key} must be a scalar or a 20-element list")
        if not isinstance(value, Real) and len(values) != 20:
            raise ValueError(f"data.{key} must be a scalar or a 20-element list")
        if any(
            isinstance(v, bool)
            or not isinstance(v, Real)
            or not math.isfinite(v)
            or (key == "action_std" and v <= 0)
            for v in values
        ):
            raise ValueError(f"data.{key} must be finite; action_std must be positive")
    return result


def apply_inference_action_normalization(config, config_path=None, *, checkpoint=False):
    """Use saved action statistics unless an inference config supplies new values."""
    result = deepcopy(config)
    previous = action_normalization_values(config)
    source = config_path or (DEFAULT_INFERENCE_CONFIG if checkpoint else None)
    if source == "checkpoint":
        if not checkpoint:
            raise ValueError('Normalization source "checkpoint" requires --checkpoint')
        effective, source = previous, "checkpoint config"
    elif source is not None:
        source = Path(source).expanduser().resolve()
        supplied = yaml.safe_load(source.read_text())
        data = supplied.get("data", {}) if isinstance(supplied, dict) else {}
        if not all(key in data for key in ("action_mean", "action_std")):
            raise ValueError(f"{source} must define data.action_mean and data.action_std")
        effective = action_normalization_values(supplied)
        source = str(source)
    else:
        effective, source = previous, "input config"
    result.setdefault("data", {}).update(deepcopy(effective))
    report = dict(
        source=source,
        effective=effective,
        checkpoint_values=previous if checkpoint else None,
        overrides_checkpoint=checkpoint and previous != effective,
    )
    return result, report


def action_normalization_rows(config):
    stats = action_normalization_values(config)
    std = stats["action_std"]
    std = [std] * 20 if isinstance(std, Real) else std
    return [
        ("Action normalization", "(raw_action - mean) / std"),
        ("Action mean", stats["action_mean"]),
        ("Left XYZ std", ", ".join(str(x) for x in std[:3])),
        ("Left rot6D / grip std", ", ".join(str(x) for x in std[3:10])),
        ("Right XYZ std", ", ".join(str(x) for x in std[10:13])),
        ("Right rot6D / grip std", ", ".join(str(x) for x in std[13:])),
    ]


def print_inference_action_normalization(config, report):
    from mora_world.bi.startup import print_sections

    rows = [("Normalization config", report["source"]), *action_normalization_rows(config)]
    if report["checkpoint_values"] is not None:
        rows.append(
            (
                "Saved normalization",
                "overridden for this inference run"
                if report["overrides_checkpoint"]
                else "matches effective values",
            )
        )
    print_sections("Effective action normalization", [("Data loader", rows)], prefix="INFER_INFO")

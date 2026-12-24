"""Inference profiles for shared-memory Ref2VA and direct RGB FL2VA models."""

import json
from pathlib import Path

from mora_world.checkpoints import bundle
from mora_world.models.conditioning import CONV3D

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def add_model_options(parser, *, required=True):
    source = parser.add_mutually_exclusive_group(required=required)
    source.add_argument("--checkpoint", help="Reference checkpoint directory or manifest")
    source.add_argument("--config", type=Path, help="Inference profile")


def select_model(args, stage):
    if args.config is None:
        return Path(args.checkpoint), None
    profile = json.loads(args.config.read_text())
    mode = profile["action_map"]
    if mode not in ("reference", "conv3d"):
        raise ValueError("Expected reference or conv3d in the inference profile")
    path = Path(profile[stage])
    return path, profile if mode == "conv3d" else None


def conv3d_config(profile, stage, manifest):
    """Read only model settings and action statistics from the export."""
    saved = manifest["config"]
    if saved["conditions"] != {"action": "adaln_default", "action_map": CONV3D, "camera": "h3_prope"}:
        raise ValueError("Expected a Conv3D action map checkpoint")
    if bool(saved.get("ar")) != (stage != "bi") or bool(saved.get("distill")) != (stage == "dmd"):
        raise ValueError(f"Expected a Conv3D {stage.upper()} checkpoint")
    cfg = json.loads((CONFIGS / ("bi.json" if stage == "bi" else "ar.json")).read_text())
    cfg["conditions"] = dict(saved["conditions"])
    if stage == "bi":
        cfg["model"]["model_base"] = profile.get("model_base", cfg["model"]["model_base"])
    else:
        if saved["ar"]["window_chunks"] != 6 or saved["ar"]["chunk_sizes"] != [5] * 9:
            raise ValueError("Expected five history chunks and one current chunk")
        cfg["ar"] = {"enabled": True, "window_chunks": 6, "chunk_sizes": [5] * 9}
        cfg["memory"] = {"enabled": False}
    cfg["sampling"].pop("reference_policy", None)
    cfg["backbone"]["base_transformer"] = profile["base_transformer"]
    cfg["stage2"]["metadata"] = profile["metadata"]
    for field in ("height", "width", "action_adaln_default"):
        cfg["model"][field] = saved["model"][field]
    cfg["model"]["num_frames"] = profile.get("num_frames", 153)
    if cfg["model"]["num_frames"] not in (153, 158):
        raise ValueError("Conv3D expects a 153- or 158-frame control window")
    for field in ("action_mean", "action_std"):
        cfg["data"][field] = saved["data"][field]
    if stage == "dmd":
        if not saved.get("sgf_shared", {}).get("enabled") or saved.get("sgf_plus", {}).get("enabled"):
            raise ValueError("Expected shared SGF weights for Conv3D DMD")
        recipe = saved["distill"]
        if recipe["num_denoising_evaluations"] != 4:
            raise ValueError("Expected a four-step DMD student")
        cfg["distill"] = {
            **{k: recipe[k] for k in ("flow_shift", "audio_shift", "num_denoising_evaluations")},
            "memory": {"enabled": False},
            "bf16_reduced_precision_reduction": recipe.get("bf16_reduced_precision_reduction", True),
            "cache_time_projection": True,
            "group_action_rows": True,
        }
        cfg["sgf_shared"] = {"enabled": True}
    return cfg


def load_conv3d(path, profile, stage):
    path, manifest = bundle.resolve_checkpoint(path)
    cfg = conv3d_config(profile, stage, manifest)
    components = bundle.checkpoint_components(manifest)
    return bundle.load_components(path, manifest, cfg, components, "cpu", stage == "dmd")

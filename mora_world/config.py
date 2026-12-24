"""Validation for the released reference configuration."""

from copy import deepcopy

from mora_world.models.conditioning import resolve_condition_modes

JOINT_SCOPE = "condition_adapter+camera"


def normalize_config(config):
    """Validate the model configuration and return an independent copy."""
    if config.get("training_recipe") is not None or "backbone" not in config:
        raise ValueError("Expected the reference backbone and standard H3 flow matching")
    if config.get("training", {}).get("train_scope") != JOINT_SCOPE:
        raise ValueError("Reference training requires the joint action adapter and camera LoRA")
    if config.get("data", {}).get("use_default_prompt"):
        raise ValueError("Reference inputs require per-window prompts")
    modes = resolve_condition_modes(config)
    if (config.get("ar") or config.get("distill")) and modes.action_map_uses_sparse_reference:
        raise ValueError("AR and DMD require dense visual references")
    return deepcopy(config)

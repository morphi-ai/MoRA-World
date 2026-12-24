"""Strict native-dtype initialization. An EMA is initialization, not an optimizer resume."""

from pathlib import Path

import torch
from safetensors import safe_open

from mora_world.config import normalize_config
from mora_world.models.conditioning import resolve_condition_modes
from mora_world.models.h3 import H3Backbone, MoRAWorldDiT
from mora_world.models.lora import attach_lora, configure_training
from mora_world.models.precision import preserve_precision


def load_model(config, *, device="cpu", lora_state=None, inference=False, distillation=False):
    config = normalize_config(config)
    if resolve_condition_modes(config).uses_conv3d and not inference:
        raise ValueError("Conv3D is an inference-only control mode")
    folder = Path(config["backbone"]["base_transformer"])
    with torch.device("meta"):
        backbone = H3Backbone()
    expected = backbone.state_dict()
    seen = set()
    counts = {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected/duplicate base key: {key}")
                value = handle.get_tensor(key)
                if value.shape != expected[key].shape:
                    raise ValueError(f"Base shape mismatch: {key}")
                owner_name, _, leaf = key.rpartition(".")
                owner = backbone.get_submodule(owner_name)
                setattr(owner, leaf, torch.nn.Parameter(value, requires_grad=False))
                seen.add(key)
                counts[str(value.dtype)] = counts.get(str(value.dtype), 0) + value.numel()
        print(f"Loaded base shard {file.name}", flush=True)
    if seen != expected.keys():
        raise ValueError(f"Missing base keys: {expected.keys() - seen}")
    del expected
    ema_path = Path(config["backbone"]["ema_checkpoint"])
    if lora_state is None:
        ema = torch.load(ema_path, map_location="cpu", weights_only=True, mmap=True)
        if ema.get("schema") != "solarwm.minimax-h3-ema.v1" or ema.get("num_updates") != 10500:
            raise ValueError("Expected audited Stage0.5 EMA step10500")
        lora = attach_lora(backbone, ema["shadow"])
        del ema
    else:
        # Full learned A/B tensors replace the EMA initialization; never add them twice.
        lora = attach_lora(backbone, lora_state)
    fp32 = preserve_precision(backbone)
    backbone.requires_grad_(False)
    modes = resolve_condition_modes(config)
    if modes.camera != "h3_prope":
        raise ValueError("MoRA-World requires h3_prope camera mode")
    model = MoRAWorldDiT(
        backbone,
        modes=modes,
        distillation=distillation,
        height=config["model"]["height"],
        width=config["model"]["width"],
        action_adaln_default=config["model"].get("action_adaln_default"),
    )
    model.ar_required = bool(config.get("ar", {}).get("enabled", bool(config.get("ar"))))
    model.distill_config = config.get("distill")
    model.condition_adapter.to(dtype=torch.bfloat16)
    policy = configure_training(model, config, inference=inference)
    model.to(device=device)  # Deliberately no global dtype cast.
    model.initialization_report = dict(
        base=str(folder),
        base_tensors=len(seen),
        base_elements_by_dtype=counts,
        ema=str(ema_path),
        ema_step=10500,
        lora=lora,
        fp32_buffer_modules=list(fp32),
        training_policy=policy,
        lora_weight_source="checkpoint" if lora_state is not None else "stage0p5_ema",
    )
    return model

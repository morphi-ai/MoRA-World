"""One-path inference bundles: learned SolarWM LoRA + action/map + frozen-base reference."""

import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from mora_world.config import normalize_config

SCHEMA = "solarwm_mobact_checkpoint_v2"
POINTER_SCHEMA = "solarwm_mobact_checkpoint_pointer_v1"
CAM_LORA_COMPONENT = "cam_lora"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(tensor):
    value = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(value).cast("B")).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def child_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Bundle file must be inside the checkpoint directory")
    return path


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        if (path / "manifest.json").is_file():
            path = path / "manifest.json"
        elif (path / "inference_checkpoint.json").is_file():
            path = path / "inference_checkpoint.json"
        else:
            raise FileNotFoundError(f"No reference manifest in {path}")
    manifest = json.loads(path.read_text())
    if manifest.get("schema") == POINTER_SCHEMA:
        path = child_path(path.parent, manifest["manifest"])
        manifest = json.loads(path.read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema: {manifest.get('schema')}")
    return path, manifest


def read_component(root, record):
    path = child_path(root, record["file"])
    if file_digest(path) != record["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    state = load_file(str(path), device="cpu")
    actual = {
        key: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": tensor_digest(value)}
        for key, value in state.items()
    }
    if actual != record["tensors"]:
        raise ValueError(f"Checkpoint tensor contract mismatch: {path}")
    if not all(torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError(f"Nonfinite checkpoint tensor: {path}")
    return state


def checkpoint_components(manifest):
    """Require the camera LoRA and condition adapter in every bundle."""
    components = dict(manifest["components"])
    expected = {CAM_LORA_COMPONENT, "condition_adapter"}
    if set(components) != expected:
        raise ValueError("A v2 bundle requires both LoRA and action/map weights")
    return components


def load_checkpoint(path, *, device="cuda:0", distillation=False):
    """No separate config, base path or original EMA argument is needed by the caller."""
    manifest_path, manifest = resolve_checkpoint(path)
    config = normalize_config(manifest["config"])
    distillation = distillation or bool(config.get("distill"))
    components = checkpoint_components(manifest)
    return load_components(manifest_path, manifest, config, components, device, distillation)


def load_components(manifest_path, manifest, config, components, device, distillation):
    """Load and verify portable weights against the selected backbone and adapter."""
    from mora_world.models.load import load_model
    from mora_world.models.lora import native_lora_parameters

    lora = read_component(manifest_path.parent, components[CAM_LORA_COMPONENT])
    model = load_model(config, device="cpu", lora_state=lora, inference=True, distillation=distillation)
    del lora
    adapter = read_component(manifest_path.parent, components["condition_adapter"])
    model.condition_adapter.load_state_dict(adapter, strict=True)
    del adapter
    # Compare the instantiated model, not just the input file: catch mapping/cast/load mistakes.
    owners = {
        CAM_LORA_COMPONENT: native_lora_parameters(model.backbone),
        "condition_adapter": dict(model.condition_adapter.named_parameters()),
    }
    for component, parameters in owners.items():
        actual = {name: tensor_digest(parameter) for name, parameter in parameters.items()}
        expected = {name: spec["sha256"] for name, spec in components[component]["tensors"].items()}
        if actual != expected:
            raise AssertionError(f"Loaded model differs from saved {component}")
    if config.get("sgf_shared", {}).get("enabled"):
        from mora_world.dmd.strategy_model import SharedStudent

        model = SharedStudent(model)
    model.eval().requires_grad_(False)
    model.to(device=device)
    receipt = dict(
        schema=manifest["schema"],
        manifest=str(manifest_path),
        step=manifest["step"],
        weight_source=manifest.get("weight_source", "saved_live_weights"),
        components_verified=True,
        model_tensors_verified=manifest["schema"] == SCHEMA,
        original_ema_required=manifest["schema"] != SCHEMA,
    )
    model.initialization_report["loaded_checkpoint"] = receipt
    return model, config, receipt

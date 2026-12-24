"""Shared camera and action weights, parent identity and resumable ZeRO state."""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from mora_world.ar.lora import SHARED, configure_shared, parameters
from mora_world.checkpoints.bundle import (
    atomic_json,
    file_digest,
    resolve_checkpoint,
    tensor_digest,
)

SHARED_SCHEMA = "ref2va_ar_shared_memory_v1"


def schema_for_config(config):
    if not permits_bi_parent(config):
        raise ValueError("Expected shared AR adaptation from a full-reference BI parent")
    return SHARED_SCHEMA


def schema_for_model(model):
    if getattr(model, "memory_adaptation", None) != SHARED:
        raise ValueError("Expected shared camera LoRA")
    return SHARED_SCHEMA


def permits_bi_parent(config):
    return (
        config["memory"]["adaptation"] == SHARED
        and config["memory"].get("initialization_stage") == "bi_to_ar_shared_memory"
        and config["training"]["train_scope"] == "condition_adapter+camera"
        and config["backbone"]["freeze_base"]
        and not config["backbone"]["freeze_lora"]
    )


def load_parent(config, parent):
    from mora_world.checkpoints.initialize import load_training_weights

    path, manifest = resolve_checkpoint(parent)
    if not permits_bi_parent(config) or manifest["config"].get("ar") or manifest["config"].get("memory"):
        raise ValueError("Shared AR requires a bidirectional parent")
    model, receipt = load_training_weights(str(path), config)
    memory = configure_shared(model)
    digest = file_digest(path)
    canonical = path
    pinned = config["memory"].get("parent_manifest_sha256")
    if pinned is not None:
        canonical = Path(config["memory"]["parent_checkpoint"]).resolve(strict=True)
        if digest != pinned or file_digest(canonical) != pinned:
            raise ValueError("Staged and canonical parent manifests must match the pinned BI snapshot")
    return model, dict(
        manifest=str(canonical),
        loaded_from=str(path),
        sha256=digest,
        step=manifest["step"],
        initialization_stage=config["memory"]["initialization_stage"],
        load_receipt=receipt,
        memory=memory,
    )


def save_bundle(engine, output, config, step, parent, *, ema=None):
    import deepspeed
    from safetensors.torch import save_file

    schema = schema_for_config(config)
    if schema != schema_for_model(engine.module):
        raise ValueError("Model/config adaptation mismatch")
    rank = dist.get_rank()
    output = Path(output)
    target = output / "checkpoints" / f"step{step:06d}"
    temp = target.with_name(target.name + ".incomplete")
    if rank == 0:
        if target.exists() or temp.exists():
            raise FileExistsError(target)
        temp.mkdir(parents=True)
    dist.barrier()
    state = {}
    for name, param in parameters(engine.module).items():
        if ema is not None:
            tensor = ema.gather_parameter(param)
            if rank == 0:
                state[name] = tensor
        else:
            with deepspeed.zero.GatheredParameters([param], modifier_rank=None):
                if rank == 0:
                    state[name] = param.detach().cpu().contiguous()
    if rank == 0:
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise FloatingPointError("Nonfinite Memory weights")
        file = temp / "shared_lora_adapter.safetensors"
        save_file(state, str(file), metadata={"schema": schema, "step": str(step)})
        manifest = dict(
            schema=schema,
            step=step,
            parent=parent,
            config=config,
            weight_source="ema" if ema else "live",
            file=file.name,
            sha256=file_digest(file),
            tensors={
                n: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=tensor_digest(v))
                for n, v in state.items()
            },
        )
        atomic_json(temp / "manifest.json", manifest)
        os.replace(temp, target)
        atomic_json(
            output / "inference_checkpoint.json",
            dict(manifest=str(target / "manifest.json"), step=step, schema=schema),
        )
    dist.barrier()
    return target / "manifest.json"


def load_bundle(model, path, parent):
    from safetensors import safe_open

    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != schema_for_model(model):
        raise ValueError("Expected a shared AR checkpoint")
    if manifest["parent"]["sha256"] != parent["sha256"]:
        raise ValueError("Memory checkpoint belongs to a different frozen parent")
    file = path.parent / manifest["file"]
    if file_digest(file) != manifest["sha256"]:
        raise ValueError("Memory checksum mismatch")
    params = parameters(model)
    with safe_open(str(file), framework="pt", device="cpu") as f:
        if set(f.keys()) != set(params):
            raise ValueError("Memory parameter topology mismatch")
        with torch.no_grad():
            for name, param in params.items():
                value = f.get_tensor(name)
                if value.shape != param.shape or tensor_digest(value) != manifest["tensors"][name]["sha256"]:
                    raise ValueError("Memory tensor mismatch: " + name)
                param.copy_(value.to(param))
    return manifest


def save_training(engine, output, config, step, parent, generator, ema, report, *, replay=None, sp=None):
    output = Path(output)
    live = save_bundle(engine, output, config, step, parent)
    save_bundle(engine, output / "ema", config, step, parent, ema=ema)
    state = output / "deepspeed" / f"step{step:06d}"
    if ema.num_updates != step:
        raise ValueError("EMA save offset mismatch")
    ema.save_state(state)
    if replay is not None:
        replay.save(state, sp)
    torch.save(
        dict(generator=generator.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
        state / f"rng_rank{dist.get_rank()}.pt",
    )
    schema = schema_for_config(config)
    client = dict(
        schema=schema,
        step=step,
        parent=parent,
        config=config,
        memory_names=list(parameters(engine.module)),
        report=report,
    )
    engine.save_checkpoint(
        str(output / "deepspeed"), tag=f"step{step:06d}", client_state=client, exclude_frozen_parameters=True
    )
    dist.barrier()
    if dist.get_rank() == 0:
        from mora_world.ar.error_replay import verify_saved

        verify_saved(state, config, dist.get_world_size())
        from mora_world.ar.run_state import config_signature

        atomic_json(
            state / "COMPLETE.json",
            dict(
                step=step,
                world_size=dist.get_world_size(),
                schema=schema,
                config_sha256=config_signature(config),
                parent_sha256=parent["sha256"],
            ),
        )
    dist.barrier()
    return str(live)


def resume_training(engine, path, config, parent, generator, ema, *, tag=None, replay=None):
    schema = schema_for_config(config)
    import re

    path = Path(path)
    tag = tag or (path / "latest").read_text().strip()
    if not re.fullmatch(r"step\d{6,}", tag):
        raise ValueError("Invalid resume checkpoint tag")
    state = path / tag
    done = json.loads((state / "COMPLETE.json").read_text())
    if done["world_size"] != dist.get_world_size() or done["schema"] != schema:
        raise ValueError("Resume world/schema mismatch")
    if done.get("parent_sha256", parent["sha256"]) != parent["sha256"]:
        raise ValueError("Resume parent signature mismatch")
    loaded, client = engine.load_checkpoint(str(path), tag=tag, load_module_strict=False)
    if not loaded or client.get("schema") != schema or client["parent"]["sha256"] != parent["sha256"]:
        raise ValueError("Resume parent/schema mismatch")
    if client["config"] != config or client["memory_names"] != list(parameters(engine.module)):
        raise ValueError("Only allow same-run SP2 restores")
    step = int(client["step"])
    if step != done["step"] or step <= 0:
        raise ValueError("Invalid AR resume step")
    ema.load_state(state, step)
    if replay is not None:
        replay.load(state)
    rng = torch.load(state / f"rng_rank{dist.get_rank()}.pt", map_location="cpu", weights_only=True)
    generator.set_state(rng["generator"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    if engine.global_steps != step:
        raise ValueError("Optimizer step mismatch")
    return step

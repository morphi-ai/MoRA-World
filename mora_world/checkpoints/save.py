"""Adapter-only exports and resumable DeepSpeed state with explicit frozen initialization."""

import hashlib
import os
from pathlib import Path

import torch

from mora_world.checkpoints.bundle import (
    CAM_LORA_COMPONENT,
    POINTER_SCHEMA,
    SCHEMA,
    atomic_json,
    file_digest,
)
from mora_world.config import normalize_config
from mora_world.models.lora import native_lora_parameters


def tensor_digest(tensor):
    value = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(value).cast("B")).hexdigest()


def frozen_digest(model):
    digest = hashlib.sha256()
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            continue
        tensor = getattr(param, "ds_tensor", param)
        digest.update(name.encode())
        digest.update(tensor_digest(tensor).encode())
        count += tensor.numel()
    for name, buf in model.named_buffers():
        digest.update(name.encode())
        digest.update(tensor_digest(buf).encode())
    return dict(sha256=digest.hexdigest(), local_elements=count)


def trainable_digests(model):
    return {
        name: tensor_digest(getattr(p, "ds_tensor", p))
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def save_joint_bundle(engine, output, config, step, report, *, weight_source="live_after_optimizer_step"):
    """Export the joint camera LoRA and action adapter."""
    import deepspeed
    from safetensors.torch import save_file

    output = Path(output)
    rank = torch.distributed.get_rank()
    target = output / "checkpoints" / f"step{step:06d}"
    temporary = target.with_name(target.name + ".incomplete")
    if rank == 0:
        if target.exists() or temporary.exists():
            raise FileExistsError(target)
        temporary.mkdir(parents=True)
    torch.distributed.barrier()
    groups = {
        CAM_LORA_COMPONENT: native_lora_parameters(engine.module.backbone),
        "condition_adapter": dict(engine.module.condition_adapter.named_parameters()),
    }
    components = {}
    for component, parameters in groups.items():
        state = {}
        for name, param in parameters.items():
            with deepspeed.zero.GatheredParameters([param], modifier_rank=None):
                if rank == 0:
                    state[name] = param.detach().cpu().contiguous()
        if rank == 0:
            if not all(torch.isfinite(v).all().item() for v in state.values()):
                raise FloatingPointError("Nonfinite " + component + " checkpoint")
            file = temporary / (component + ".safetensors")
            save_file(
                state, str(file), metadata={"schema": SCHEMA, "step": str(step), "component": component}
            )
            components[component] = dict(
                file=file.name,
                sha256=file_digest(file),
                elements=sum(v.numel() for v in state.values()),
                tensors={
                    k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=tensor_digest(v))
                    for k, v in state.items()
                },
            )
            print("COMPONENT_SAVED " + component, flush=True)
        del state
    if rank == 0:
        manifest = dict(
            schema=SCHEMA,
            step=step,
            weight_source=weight_source,
            config=config,
            initialization=engine.module.initialization_report,
            components=components,
            base_reference=dict(
                path=config["backbone"]["base_transformer"],
                frozen=True,
                included=False,
                original_ema_required_for_inference=False,
            ),
            training_report=report,
        )
        atomic_json(temporary / "manifest.json", manifest)
        os.replace(temporary, target)
    torch.distributed.barrier()
    return target


def save(engine, output, config, step, report, generator):
    config = normalize_config(config)
    output = Path(output)
    rank = torch.distributed.get_rank()
    bundle = save_joint_bundle(engine, output, config, step, report)
    torch.distributed.barrier()
    # Each rank enters this collective; joint mode includes the updated LoRA optimizer state.
    if config["training"].get("save_deepspeed_checkpoint", False):
        client = dict(
            schema="solarwm_mobact_resume_v1",
            step=step,
            config=config,
            init_profile=config["backbone"],
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            generator_state=generator.get_state(),
        )
        engine.save_checkpoint(
            str(output / "deepspeed"),
            tag=f"step{step:06d}",
            client_state=client,
            exclude_frozen_parameters=True,
        )
        rng_dir = output / "deepspeed" / f"step{step:06d}"
        torch.save(
            {k: client[k] for k in ("torch_rng", "cuda_rng", "generator_state")},
            rng_dir / f"rng_rank{rank}.pt",
        )
    torch.distributed.barrier()
    if rank == 0:
        pointer = dict(
            schema=POINTER_SCHEMA, manifest=str((bundle / "manifest.json").relative_to(output)), step=step
        )
        atomic_json(output / "inference_checkpoint.json", pointer)
        atomic_json(output / f"checkpoint_step{step:06d}.json", pointer)
        print(f"CHECKPOINT_SAVED step={step} output={output}", flush=True)

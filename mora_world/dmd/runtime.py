import gc
import hashlib
import json

import deepspeed
import torch

from mora_world.checkpoints.bundle import load_checkpoint
from mora_world.dmd.objectives import check_finite
from mora_world.models.lora import configure_training


def log(event, **kw):
    if torch.distributed.get_rank() == 0:
        print(json.dumps({"event": event, **kw}), flush=True)


def parameter_hash(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        v = getattr(p, "ds_tensor", p).detach().flatten()
        # A reproducible sentinel across every tensor, not an expensive full hash.
        h.update(name.encode())
        h.update(v[: min(32, v.numel())].cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_role(
    path,
    *,
    role,
    trainable,
    lr,
    weight_decay,
    world,
    accum,
    shared_student=False,
    recipe,
    sp,
):
    log("load_role", role=role, path=path)
    if role == "student":
        from mora_world.dmd.init_weights import load_student

        model, cfg, receipt = load_student(recipe)
    else:
        model, cfg, receipt = load_checkpoint(path, device="cpu", distillation=True)
    log("weights_verified", role=role)
    if trainable:
        configure_training(model, cfg)
    model.set_training_parallelism(sp)
    model.cache_time_projection = recipe["cache_time_projection"]
    model.group_action_rows = recipe["group_action_rows"]
    if shared_student:
        if role != "student" or not trainable:
            raise ValueError("Expected a trainable shared student")
        from mora_world.dmd.strategy_model import SharedStudent

        if not isinstance(model, SharedStudent):
            model = SharedStudent(model)
        cfg["sgf_shared"] = {"enabled": True, "scope": "all_trainable", "replay": recipe["replay_impl"]}
        model.denoiser.shared_mlp_checkpoint = True
        model.denoiser.offload_inner_mlp = recipe.get("offload_inner_mlp", True)
        log(
            "shared_memory_policy",
            nested_mlp_checkpoint=True,
            activation_offload=True,
            offload_inner_mlp=model.denoiser.offload_inner_mlp,
        )
    model.eval()
    learned = [p for p in model.parameters() if p.requires_grad]
    if trainable != bool(learned):
        raise ValueError(f"Bad trainable scope for {role}")
    if trainable and len(learned) != 778:
        raise ValueError(f"Expected shared 624 LoRA + 154 action parameters in {role}")
    opt = (
        torch.optim.AdamW(learned, lr=lr, betas=(0.0, 0.999), weight_decay=weight_decay, foreach=False)
        if trainable
        else None
    )
    ds = dict(
        train_micro_batch_size_per_gpu=1,
        gradient_accumulation_steps=accum,
        train_batch_size=world * accum,
        bf16={"enabled": True},
        gradient_clipping=10.0,
        zero_allow_untested_optimizer=True,
        steps_per_print=1000000,
        zero_optimization=dict(
            stage=3,
            overlap_comm=False,
            contiguous_gradients=True,
            reduce_bucket_size=25000000,
            stage3_prefetch_bucket_size=25000000,
            stage3_param_persistence_threshold=100000,
            stage3_max_live_parameters=300000000,
            stage3_max_reuse_distance=300000000,
            stage3_gather_16bit_weights_on_model_save=False,
        ),
    )
    if trainable and recipe["offload_optimizer"]:
        ds["zero_optimization"]["offload_optimizer"] = dict(device="cpu", pin_memory=True)
        ds["zero_force_ds_cpu_optimizer"] = False
    if recipe["offload_param"]:
        ds["zero_optimization"]["offload_param"] = dict(device="cpu", pin_memory=True)
    # A second 36B role cannot be moved to CUDA in full beside the first role.
    # Partition the already verified CPU model before engine device placement.
    deepspeed.zero.Init(
        module=model,
        config_dict_or_path=ds,
        remote_device="cpu" if recipe["offload_param"] else None,
        pin_memory=recipe["offload_param"],
        dtype=torch.bfloat16,
    )
    for module in model.modules():
        for name, buffer in module._buffers.items():
            if buffer is not None:
                module._buffers[name] = buffer.to(torch.device("cuda", torch.cuda.current_device()))
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=opt, config=ds, model_parameters=learned if trainable else None
    )
    engine.eval()
    if not recipe["offload_param"] and any(
        p.ds_tensor.device.type != "cuda" for p in engine.module.parameters()
    ):
        raise RuntimeError("Expected GPU parameter shards")
    if trainable and engine.optimizer.offload_optimizer != recipe["offload_optimizer"]:
        raise RuntimeError("Unexpected ZeRO optimizer placement")
    for n, b in engine.module.named_buffers():
        if n.endswith(("weight", "bias")) and b.dtype != torch.float32:
            raise AssertionError("Frozen FP32 projection cast: " + n)
    gc.collect()
    torch.cuda.empty_cache()
    # Release unused pinned allocations left by CPU load/ZeRO partitioning.
    # Active offloaded parameters are unaffected. This keeps three-role startup
    # from reserving host RAM needed by multi-chunk activation checkpointing.
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()
    import ctypes

    ctypes.CDLL("libc.so.6").malloc_trim(0)
    log(
        "role_ready",
        role=role,
        source_step=receipt["step"],
        trainable_elements=sum(getattr(p, "ds_numel", p.numel()) for p in learned),
    )
    return engine, cfg, receipt


def update(engine, loss, *, boundary):
    check_finite(loss, "training loss")
    if engine.is_gradient_accumulation_boundary() != boundary:
        raise AssertionError("Unexpected DeepSpeed accumulation boundary")
    before = engine.global_steps
    # DeepSpeed divides the loss by GAS. Never divide it a second time here.
    engine.backward(loss)
    engine.step()
    if not boundary:
        if engine.global_steps != before:
            raise AssertionError("Premature optimizer update")
        return None
    norm = float(engine.get_global_grad_norm())
    if (
        not torch.isfinite(torch.tensor(norm))
        or norm < 0
        or engine.skipped_steps
        or engine.global_steps != before + 1
    ):
        raise FloatingPointError(f"Invalid optimizer update: norm={norm}, skipped={engine.skipped_steps}")
    return norm

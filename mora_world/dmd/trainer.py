"""Shared SGF with a BI critic and frozen teacher, fresh initialization or full-state resume."""

import copy
import faulthandler
import gc
import json
import os
import signal
import time
from pathlib import Path

import deepspeed
import torch

from mora_world.checkpoints.bundle import atomic_json
from mora_world.checkpoints.save import save_joint_bundle
from mora_world.dmd.config import contract, validate_resume
from mora_world.dmd.ema import ShardedEMA
from mora_world.dmd.runtime import build_role, log, parameter_hash, update


def save(output, step, student, student_cfg, aux, aux_cfg, ema, state, rng, c):
    if c["skip_save"]:
        return
    log("save_start", step=step)
    report = {**state, "outer_step": step, "ema_updates": ema.updates}
    live = save_joint_bundle(student, output / "student", student_cfg, step, report)
    aux_path = save_joint_bundle(aux, output / "aux", aux_cfg, step, report, weight_source="live_critic")
    ema_path = None
    if c["export_ema"] and ema.ready:
        with ema.applied():
            ema_path = save_joint_bundle(
                student, output / "student_ema", student_cfg, step, report, weight_source="ema_student"
            )
    rank = torch.distributed.get_rank()
    root = output / "state" / f"step{step:06d}"
    root.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            ema=ema.state_dict(),
            rng=rng.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            state=report,
        ),
        root / f"rank{rank}.pt",
    )
    if c["save_optimizer"]:
        student.save_checkpoint(
            str(root / "student"), tag="optimizer", client_state=report, exclude_frozen_parameters=True
        )
        aux.save_checkpoint(
            str(root / "critic"), tag="optimizer", client_state=report, exclude_frozen_parameters=True
        )
    torch.distributed.barrier()
    if rank == 0:
        atomic_json(root / "COMPLETE.json", {**report, "has_optimizer": c["save_optimizer"]})
        atomic_json(
            output / "latest.json",
            dict(
                outer_step=step,
                state=str(root),
                student=str(live),
                student_ema=str(ema_path) if ema_path else None,
                aux=str(aux_path),
            ),
        )
    log("save_complete", step=step)


def main(c, resume=None):
    from mora_world.dmd.inputs import Windows, data_config
    from mora_world.dmd.restore import restore_trainable_checkpoint
    from mora_world.dmd.sampling import RoleSampler
    from mora_world.dmd.strategy_rollout import run_step as step_runner

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    loaded = None
    if resume:
        complete = json.loads((Path(resume) / "COMPLETE.json").read_text())
        if not complete.get("has_optimizer"):
            raise ValueError("Checkpoint has no optimizer state; use portable weights")
        validate_resume(complete, c)
        loaded = torch.load(
            Path(resume) / f"rank{int(os.environ.get('RANK', '0'))}.pt",
            map_location="cpu",
            weights_only=False,
        )
        validate_resume(loaded["state"], c)
    output = Path(c["output"])
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Run output is not empty")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = c["bf16_reduced_precision_reduction"]
    deepspeed.init_distributed("nccl")
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    log("numerical_policy", bf16_reduced_precision_reduction=c["bf16_reduced_precision_reduction"])
    if world != c["world_size"]:
        raise ValueError("Unexpected world size")
    from mora_world.training.layout import distributed_layout
    from mora_world.training.sequence_parallel import init_training_parallelism

    sp = init_training_parallelism(c["sequence_parallel_size"])
    device = torch.device("cuda", local)
    torch.manual_seed(c["seed"])
    log(
        "gpu_info",
        name=torch.cuda.get_device_name(device),
        total_bytes=torch.cuda.get_device_properties(device).total_memory,
    )
    rng = torch.Generator(device=device).manual_seed(c["seed"] + sp.data_rank)
    accum = c["gradient_accumulation_steps"]
    output.mkdir(parents=True, exist_ok=True)
    student, student_cfg, student_receipt = build_role(
        c["student"],
        role="student",
        trainable=True,
        lr=c["student_lr"],
        weight_decay=c["weight_decay"],
        world=world,
        accum=accum,
        shared_student=True,
        recipe=c,
        sp=sp,
    )
    teacher, _, teacher_receipt = build_role(
        c["teacher"],
        role="teacher",
        trainable=False,
        lr=0.0,
        weight_decay=0.0,
        world=world,
        accum=accum,
        recipe=c,
        sp=sp,
    )
    aux, aux_cfg, aux_receipt = build_role(
        c["teacher"],
        role="critic",
        trainable=True,
        lr=c["critic_lr"],
        weight_decay=c["weight_decay"],
        world=world,
        accum=accum,
        recipe=c,
        sp=sp,
    )
    student_cfg = copy.deepcopy(student_cfg)
    student_cfg["distill"] = {**c, "sampler": "consistency_resample", "algorithm_contract": contract(c)}
    student.module.distill_config = student_cfg["distill"]
    student_cfg["stage2"].update(metadata=c["train_metadata"], sources=c["train_sources"])
    student_cfg["training"].update(
        sources=c["train_sources"],
        gradient_accumulation_steps=accum,
        output_dir=str(output),
        resume_checkpoint=None,
    )
    student_cfg["training"].pop("source_selection", None)
    dataset = data_config(c)
    for role_cfg, receipt, lr in (
        (student_cfg, student_receipt, c["student_lr"]),
        (aux_cfg, aux_receipt, c["critic_lr"]),
    ):
        # Drop inherited teacher settings before exporting the new training configuration.
        role_cfg.pop("continuation", None)
        role_cfg["distributed"] = distributed_layout(sp)
        role_cfg["wandb"] = {"enabled": False}
        role_cfg["stage2"] = copy.deepcopy(dataset["stage2"])
        role_cfg["sampling"] = dict(
            seed=c["seed"],
            logical_batch_size=sp.data_world * accum,
            windows_by_route=c["windows_by_route"],
            policy=c["sampling_policy"],
        )
        role_cfg["training"] = dict(
            train_scope="condition_adapter+camera",
            gradient_accumulation_steps=accum,
            sequence_parallel_size=sp.size,
            seed=c["seed"],
            output_dir=str(output),
            learning_rate=lr,
            weight_decay=c["weight_decay"],
            source_checkpoint=receipt["manifest"],
            source_checkpoint_step=receipt["step"],
            save_ckpt_steps=c["save_every"],
            max_steps=c["max_steps"],
            sources=c["train_sources"],
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=True,
            save_deepspeed_checkpoint=c["save_optimizer"],
            routed_mix=True,
        )
    windows = Windows(sp.data_world, c["seed"], config=dataset, memory=c["memory"]["enabled"])
    sampler = RoleSampler(windows, c)
    log(
        "data_ready",
        routes=windows.plan.windows_by_route,
        microbatches=sampler.route_counts(),
        sampler_sha256=sampler.signature,
    )
    ema = ShardedEMA(student, c)
    initial_critic = parameter_hash(aux.module)
    initial_student = parameter_hash(student.module)
    initial_teacher = parameter_hash(teacher.module)
    state = dict(
        stage=c["stage"],
        algorithm_contract=contract(c),
        student_updates=0,
        critic_updates=0,
        samples_consumed_per_rank=0,
        role_draws=dict(student=0, critic=0),
        sampler_sha256=sampler.signature,
        gradient_accumulation_steps=accum,
        world_size=world,
        effective_batch_size=sp.data_world * accum,
        initialization=dict(student=student_receipt, teacher=teacher_receipt, aux=aux_receipt),
    )
    start = 0
    if loaded is not None:
        state = loaded["state"]
        start = state["outer_step"]
        root = Path(resume)
        sampler.validate_state(state)
        student_result = student.load_checkpoint(
            str(root / "student"),
            tag="optimizer",
            load_module_strict=True,
            custom_load_fn=restore_trainable_checkpoint,
        )
        critic_result = aux.load_checkpoint(
            str(root / "critic"),
            tag="optimizer",
            load_module_strict=True,
            custom_load_fn=restore_trainable_checkpoint,
        )
        if not student_result[0] or not critic_result[0]:
            raise RuntimeError("Incomplete DeepSpeed restore")
        if student.global_steps != state["student_updates"] or aux.global_steps != state["critic_updates"]:
            raise ValueError("Restored update counters differ")
        ema.load_state_dict(loaded["ema"])
        rng.set_state(loaded["rng"])
        torch.set_rng_state(loaded["torch_rng"])
        torch.cuda.set_rng_state(loaded["cuda_rng"])
    if rank == 0:
        atomic_json(output / "resolved_config.json", c)

    def next_inputs(role):
        return sampler.read(windows, state, role, sp.data_rank, device)

    nonzero_student_gradient_seen = False
    for step in range(start, c["max_steps"]):
        begun = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        stats = dict(
            outer_step=step + 1,
            student_updated=False,
            gradient_accumulation_steps=accum,
            effective_batch_size=sp.data_world * accum,
        )
        provenance = step_runner(
            student=student,
            teacher=teacher,
            aux=aux,
            ema=ema,
            rng=rng,
            config=c,
            state=state,
            stats=stats,
            step=step,
            accum=accum,
            next_inputs=next_inputs,
            update=update,
            log=log,
        )
        nonzero_student_gradient_seen |= bool(
            stats.get("student_updated") and stats.get("student_grad_norm", 0) > 0
        )
        blocks = len(student.module.backbone.blocks)
        useful = sum(stats.get(phase + "_flops_per_block", 0) for phase in ("student", "critic")) * blocks
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - begun
        values = torch.tensor([useful / sp.size, elapsed], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(values[:1])
        torch.distributed.all_reduce(values[1:], op=torch.distributed.ReduceOp.MAX)
        tflops = values[0].item() / world / values[1].item() / 1e12
        stats.update(
            wall_end=time.time(),
            block_tflops_per_gpu=tflops,
            slowest_rank_seconds=values[1].item(),
            block_mfu=tflops / 312 if "A100" in torch.cuda.get_device_name(device) else None,
            blocks=blocks,
            sp=sp.size,
            windows_per_second=sp.data_world * accum * (1 + int(stats["student_updated"])) / values[1].item(),
        )
        stats.update(
            role_draws=dict(state["role_draws"]),
            student_updates=state["student_updates"],
            critic_updates=state["critic_updates"],
            elapsed_seconds=time.monotonic() - begun,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
            metadata_index=provenance["index"],
            ema_ready=ema.ready,
            ema_updates=ema.updates,
        )
        with (output / f"metrics_rank{rank}.jsonl").open("a") as f:
            f.write(json.dumps(stats) + "\n")
        log("train", **stats)
        if (step + 1) % 10 == 0:
            gc.collect()
        if (
            (step + 1) % c["save_every"] == 0
            or step + 1 == c["max_steps"]
            or step + 1 in c.get("save_steps", [])
        ):
            save(output, step + 1, student, student_cfg, aux, aux_cfg, ema, state, rng, c)
    acceptance = dict(
        critic_changed=parameter_hash(aux.module) != initial_critic,
        teacher_unchanged=parameter_hash(teacher.module) == initial_teacher,
        student_changed=parameter_hash(student.module) != initial_student,
        state=state,
        nonzero_student_gradient_seen=nonzero_student_gradient_seen,
    )
    atomic_json(output / f"acceptance_rank{rank}.json", acceptance)
    if start < c["max_steps"] and not acceptance["critic_changed"]:
        raise AssertionError("Critic unchanged")
    if not acceptance["teacher_unchanged"] or (
        nonzero_student_gradient_seen and not acceptance["student_changed"]
    ):
        raise AssertionError(acceptance)
    log("complete", output=str(output), **acceptance)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()

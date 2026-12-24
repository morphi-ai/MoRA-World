"""Causal W6 training with shared M5 memory and error replay."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist

from mora_world.ar import checkpoint, flow, lora
from mora_world.ar.ema import Zero3EMA
from mora_world.ar.error_replay import ErrorReplay
from mora_world.ar.error_replay import settings as replay_settings
from mora_world.ar.revisit_epochs import RevisitMixedEpochPlan
from mora_world.checkpoints.bundle import atomic_json, file_digest
from mora_world.data.magpie_data import MagpieInputAssembler
from mora_world.data.multiview_data import MultiviewInputAssembler
from mora_world.data.revisit_data import RevisitInputAssembler
from mora_world.data.windows import make_assembler, packed_pipe
from mora_world.memory.catalog import build_target, make_catalog
from mora_world.training.distributed_config import deepspeed_config
from mora_world.training.memory_policy import configure_cuda_memory, prepare_cuda_step
from mora_world.training.layout import prepare_metadata, record_layout
from mora_world.training.sequence_parallel import init_training_parallelism


def validate(config, parent):
    m = config["memory"]
    tr = config["training"]
    replay_config = replay_settings(m.get("error_replay"))
    if not replay_config or m["history_policy"] != "recent5" or m["policy"] != "fov_time":
        raise ValueError("Reference AR requires SVI replay and five recent chunks")
    if config["conditions"] != dict(
        action="adaln_default", action_map="actionmap_reference", camera="h3_prope"
    ):
        raise ValueError("Memory requires the current Ref2VA reference interface")
    if config["model"]["num_frames"] != 158 or m["read_k"] != 5 or m["temporal_rope"] != -1:
        raise ValueError("Expected 158f cache, M5, fixed -1 Memory RoPE")
    if tr["gradient_accumulation_steps"] != 3 or m.get("generated_writeback_training") is not False:
        raise ValueError("Training requires K3 true-history accumulation, no generated writeback")
    if not parent:
        raise ValueError("Supply the full-reference BI manifest with --parent")
    path, manifest = checkpoint.resolve_checkpoint(parent)
    if manifest["config"].get("ar") or not checkpoint.permits_bi_parent(config):
        raise ValueError("BI initialization requires an explicit bi_to_ar_shared_memory recipe")
    return path


def readers(config):
    fold = make_assembler(config, sources="all")
    white = MultiviewInputAssembler(config)
    revisit = RevisitInputAssembler(config)
    return fold, white, white.routed_window_indices(), revisit


def read_sample(fold, white, index, revisit, magpie):
    magpie_start = len(fold) + len(white) + len(revisit)
    if index >= magpie_start:
        device = torch.device("cuda", torch.cuda.current_device())
        inputs, provenance = magpie.build_inputs(index - magpie_start, packed_pipe(device), device)
        return inputs, None, provenance
    if index >= len(fold) + len(white):
        device = torch.device("cuda", torch.cuda.current_device())
        return revisit.build_inputs(index - len(fold) - len(white), packed_pipe(device), device)
    reader, local = (fold, index) if index < len(fold) else (white, index - len(fold))
    window = reader.read_window(local)
    inputs, provenance = reader.build_inputs_from_window(
        window,
        packed_pipe(torch.device("cuda", torch.cuda.current_device())),
        torch.device("cuda", torch.cuda.current_device()),
    )
    catalog = make_catalog(reader, window, inputs)
    del window
    return inputs, catalog, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--parent")
    parser.add_argument("--output")
    parser.add_argument("--resume")
    parser.add_argument("--resume-tag")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    from mora_world.config import normalize_config

    cfg = normalize_config(json.loads(Path(args.config).read_text()))
    tr = cfg["training"]
    m = cfg["memory"]
    for route, field in [("magpie", "manifest"), ("revisit", "metadata")]:
        spec = cfg["stage2"][route]
        if spec.get(field + "_sha256") is None:
            spec[field + "_sha256"] = file_digest(Path(spec[field]))
    parent = args.parent or m.get("parent_checkpoint")
    parent = validate(cfg, parent)
    m["parent_checkpoint"] = str(parent)
    m["parent_manifest_sha256"] = file_digest(parent)
    if args.dry_run:
        print(json.dumps(dict(status="ready", parent=str(parent), sp=tr["sequence_parallel_size"], K=3, M=5)))
        return
    prepare_metadata(cfg["stage2"])
    output = Path(args.output or tr["output_dir"]).resolve()
    tr["output_dir"] = str(output)
    automatic = tr.get("auto_resume", False) and not args.resume
    if args.resume_tag and not args.resume:
        parser.error("--resume-tag requires --resume")
    if args.max_steps:
        tr["max_steps"] = args.max_steps
    if output.exists() and any(output.iterdir()) and not args.resume and not automatic:
        raise FileExistsError("Choose a fresh output directory or pass --resume")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    configure_cuda_memory(cfg)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    deepspeed.init_distributed(dist_backend="nccl")
    sp = init_training_parallelism(tr["sequence_parallel_size"])
    rank = sp.rank
    fold, white, routes, revisit = readers(cfg)
    extra = dict(
        revisit_indices=revisit.routed_window_indices(), revisit_sha256=revisit.spec["metadata_sha256"]
    )
    magpie = MagpieInputAssembler(cfg)
    extra["revisit_indices"] = {
        **extra["revisit_indices"],
        "magpie": range(len(revisit), len(revisit) + len(magpie)),
    }
    extra["revisit_sha256"] += ":" + magpie.manifest_sha256
    plan = RevisitMixedEpochPlan(
        dataset_size=len(fold),
        world_size=sp.data_world,
        max_epochs=tr.get("max_epochs", 1),
        max_steps=args.max_steps or tr.get("max_steps"),
        seed=tr["seed"],
        route_indices=routes,
        fold_metadata_sha256=fold.manifest_sha256,
        routes_sha256=file_digest(Path(cfg["stage2"]["multiview"]["candidates"])),
        **extra,
    )
    record_layout(cfg, plan, sp)
    if automatic:
        from mora_world.ar.run_state import coordinate_run

        decision, run_lease = coordinate_run(output, cfg, rank, sp.world, device)
        if decision["mode"] == "complete":
            dist.destroy_process_group()
            return
        output = Path(decision["output"])
        args.resume = decision["resume"]
        args.resume_tag = decision["resume_tag"]
    torch.manual_seed(tr["seed"])
    model, parent_receipt = checkpoint.load_parent(cfg, str(parent))
    for key in (
        "cache_time_projection",
        "group_action_rows",
        "gc_per_target",
        "trim_per_target",
        "attention_inner_checkpoint",
    ):
        if key in tr and type(tr[key]) is not bool:
            raise ValueError(f"Expected a boolean training setting for {key}")
    model.cache_time_projection = tr.get("cache_time_projection", False)
    model.group_action_rows = tr.get("group_action_rows", False)
    if rank == 0:
        print(
            "H3_OPTIMIZATIONS "
            + json.dumps(
                {
                    key: tr[key]
                    for key in (
                        "cache_time_projection",
                        "group_action_rows",
                        "gc_per_target",
                        "trim_per_target",
                        "attention_inner_checkpoint",
                        "save_ckpt_steps",
                    )
                }
            ),
            flush=True,
        )
    model.set_training_parallelism(sp)
    optimizer = torch.optim.AdamW(
        list(lora.parameters(model).values()),
        lr=tr["learning_rate"],
        weight_decay=tr["weight_decay"],
        foreach=False,
    )
    ds = deepspeed_config(cfg, sp.world, 100)
    ds["gradient_accumulation_steps"] = 3
    ds["train_batch_size"] = sp.world * 3
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, config=ds, model_parameters=list(lora.parameters(model).values())
    )
    ema = Zero3EMA(engine.module, tr["ema"])
    generator = torch.Generator(device=device).manual_seed(tr["seed"] + sp.data_rank)
    replay = ErrorReplay(m["error_replay"], data_rank=sp.data_rank)
    completed = (
        checkpoint.resume_training(
            engine, args.resume, cfg, parent_receipt, generator, ema, tag=args.resume_tag, replay=replay
        )
        if args.resume
        else 0
    )
    ema.normalize_resumed_shards(engine.optimizer)
    if ema.num_updates != completed:
        raise ValueError("EMA updates differ from run-local optimizer step")
    if rank == 0:
        print(
            "EMA_READY "
            + json.dumps(
                dict(
                    initialized_from="own_checkpoint" if args.resume else "BI",
                    global_step=completed,
                    updates=ema.num_updates,
                    decay=ema.decay,
                )
            ),
            flush=True,
        )
    shards = [p.ds_tensor for p in engine.module.parameters() if hasattr(p, "ds_tensor")]
    if not shards or any(t is None or t.device != device for t in shards):
        raise RuntimeError("Expected ZeRO-3 parameter shards on the local GPU after resume")
    if engine.optimizer.offload_param or not engine.optimizer.offload_optimizer:
        raise RuntimeError("Unexpected optimizer or parameter placement")
    if rank == 0:
        print(
            "ZERO3_PLACEMENT "
            + json.dumps(
                dict(
                    step=completed,
                    parameter_shards="cuda",
                    shard_bytes=sum(t.numel() * t.element_size() for t in shards),
                    optimizer="cpu",
                )
            ),
            flush=True,
        )
    del shards
    output.mkdir(parents=True, exist_ok=True)
    if (
        (automatic and completed != decision["completed"])
        or completed < 0
        or engine.global_steps != completed
    ):
        raise ValueError("Completed step and optimizer step differ")
    end = plan.total_steps
    if end <= completed:
        raise ValueError("Requested end must exceed restored step")
    order = plan.order(0)
    if rank == 0:
        atomic_json(output / "effective_config.json", cfg)
        atomic_json(output / "parent.json", parent_receipt)
        print(
            "MEMORY_READY "
            + json.dumps(dict(sp=sp.size, world=sp.world, parent=parent_receipt, completed=completed)),
            flush=True,
        )
    for step in range(completed, end):
        started = time.monotonic()
        index = plan.index(order, step, sp.data_rank)
        label = "train"
        base, catalog, provenance = read_sample(fold, white, index, revisit, magpie)
        # Ordinary windows retain 20% cold starts. Curated revisit clips always
        # supervise their aligned return blocks 5..7 with the real recent history.
        import random

        rng = random.Random(tr["seed"] + step * 100003 + sp.data_rank)
        startup = provenance.get("allow_startup", True) and rng.random() < m.get("startup_probability", 0.2)
        first = provenance.get("first_target_block", rng.choice((0, 3)) if startup else 6)
        lr = tr["learning_rate"]
        warm = tr.get("lr_warmup", {})
        if warm:
            lr = warm["start_lr"] + (lr - warm["start_lr"]) * min(step, warm["updates"] - 1) / (
                warm["updates"] - 1
            )
        for group in engine.optimizer.param_groups:
            group["lr"] = lr
        losses = []
        receipts = []
        peaks = []
        engine.train()
        for target in range(first, first + 3):
            inputs, receipt = build_target(
                base, catalog, target, m, seed=tr["seed"] + step, training=True, startup=startup
            )
            receipts.append(receipt)
            inputs["inner_checkpoint"] = tr.get("attention_inner_checkpoint", True)
            if tr.get("trim_per_target", True):
                prepare_cuda_step(cfg)
            torch.cuda.reset_peak_memory_stats()
            loss, stats = flow.training_loss(
                engine,
                inputs,
                generator,
                offload=tr["use_gradient_checkpointing_offload"],
                replay=replay,
                scene=receipt["scene"],
                optimizer_step=step,
                sp=sp,
            )
            receipt["error_replay"] = stats.get("error_replay")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Memory loss")
            engine.backward(loss)
            engine.step()
            torch.cuda.synchronize()
            allocated = torch.cuda.max_memory_allocated() / 2**30
            reserved = torch.cuda.max_memory_reserved() / 2**30
            free, total = torch.cuda.mem_get_info()
            external = max(0, total - free - torch.cuda.memory_reserved()) / 2**30
            peaks.append(
                dict(allocated=allocated, reserved=reserved, headroom=total / 2**30 - reserved - external)
            )
            losses.append(float(loss.detach()))
            if rank == 0:
                print(
                    "MEMORY_TARGET "
                    + json.dumps(
                        dict(
                            step=step + 1,
                            target=target,
                            loss=losses[-1],
                            memory=len(receipt["retrieval"]),
                            peak=peaks[-1],
                        )
                    ),
                    flush=True,
                )
            del inputs, loss
            if tr.get("gc_per_target", True):
                gc.collect()
        if engine.global_steps != step + 1 or engine.skipped_steps:
            raise RuntimeError("Expected exactly one successful K3 optimizer update")
        ema.update(step + 1)
        grad = float(engine.get_global_grad_norm())
        if not 0 < grad < float("inf"):
            raise FloatingPointError("Invalid Memory gradient")
        values = torch.tensor(losses, device=device)
        hi = values.clone()
        lo = values.clone()
        if sp.group is not None:
            dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=sp.group)
            dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=sp.group)
        if float((hi - lo).max()) > 1e-5:
            raise AssertionError("SP peers disagree on Memory loss")
        record = dict(
            step=step + 1,
            rank=rank,
            route=label,
            index=index,
            losses=losses,
            grad_norm=grad,
            learning_rate=lr,
            ema_updates=ema.num_updates,
            optimizer_step=step + 1,
            receipts=receipts,
            peaks=peaks,
            seconds=time.monotonic() - started,
            provenance=provenance,
        )
        with (output / f"metrics_rank{rank}.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        del base, catalog
        gc.collect()
        if (step + 1) % tr["save_ckpt_steps"] == 0 or step + 1 == end:
            # Flush outstanding ZeRO prefetch handles before the first parameter gather.
            dist.barrier()
            engine.optimizer.empty_partition_cache()
            torch.cuda.synchronize()
            if getattr(engine.module, "ds_inflight_param_registry", {}):
                raise RuntimeError("ZeRO parameter transfers remain after drain")
            dist.barrier()
            checkpoint.save_training(
                engine,
                output,
                cfg,
                step + 1,
                parent_receipt,
                generator,
                ema,
                dict(status="trained", step=step + 1),
                replay=replay,
                sp=sp,
            )
            if automatic and rank == 0:
                atomic_json(
                    Path(tr["output_dir"]) / "latest_checkpoint.json",
                    dict(
                        step=step + 1,
                        attempt=str(output),
                        live=str(output / "checkpoints" / f"step{step + 1:06d}" / "manifest.json"),
                        ema=str(output / "ema" / "checkpoints" / f"step{step + 1:06d}" / "manifest.json"),
                        deepspeed=str(output / "deepspeed"),
                        tag=f"step{step + 1:06d}",
                    ),
                )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

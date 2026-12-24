"""Single/multi-node ZeRO-3 training: one complete dataset epoch by default."""

import argparse
import gc
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import deepspeed
import torch
import yaml

from mora_world.bi.periodic_checkpoint import (
    periodic_checkpoint_due,
    resolve_save_ckpt_steps,
    save_training_checkpoint,
)
from mora_world.bi.startup import print_startup_info, print_training_ready
from mora_world.bi.tracking import TrainingTracker, global_mean_loss, wandb_options
from mora_world.bi.training_validation import (
    capture_parameter_state,
    check_parameter_updates,
    resolve_validation_options,
    validation_bool,
)
from mora_world.checkpoints.bundle import atomic_json, file_digest
from mora_world.checkpoints.initialize import (
    checkpoint_bool,
    ensure_new_weight_run,
    load_training_weights,
    resolve_save_deepspeed,
    resolve_training_checkpoint,
    validate_warm_start_config,
)
from mora_world.config import normalize_config
from mora_world.data.action_normalization import action_normalization_values
from mora_world.data.source_selection import (
    normalize_sources,
    prepare_distributed_sources,
    validate_resume_sources,
)
from mora_world.data.windows import make_assembler, packed_pipe
from mora_world.models.conditioning import resolve_condition_modes
from mora_world.models.flow import training_loss
from mora_world.models.load import load_model
from mora_world.models.lora import JOINT_SCOPE, native_lora_parameters
from mora_world.training.epochs import resolve_epoch_plan
from mora_world.training.layout import prepare_metadata, record_layout
from mora_world.training.sequence_parallel import init_training_parallelism


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _reader_for_index(index, assembler, multiview_assembler, fold_size):
    if fold_size is not None and index >= fold_size:
        return multiview_assembler, index - fold_size
    return assembler, index


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--metadata")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--prefetch-multiview",
        type=checkpoint_bool,
        help="Overlap the next multiview CPU window read with training: true/false",
    )
    parser.add_argument(
        "--prefetch-fold",
        type=checkpoint_bool,
        help="Overlap the next single-view clip read with training: true/false",
    )
    parser.add_argument("--sources", help="Comma-separated dataset sources, or all (default: config or all)")
    parser.add_argument("--learning-rate", type=float, help="Override training.learning_rate from CONFIG")
    parser.add_argument("--weight-decay", type=float, help="Override training.weight_decay from CONFIG")
    parser.add_argument("--progress-every-steps", type=int, help="Override training.progress_every_steps")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument(
        "--sequence-parallel-size",
        type=int,
        choices=(1, 2, 4),
        help="Ranks per video; defaults to training.sequence_parallel_size or 1",
    )
    parser.add_argument("--max-steps", help="Positive step cap, or none to complete the requested epochs")
    parser.add_argument(
        "--offload-optimizer", type=checkpoint_bool, help="Override training.offload_optimizer"
    )
    parser.add_argument(
        "--save-ckpt-steps",
        "--save_ckpt_steps",
        type=int,
        help="Save every N optimizer steps (default: config or 200; 0: final only)",
    )
    parser.add_argument(
        "--save-deepspeed-checkpoint",
        "--save_deepspeed_checkpoint",
        type=checkpoint_bool,
        help="Save optimizer/RNG state too: true/false (default: false)",
    )
    parser.add_argument(
        "--validate-parameter-updates",
        type=validation_bool,
        help="Hash frozen/trainable weights before and after training: true/false (default: false)",
    )
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--reference", choices=("full", "2fps"), default="full")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    cfg = normalize_config(yaml.safe_load(Path(args.config).read_text()))
    sparse = args.reference == "2fps"
    cfg["conditions"]["action_map"] = "actionmap_reference_2fps" if sparse else "actionmap_reference"
    density = "2fps" if sparse else "all_47_latent_groups"
    cfg["sampling"]["reference_policy"] = density
    multiview = cfg["stage2"]["multiview"]
    multiview["reference_policy"] = density
    prefetch_multiview = checkpoint_bool(
        cfg["training"].get("prefetch_multiview", False)
        if args.prefetch_multiview is None
        else args.prefetch_multiview
    )
    cfg["training"]["prefetch_multiview"] = prefetch_multiview
    prefetch_fold = checkpoint_bool(
        cfg["training"].get("prefetch_fold", False) if args.prefetch_fold is None else args.prefetch_fold
    )
    if prefetch_fold:
        cfg["training"]["prefetch_fold"] = True
    if args.offload_optimizer is not None:
        cfg["training"]["offload_optimizer"] = args.offload_optimizer
    action_normalization_values(cfg)  # Validate before distributed/model initialization.
    if args.max_steps is not None:
        args.max_steps = None if args.max_steps.lower() == "none" else int(args.max_steps)
        if args.max_steps is not None and args.max_steps < 1:
            raise ValueError("--max-steps must be a positive integer or none")
        cfg["training"]["max_steps"] = args.max_steps
    for key, override in (("learning_rate", args.learning_rate), ("weight_decay", args.weight_decay)):
        value = float(cfg["training"][key] if override is None else override)
        if not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(
                f"training.{key} must be finite and {'positive' if key == 'learning_rate' else 'nonnegative'}"
            )
        cfg["training"][key] = value
    if args.progress_every_steps is not None:
        cfg["training"]["progress_every_steps"] = args.progress_every_steps
    cfg["training"]["sources"] = normalize_sources(
        args.sources if args.sources is not None else cfg["training"].get("sources")
    )
    cfg["training"].pop("source_selection", None)
    cfg["training"].pop("source_counts", None)
    cfg["training"]["save_ckpt_steps"] = resolve_save_ckpt_steps(cfg, args.save_ckpt_steps)
    cfg["training"]["save_deepspeed_checkpoint"] = resolve_save_deepspeed(cfg, args.save_deepspeed_checkpoint)
    cfg["training"].update(resolve_validation_options(cfg, parameter_updates=args.validate_parameter_updates))
    progress_every_steps = cfg["training"].get("progress_every_steps", 1)
    if (
        isinstance(progress_every_steps, bool)
        or not isinstance(progress_every_steps, int)
        or progress_every_steps < 1
    ):
        raise ValueError("training.progress_every_steps must be a positive integer")
    cfg["training"]["progress_every_steps"] = progress_every_steps
    # An explicit empty --resume requests fresh camera EMA initialization.
    if args.resume is None:
        args.resume = cfg["training"].get("resume_checkpoint")
    args.resume = args.resume or None
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", timeout=timedelta(hours=4))
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    sp_size = (
        args.sequence_parallel_size
        if args.sequence_parallel_size is not None
        else cfg["training"].get("sequence_parallel_size", 1)
    )
    parallel = init_training_parallelism(sp_size)
    cfg["training"]["sequence_parallel_size"] = parallel.size
    if parallel.size > 1:
        # H3 rank-384 LoRA GEMMs otherwise choose reduced-precision BF16
        # partial sums based on the number of rows on a rank.
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data_rank, data_world = parallel.data_rank, parallel.data_world
    from mora_world.bi.restart_run import coordinate_attempt

    if args.metadata:
        cfg["stage2"]["metadata"] = str(Path(args.metadata).resolve())
    prepare_metadata(cfg["stage2"])
    selection = prepare_distributed_sources(cfg)
    if selection is not None:
        cfg["training"]["source_selection"] = selection
        cfg["training"]["source_counts"] = selection["source_counts"]
    assembler = make_assembler(cfg, metadata=cfg["stage2"]["metadata"], sources=cfg["training"]["sources"])
    if selection is not None and len(assembler) != selection["selected_rows"]:
        raise ValueError("Data reader count differs from the selected source windows")
    from mora_world.data.multiview_data import MultiviewInputAssembler

    modes = resolve_condition_modes(cfg, scope="training")
    if (modes.action, modes.action_map, modes.camera) not in (
        ("adaln_default", "actionmap_reference_2fps", "h3_prope"),
        ("adaln_default", "actionmap_reference", "h3_prope"),
    ):
        raise ValueError("Multiview training requires adaln_default, full or 2 fps Reference and H3 PRoPE")
    multiview_config = cfg
    if "prompt_metadata" in multiview:
        multiview_config = {**cfg, "stage2": {**cfg["stage2"], "metadata": multiview["prompt_metadata"]}}
    multiview_assembler = MultiviewInputAssembler(multiview_config)
    multiview["input_version"] = multiview_assembler.prompt_index.stem
    if rank == 0:
        print(
            f"[MULTIVIEW] {len(multiview_assembler)} windows in {len(multiview_assembler.episodes)} episodes",
            flush=True,
        )
    multiview_assembler.prepare(device, rank, world)
    torch.distributed.barrier()
    gc.collect()
    torch.cuda.empty_cache()
    plan = resolve_epoch_plan(
        cfg, len(assembler), data_world, max_epochs=args.max_epochs, max_steps=args.max_steps
    )
    fold_size = len(assembler)
    from mora_world.training.routed_epochs import RoutedMixedEpochPlan

    plan = RoutedMixedEpochPlan(
        dataset_size=fold_size,
        world_size=data_world,
        max_epochs=plan.max_epochs,
        max_steps=plan.max_steps,
        seed=plan.seed,
        route_indices=multiview_assembler.routed_window_indices(),
        fold_metadata_sha256=assembler.manifest_sha256,
        routes_sha256=file_digest(Path(multiview["candidates"])),
    )
    record_layout(cfg, plan, parallel)
    decision, run_lease = coordinate_attempt(
        args.output,
        None,
        args.resume,
        rank,
        world,
        plan.total_steps,
        device,
    )
    if decision["mode"] == "complete":
        torch.distributed.destroy_process_group()
        return
    # Hold the rank-zero lease until this distributed launch exits.
    args.output, args.resume = decision["output"], decision["checkpoint"]
    initialization = resolve_training_checkpoint(args.resume)
    args.resume = initialization["path"]
    cfg["training"]["initialization_mode"] = initialization["kind"]
    if initialization["kind"] == "weights":
        ensure_new_weight_run(args.output)
        cfg["training"]["source_checkpoint_step"] = initialization["step"]
        cfg["training"]["source_checkpoint"] = args.resume
    cfg["training"]["output_dir"] = str(Path(args.output).resolve())
    if (Path(args.output) / "training_report.json").exists() and not args.resume:
        raise FileExistsError("Completed output exists; choose a new output or explicit --resume")
    if rank == 0:
        print("[ROUTED MIX] " + json.dumps(plan.as_dict(), sort_keys=True), flush=True)
    cfg["training"].update(
        max_epochs=plan.max_epochs,
        max_steps=plan.total_steps,
        max_steps_limit=plan.max_steps,
        epoch_plan=plan.as_dict(),
    )
    torch.manual_seed(cfg["training"]["seed"])
    if initialization["kind"] == "weights":
        model, weight_receipt = load_training_weights(args.resume, cfg)
    else:
        model = load_model(cfg, device="cpu")
    model.set_training_parallelism(parallel)
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    joint = cfg["training"]["train_scope"] == JOINT_SCOPE
    lora_ids = {id(p) for p in native_lora_parameters(model.backbone).values()}
    if not trainable or any(
        not name.startswith("condition_adapter.") and not (joint and id(p) in lora_ids)
        for name, p in trainable
    ):
        raise AssertionError("Unexpected trainable parameter outside the selected scope")
    trainable_groups = {"action": 0, "action_map": 0, "camera": 0}
    for name, p in trainable:
        group = "camera" if id(p) in lora_ids else ("action_map" if ".action_map_" in name else "action")
        trainable_groups[group] += p.numel()
    optimizer = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        foreach=False,
    )
    from mora_world.training.distributed_config import deepspeed_config

    ds_config = deepspeed_config(cfg, world, plan.total_steps + 1)
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, config=ds_config, model_parameters=[p for _, p in trainable]
    )
    model = engine.module
    for name, b in model.named_buffers():
        if name.endswith(("weight", "bias")) and b.dtype != torch.float32:
            raise AssertionError(f"Frozen FP32 owner cast by runtime: {name} {b.dtype}")
    generator = torch.Generator(device=device).manual_seed(cfg["training"]["seed"] + data_rank)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    completed = 0
    loaded_checkpoint = args.resume if initialization["kind"] == "weights" else None
    if initialization["kind"] == "deepspeed":
        path, client = engine.load_checkpoint(args.resume, load_module_strict=False)
        if not path or client.get("init_profile") != cfg["backbone"]:
            raise ValueError("Resume profile mismatch")
        validate_warm_start_config(cfg, client["config"])
        if client["config"]["training"].get("sequence_parallel_size", 1) != parallel.size:
            raise ValueError("Sequence parallel size changed; initialize from weights for a new topology")
        if multiview != client["config"].get("stage2", {}).get("multiview"):
            raise ValueError("Full-state resume requires the same multiview dataset")
        completed = int(client["step"])
        validate_resume_sources(cfg, client.get("config", {}))
        plan.validate_resume(completed, client.get("config", {}).get("training", {}).get("epoch_plan"))
        rng_file = Path(args.resume) / f"step{completed:06d}" / f"rng_rank{rank}.pt"
        rng = torch.load(rng_file, map_location="cpu", weights_only=True)
        generator.set_state(rng["generator_state"])
        torch.set_rng_state(rng["torch_rng"])
        torch.cuda.set_rng_state(rng["cuda_rng"])
        loaded_checkpoint = path
    current_epoch = completed // plan.steps_per_epoch
    order = plan.order(current_epoch)
    with TrainingTracker(cfg, output) as tracker, ExitStack() as runtime:
        # Print once after W&B initializes so rank-zero console capture includes startup info.
        if rank == 0:
            print_startup_info(
                cfg,
                config_path=args.config,
                resume=args.resume,
                plan=plan,
                world_size=world,
                gpu_name=torch.cuda.get_device_name(local_rank),
                conditions=resolve_condition_modes(cfg, scope="training").as_dict(),
                wandb=wandb_options(cfg, args.output),
            )
        if rank == 0:
            atomic_json(output / "effective_config.json", cfg)
            print_training_ready(
                checkpoint=loaded_checkpoint,
                completed=completed,
                plan=plan,
                learning_rates=engine.get_lr(),
                trainable_groups=trainable_groups,
                initialization=initialization,
            )
        parameter_before = capture_parameter_state(
            model, enabled=cfg["training"]["validate_parameter_updates"]
        )
        # Full history stays in per-rank JSONL; never all-gather an entire long epoch.
        history = deque(maxlen=100)
        engine.train()
        prefetch_pool = None
        prefetched = None
        prefetch_readers = []
        if prefetch_fold:
            prefetch_readers.append(assembler)
        if prefetch_multiview:
            prefetch_readers.append(multiview_assembler)
        if prefetch_readers:
            prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-window")
            runtime.callback(prefetch_pool.shutdown, cancel_futures=True)
            if rank == 0:
                print(
                    f"[PREFETCH] one CPU window per rank; fold={prefetch_fold}, "
                    f"multiview={prefetch_multiview}",
                    flush=True,
                )
        training_started = time.monotonic()
        for step in range(completed, plan.total_steps):
            started = time.monotonic()
            epoch = step // plan.steps_per_epoch
            if epoch != current_epoch:
                order = plan.order(epoch)
                current_epoch = epoch
            index = plan.index(order, step, data_rank)
            reader, reader_index = _reader_for_index(index, assembler, multiview_assembler, fold_size)
            window = None
            data_wait_seconds = None
            if reader in prefetch_readers:
                read_started = time.monotonic()
                window = reader.read_window(reader_index) if prefetched is None else prefetched.result()
                prefetched = None
                data_wait_seconds = time.monotonic() - read_started
                if window.index != reader_index:
                    raise RuntimeError(
                        f"Prefetched window {window.index} does not match requested index {reader_index}"
                    )
            next_step = step + 1
            if prefetch_pool is not None and next_step < plan.total_steps:
                next_epoch = next_step // plan.steps_per_epoch
                next_order = order if next_epoch == epoch else plan.order(next_epoch)
                next_index = plan.index(next_order, next_step, data_rank)
                next_reader, next_reader_index = _reader_for_index(
                    next_index,
                    assembler,
                    multiview_assembler,
                    fold_size,
                )
                if next_reader in prefetch_readers:
                    prefetched = prefetch_pool.submit(next_reader.read_window, next_reader_index)
            if window is None:
                inputs, provenance = reader.build_inputs(reader_index, packed_pipe(device), device)
            else:
                inputs, provenance = reader.build_inputs_from_window(window, packed_pipe(device), device)
                del window
            from mora_world.training.memory_policy import prepare_cuda_step

            prepare_cuda_step(cfg)
            inputs_ready = time.monotonic()
            loss, times = training_loss(
                engine, inputs, generator, offload=cfg["training"]["use_gradient_checkpointing_offload"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
            engine.backward(loss)
            engine.step()
            grad_norm = float(engine.get_global_grad_norm())
            if not torch.isfinite(torch.tensor(grad_norm)) or grad_norm < 0 or (grad_norm == 0):
                raise FloatingPointError(f"Invalid gradient norm at step {step + 1}: {grad_norm}")
            if engine.global_steps != step + 1:
                raise AssertionError("Expected one actual optimizer update per iteration")
            if engine.skipped_steps != 0:
                raise AssertionError("Optimizer update was skipped")
            loss_mean = global_mean_loss(loss)
            epoch_progress = (step + 1) / plan.steps_per_epoch
            item = dict(
                optimizer_step=step + 1,
                epoch=epoch + 1,
                epoch_progress=epoch_progress,
                step_in_epoch=step % plan.steps_per_epoch + 1,
                loss=float(loss.detach()),
                loss_global_mean=loss_mean,
                grad_norm=grad_norm,
                elapsed_seconds=time.monotonic() - started,
                metadata_index=provenance["index"],
                data_seconds=inputs_ready - started,
                update_seconds=time.monotonic() - inputs_ready,
                dataset_index=index,
                source=provenance["source"],
                data_rank=data_rank,
                peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                **times,
            )
            item["data_layout"] = {"h3_head": "head", "h3_multiview": "multiview"}.get(
                provenance.get("layout"),
                "fold",
            )
            item["training_group"] = provenance.get("group", "fold")
            if "clay_kind" in provenance:
                item["clay_kind"] = provenance["clay_kind"]
            if data_wait_seconds is not None:
                item["data_wait_seconds"] = data_wait_seconds
            history.append(item)
            with (output / f"metrics_rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(item) + "\n")
            current_step = step + 1
            if rank == 0 and (current_step % progress_every_steps == 0 or current_step == plan.total_steps):
                elapsed_seconds = time.monotonic() - training_started
                session_steps = current_step - completed
                remaining_steps = plan.total_steps - current_step
                eta_seconds = elapsed_seconds / session_steps * remaining_steps if session_steps else 0.0
                print(
                    f"[TRAIN] step epoch={epoch + 1}/{plan.max_epochs} "
                    f"global_step={current_step} "
                    f"batch={item['step_in_epoch']}/{plan.steps_per_epoch} "
                    f"loss_rank0={item['loss']:.6f} "
                    f"loss_global={loss_mean:.6f} "
                    f"time={_format_duration(elapsed_seconds)}/{_format_duration(eta_seconds)}",
                    flush=True,
                )
            tracker.log(
                step=current_step,
                loss_local=item["loss"],
                loss_global_mean=loss_mean,
                grad_norm=grad_norm,
                learning_rate=engine.get_lr()[0],
                epoch=epoch_progress,
            )
            del loss, inputs
            gc.collect()
            if periodic_checkpoint_due(
                engine.global_steps, plan.total_steps, cfg["training"]["save_ckpt_steps"]
            ):
                periodic_report = dict(
                    status="in_progress",
                    checkpoint_kind="periodic",
                    optimizer_steps=engine.global_steps,
                    world_size=world,
                    epoch_plan=plan.as_dict(),
                    epoch_progress=epoch_progress,
                    train_scope=cfg["training"]["train_scope"],
                    trainable_groups=trainable_groups,
                    deepspeed_config=ds_config,
                    wandb=dict(tracker.info),
                    last_global_metrics=dict(loss_global_mean=loss_mean, grad_norm=grad_norm),
                    final_validation="pending"
                    if cfg["training"]["validate_parameter_updates"]
                    else "disabled",
                )
                save_training_checkpoint(
                    engine,
                    output,
                    cfg,
                    engine.global_steps,
                    periodic_report,
                    generator,
                    device=device,
                    kind="periodic",
                )
        parameter_result = check_parameter_updates(model, parameter_before, device=device)
        local = dict(
            rank=rank,
            history=list(history),
            history_complete=(plan.total_steps - completed) <= len(history),
            metrics_file=f"metrics_rank{rank}.jsonl",
            start_step=completed,
            frozen_before=parameter_result["frozen_before"],
            frozen_after=parameter_result["frozen_after"],
            changed_local_parameters=parameter_result["changed_local_parameters"],
            parameter_validation=parameter_result["status"],
            optimizer_steps=engine.global_steps,
        )
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, local)
        report = dict(
            status="completed",
            optimizer_steps=engine.global_steps,
            world_size=world,
            sequence_parallel_size=parallel.size,
            data_parallel_size=data_world,
            scope="epoch-based training; no claim of learned control quality",
            ranks=gathered,
            wandb=dict(tracker.info),
            epoch_plan=plan.as_dict(),
            epoch_progress=engine.global_steps / plan.steps_per_epoch,
            train_scope=cfg["training"]["train_scope"],
            trainable_groups=trainable_groups,
            trainable_elements=sum(getattr(p, "ds_numel", p.numel()) for _, p in trainable),
            deepspeed_config=ds_config,
        )
        report["checkpoint_kind"] = "final"
        report["validation_options"] = resolve_validation_options(cfg)
        report["final_validation"] = parameter_result["status"]
        save_training_checkpoint(
            engine, output, cfg, engine.global_steps, report, generator, device=device, kind="final"
        )
        if rank == 0:
            atomic_json(output / "training_report.json", report)
        if rank == 0:
            print("TRAINING_COMPLETE", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

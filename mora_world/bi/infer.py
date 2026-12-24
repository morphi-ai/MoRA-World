"""Independent GPU workers; each sample is generated, decoded and committed immediately."""

import argparse
import collections
import fcntl
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def select_indices(rows, value="all", sources="all", per_source=0):
    indices = list(range(len(rows))) if value == "all" else [int(x) for x in value.split(",")]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(rows) for i in indices):
        raise ValueError("Indices must be unique and within the metadata")
    wanted = None if sources == "all" else set(sources.split(","))
    count = collections.Counter()
    selected = []
    for i in indices:
        source = rows[i].get("source", "unknown")
        if wanted is not None and source not in wanted:
            continue
        if per_source > 0 and count[source] >= per_source:
            continue
        selected.append(i)
        count[source] += 1
    if not selected:
        raise ValueError("No samples selected")
    if wanted and wanted - set(count):
        raise ValueError(f"Missing sources: {sorted(wanted - set(count))}")
    if per_source > 0 and any(n != per_source for n in count.values()):
        raise ValueError(f"Not enough samples per source: {dict(count)}")
    return selected


def shard_indices(indices, rank, workers):
    if not 0 <= rank < workers:
        raise ValueError("Invalid worker rank")
    return indices[rank::workers]


def sample_seed(base, metadata_index):
    return int(base) + int(metadata_index) * 1009


def parser():
    from mora_world.inference import add_model_options

    p = argparse.ArgumentParser(description=__doc__)
    add_model_options(p, required=False)
    p.add_argument(
        "--action-normalization-config",
        help="Read data.action_mean/std from this config (checkpoint default: saved normalization); use checkpoint for saved values",
    )
    p.add_argument("--cases")
    p.add_argument("--output", required=True)
    p.add_argument("--indices", default="all")
    p.add_argument("--sources", default="all")
    p.add_argument("--cases-per-source", type=int, default=0)
    p.add_argument("--gpus", help="Physical GPU IDs or UUIDs, e.g. 0,1,2,3,4,5,6,7")
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int, default=20260907)
    steps = p.add_mutually_exclusive_group()
    steps.add_argument("--num-steps", type=int)
    steps.add_argument("--points", type=int)
    p.add_argument("--save-latents", action="store_true", help="Opt in to latents/<source>/*.pt")
    p.add_argument(
        "--existing",
        choices=("skip", "overwrite", "error"),
        default="skip",
        help="Existing selected videos: skip complete sets (default), overwrite, or error",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--run-dir", help=argparse.SUPPRESS)
    p.add_argument("--worker-rank", type=int, help=argparse.SUPPRESS)
    return p


def run_worker(out, rank, run_dir=None):

    import torch

    from mora_world.bi.video_export import VideoExporter, completed_case, output_paths
    from mora_world.checkpoints.bundle import (
        atomic_json,
        checkpoint_components,
        file_digest,
        load_components,
        resolve_checkpoint,
    )
    from mora_world.data.windows import make_assembler, packed_pipe
    from mora_world.models.flow import generate

    state = Path(run_dir) if run_dir is not None else out
    run = json.loads((state / "run.json").read_text())
    cfg = json.loads((state / "config.json").read_text())
    rows = [json.loads(line) for line in Path(run["metadata"]).read_text().splitlines()]
    assert file_digest(run["metadata"]) == run["signature"]["metadata_sha256"]
    indices = shard_indices(run["indices"], rank, len(run["gpus"]))
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    signature = run["signature_sha256"]
    completed = []
    model = assembler = exporter = None
    started = time.monotonic()
    for i in indices:
        seed = sample_seed(run["seed"], i)
        receipt = (
            None
            if run.get("preflight_complete")
            else completed_case(out, rows[i], i, signature=signature, seed=seed)
        )
        if receipt is not None:
            completed.append(receipt)
            print(f"CASE_SKIP index={i} reason=completed_video", flush=True)
            continue
        if model is None:
            expected = run["signature"]["identity"]["manifest_sha256"]
            if file_digest(Path(run["checkpoint"]) / "manifest.json") != expected:
                raise ValueError("Checkpoint identity changed after launch")
            path, manifest = resolve_checkpoint(run["checkpoint"])
            model, _, load_report = load_components(
                path, manifest, cfg, checkpoint_components(manifest), "cuda:0", bool(cfg.get("distill"))
            )
            load_report["action_normalization"] = run.get("action_normalization")
            atomic_json(state / "worker_reports" / f"gpu{rank}_load.json", load_report)
            assembler = make_assembler(cfg, metadata=run["metadata"])
            exporter = VideoExporter(cfg, run["metadata"], out)
        else:
            model.to("cuda:0")  # Preserve each parameter/buffer's native dtype.
        case_start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        inputs, provenance = assembler.build_inputs(i, packed_pipe("cuda:0"), torch.device("cuda:0"))
        shape = tuple(inputs.pop("input_latents").shape)
        action_map = inputs.get("mobact_conditions", {}).get("action_map_rgb")
        if action_map is not None:
            action_map = action_map.detach().float().cpu().clone()
        print(
            f"CASE_START worker={rank} index={i} seed={seed} "
            f"prompt_source={cfg.get('data', {}).get('prompt_input_contract')}",
            flush=True,
        )

        def progress(step, total):
            if step == 1 or step % 10 == 0 or step == total:
                print(
                    f"DENOISE index={i} step={step}/{total} seconds={time.monotonic() - case_start:.2f}",
                    flush=True,
                )

        with torch.no_grad():
            latent = generate(model, inputs, seed=seed, points=run["points"], progress=progress)
        if tuple(latent.shape) != shape or not torch.isfinite(latent).all():
            raise ValueError(f"Invalid generated latent at metadata index {i}")
        latent = latent.detach().cpu()
        generation_seconds = time.monotonic() - case_start
        if run["save_latents"]:
            path = output_paths(out, rows[i], i)["latent"]
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".pt.incomplete")
            torch.save(
                dict(
                    schema="mobactworld_h3_modular_inference_latent_v1",
                    video_latents=latent,
                    seed=seed,
                    index=i,
                    run_signature_sha256=signature,
                    denoiser_evaluations=run["points"] - 1,
                ),
                temporary,
            )
            temporary.replace(path)
        del inputs
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        frames = exporter.decode(latent)
        receipt = exporter.export(
            i,
            rows[i],
            frames,
            action_map=action_map,
            signature=signature,
            seed=seed,
            provenance=dict(
                checkpoint=run["checkpoint"],
                generation_seconds=generation_seconds,
                denoiser_evaluations=run["points"] - 1,
                gt_target_removed_before_generation=True,
                action_normalization=run.get("action_normalization"),
                cache_provenance=provenance,
            ),
        )
        completed.append(receipt)
        atomic_json(
            state / "worker_reports" / f"gpu{rank}.json",
            dict(
                status="running",
                rank=rank,
                indices=indices,
                completed_indices=[r["index"] for r in completed],
            ),
        )
        print(
            f"CASE_COMPLETE index={i} generation_seconds={generation_seconds:.2f} total_seconds={time.monotonic() - case_start:.2f}",
            flush=True,
        )
        del latent, frames, action_map
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(
        state / "worker_reports" / f"gpu{rank}.json",
        dict(
            status="complete",
            rank=rank,
            indices=indices,
            completed_indices=[r["index"] for r in completed],
            elapsed_seconds=time.monotonic() - started,
        ),
    )
    print(f"WORKER_COMPLETE worker={rank} videos={len(completed)}", flush=True)


def run_controller(args):
    import torch

    from mora_world.bi.video_export import existing_case, output_paths
    from mora_world.checkpoints.bundle import (
        atomic_json,
        file_digest,
        resolve_checkpoint,
    )
    from mora_world.config import normalize_config
    from mora_world.data.action_normalization import (
        apply_inference_action_normalization,
        print_inference_action_normalization,
    )
    from mora_world.inference import conv3d_config, select_model

    if not (args.config or args.checkpoint):
        raise ValueError("BI inference needs --config or --checkpoint")
    path, profile = select_model(args, "bi")
    cases = args.cases or (profile or {}).get("metadata")
    if not cases:
        raise ValueError("BI inference needs --cases or profile metadata")
    manifest_path, manifest = resolve_checkpoint(path)
    checkpoint = str(manifest_path.parent.resolve())
    if profile:
        cfg = conv3d_config({**profile, "metadata": cases}, "bi", manifest)
    else:
        cfg = normalize_config(manifest["config"])
    identity = dict(checkpoint=checkpoint, manifest_sha256=file_digest(manifest_path), step=manifest["step"])
    cfg, normalization = apply_inference_action_normalization(
        cfg, args.action_normalization_config, checkpoint=bool(checkpoint)
    )
    print_inference_action_normalization(cfg, normalization)
    points = (
        args.points
        if args.points is not None
        else ((args.num_steps if args.num_steps is not None else 50) + 1)
    )
    if points < 2:
        raise ValueError("At least one denoiser evaluation is required")
    cfg["inference"].update(
        schedule_points=points,
        num_inference_steps=points - 1,
        seed=args.seed,
        fps=(profile or {}).get("fps", 24),
    )
    metadata = Path(cases).resolve()
    rows = [json.loads(line) for line in metadata.read_text().splitlines()]
    indices = select_indices(rows, args.indices, args.sources, args.cases_per_source)
    visible = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = (
        [x.strip() for x in visible.split(",") if x.strip()]
        if visible is not None
        else list(map(str, range(torch.cuda.device_count())))
    )
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Provide at least one distinct GPU ID")
    if args.workers is not None:
        if not 1 <= args.workers <= len(gpus):
            raise ValueError("--workers must be between 1 and the number of visible GPUs")
        gpus = gpus[: args.workers]
    prompt_contract = cfg["data"]["prompt_input_contract"]
    signature = dict(
        identity=identity,
        config=cfg,
        metadata=str(metadata),
        metadata_sha256=file_digest(metadata),
        seed_rule="seed + original_metadata_index * 1009",
        layout=["gt", "generated", "generated_with_action_map_overlay"],
        save_latents=args.save_latents,
    )
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    run = dict(
        signature=signature,
        signature_sha256=digest,
        metadata=str(metadata),
        indices=indices,
        gpus=gpus,
        checkpoint=checkpoint,
        points=points,
        seed=args.seed,
        save_latents=args.save_latents,
        existing_policy=args.existing,
        action_normalization=normalization,
        prompt_input_contract=prompt_contract,
    )
    if args.dry_run:
        shards = [
            dict(gpu=g, rank=r, indices=shard_indices(indices, r, len(gpus))) for r, g in enumerate(gpus)
        ]
        print(
            "INFERENCE_PLAN "
            + json.dumps(
                dict(
                    cases=len(indices),
                    workers=len(gpus),
                    shards=shards,
                    denoiser_evaluations=points - 1,
                    save_latents=args.save_latents,
                    output=args.output,
                    existing_policy=args.existing,
                    prompt_input_contract=prompt_contract,
                    existing_video_check="not_run_in_dry_run",
                )
            ),
            flush=True,
        )
        return
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Keep the same lock path as older controllers, including across new run directories.
    with (out / "inference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        skipped, pending = [], []
        for i in indices:
            receipt = existing_case(
                out,
                rows[i],
                i,
                signature=digest,
                seed=sample_seed(args.seed, i),
                policy=args.existing,
                config=cfg,
            )
            if receipt is None:
                pending.append(i)
            else:
                if args.save_latents and (
                    not receipt["configuration_verified"]
                    or not output_paths(out, rows[i], i)["latent"].is_file()
                ):
                    raise ValueError(
                        f"Sample {i} has no verified latent for this request; use --existing overwrite"
                    )
                skipped.append(receipt)
                print(
                    f"CASE_SKIP index={i} source={receipt['source']} reason={receipt['existing_reason']} "
                    f"configuration_verified={receipt['configuration_verified']}",
                    flush=True,
                )
        gpus = gpus[: min(len(gpus), len(pending))]
        run.update(
            indices=pending,
            selected_indices=indices,
            gpus=gpus,
            skipped_cases=skipped,
            preflight_complete=True,
        )
        runs = out / ".inference_runs"
        runs.mkdir(exist_ok=True)
        state = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%S_"), dir=runs))
        atomic_json(state / "run_signature.json", signature)
        atomic_json(state / "config.json", cfg)
        atomic_json(state / "run.json", run)
        (state / "worker_reports").mkdir()
        (state / "logs").mkdir()
        shards = [
            dict(gpu=g, rank=r, indices=shard_indices(pending, r, len(gpus))) for r, g in enumerate(gpus)
        ]
        print(
            "INFERENCE_PLAN "
            + json.dumps(
                dict(
                    cases=len(indices),
                    cases_to_generate=len(pending),
                    skipped_videos=len(skipped),
                    workers=len(gpus),
                    shards=shards,
                    denoiser_evaluations=points - 1,
                    save_latents=args.save_latents,
                    existing_policy=args.existing,
                    output=str(out),
                    run_dir=str(state),
                    prompt_input_contract=prompt_contract,
                )
            ),
            flush=True,
        )
        run_prepared_workers(out, state, run, rows, args, skipped)


def run_prepared_workers(out, state, run, rows, args, skipped):
    from mora_world.bi.video_export import completed_case
    from mora_world.checkpoints.bundle import atomic_json

    gpus, indices = run["gpus"], run["indices"]
    digest, signature = run["signature_sha256"], run["signature"]
    active = []
    finished = []
    started = time.time()

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
    try:
        for rank, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
                env.pop(key, None)
            env.setdefault("H3_WINDOW_IO_SLOTS_PER_NODE", "1")
            with (state / "logs" / f"gpu{rank}.log").open("w") as log:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-m",
                        "mora_world.bi.infer",
                        "--output",
                        str(out),
                        "--run-dir",
                        str(state),
                        "--worker-rank",
                        str(rank),
                    ],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            active.append((p, dict(rank=rank, gpu=gpu, pid=p.pid)))
        while active:
            remaining = []
            for process, identity in active:
                rc = process.poll()
                if rc is None:
                    remaining.append((process, identity))
                elif rc:
                    raise RuntimeError(
                        f"Worker {identity['rank']} failed with exit code {rc}; see {state}/logs/gpu{identity['rank']}.log"
                    )
                else:
                    finished.append(identity)
            active = remaining
            atomic_json(
                state / "job_status.json",
                dict(
                    status="running" if active else "validating",
                    active_workers=[i for _, i in active],
                    finished_workers=finished,
                    started_at=started,
                ),
            )
            if active:
                time.sleep(5)
        receipts = [
            completed_case(out, rows[i], i, signature=digest, seed=sample_seed(args.seed, i)) for i in indices
        ]
        if any(r is None for r in receipts):
            raise ValueError("A worker exited without committing all selected videos")
        receipts = [dict(r, outcome="generated", configuration_verified=True) for r in receipts]
        all_receipts = sorted(receipts + skipped, key=lambda r: r["index"])
        report = dict(
            status="complete",
            selected_cases=len(all_receipts),
            generated_videos=len(receipts),
            skipped_videos=len(skipped),
            existing_policy=args.existing,
            workers=len(gpus),
            source_counts=dict(collections.Counter(r["source"] for r in all_receipts)),
            combined_layout=signature["layout"],
            save_latents=args.save_latents,
            run_signature_sha256=digest,
            elapsed_seconds=time.time() - started,
            per_case=all_receipts,
        )
        atomic_json(state / "inference_report.json", report)
        atomic_json(
            state / "job_status.json",
            dict(
                status="completed",
                completed_videos=len(all_receipts),
                generated_videos=len(receipts),
                skipped_videos=len(skipped),
                elapsed_seconds=time.time() - started,
            ),
        )
        print(
            f"INFERENCE_COMPLETE videos={len(all_receipts)} generated={len(receipts)} skipped={len(skipped)} output={out} run_dir={state}",
            flush=True,
        )
    except BaseException as error:
        atomic_json(
            state / "job_status.json",
            dict(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=str(error),
                started_at=started,
            ),
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        for process, _ in active:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process, _ in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main(*, argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.worker_rank is not None:
        run_worker(Path(args.output), args.worker_rank, args.run_dir)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()

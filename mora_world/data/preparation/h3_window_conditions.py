"""Plan -> independent multi-node GPU workers -> strict finalize. Never rewrites old caches."""

import argparse
import collections
import gc
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIFF = Path(importlib.util.find_spec("diffsynth").origin).resolve().parents[1]
sys.dont_write_bytecode = True
from mora_world.data.preparation.h3_postprocess_progress import update_progress
from mora_world.data.window_condition_io import SCHEMA, digest, window_contract
from mora_world.data.window_condition_stream_io import io_slot, scan_pack


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w") as f:
            json.dump(data, f, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def completed_worker_validation(folder, p):
    """Return an exact completed-world proof before trusting worker validation."""
    groups = collections.defaultdict(dict)
    pattern = re.compile(r"^rank_(\d+)_world_(\d+)\.json$")
    for path in (folder / "progress").glob("rank_*_world_*.json"):
        match = pattern.match(path.name)
        if not match:
            continue
        file_rank, file_world = map(int, match.groups())
        try:
            value = read_json(path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if value.get("rank") != file_rank or value.get("world") != file_world:
            continue
        groups[file_world][file_rank] = value
    candidates = []
    for world, ranks in groups.items():
        if world <= 0 or set(ranks) != set(range(world)):
            continue
        values = [ranks[i] for i in range(world)]
        if any(x.get("status") != "complete" for x in values):
            continue
        rows = sum(int(x.get("rows_completed_or_reused", -1)) for x in values)
        if rows != int(p["rows"]):
            continue
        candidates.append((max(float(x.get("updated_at", 0)) for x in values), world, rows))
    if not candidates:
        raise ValueError("Cannot skip pack validation without an exact complete-worker proof")
    updated_at, world, rows = max(candidates)
    return {
        "world": world,
        "complete_workers": world,
        "rows_completed_or_reused": rows,
        "latest_worker_updated_at": updated_at,
    }


def snapshot(config_path):
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text())
    model = cfg["model"]
    # Bind the encoding ID only to numerical semantics. Writer retries,
    # progress/status and storage-reader changes must not invalidate completed
    # embeddings. Bump algorithm.version for any semantic encoding change.
    paths = [
        DIFF / "diffsynth/models/minimax_h3_video_vae.py",
        DIFF / "diffsynth/models/minimax_h3_text_encoder.py",
        DIFF / "diffsynth/pipelines/minimax_h3_audio_video.py",
    ]
    weightroot = Path(model["model_base"]) / "MiniMax-H3/FL2VA"
    weights = sorted((weightroot / "text_encoder").glob("*.safetensors")) + [
        weightroot / "video_vae/source/model.safetensors"
    ]
    processors = sorted(p for p in (weightroot / "processor").rglob("*") if p.is_file())
    condition_model = {key: model[key] for key in ("model_id", "model_base", "height", "width")}
    algorithm = {
        "version": "minimax_h3_window_first_joint_v2",
        "prompt_embedder": "official_fl2va",
        "keyframe_encoder": "official_fl2va",
        "canonical_noise_latent_t": 2,
        "output_dtype": "bfloat16",
        "resize": "PIL_LANCZOS_stretch",
        "noise_aug": 0.999,
        "seed": 42,
    }
    return cfg, {
        "model": condition_model,
        "algorithm": algorithm,
        "code": {str(p): file_sha(p) for p in paths},
        "weights": {str(p): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in weights},
        "processor": {str(p): file_sha(p) for p in processors},
    }


def plan(args):
    import sqlite3

    import numpy as np

    from mora_world.data.preparation.h3_temporal import metadata_window_latent_slice

    out = Path(args.plan).resolve()
    if (out / "plan.json").exists():
        raise ValueError(
            "Plan already exists: use worker/finalize to resume; use a new plan directory for changed inputs."
        )
    source = Path(args.metadata).resolve()
    cache = Path(args.cache_root).resolve()
    if not source.is_file() or not (1 <= args.pack_windows <= args.job_windows):
        raise ValueError("invalid planning arguments")
    cfg, snap = snapshot(args.config)
    num_frames = int(cfg["model"]["num_frames"])
    out.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    count = jobs = offset = 0
    counts = collections.Counter()
    first = None
    videos = {}
    batch = []
    startstat = source.stat()
    # The training JSONL is already shuffled within sources. Globally group offsets
    # in a disk-backed index; contiguous-only grouping degenerates to millions of jobs.
    dbpath = out / "planning_offsets.sqlite"
    if dbpath.exists():
        raise ValueError("Incomplete planning directory: choose a new directory, do not overwrite it")
    db = sqlite3.connect(dbpath)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-131072")
    db.execute("CREATE TABLE rows(v BLOB,s INTEGER,b INTEGER,e INTEGER,i INTEGER)")
    with source.open("rb") as f:
        for line in f:
            if not line.strip():
                raise ValueError("Blank metadata lines are not permitted")
            r = json.loads(line)
            metadata_window_latent_slice(r, num_frames)
            vkey = hashlib.sha256(r["video"].encode()).digest()
            if vkey in videos and videos[vkey] != r["video"]:
                raise ValueError("Video grouping hash collision")
            videos[vkey] = r["video"]
            batch.append((vkey, int(r["start_id"]), offset, offset + len(line), count))
            if len(batch) >= 10000:
                db.executemany("INSERT INTO rows VALUES(?,?,?,?,?)", batch)
                db.commit()
                batch.clear()
            if first is None:
                first = r
            count += 1
            counts[r["source"]] += 1
            h.update(line)
            offset += len(line)
            if count % 500000 == 0:
                print("plan_rows", count, flush=True)
    if batch:
        db.executemany("INSERT INTO rows VALUES(?,?,?,?,?)", batch)
        db.commit()
    if not count:
        raise ValueError("Empty metadata")
    print("sorting_video_offsets", count, len(videos), flush=True)
    db.execute("CREATE INDEX sorted_rows ON rows(v,s,i)")
    db.commit()
    mapping = np.memmap(out / "row_job_part.i64", mode="w+", dtype="<i8", shape=(count, 2))
    spoolpath = out / "grouped_input.jsonl"
    spoolhash = hashlib.sha256()
    pending = 0
    video = None
    job_begin = 0
    first_index = 0
    with (
        source.open("rb") as original,
        spoolpath.open("wb") as spool,
        (out / "jobs.jsonl").open("wb") as tasks,
        (out / "jobs.offsets.i64").open("wb") as offsets,
    ):

        def emit():
            nonlocal jobs, pending
            if not pending:
                return
            task = {
                "id": jobs,
                "begin": job_begin,
                "end": spool.tell(),
                "first_index": first_index,
                "rows": pending,
                "video": video,
            }
            offsets.write(struct.pack("<q", tasks.tell()))
            tasks.write(json.dumps(task, separators=(",", ":")).encode() + b"\n")
            jobs += 1
            pending = 0

        for vkey, start, b, e, i in db.execute("SELECT v,s,b,e,i FROM rows ORDER BY v,s,i"):
            path = videos[vkey]
            if pending and (path != video or pending >= args.job_windows):
                emit()
            if not pending:
                video = path
                job_begin = spool.tell()
                first_index = i
            mapping[i] = [jobs, pending // args.pack_windows]
            original.seek(b)
            raw = original.read(e - b)
            spool.write(raw)
            spoolhash.update(raw)
            pending += 1
            if (jobs + 1) % 10000 == 0 and pending == 1:
                print("grouped_jobs", jobs, flush=True)
        emit()
        offsets.write(struct.pack("<q", tasks.tell()))
    mapping.flush()
    del mapping
    db.close()
    dbpath.unlink()
    endstat = source.stat()
    if (startstat.st_size, startstat.st_mtime_ns) != (endstat.st_size, endstat.st_mtime_ns):
        raise ValueError("Input changed during planning")
    spec = {
        "schema": SCHEMA,
        "planning_version": 4,
        "input_sha256": h.hexdigest(),
        "encoding_id": digest(snap),
        "job_windows": args.job_windows,
        "pack_windows": args.pack_windows,
    }
    plan_id = digest(spec)
    result = {
        **spec,
        "plan_id": plan_id,
        "input": str(source),
        "input_size": endstat.st_size,
        "input_mtime_ns": endstat.st_mtime_ns,
        "rows": count,
        "jobs": jobs,
        "source_counts": dict(counts),
        "config": cfg,
        "encoding_snapshot": snap,
        "config_source": str(Path(args.config).resolve()),
        "cache_root": str(cache / digest(snap)[:20]),
        "jobs_sha256": file_sha(out / "jobs.jsonl"),
        "offsets_sha256": file_sha(out / "jobs.offsets.i64"),
    }
    result.update(
        grouped_input=str(spoolpath),
        grouped_sha256=spoolhash.hexdigest(),
        grouped_size=spoolpath.stat().st_size,
        grouped_mtime_ns=spoolpath.stat().st_mtime_ns,
        row_map_sha256=file_sha(out / "row_job_part.i64"),
        unique_videos=len(videos),
    )
    atomic_json(out / "plan.json", result)
    atomic_json(out / "first_record.json", first)
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("config", "encoding_snapshot")}, indent=2),
        flush=True,
    )


def load_plan(path):
    folder = Path(path).resolve()
    p = read_json(folder / "plan.json")
    s = Path(p["input"]).stat()
    if (s.st_size, s.st_mtime_ns) != (p["input_size"], p["input_mtime_ns"]):
        raise ValueError("Input metadata changed; new plan required")
    if (
        file_sha(folder / "jobs.jsonl") != p["jobs_sha256"]
        or file_sha(folder / "jobs.offsets.i64") != p["offsets_sha256"]
    ):
        raise ValueError("Job manifest changed")
    if "grouped_input" in p:
        g = Path(p["grouped_input"]).stat()
        if (g.st_size, g.st_mtime_ns) != (p["grouped_size"], p["grouped_mtime_ns"]):
            raise ValueError("Grouped spool changed")
    return folder, p


def job_at(folder, index):
    with (folder / "jobs.offsets.i64").open("rb") as f:
        f.seek(index * 8)
        begin, end = struct.unpack("<qq", f.read(16))
    with (folder / "jobs.jsonl").open("rb") as f:
        f.seek(begin)
        return json.loads(f.read(end - begin))


def job_rows(p, job):
    with Path(p.get("grouped_input", p["input"])).open("rb") as f:
        f.seek(job["begin"])
        rows = [json.loads(x) for x in f.read(job["end"] - job["begin"]).splitlines()]
    if len(rows) != job["rows"] or any(r["video"] != job["video"] for r in rows):
        raise ValueError("Job row identity mismatch")
    return rows


def parts(p, job, rows):
    for i in range(0, len(rows), p["pack_windows"]):
        group = rows[i : i + p["pack_windows"]]
        keys = sorted(digest(window_contract(r, p["config"]["model"], p["encoding_id"])) for r in group)
        pack_id = digest(keys)
        path = Path(p["cache_root"]) / pack_id[:2] / pack_id[2:4] / f"{pack_id}.safetensors"
        yield path, group


def valid_pack(path, rows, p, verify_sha=False):
    ready = path.with_suffix(".ready.json")
    if not path.exists() or not ready.exists():
        return False
    try:
        m = read_json(ready)
        if m["encoding_id"] != p["encoding_id"] or m["size"] != path.stat().st_size or m["rows"] != len(rows):
            return False
        contracts = {
            digest(c): c for r in rows for c in [window_contract(r, p["config"]["model"], p["encoding_id"])]
        }
        if m["contracts_sha256"] != digest(contracts) or m.get("entries") != len(contracts):
            return False
        expected = m["sha256"] if verify_sha else None
        with io_slot():
            scan_pack(path, contracts, dict(p, schema=SCHEMA), finite=verify_sha, expected_sha=expected)
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def retry_io(fn, label):
    attempts = max(1, int(os.environ.get("H3_WINDOW_IO_ATTEMPTS", "8")))
    for number in range(attempts):
        try:
            return fn()
        except OSError as exc:
            if number + 1 == attempts:
                raise
            delay = min(30.0, 2.0 * (2**number)) * random.uniform(0.8, 1.2)
            print("io_retry", label, number + 1, repr(exc), round(delay, 1), flush=True)
            time.sleep(delay)


def commit_pack(path, rows, p, tensors, contracts, modes, rank):
    from safetensors.torch import save_file

    scratch = Path(os.environ.get("H3_WINDOW_LOCAL_TMP", "/tmp/h3-standard-window-stage")).resolve()
    if os.environ.get("MORA_REMOTE_ROOT") and scratch.resolve().is_relative_to(
        os.environ["MORA_REMOTE_ROOT"]
    ):
        raise ValueError("H3_WINDOW_LOCAL_TMP must be node-local storage")
    scratch.mkdir(parents=True, exist_ok=True)
    needed = sum(x.numel() * x.element_size() for x in tensors.values()) + (128 << 20)
    if shutil.disk_usage(scratch).free < needed:
        raise OSError(28, "not enough node-local staging space", str(scratch))
    stage = Path(tempfile.mkdtemp(prefix=f"rank{rank}-", dir=scratch))
    local = stage / "payload.safetensors"
    local_ready = stage / "ready.json"
    ready = path.with_suffix(".ready.json")
    try:
        save_file(
            tensors,
            str(local),
            metadata={
                "schema": SCHEMA,
                "encoding_id": p["encoding_id"],
                "contracts": json.dumps(contracts, ensure_ascii=False, sort_keys=True),
                "modes": json.dumps(modes, sort_keys=True),
            },
        )
        with local.open("rb") as f:
            os.fsync(f.fileno())
        local_sha = scan_pack(local, contracts, dict(p, schema=SCHEMA), finite=True)
        marker = {
            "schema": SCHEMA,
            "encoding_id": p["encoding_id"],
            "rows": len(rows),
            "entries": len(contracts),
            "size": local.stat().st_size,
            "sha256": local_sha,
            "contracts_sha256": digest(contracts),
            "writer_rank": rank,
        }
        with local_ready.open("w") as f:
            json.dump(marker, f, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        retry_io(lambda: path.parent.mkdir(parents=True, exist_ok=True), "mkdir")
        retry_io(lambda: ready.unlink(missing_ok=True), "unpublish")

        def upload_payload():
            with io_slot(), local.open("rb") as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
                dst.flush()
            if path.stat().st_size != marker["size"]:
                raise OSError(5, "uploaded payload size mismatch")
            with io_slot():
                scan_pack(path, contracts, dict(p, schema=SCHEMA), expected_sha=local_sha)

        retry_io(upload_payload, "upload_payload")

        def publish_ready():
            with io_slot(), local_ready.open("rb") as src, ready.open("wb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
            if ready.read_bytes() != local_ready.read_bytes():
                raise OSError(5, "ready marker read-back mismatch")

        retry_io(publish_ready, "publish_ready")
    finally:
        shutil.rmtree(stage)


def decode_first_frames(path, indices, model):
    """One indexed batch or one sequential fallback per job, never one full decode per window."""
    import decord
    from PIL import Image

    indices = sorted(set(indices))
    if not indices:
        return {}
    size = (int(model["width"]), int(model["height"]))
    try:
        reader = decord.VideoReader(path, num_threads=2)
        result = {}
        batch = max(1, int(os.environ.get("H3_WINDOW_DECODE_BATCH", "8")))
        for begin in range(0, len(indices), batch):
            wanted = indices[begin : begin + batch]
            raw = reader.get_batch(wanted).asnumpy()
            for i, x in zip(wanted, raw):
                result[i] = Image.fromarray(x).convert("RGB").resize(size, Image.Resampling.LANCZOS)
            del raw
        return result
    except Exception as exc:
        import av

        print("decode_fallback", path, type(exc).__name__, flush=True)
        wanted = set(indices)
        result = {}
        with av.open(path) as c:
            c.streams.video[0].codec_context.thread_count = 2
            for i, frame in enumerate(c.decode(video=0)):
                if i > indices[-1]:
                    break
                if i in wanted:
                    result[i] = frame.to_image().convert("RGB").resize(size, Image.Resampling.LANCZOS)
        if set(result) != wanted:
            raise ValueError("Cannot decode all required first frames")
        return result


def worker(args):
    import torch
    from diffsynth.pipelines.minimax_h3_audio_video import (
        MiniMaxH3Unit_KeyframeEncoder,
        MiniMaxH3Unit_PromptEmbedder,
    )

    from mora_world.models.bundles import resolve_model_bundle
    from mora_world.models.pipeline import load_h3_pipeline_components

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    folder, p = load_plan(args.plan)
    _, snap = snapshot(p["config_source"])
    if digest(snap) != p["encoding_id"]:
        raise ValueError("Encoder code/model/config snapshot changed; create a new plan")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    nodes = int(os.environ.get("H3_WINDOW_NNODES", "1"))
    node = int(os.environ.get("H3_WINDOW_NODE_RANK", "0"))
    rank = node * local_world + local
    world = nodes * local_world
    if not 0 <= node < nodes:
        raise ValueError("Invalid repair topology")
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
    pipe = None
    begin = time.monotonic()
    complete = new = reused = 0
    assigned = range(rank, p["jobs"], world)
    progress = folder / "progress" / f"rank_{rank:05d}_world_{world:05d}.json"

    def publish(status, last_job=None):
        value = {
            "rank": rank,
            "world": world,
            "rows_completed_or_reused": complete,
            "new_conditions": new,
            "reused_first_conditions": reused,
            "elapsed_seconds": time.monotonic() - begin,
            "status": status,
            "updated_at": time.time(),
        }
        if last_job is not None:
            value["last_job"] = last_job
        atomic_json(progress, value)

    publish("running")
    jobs_seen = 0
    for index in assigned:
        jobs_seen += 1
        job = job_at(folder, index)
        rows = job_rows(p, job)
        # A ready marker is only published after a full upload read-back SHA.
        # Resume therefore validates marker, size, header and contracts without
        # rereading every completed tensor body from OSS.
        pending = [
            (path, rr) for path, rr in parts(p, job, rows) if not valid_pack(path, rr, p, verify_sha=False)
        ]
        if not pending:
            complete += len(rows)
            if jobs_seen % 10 == 0:
                publish("running", index)
            continue
        wanted = [int(r["start_id"]) for _, rr in pending for r in rr]
        # Only resized PIL frames survive across packs. The decoder itself
        # holds at most H3_WINDOW_DECODE_BATCH original-resolution frames.
        images = decode_first_frames(job["video"], wanted, p["config"]["model"])
        for path, rr in pending:
            tensors = {}
            contracts = {}
            modes = {}
            model = p["config"]["model"]
            for r in rr:
                c = window_contract(r, model, p["encoding_id"])
                key = digest(c)
                if key in contracts:
                    continue
                if pipe is None:
                    pipe = load_h3_pipeline_components(
                        resolve_model_bundle(model["model_id"]),
                        model_base=model["model_base"],
                        components=("text_encoder", "video_vae"),
                        device=device,
                        with_processor=True,
                    )
                    pipe.imgvid_cond_noise_aug = 0.999
                    print("models_ready", rank, torch.cuda.memory_allocated() / 1024**3, flush=True)
                image = images[int(r["start_id"])]
                with torch.inference_mode():
                    # Canonical length-independent shape. Only the first noise
                    # slice is consumed by the official keyframe encoder.
                    z = torch.empty(
                        (1, 24, 2, int(model["height"]) // 16, int(model["width"]) // 16),
                        device=device,
                        dtype=pipe.torch_dtype,
                    )
                    anchor = MiniMaxH3Unit_KeyframeEncoder().process(
                        pipe,
                        keyframes=[image],
                        keyframe_indices=[0],
                        video_latents=z,
                        rand_device="cpu",
                        seed=42,
                        height=model["height"],
                        width=model["width"],
                    )["keyframe_cond_anchor"]
                    text = MiniMaxH3Unit_PromptEmbedder().process(
                        pipe,
                        prompt=str(r.get("prompt", "")),
                        keyframes=[image],
                        ref_blocks=None,
                        height=model["height"],
                        width=model["width"],
                        text_embedding=None,
                    )
                    d = {
                        "keyframe_cond_anchor": anchor.cpu().to(torch.bfloat16),
                        "prompt_embeds": text["prompt_embeds"].cpu().to(torch.bfloat16),
                        "text_token_tags": text["text_token_tags"].cpu().long(),
                    }
                    del anchor, text, z
                new += 1
                modes[key] = "window_first_reencoded"
                for name, value in d.items():
                    if not torch.isfinite(value).all():
                        raise ValueError("Nonfinite condition output")
                    tensors[key + "." + name] = value.contiguous()
                contracts[key] = c
            commit_pack(path, rr, p, tensors, contracts, modes, rank)
            if not valid_pack(path, rr, p, verify_sha=False):
                raise ValueError("Written pack failed read-back validation")
            del tensors, contracts, d
        complete += len(rows)
        del images
        gc.collect()
        publish("running", index)
        print(
            "job_complete", rank, index, complete, new, reused, round(time.monotonic() - begin, 2), flush=True
        )
    publish("complete")


def finalize(args, *, write_training_config=True):
    import numpy as np

    from mora_world.data.preparation.h3_metadata_compact import compact

    folder, p = load_plan(args.plan)
    out = Path(args.output).resolve()
    if out == Path(p["input"]):
        raise ValueError("Never overwrite original metadata")
    if out.exists():
        raise ValueError("Output already exists; use preflight or a new output filename")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp")
    total = 0
    counts = collections.Counter()
    worker_proof = None
    try:
        # First validate every output pack. Then restore the original row order.
        # Nothing is published if any job is absent/corrupt.
        if args.skip_pack_validation:
            worker_proof = completed_worker_validation(folder, p)
            print("TRUSTED_COMPLETE_WORKERS", json.dumps(worker_proof, sort_keys=True), flush=True)
        else:
            for index in range(p["jobs"]):
                job = job_at(folder, index)
                rows = job_rows(p, job)
                for path, rr in parts(p, job, rows):
                    if not valid_pack(path, rr, p, verify_sha=args.verify_sha):
                        raise ValueError(f"Missing/invalid pack {path}; resume worker, do not skip it")
                if index % 10000 == 0:
                    print("validated_jobs", index, flush=True)
        if file_sha(folder / "row_job_part.i64") != p["row_map_sha256"]:
            raise ValueError("Original-order mapping changed")
        mapping = np.memmap(folder / "row_job_part.i64", mode="r", dtype="<i8", shape=(p["rows"], 2))
        pack_paths = {}
        update_progress("build_pack_map", 0, p["jobs"], detail="pack 校验已由完整 worker 证明复用")
        for j in range(p["jobs"]):
            job = job_at(folder, j)
            rows = job_rows(p, job)
            for part, (path, _) in enumerate(parts(p, job, rows)):
                pack_paths[(j, part)] = str(path)
            if (j + 1) % 1000 == 0 or j + 1 == p["jobs"]:
                update_progress("build_pack_map", j + 1, p["jobs"])
        update_progress("write_full_metadata", 0, p["rows"])
        with Path(p["input"]).open() as original, tmp.open("w") as f:
            for index, line in enumerate(original):
                r = json.loads(line)
                j, part = map(int, mapping[index])
                c = window_contract(r, p["config"]["model"], p["encoding_id"])
                path = pack_paths[(j, part)]
                r.update(
                    window_condition_cache=str(path),
                    window_condition_key=digest(c),
                    window_condition_encoding_id=p["encoding_id"],
                )
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                total += 1
                counts[r["source"]] += 1
                if total % 50000 == 0 or total == p["rows"]:
                    update_progress("write_full_metadata", total, p["rows"])
            f.flush()
            os.fsync(f.fileno())
        if total != p["rows"] or dict(counts) != p["source_counts"]:
            raise ValueError("Final row/source counts changed")
        os.replace(tmp, out)
        update_progress("compact_full_metadata", 0, p["rows"])
        c = compact(
            out,
            Path(str(out) + ".compact"),
            sources="all",
            num_frames=int(p["config"]["model"]["num_frames"]),
            progress_callback=lambda done: update_progress("compact_full_metadata", done, p["rows"]),
        )
        st = out.stat()
        update_progress("publish_full_ready", 0, 1)
        ready = {
            "schema": SCHEMA,
            "status": "ready",
            "metadata": str(out),
            "metadata_sha256": c["input_sha256"],
            "metadata_size": st.st_size,
            "metadata_mtime_ns": st.st_mtime_ns,
            "rows": total,
            "source_counts": dict(counts),
            "encoding_id": p["encoding_id"],
            "plan_id": p["plan_id"],
            "selector": c["stage2_selector"],
            "selector_sha256": file_sha(c["stage2_selector"]),
            "offsets": c["metadata_offsets"],
            "offsets_sha256": file_sha(c["metadata_offsets"]),
            "first_record": c["first_record"],
            "first_sha256": file_sha(c["first_record"]),
            "pack_validation": (
                "trusted exact complete-worker proof; duplicate finalize scan skipped"
                if args.skip_pack_validation
                else (
                    "sha256+headers"
                    if args.verify_sha
                    else "worker write/read-back + ready marker/header validation"
                )
            ),
        }
        if worker_proof is not None:
            ready["worker_validation_proof"] = worker_proof
        atomic_json(out.with_suffix(".window_conditions_ready.json"), ready)
        if write_training_config:
            cfg = p["config"]
            cfg.setdefault("stage2", {})["require_window_conditions_v2"] = True
            cfg["stage2"]["metadata"] = str(out)
            import yaml

            (out.parent / "train_window_conditions.yaml").write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            )
        update_progress("publish_full_ready", 1, 1)
        print("READY", out, total, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def preflight(args):
    from mora_world.data.window_condition_io import load_window_condition

    out = Path(args.metadata).resolve()
    r = read_json(out.with_suffix(".window_conditions_ready.json"))
    st = out.stat()
    if (
        r["status"] != "ready"
        or r["metadata"] != str(out)
        or (r["metadata_size"], r["metadata_mtime_ns"]) != (st.st_size, st.st_mtime_ns)
    ):
        raise ValueError("Metadata is missing readiness or changed after finalize")
    if args.verify_sha and file_sha(out) != r["metadata_sha256"]:
        raise ValueError("Metadata SHA mismatch")
    for k in ("selector", "offsets", "first_record"):
        p = Path(r[k])
        expected = r[
            {"selector": "selector_sha256", "offsets": "offsets_sha256", "first_record": "first_sha256"}[k]
        ]
        if file_sha(p) != expected:
            raise ValueError("Changed metadata sidecar " + k)
    row = json.loads(Path(r["first_record"]).read_text())
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    if not cfg.get("stage2", {}).get("require_window_conditions_v2"):
        raise ValueError("Training config must require v2 window conditions")
    load_window_condition(row, cfg["model"])
    sources_arg = str(args.sources or "all").strip()
    available = {str(k): int(v) for k, v in r.get("source_counts", {}).items()}
    if not available:
        raise ValueError("Readiness marker has no source counts")
    if sources_arg.lower() == "all":
        canonical = "all"
        selected_rows = int(r["rows"])
    else:
        requested = sorted(set(x.strip() for x in sources_arg.split(",") if x.strip()))
        unknown = set(requested) - set(available)
        if unknown:
            raise ValueError(f"Unknown sources: {sorted(unknown)}")
        canonical = ",".join(requested)
        selected_rows = sum(available[x] for x in requested)
    source_tag = hashlib.sha256(("all" if canonical == "all" else canonical).encode()).hexdigest()[:16]
    selector = out.with_name(
        f"{out.name}.{r['metadata_sha256'][:16]}.frames-{int(cfg['model']['num_frames'])}.sources-{source_tag}.i64"
    )
    if not selector.is_file() or selector.stat().st_size != selected_rows * 8:
        raise ValueError(f"Missing/invalid prebuilt selector for sources={canonical}: {selector}")
    result = {
        **r,
        "canonical_sources": canonical,
        "selected_rows": selected_rows,
        "selected_selector": str(selector),
        "config": str(Path(args.config).resolve()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase", choices=["plan", "worker", "finalize", "preflight"])
    a.add_argument("--plan", required=False)
    a.add_argument("--metadata")
    a.add_argument("--cache-root")
    a.add_argument("--config", default=str(ROOT / "configs/bi.json"))
    a.add_argument("--sources", default="all")
    a.add_argument("--job-windows", type=int, default=256)
    a.add_argument("--pack-windows", type=int, default=32)
    a.add_argument("--output")
    a.add_argument("--verify-sha", action="store_true")
    a.add_argument(
        "--skip-pack-validation",
        action="store_true",
        help="Trust an exact complete-worker proof and skip the duplicate finalize pack scan",
    )
    args = a.parse_args()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()

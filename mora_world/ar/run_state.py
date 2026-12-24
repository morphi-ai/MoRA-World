"""AR restart: ignore partial saves, resume complete same-mesh state."""

import fcntl
import hashlib
import json
import re
import tempfile
from pathlib import Path


def config_signature(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def plan_attempt(run, config, world):
    from mora_world.ar.checkpoint import schema_for_config

    run = Path(run).resolve()
    attempts = run / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    schema = schema_for_config(config)
    signature = config_signature(config)
    parent = config["memory"]["parent_manifest_sha256"]
    candidates = []
    for attempt in sorted(attempts.glob("attempt-*")):
        if attempt.is_symlink() or not attempt.is_dir():
            continue
        for done_path in (attempt / "deepspeed").glob("step*/COMPLETE.json"):
            state = done_path.parent
            if not re.fullmatch(r"step\d{6,}", state.name) or state.is_symlink():
                continue
            done = json.loads(done_path.read_text())
            step = int(state.name[4:])
            expected = dict(
                step=step, world_size=world, schema=schema, config_sha256=signature, parent_sha256=parent
            )
            if any(done.get(k) != v for k, v in expected.items()):
                raise ValueError("Existing completed state belongs to a different recipe: " + str(state))
            required = [*state.glob("*model_states.pt"), *state.glob("*optim_states.pt")]
            if (
                len(list(state.glob("*model_states.pt"))) != world
                or len(list(state.glob("*optim_states.pt"))) != world
            ):
                raise ValueError("Completed checkpoint has missing ZeRO shards: " + str(state))
            required += [state / f"{kind}_rank{rank}.pt" for kind in ("rng", "ema") for rank in range(world)]
            from mora_world.ar.error_replay import verify_saved

            required += verify_saved(state, config, world, full=True)
            for prefix in ("checkpoints", "ema/checkpoints"):
                file = attempt / prefix / state.name / "manifest.json"
                m = json.loads(file.read_text())
                if m.get("schema") != schema or m.get("step") != step or m["parent"]["sha256"] != parent:
                    raise ValueError("Completed live/EMA bundle mismatch: " + str(file))
                required += [file, file.parent / m["file"]]
            if any(not p.is_file() or p.stat().st_size == 0 for p in required):
                raise ValueError("Completed checkpoint has missing/empty files: " + str(state))
            candidates.append((step, attempt))
    completed, previous = max(candidates, key=lambda item: item[0], default=(0, None))
    if previous is None:
        completed = 0
    elif completed <= 0:
        raise ValueError("Unexpected step in LIVE run")
    limit = config["sampling"]["total_steps"]
    if completed >= limit:
        return dict(mode="complete", completed=completed)
    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=attempts))
    output.chmod(0o755)
    return dict(
        mode="resume" if previous else "bi_parent",
        completed=completed,
        output=str(output),
        resume=str(previous / "deepspeed") if previous else None,
        resume_tag=f"step{completed:06d}" if previous else None,
        config_sha256=signature,
        parent_sha256=parent,
        world_size=world,
    )


def coordinate_run(run, config, rank, world, device):
    import torch.distributed as dist

    from mora_world.checkpoints.bundle import atomic_json

    status = [None]
    lease = None
    if rank == 0:
        try:
            run = Path(run).resolve()
            run.mkdir(parents=True, exist_ok=True)
            lease = (run / ".training.lock").open("ab")
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            status[0] = plan_attempt(run, config, world)
            atomic_json(run / "active_attempt.json", status[0])
            print("AR_MEMORY_ATTEMPT " + json.dumps(status[0]), flush=True)
        except Exception as error:
            if lease is not None:
                lease.close()
                lease = None
            status[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(status, src=0, device=device)
    if "error" in status[0]:
        raise RuntimeError(status[0]["error"])
    return status[0], lease

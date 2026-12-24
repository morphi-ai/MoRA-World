"""Choose one restart checkpoint and one new metrics directory for all ranks."""

import fcntl
import json
import tempfile
from pathlib import Path

from mora_world.checkpoints.local import atomic_bytes, resume_path


def plan_attempt(run, archive, warm_start, world_size, total_steps):
    attempts = run / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    previous = [run, *sorted(p for p in attempts.glob("attempt-*") if p.is_dir() and not p.is_symlink())]
    if archive is not None:
        previous.append(archive)

    candidates = {}
    for output in previous:
        checkpoint = resume_path(output, warm_start, world_size)
        if checkpoint is None:
            continue
        checkpoint = checkpoint.resolve()
        if checkpoint.is_dir() and checkpoint not in candidates:
            candidates[checkpoint] = int((checkpoint / "latest").read_text().strip()[4:])

    checkpoint = max(candidates, key=candidates.get, default=warm_start)
    completed = candidates.get(checkpoint, 0)
    if completed >= total_steps:
        return dict(mode="complete", checkpoint=str(checkpoint), completed=completed)

    output = Path(tempfile.mkdtemp(prefix="attempt-", dir=attempts))
    # Experiment workers may run as a different account from the coordinator host.
    output.chmod(0o755)
    decision = dict(
        mode="deepspeed" if completed else "weights",
        checkpoint=str(checkpoint) if checkpoint else None,
        completed=completed,
        output=str(output),
        world_size=world_size,
    )
    atomic_bytes(run / "active_attempt.json", (json.dumps(decision, indent=2) + "\n").encode())
    return decision


def coordinate_attempt(run, archive, warm_start, rank, world_size, total_steps, device):
    import torch.distributed as dist

    result = [None]
    lease = None
    if rank == 0:
        try:
            run = Path(run).resolve()
            run.mkdir(parents=True, exist_ok=True)
            lease = (run / ".training.lock").open("ab")
            try:
                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another training process owns {run}") from error
            archive = Path(archive).resolve() if archive else None
            result[0] = plan_attempt(
                run, archive, Path(warm_start).resolve() if warm_start else None, world_size, total_steps
            )
            print("TRAINING_ATTEMPT " + json.dumps(result[0], sort_keys=True), flush=True)
        except Exception as error:
            if lease is not None:
                lease.close()
                lease = None
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(result, src=0, device=device)
    decision = result[0]
    if "error" in decision:
        raise RuntimeError(decision["error"])
    return decision, lease

"""Validate local distributed checkpoints and write atomic restart metadata."""

import os
import re
import tempfile
from pathlib import Path

_TAG = re.compile(r"step\d{6,}")


def atomic_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        if path.read_bytes() != payload:
            raise OSError(f"Checkpoint metadata failed read-back: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def validate_state(root, tag, world):
    if not _TAG.fullmatch(tag):
        raise ValueError(f"Invalid checkpoint tag {tag!r}")
    state = root / tag
    models = list(state.glob("*model_states.pt"))
    optimizers = list(state.glob("*optim_states.pt"))
    rng = [state / f"rng_rank{i}.pt" for i in range(world)]
    if (
        len(models) != world
        or len(optimizers) != world
        or any(not path.is_file() or not path.stat().st_size for path in (*models, *optimizers, *rng))
    ):
        raise ValueError(f"Incomplete {world}-rank DeepSpeed checkpoint: {state}")


def local_checkpoints(run):
    root = run / "checkpoint_pfs"
    return (
        sorted(
            (
                p
                for p in root.iterdir()
                if _TAG.fullmatch(p.name)
                and p.is_dir()
                and not p.is_symlink()
                and (p / "PFS_READY.json").is_file()
            ),
            key=lambda p: int(p.name[4:]),
        )
        if root.is_dir()
        else []
    )


def resume_path(run, fallback, world):
    local = local_checkpoints(run)
    if local:
        root = local[-1] / "deepspeed"
        if (root / "latest").read_text().strip() != local[-1].name:
            raise ValueError(f"PFS latest tag differs from {local[-1]}")
        validate_state(root, local[-1].name, world)
        return root
    for root in (run / "deepspeed", fallback):
        if root is None:
            return None
        if root == fallback and root.is_file():
            return root
        latest = root / "latest"
        if latest.is_file():
            validate_state(root, latest.read_text().strip(), world)
            return root
    raise FileNotFoundError("No complete checkpoint to resume")

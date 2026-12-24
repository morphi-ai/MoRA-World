"""Small atomic progress records shared by Stage3 post-processing steps."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path


def _path() -> Path | None:
    value = os.environ.get("H3_POSTPROCESS_PROGRESS", "").strip()
    return Path(value).expanduser().resolve() if value else None


def update_progress(
    stage: str,
    completed: int | None = None,
    total: int | None = None,
    *,
    detail: str | None = None,
    status: str = "running",
) -> None:
    path = _path()
    if path is None:
        return
    now = time.time()
    previous: dict = {}
    try:
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        previous = {}
    started = float(previous.get("stage_started_at", now)) if previous.get("stage") == stage else now
    value = {
        "status": status,
        "stage": stage,
        "stage_started_at": started,
        "updated_at": now,
    }
    if completed is not None:
        completed = int(completed)
        value["completed"] = completed
    if total is not None:
        total = int(total)
        value["total"] = total
    if completed is not None and total is not None and total > 0:
        elapsed = max(0.0, now - started)
        rate = completed / elapsed if elapsed > 0 and completed > 0 else None
        value.update(
            percent=round(100.0 * min(completed, total) / total, 4),
            elapsed_seconds=elapsed,
            rate_per_second=rate,
            eta_seconds=(
                (total - completed) / rate
                if rate and completed < total
                else 0.0
                if completed >= total
                else None
            ),
        )
    if detail:
        value["detail"] = detail
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

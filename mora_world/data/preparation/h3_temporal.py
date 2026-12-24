"""Dependency-light temporal contracts for episode-addressed H3 caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

H3_ASSET_CACHE_SCHEMA = "mobactworld_h3_episode_cache_v2"
H3_METADATA_SCHEMA = "mobactworld_h3_episode_metadata_v2"
H3_TRAIN_METADATA_SCHEMA = "mobactworld_h3_train_metadata_v3"


def asset_key(record: dict[str, Any]) -> str:
    """Return the identity of one episode cache, not merely one video file."""
    names = (
        "source",
        "video",
        "action",
        "camera",
        "action_map",
        "start_orig_id",
        "end_orig_id",
    )
    return "|".join(str(record.get(name, "") or "") for name in names)


def asset_digest(record: dict[str, Any]) -> str:
    return hashlib.sha256(asset_key(record).encode("utf-8")).hexdigest()[:24]


def asset_key_sha256(record: dict[str, Any]) -> str:
    return hashlib.sha256(asset_key(record).encode("utf-8")).hexdigest()


def text_digest(record: dict[str, Any]) -> str:
    return hashlib.sha256(
        (asset_key(record) + "|" + str(record.get("prompt", "") or "")).encode("utf-8")
    ).hexdigest()[:24]


def h3_cache_frame_count(original_frames: int) -> int:
    """Largest complete causal H3 VAE prefix: ``17*n + 5``."""
    original_frames = int(original_frames)
    return 0 if original_frames < 5 else ((original_frames - 5) // 17) * 17 + 5


def h3_latent_frame_count(real_frames: int) -> int:
    """Number of H3 video latents for a complete ``17*n+5`` frame prefix."""
    real_frames = int(real_frames)
    if real_frames < 5 or real_frames % 17 != 5:
        raise ValueError(f"frames_must_be_17n_plus_5:{real_frames}")
    return ((real_frames - 5) // 17) * 5 + 2


def h3_group_spans(total_frames: int, *, offset: int = 0) -> list[tuple[int, int]]:
    """Source-frame half-open spans represented by full H3 temporal latents.

    ``offset=0`` returns episode-cache-local coordinates.  A non-zero offset
    returns source-video coordinates; cache payloads use that form so the
    existing Stage-2 reader can address an episode cache with absolute
    ``start_id/end_id`` values.
    """
    total_frames = int(total_frames)
    offset = int(offset)
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    usable = h3_cache_frame_count(total_frames)
    if usable <= 0:
        raise ValueError(f"total_frames must contain at least five frames, got {total_frames}")
    spans: list[tuple[int, int]] = []
    cursor = 0
    pattern = (1, 4, 4, 4, 4)
    while cursor < usable:
        for width in pattern:
            if cursor >= usable:
                break
            end = cursor + width
            if end > usable:
                raise RuntimeError("H3 cache prefix is not a complete temporal grouping")
            spans.append((offset + cursor, offset + end))
            cursor = end
    return spans


def h3_boundary_latent_index(frame: int) -> int | None:
    frame = int(frame)
    if frame < 0:
        return None
    cycle, phase = divmod(frame, 17)
    return cycle * 5 + {0: 0, 1: 1, 5: 2, 9: 3, 13: 4}.get(phase, -1) if phase in {0, 1, 5, 9, 13} else None


def h3_training_window_starts(cache_frames: int, num_frames: int) -> list[int]:
    """Split an episode cache into aligned windows with five-frame overlap.

    H3 encodes 17-frame temporal chunks and keeps five source-frame context at
    the end.  A ``17*n+5`` training window therefore advances by ``17*n``.
    The final aligned window is always included so the cache tail is covered.
    """
    cache_frames = int(cache_frames)
    num_frames = int(num_frames)
    h3_latent_frame_count(cache_frames)
    h3_latent_frame_count(num_frames)
    if cache_frames < num_frames:
        return []
    maximum = cache_frames - num_frames
    stride = num_frames - 5
    starts = list(range(0, maximum + 1, stride))
    if not starts or starts[-1] != maximum:
        starts.append(maximum)
    if any(start < 0 or start % 17 for start in starts):
        raise RuntimeError("generated_training_window_is_not_h3_chunk_aligned")
    return starts


def h3_window_latent_slice(
    *, cache_frame_spans: list[tuple[int, int]], start_id: int, num_frames: int
) -> tuple[int, int]:
    start, end = int(start_id), int(start_id) + int(num_frames)
    if start < 0 or end <= start:
        raise ValueError(f"invalid H3 window [{start},{end})")
    starts = {left: i for i, (left, _) in enumerate(cache_frame_spans)}
    ends = {right: i + 1 for i, (_, right) in enumerate(cache_frame_spans)}
    if start not in starts or end not in ends:
        raise ValueError(f"window [{start},{end}) does not align to H3 latent boundaries")
    return starts[start], ends[end]


def parse_terminal(value: Any) -> list[int] | None:
    if value in (None, "", "None"):
        return None
    raw = value
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, (list, tuple)):
        return None
    try:
        values = [int(item) for item in raw]
    except (TypeError, ValueError):
        return None
    if len(values) < 2 or values[0] != 0 or any(b <= a for a, b in zip(values, values[1:])):
        return None
    return values


def terminal_contains_window(terminal: list[int], start: int, end: int) -> bool:
    return any(left <= int(start) and int(end) <= right for left, right in zip(terminal, terminal[1:]))


def metadata_window_latent_slice(record: dict[str, Any], num_frames: int) -> tuple[int, int]:
    requested = int(num_frames)
    if requested < 5 or requested % 17 not in (0, 5):
        raise ValueError(f"num_frames_must_be_17n_or_17n_plus_5:{requested}")
    # Stage-2 output carries two coordinate systems.  ``start_id/end_id`` are
    # absolute source-video coordinates used by Action/Camera/Action Map,
    # while ``h3_cache_*`` are episode-cache-local coordinates used by video.
    if all(
        record.get(name) not in (None, "", "None")
        for name in (
            "h3_cache_start_id",
            "h3_cache_end_id",
            "h3_cache_latent_start",
            "h3_cache_latent_end",
        )
    ):
        source_start = int(record.get("start_id", 0) or 0)
        source_end = int(record.get("end_id", 0) or 0)
        cache_start = int(record["h3_cache_start_id"])
        cache_end = int(record["h3_cache_end_id"])
        latent_start = int(record["h3_cache_latent_start"])
        latent_end = int(record["h3_cache_latent_end"])
        cache_frames = int(
            record.get(
                "episode_h3_cache_real_frames",
                record.get("video_h3_cache_real_frames", record.get("h3_cache_real_frames", 0)),
            )
            or 0
        )
        expected_latents = h3_boundary_latent_index(requested)
        if source_end - source_start != requested:
            raise ValueError("training_source_window_length_mismatch")
        if cache_end - cache_start != requested:
            raise ValueError("training_cache_window_length_mismatch")
        if cache_start < 0 or cache_end > cache_frames:
            raise ValueError("training_cache_window_out_of_range")
        if cache_start % 17:
            raise ValueError("training_cache_start_not_17_aligned")
        expected_start = (cache_start // 17) * 5
        if latent_start != expected_start or latent_end - latent_start != expected_latents:
            raise ValueError("training_latent_window_mismatch")
        cache_latents = h3_boundary_latent_index(cache_frames)
        if cache_frames % 17 not in (0, 5) or cache_latents is None or latent_end > cache_latents:
            raise ValueError("training_latent_window_out_of_range")
        return latent_start, latent_end

    start = int(record.get("start_id", 0) or 0)
    end = start + requested
    source_end = record.get("end_id")
    if source_end not in (None, "", "None") and end > int(source_end):
        raise ValueError("training_window_exceeds_source_segment")
    cache_frames = record.get("video_h3_cache_real_frames", record.get("video_h3_cache_frames", 0))
    if cache_frames in (None, "", "None"):
        raise ValueError("missing_video_h3_cache_frame_count")
    cache_frames = int(cache_frames)
    if end > cache_frames:
        raise ValueError("window_exceeds_h3_cache_prefix")
    lo = h3_boundary_latent_index(start)
    hi = h3_boundary_latent_index(end)
    if lo is None or hi is None:
        raise ValueError("window_not_h3_latent_boundary")
    terminal = parse_terminal(record.get("terminal")) or parse_terminal(record.get("h3_terminal"))
    if terminal is not None and not terminal_contains_window(terminal, start, end):
        raise ValueError("window_crosses_terminal")
    return lo, hi


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            yield value

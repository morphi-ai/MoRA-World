"""Length-independent MiniMax-H3 window-first condition contract and reader."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path

from mora_world.data.window_condition_stream_io import (
    ShortRead,
    io_slot,
    retry_remote_io,
)

SCHEMA = "mobactworld_h3_window_start_conditions_v2"
NAMES = ("prompt_embeds", "text_token_tags", "keyframe_cond_anchor")


def digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def window_contract(row: dict, model: dict, encoding_id: str) -> dict:
    """Identity depends on the window first frame, never on target length."""
    start = int(row["start_id"])
    end = int(row["end_id"])
    if end <= start:
        raise ValueError("empty training window")
    return {
        "schema": SCHEMA,
        "source": str(row["source"]),
        "video": str(row["video"]),
        "asset_sha256": str(row["h3_asset_key_sha256"]),
        "first_frame": start,
        "prompt_sha256": hashlib.sha256(str(row.get("prompt", "")).encode("utf-8")).hexdigest(),
        "height": int(model["height"]),
        "width": int(model["width"]),
        "model_id": str(model["model_id"]),
        "resize": "PIL_LANCZOS_stretch",
        "noise_aug": 0.999,
        "seed": 42,
        "canonical_noise_latent_t": 2,
        "encoding_id": encoding_id,
    }


def _read_exact(handle, size: int) -> bytearray:
    out = bytearray()
    while len(out) < size:
        block = handle.read(min(8 << 20, size - len(out)))
        if not block:
            raise ShortRead("unexpected EOF in condition pack")
        out.extend(block)
    return out


def _header(handle) -> tuple[int, dict, dict]:
    prefix = _read_exact(handle, 8)
    size = struct.unpack("<Q", prefix)[0]
    if not 2 <= size <= 64 << 20:
        raise ValueError("invalid safetensors header length")
    raw = _read_exact(handle, size)
    value = json.loads(raw)
    metadata = value.pop("__metadata__", {})
    if not isinstance(value, dict) or not isinstance(metadata, dict):
        raise ValueError("invalid condition pack header")
    return 8 + size, metadata, value


def _tensor(handle, data_start: int, entry: dict):
    import torch

    dtype = {"BF16": torch.bfloat16, "I64": torch.int64}.get(entry.get("dtype"))
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if dtype is None or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError("unsupported condition tensor descriptor")
    begin, end = map(int, offsets)
    item_size = torch.empty((), dtype=dtype).element_size()
    if begin < 0 or end < begin or end - begin != math.prod(shape) * item_size:
        raise ValueError("condition tensor size mismatch")
    handle.seek(data_start + begin)
    raw = _read_exact(handle, end - begin)
    return torch.frombuffer(raw, dtype=dtype).reshape(shape).clone()


def load_window_condition(row: dict, model: dict) -> dict:
    """Ordinary read/seek only; never mmap an OSS/FUSE safetensors file."""
    import torch

    path = Path(row["window_condition_cache"])
    encoding_id = str(row["window_condition_encoding_id"])
    expected = window_contract(row, model, encoding_id)
    key = digest(expected)
    if row.get("window_condition_key") != key:
        raise ValueError("window-start condition key mismatch")
    ready = path.with_suffix(".ready.json")

    def read_marker():
        with io_slot():
            return json.loads(ready.read_text())

    try:
        marker = retry_remote_io(
            read_marker,
            path=ready,
            description="window-condition ready marker read",
        )
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError("window-start condition is not committed") from exc

    def read_pack():
        with io_slot(), path.open("rb") as handle:
            pack_size = os.fstat(handle.fileno()).st_size
            data_start, metadata, entries = _header(handle)
            values = {name: _tensor(handle, data_start, entries[key + "." + name]) for name in NAMES}
        return pack_size, metadata, values

    pack_size, metadata, values = retry_remote_io(
        read_pack,
        path=path,
        description="window-condition pack read",
    )
    if (
        marker.get("schema") != SCHEMA
        or marker.get("encoding_id") != encoding_id
        or marker.get("size") != pack_size
    ):
        raise ValueError("window-start condition ready marker mismatch")
    if metadata.get("schema") != SCHEMA or metadata.get("encoding_id") != encoding_id:
        raise ValueError("condition pack schema/encoding mismatch")
    contracts = json.loads(metadata.get("contracts", "{}"))
    if contracts.get(key) != expected:
        raise ValueError("condition contract mismatch")
    h, w = int(model["height"]), int(model["width"])
    if values["prompt_embeds"].ndim != 2 or values["prompt_embeds"].shape[1] != 5120:
        raise ValueError("bad prompt embedding shape")
    if tuple(values["text_token_tags"].shape) != (values["prompt_embeds"].shape[0],):
        raise ValueError("bad token tag shape")
    if tuple(values["keyframe_cond_anchor"].shape) != ((h // 32) * (w // 32), 96):
        raise ValueError("bad keyframe anchor shape")
    if not all(torch.isfinite(value).all().item() for value in values.values()):
        raise ValueError("non-finite window-start condition")
    values["imgvid_cond_noise_aug"] = expected["noise_aug"]
    return values

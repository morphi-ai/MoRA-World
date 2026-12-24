from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import yaml


def atomic_safetensors_save(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a safetensors file atomically on the destination filesystem."""
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        save_file(tensors, temp_path, metadata=metadata)
        os.replace(temp_path, path)
        drop_file_cache(path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    config["_config_path"] = str(path)
    return config


def atomic_json_dump(payload: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def drop_file_cache(path: str | Path) -> None:
    """Hint that cached pages from a completed file can be reclaimed."""
    advise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or dontneed is None:
        return
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return
    try:
        advise(fd, 0, 0, dontneed)
    except OSError:
        # Some distributed filesystems intentionally do not implement this
        # advisory call. Cache correctness must never depend on it.
        pass
    finally:
        os.close(fd)


def atomic_torch_save(payload: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
        drop_file_cache(path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def to_cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().contiguous()
    if isinstance(value, dict):
        return {key: to_cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [to_cpu_tree(item) for item in value]
    return value


def to_device_tree(value: Any, device: torch.device, float_dtype: torch.dtype) -> Any:
    if torch.is_tensor(value):
        if value.is_floating_point():
            return value.to(device=device, dtype=float_dtype)
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: to_device_tree(item, device, float_dtype) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_device_tree(item, device, float_dtype) for item in value)
    if isinstance(value, list):
        return [to_device_tree(item, device, float_dtype) for item in value]
    return value


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()

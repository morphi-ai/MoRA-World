"""Ordinary read/seek only: no mmap, safe_open, or torch.load on remote caches."""

import errno
import fcntl
import hashlib
import io
import json
import math
import os
import pickle
import random
import struct
import sys
import threading
import time
import zipfile
import zlib
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

CHUNK = 8 << 20
_state = threading.local()


class InvalidPack(ValueError):
    pass


class ShortRead(InvalidPack):
    """A file handle returned EOF before a complete range was read."""


_RETRYABLE_ERRNOS = frozenset(
    value
    for value in (
        errno.EIO,
        errno.EAGAIN,
        errno.EBUSY,
        errno.ETIMEDOUT,
        errno.ESTALE,
        errno.ECONNRESET,
        errno.ENOTCONN,
    )
    if value is not None
)


def retry_remote_io(operation, *, path, description):
    """Retry transient OSS/FUSE failures with bounded exponential backoff.

    The callable must reopen/restart the complete remote operation on every
    invocation.  Deterministic format/validation errors are deliberately not
    retried.
    """
    max_attempts = int(os.environ.get("H3_REMOTE_IO_MAX_ATTEMPTS", "12"))
    initial_delay = float(os.environ.get("H3_REMOTE_IO_INITIAL_BACKOFF_SECONDS", "0.5"))
    max_delay = float(os.environ.get("H3_REMOTE_IO_MAX_BACKOFF_SECONDS", "30"))
    if not 1 <= max_attempts <= 100:
        raise ValueError("H3_REMOTE_IO_MAX_ATTEMPTS must be 1..100")
    if initial_delay < 0 or max_delay < initial_delay:
        raise ValueError("invalid H3 remote I/O backoff configuration")

    path = Path(path)
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except (OSError, zipfile.BadZipFile, ShortRead) as exc:
            if isinstance(exc, OSError):
                error_number = exc.errno
                retryable = error_number in _RETRYABLE_ERRNOS
            else:
                error_number = errno.EIO
                retryable = os.environ.get("MORA_REMOTE_ROOT") and path.resolve().is_relative_to(
                    os.environ["MORA_REMOTE_ROOT"]
                )
            if not retryable or attempt == max_attempts:
                if retryable:
                    raise OSError(
                        error_number,
                        f"{description} failed after {attempt} attempts: {exc}",
                        os.fspath(path),
                    ) from exc
                raise
            base = min(max_delay, initial_delay * (2 ** (attempt - 1)))
            delay = base * random.uniform(0.75, 1.25)
            print(
                f"[h3-io-retry] rank={os.environ.get('RANK', '?')} "
                f"op={description} path={path} errno={error_number} "
                f"attempt={attempt}/{max_attempts} sleep={delay:.2f}s reason={type(exc).__name__}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


@contextmanager
def io_slot():
    """Bound OSS operations per node; flock is released even on process death."""
    if getattr(_state, "depth", 0):
        yield
        return
    limit = int(os.environ.get("H3_WINDOW_IO_SLOTS_PER_NODE", "2"))
    if not 1 <= limit <= 64:
        raise ValueError("H3_WINDOW_IO_SLOTS_PER_NODE must be 1..64")
    root = Path(os.environ.get("H3_WINDOW_IO_LOCK_DIR", "/tmp/h3-standard-window-io-locks"))
    if os.environ.get("MORA_REMOTE_ROOT") and root.resolve().is_relative_to(os.environ["MORA_REMOTE_ROOT"]):
        raise ValueError("I/O locks must live on node-local disk")
    root.mkdir(parents=True, exist_ok=True)
    files = [open(root / f"slot_{i}.lock", "a+b") for i in range(limit)]
    chosen = None
    try:
        while chosen is None:
            for f in files:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    chosen = f
                    break
                except BlockingIOError:
                    pass
            if chosen is None:
                time.sleep(0.1)
        _state.depth = 1
        yield
    finally:
        _state.depth = 0
        if chosen is not None:
            fcntl.flock(chosen.fileno(), fcntl.LOCK_UN)
        for f in files:
            f.close()


def read_exact(f, size):
    chunks = bytearray()
    while len(chunks) < size:
        block = f.read(min(CHUNK, size - len(chunks)))
        if not block:
            raise ShortRead("unexpected EOF while reading tensor/cache")
        chunks.extend(block)
    return chunks


def scan_pack(path, contracts, plan, finite=False, expected_sha=None):
    """Validate header, layout, SHA and finiteness with bounded ordinary reads.

    Header-only mode reads no tensor bodies. Full mode reads every byte exactly
    once; tensors are checked in <=8MiB pieces (not whole files in RAM).
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        prefix = read_exact(f, 8)
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= (64 << 20):
            raise InvalidPack("invalid safetensors header length")
        raw = read_exact(f, length)
        try:
            header = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise InvalidPack("invalid safetensors JSON") from exc
        if not isinstance(header, dict):
            raise InvalidPack("header must be an object")
        meta = header.pop("__metadata__", {})
        try:
            encoded_contracts = json.loads(meta.get("contracts", "{}"))
        except (ValueError, TypeError, AttributeError) as exc:
            raise InvalidPack("invalid contracts metadata") from exc
        if (
            meta.get("schema") != plan["schema"]
            or meta.get("encoding_id") != plan["encoding_id"]
            or encoded_contracts != contracts
        ):
            raise InvalidPack("schema/encoding/window contract mismatch")
        names = ("prompt_embeds", "text_token_tags", "keyframe_cond_anchor")
        if set(header) != {key + "." + name for key in contracts for name in names}:
            raise InvalidPack("tensor keys mismatch")
        model = plan["config"]["model"]
        expected_anchor = [(model["height"] // 32) * (model["width"] // 32), 96]
        entries = []
        try:
            for key in contracts:
                emb, tags, anchor = [header[key + "." + name] for name in names]
                shape = emb["shape"]
                if len(shape) != 2 or shape[0] <= 0 or shape[1] != 5120 or emb["dtype"] != "BF16":
                    raise InvalidPack("prompt shape/dtype")
                if tags["shape"] != [shape[0]] or tags["dtype"] != "I64":
                    raise InvalidPack("tags shape/dtype")
                if anchor["shape"] != expected_anchor or anchor["dtype"] != "BF16":
                    raise InvalidPack("anchor shape/dtype")
            for name, entry in header.items():
                shape = entry["shape"]
                offsets = entry["data_offsets"]
                dtype = entry["dtype"]
                if (
                    not all(type(x) is int and x >= 0 for x in shape)
                    or len(offsets) != 2
                    or not all(type(x) is int and x >= 0 for x in offsets)
                ):
                    raise InvalidPack("invalid tensor shape/offset")
                begin, end = offsets
                size = {"BF16": 2, "I64": 8}[dtype]
                if end - begin != math.prod(shape) * size:
                    raise InvalidPack("tensor byte length mismatch")
                entries.append((begin, end, dtype))
        except (KeyError, TypeError, IndexError) as exc:
            raise InvalidPack("malformed tensor descriptor") from exc
        cursor = 0
        for begin, end, dtype in sorted(entries):
            if begin != cursor:
                raise InvalidPack("overlap or hole in tensor payload")
            cursor = end
        if os.fstat(f.fileno()).st_size != 8 + length + cursor:
            raise InvalidPack("file size does not match tensor layout")
        if not finite and expected_sha is None:
            return None
        h.update(prefix)
        h.update(raw)
        for begin, end, dtype in sorted(entries):
            remaining = end - begin
            while remaining:
                block = read_exact(f, min(CHUNK, remaining))
                h.update(block)
                if finite and dtype == "BF16":
                    import torch

                    values = torch.frombuffer(block, dtype=torch.bfloat16)
                    if not torch.isfinite(values).all().item():
                        raise InvalidPack("nonfinite tensor")
                    del values
                remaining -= len(block)
        if f.read(1):
            raise InvalidPack("file grew during validation")
    actual = h.hexdigest()
    if expected_sha is not None and actual != expected_sha:
        raise InvalidPack("payload SHA256 mismatch")
    return actual


class LazyTensor:
    def __init__(self, storage, offset, shape, stride, *unused):
        self.storage, self.offset, self.shape, self.stride = storage, offset, tuple(shape), tuple(stride)

    @property
    def ndim(self):
        return len(self.shape)

    def clone(self):
        import torch

        path, info, dtype, count = self.storage
        if (
            len(self.shape) != len(self.stride)
            or self.offset < 0
            or any(type(x) is not int or x < 0 for x in self.shape + self.stride)
        ):
            raise InvalidPack("unsupported asset tensor layout")
        if not math.prod(self.shape):
            return torch.empty(self.shape, dtype=dtype)
        span = 1 + sum((size - 1) * stride for size, stride in zip(self.shape, self.stride))
        size = torch.empty((), dtype=dtype).element_size()
        if self.offset + span > count or info.file_size != count * size:
            raise InvalidPack("asset tensor storage bounds mismatch")
        if span * size > (256 << 20):
            raise InvalidPack("refusing oversized asset condition tensor; video latent is never loaded")
        if info.compress_type != zipfile.ZIP_STORED:
            raise InvalidPack("asset cache must use uncompressed torch ZIP storage")

        def read_storage():
            with io_slot(), Path(path).open("rb") as f:
                f.seek(info.header_offset)
                raw = read_exact(f, 30)
                if raw[:4] != b"PK\x03\x04":
                    raise InvalidPack("invalid torch ZIP local header")
                name_len, extra_len = struct.unpack("<HH", raw[26:30])
                f.seek(info.header_offset + 30 + name_len + extra_len + self.offset * size)
                return read_exact(f, span * size)

        buffer = retry_remote_io(
            read_storage,
            path=path,
            description="asset tensor read",
        )
        if self.offset == 0 and span == count and zlib.crc32(buffer) != info.CRC:
            raise InvalidPack("asset tensor CRC mismatch")
        flat = torch.frombuffer(buffer, dtype=dtype)
        return torch.as_strided(flat, self.shape, self.stride).clone()

    def selected_frames(self, indices):
        """Read the requested single-frame CTHW slices with one open per view."""
        import torch

        if len(self.shape) != 5 or self.shape[0] != 1 or not 1 <= len(indices) <= 5:
            raise InvalidPack("expected a single video and one to five selected frames")
        if any(type(i) is not int or not 0 <= i < self.shape[2] for i in indices):
            raise InvalidPack("frame outside storage")
        path, info, dtype, count = self.storage
        item = torch.empty((), dtype=dtype).element_size()
        _, channels, frames, h, w = self.shape
        width = h * w
        if self.stride != (channels * frames * width, frames * width, width, w, 1):
            raise InvalidPack("expected contiguous video")
        if self.offset < 0 or self.offset + math.prod(self.shape) > count or info.file_size != count * item:
            raise InvalidPack("incorrect frame storage size")
        if info.compress_type != zipfile.ZIP_STORED or len(indices) * channels * width * item > (64 << 20):
            raise InvalidPack("unsupported frame storage layout or selection too large")

        def read():
            # Seek in file order, write in requested order. Do not read intervening frames.
            result = bytearray(len(indices) * channels * width * item)
            order = sorted(enumerate(indices), key=lambda pair: pair[1])
            with io_slot(), Path(path).open("rb") as f:
                f.seek(info.header_offset)
                raw = read_exact(f, 30)
                if raw[:4] != b"PK\x03\x04":
                    raise InvalidPack("invalid torch ZIP local header")
                name_len, extra_len = struct.unpack("<HH", raw[26:30])
                origin = info.header_offset + 30 + name_len + extra_len + self.offset * item
                for c in range(channels):
                    for dest, i in order:
                        f.seek(origin + (c * frames + i) * width * item)
                        start = (dest * channels + c) * width * item
                        result[start : start + width * item] = read_exact(f, width * item)
            return result

        buf = retry_remote_io(read, path=path, description="selected observed frames")
        return torch.frombuffer(buf, dtype=dtype).reshape(len(indices), 1, channels, 1, h, w).clone()

    def narrow_clone(self, dim, start, length):
        """Materialize one contiguous-layout narrow without loading the full storage."""
        import itertools

        import torch

        dim, start, length = int(dim), int(start), int(length)
        if not 0 <= dim < len(self.shape) or start < 0 or length < 0 or start + length > self.shape[dim]:
            raise InvalidPack("asset tensor narrow is out of bounds")
        expected = []
        value = 1
        for size in reversed(self.shape):
            expected.append(value)
            value *= size
        expected = tuple(reversed(expected))
        if self.stride != expected:
            raise InvalidPack("selective read requires contiguous asset tensor")
        path, info, dtype, count = self.storage
        item = torch.empty((), dtype=dtype).element_size()
        if info.compress_type != zipfile.ZIP_STORED:
            raise InvalidPack("asset tensor storage must be uncompressed")
        suffix = math.prod(self.shape[dim + 1 :])
        run = length * suffix
        output_shape = list(self.shape)
        output_shape[dim] = length

        def read_storage():
            buffer = bytearray(math.prod(output_shape) * item)
            cursor = 0
            prefixes = itertools.product(*(range(x) for x in self.shape[:dim]))
            with io_slot(), Path(path).open("rb") as f:
                f.seek(info.header_offset)
                raw = read_exact(f, 30)
                if raw[:4] != b"PK\x03\x04":
                    raise InvalidPack("invalid torch ZIP local header")
                name_len, extra_len = struct.unpack("<HH", raw[26:30])
                payload = info.header_offset + 30 + name_len + extra_len
                for prefix in prefixes:
                    base = (
                        self.offset
                        + sum(i * s for i, s in zip(prefix, self.stride[:dim]))
                        + start * self.stride[dim]
                    )
                    if base < 0 or base + run > count:
                        raise InvalidPack("asset tensor narrow storage bounds")
                    f.seek(payload + base * item)
                    block = read_exact(f, run * item)
                    buffer[cursor : cursor + len(block)] = block
                    cursor += len(block)
            return buffer

        buffer = retry_remote_io(
            read_storage,
            path=path,
            description="asset tensor slice read",
        )
        return torch.frombuffer(buffer, dtype=dtype).reshape(output_shape).clone()


def load_asset_metadata(path):
    """Read torch ZIP metadata and materialize ONLY requested conditions via clone.

    No remote mmap and no full episode-latent allocation or disk staging.
    Unpickling is deliberately restricted to the cache's tensor/dict primitives.
    """
    import torch

    def read_metadata():
        with io_slot(), zipfile.ZipFile(path) as archive:
            items = archive.infolist()
            candidates = [x for x in items if x.filename.endswith("/data.pkl")]
            if len(candidates) != 1 or candidates[0].file_size > (16 << 20):
                raise InvalidPack("unsupported torch cache metadata")
            root = candidates[0].filename[: -len("data.pkl")]
            endian = root + "byteorder"
            if endian in archive.namelist() and archive.read(endian) != b"little":
                raise InvalidPack("asset cache must be little endian")
            infos = {x.filename: x for x in items}
            raw = archive.read(candidates[0])
        return root, infos, raw

    root, infos, raw = retry_remote_io(
        read_metadata,
        path=path,
        description="asset cache metadata read",
    )

    class MetadataUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return OrderedDict
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return LazyTensor
            if module == "torch" and name in (
                "BFloat16Storage",
                "FloatStorage",
                "HalfStorage",
                "LongStorage",
                "IntStorage",
                "ByteStorage",
                "BoolStorage",
                "DoubleStorage",
            ):
                return {
                    "BFloat16Storage": torch.bfloat16,
                    "FloatStorage": torch.float32,
                    "HalfStorage": torch.float16,
                    "LongStorage": torch.int64,
                    "IntStorage": torch.int32,
                    "ByteStorage": torch.uint8,
                    "BoolStorage": torch.bool,
                    "DoubleStorage": torch.float64,
                }[name]
            if module == "torch" and isinstance(getattr(torch, name, None), torch.dtype):
                return getattr(torch, name)
            raise InvalidPack(f"unsupported pickle global {module}.{name}")

        def persistent_load(self, identifier):
            if len(identifier) != 5 or identifier[0] != "storage":
                raise InvalidPack("unsupported torch storage descriptor")
            _, dtype, key, location, count = identifier
            if not isinstance(dtype, torch.dtype) or type(count) is not int or count < 0:
                raise InvalidPack("invalid storage dtype/count")
            name = root + "data/" + str(key)
            if name not in infos:
                raise InvalidPack("missing torch storage record")
            return str(path), infos[name], dtype, count

    return MetadataUnpickler(io.BytesIO(raw)).load()

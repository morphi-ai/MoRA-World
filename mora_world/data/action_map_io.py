"""Translate OSS video open failures into the training reader's I/O retry."""

import errno
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def retryable_action_map_open(path):
    path = Path(path)
    if not (
        os.environ.get("MORA_REMOTE_ROOT")
        and path.resolve().is_relative_to(os.environ["MORA_REMOTE_ROOT"])
        and path.suffix.lower() == ".mp4"
    ):
        yield
        return

    try:
        yield
    except subprocess.CalledProcessError as error:
        command = error.cmd
        if not isinstance(command, (list, tuple)) or not command or Path(command[0]).name != "ffprobe":
            raise
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        detail = " ".join(stderr.split())[:400] or f"exit status {error.returncode}"
        raise OSError(errno.EIO, f"ffprobe could not read the action map: {detail}", path) from error
    except RuntimeError as error:
        if not str(error).startswith("decord 与 PyAV 均无法解码视频 "):
            raise
        raise OSError(errno.EIO, str(error), path) from error

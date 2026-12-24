from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def _output_name(record: dict[str, Any], index: int, sample_number: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(str(record.get("video", "sample"))).stem)
    return f"{stem}_idx{index:08d}_sample{sample_number:02d}"


def _verify_video(path: Path, *, frames: int, width: int, height: int) -> None:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type,width,height,nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream in {path}, got {len(streams)}")
    stream = streams[0]
    decoded_frames = int(stream.get("nb_read_frames") or stream.get("nb_frames") or -1)
    if (
        decoded_frames != frames
        or int(stream.get("width", -1)) != width
        or int(stream.get("height", -1)) != height
    ):
        raise ValueError(f"Encoded video contract mismatch in {path}: {stream}")


def _video_to_numpy(video: Any) -> np.ndarray:
    if isinstance(video, torch.Tensor):
        return video.detach().float().cpu().numpy()
    if isinstance(video, list):
        return np.asarray([np.asarray(frame) for frame in video])
    return np.asarray(video)


def _create_action_map_overlay(video: list[Image.Image], action_map: Any, alpha: float = 0.85) -> np.ndarray:
    """Render the action-map overlay and return uint8 RGB frames."""
    import cv2

    video_array = _video_to_numpy(video)
    action_array = _video_to_numpy(action_map)
    if action_array.ndim == 5:
        action_array = action_array[0]
    if action_array.ndim == 4 and action_array.shape[0] == 3:
        action_array = action_array.transpose(1, 2, 3, 0)
    elif action_array.ndim == 4 and action_array.shape[1] == 3:
        action_array = action_array.transpose(0, 2, 3, 1)
    if action_array.ndim != 4 or action_array.shape[-1] != 3:
        raise ValueError(f"action_map must have shape [3,T,H,W] or [T,H,W,3], got {action_array.shape}")
    if np.issubdtype(action_array.dtype, np.floating):
        if action_array.min() < 0:
            action_array = (action_array + 1.0) * 127.5
        elif action_array.max() <= 1.0:
            action_array = action_array * 255.0
    action_array = np.clip(action_array, 0, 255).astype(np.float32) / 255.0
    target_frames, target_height, target_width = video_array.shape[:3]
    if len(action_array) == 0:
        raise ValueError("action_map is empty")
    if len(action_array) < target_frames:
        action_array = np.concatenate(
            (action_array, np.repeat(action_array[-1:], target_frames - len(action_array), axis=0)),
            axis=0,
        )
    action_array = action_array[:target_frames]
    if action_array.shape[1:3] != (target_height, target_width):
        action_array = np.asarray(
            [
                cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
                for frame in action_array
            ]
        )
    video_float = np.clip(video_array, 0, 255).astype(np.float32) / 255.0
    background = 50.0 / 255.0
    background_distance = np.max(np.abs(action_array - background), axis=-1)
    mask_floor = 10.0 / 255.0
    mask_full = 32.0 / 255.0
    coverage = np.clip((background_distance - mask_floor) / (mask_full - mask_floor), 0.0, 1.0)
    coverage = coverage * coverage * (3.0 - 2.0 * coverage)
    for frame_index in range(len(coverage)):
        coverage[frame_index] = cv2.GaussianBlur(coverage[frame_index], (0, 0), sigmaX=0.5, sigmaY=0.5)
    weight = float(np.clip(alpha, 0.0, 1.0)) * coverage[..., None]
    return (
        (np.clip(video_float * (1.0 - weight) + action_array * weight, 0.0, 1.0) * 255.0)
        .round()
        .astype(np.uint8)
    )

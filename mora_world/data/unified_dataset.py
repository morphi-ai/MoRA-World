"""Load robot video clips, camera poses, actions, action maps and prompts.

Each JSONL record gives a source and the paths to the requested modalities.
The clip spans [start_id, end_id). Reading video also returns its first frame
as input_image. Camera poses are camera-to-world transforms. Intrinsics use
the source image resolution before resizing.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from einops import rearrange, repeat
from torch.utils.data import Dataset, get_worker_info

from mora_world.data.resize_geometry import (
    VALID_RESIZE_MODES,
    horizontal_fov_from_intrinsic,
    resize_frames_numpy,
    resize_intrinsics,
    resize_x_fov_for_mode,
)

DEFAULT_X_FOV = 70.14
DEFAULT_XI = 0.0

LATENT_ACTION_DIM = 32
REAL_ACTION_DIM = 20
ACTION_DIM = LATENT_ACTION_DIM + REAL_ACTION_DIM
LATENT_ACTION_SLICE = slice(0, LATENT_ACTION_DIM)
REAL_ACTION_SLICE = slice(LATENT_ACTION_DIM, ACTION_DIM)


class ActionMapSizeMismatchError(ValueError):
    """Action-map source resolution differs from the configured train size."""


class ActionMapResizeModeMismatchError(ValueError):
    """Action Map was rendered with a different or unknown resize contract."""


def resize_intrinsics_for_stretch(intrinsic, source_hw, target_hw):
    """Resize pinhole intrinsics for an align_corners=False image stretch.

    Supports ``[..., 3, 3]`` NumPy arrays and tensors, including a single K or
    per-frame Ks. Pixel centers follow ``x'=(x+0.5)*scale-0.5``.
    """
    return resize_intrinsics(
        intrinsic,
        source_hw,
        target_hw,
        "stretch",
        pixel_center_convention="half_pixel",
    )


def resize_intrinsics_for_mode(intrinsic, source_hw, target_hw, resize_mode):
    """Resize pinhole intrinsics according to the configured RGB resize mode."""
    convention = "half_pixel"
    return resize_intrinsics(
        intrinsic,
        source_hw,
        target_hw,
        resize_mode,
        pixel_center_convention=convention,
    )


def _normalize_pose_zero_first_yaw(pose: np.ndarray) -> np.ndarray:
    """Rotate the first camera forward vector into the YZ plane."""
    forward = pose[0, :, 2]  # (3,) 第 0 帧相机 z 轴 (世界系)
    forward_xz = np.array([forward[0], 0.0, forward[2]], dtype=pose.dtype)
    norm = np.linalg.norm(forward_xz)
    if norm <= 1e-8:
        return pose
    forward_xz /= norm
    theta = np.arctan2(forward_xz[0], forward_xz[2])
    c, s = np.cos(-theta), np.sin(-theta)
    R_y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=pose.dtype)
    pose = pose.copy()
    pose[..., :3] = R_y[None] @ pose[..., :3]
    pose[..., 3] = (R_y[None] @ pose[..., 3:4]).squeeze(-1)
    return pose


def _relativize_pose(pose: np.ndarray) -> np.ndarray:
    """把一段绝对 c2w (T,3,4) 或 (T,4,4) 归一化为相对第 0 帧的 (T,3,4)。"""
    if pose.shape[-2] == 3:  # (T, 3, 4) -> 补成 (T, 4, 4)
        last = repeat(np.array([0, 0, 0, 1], dtype=pose.dtype), "n -> t 1 n", t=pose.shape[0])
        c2w = np.concatenate([pose, last], axis=-2)
    else:
        c2w = pose
    w2c0 = np.linalg.inv(c2w[0])
    c2w = w2c0[None] @ c2w
    return c2w[:, :3].astype(np.float32)


# Flip both axes to preserve handedness.
_FLIP_Y_UP_TO_DOWN = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


def _flip_world_y_up_to_down(pose: np.ndarray) -> np.ndarray:
    """把 Y-up 世界系的 c2w (T,4,4) 左乘 diag[1,-1,-1,1] 翻成 Y-down。"""
    return (_FLIP_Y_UP_TO_DOWN[None] @ pose).astype(pose.dtype)


class UnifiedRobotDataset(Dataset):
    """metadata.json 驱动的统一数据集。"""

    def __init__(
        self,
        metadata_path,
        load_keys=("video",),
        sources=None,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        action_dim: int = ACTION_DIM,
        zero_first_yaw: bool = True,
        relativize_pose: bool = False,
        sekai_flip_world_y: bool = True,
        sekai_translation_scale: float = 1.0,
        default_x_fov: float = DEFAULT_X_FOV,
        default_xi: float = DEFAULT_XI,
        action_mean: float | list[float] = 0.0,
        action_std: float | list[float] = 1.0,
        force_default_fov: bool = False,
        resize: bool = True,
        resize_mode: str = "stretch",
        intrinsic_source_hw_by_source: dict | None = None,
        strict_action_map_source_size: bool = True,
        strict_action_map_resize_mode: bool = True,
        compact_window_index: bool = False,
        compact_windows_path: str | None = None,
        repeat: int = 1,
        limit_samples: int = 0,
    ):
        self.metadata_path = Path(metadata_path)
        self.load_keys = list(load_keys)
        self.num_frames = int(num_frames)
        self.height = int(height)
        self.width = int(width)
        self.action_dim = int(action_dim)
        if self.action_dim != ACTION_DIM:
            raise ValueError(f"UnifiedRobotDataset requires action_dim={ACTION_DIM}, got {self.action_dim}")
        self.zero_first_yaw = bool(zero_first_yaw)
        self.relativize_pose = bool(relativize_pose)
        self.sekai_flip_world_y = bool(sekai_flip_world_y)
        self.sekai_translation_scale = float(sekai_translation_scale)
        self.default_x_fov = float(default_x_fov)
        self.default_xi = float(default_xi)
        self.action_mean = self._action_stat(action_mean, "action_mean")
        self.action_std = self._action_stat(action_std, "action_std")
        if not np.isfinite(self.action_mean).all():
            raise ValueError("action_mean must contain only finite values")
        if not np.isfinite(self.action_std).all() or np.any(self.action_std <= 0):
            raise ValueError("action_std must contain only finite positive values")
        # 打开后强制 x_fov/xi 用默认值；完整 K 仍保留给射线构造。
        # 适用于派生 FOV 不可信，但 pixel-space intrinsic 仍可用的数据。
        self.force_default_fov = bool(force_default_fov)
        self.resize = bool(resize)
        if resize_mode not in VALID_RESIZE_MODES:
            raise ValueError(f"resize_mode 须为 {VALID_RESIZE_MODES}, 实际: {resize_mode!r}")
        self.resize_mode = str(resize_mode)
        self.intrinsic_source_hw_by_source = self._normalize_source_hw_map(intrinsic_source_hw_by_source)
        self.strict_action_map_source_size = bool(strict_action_map_source_size)
        self.strict_action_map_resize_mode = bool(strict_action_map_resize_mode)
        self._action_map_resize_mode_cache: dict[tuple[str, int, int], str | None] = {}
        self.compact_window_index = bool(compact_window_index)
        self.compact_windows_path = compact_windows_path
        self._worker_gc_every = int(os.environ.get("DL_GC_EVERY", "32"))
        if self._worker_gc_every < 0:
            raise ValueError(f"DL_GC_EVERY must be >= 0, got {self._worker_gc_every}")
        self._worker_sample_count = 0

        records = self._load_metadata(self.metadata_path)

        # sources 过滤: None=全用; str/list=只保留 record["source"] 命中的。
        if sources not in (None, "", "all", "None"):
            if isinstance(sources, str):
                sources = [s.strip() for s in sources.split(",") if s.strip()]
            source_set = set(sources)
            records = [r for r in records if r.get("source") in source_set]

        self._compact_window_offsets = None
        self._compact_window_starts = None
        self._compact_window_ends = None
        self._compact_windows = None
        self._compact_base_length = 0
        self._compact_repeat = max(int(repeat), 1)
        self._compact_limit = int(limit_samples)
        if self.compact_window_index:
            self.records = records
            self._build_compact_window_index()
        else:
            if repeat and repeat > 1:
                records = records * int(repeat)
            if limit_samples and limit_samples > 0:
                records = records[:limit_samples]
            self.records = records
        # print(
        #     f"[UnifiedRobotDataset] {len(self.records)} samples from {self.metadata_path} "
        #     f"| load_keys={self.load_keys} | by source={n_by_source}"
        # )

    @staticmethod
    def _action_stat(value, name: str) -> np.ndarray:
        """Return a broadcastable scalar/20D real-action normalization stat."""
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 0:
            return array.reshape(1)
        array = array.reshape(-1)
        if array.size not in (1, REAL_ACTION_DIM):
            raise ValueError(f"{name} must be scalar or {REAL_ACTION_DIM}D, got {array.size} values")
        return array

    @staticmethod
    def _normalize_source_hw_map(value) -> dict[str, tuple[int, int]]:
        """Validate source-name -> intrinsic calibration (height,width) overrides."""
        if value in (None, "", "None"):
            return {}
        if not isinstance(value, dict):
            raise ValueError("intrinsic_source_hw_by_source must be a mapping")
        output: dict[str, tuple[int, int]] = {}
        for source, raw_hw in value.items():
            if not isinstance(raw_hw, (list, tuple)) or len(raw_hw) != 2:
                raise ValueError(
                    "intrinsic_source_hw_by_source values must be [height,width], "
                    f"got {raw_hw!r} for source={source!r}"
                )
            height, width = int(raw_hw[0]), int(raw_hw[1])
            if height <= 0 or width <= 0:
                raise ValueError(
                    "intrinsic_source_hw_by_source values must be positive, "
                    f"got {(height, width)} for source={source!r}"
                )
            output[str(source)] = (height, width)
        return output

    @staticmethod
    def _load_metadata(path: Path):
        """支持 .json (list) 与 .jsonl (每行一条)。"""
        if not path.exists():
            raise FileNotFoundError(f"metadata not found: {path}")
        text_suffix = path.suffix.lower()
        records = []
        if text_suffix == ".jsonl":
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        else:
            with open(path, "r") as f:
                obj = json.load(f)
            records = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
        if not isinstance(records, list):
            raise ValueError(f"metadata must be a list (or dict with 'data'): {path}")
        return records

    def _build_compact_window_index(self) -> None:
        """Move per-record ``windows`` lists into compact contiguous arrays."""
        if self.compact_windows_path not in (None, "", "None"):
            path = Path(str(self.compact_windows_path)).expanduser()
            if not path.is_absolute():
                path = (self.metadata_path.parent / path).resolve()
            if not path.is_file() or path.stat().st_size % 16:
                raise ValueError(f"compact windows sidecar must be an int64 (N,2) file: {path}")
            windows = np.memmap(path, dtype="<i8", mode="r").reshape(-1, 2)
            offsets = [0]
            previous_end = 0
            for record_index, record in enumerate(self.records):
                start = int(record.pop("window_offset", -1))
                count = int(record.pop("window_count", -1))
                if start < 0 or count <= 0 or start + count > len(windows):
                    raise ValueError(f"invalid sidecar window offset/count at compact record {record_index}")
                if record_index and start < previous_end:
                    raise ValueError("compact sidecar record ranges must not overlap or regress")
                previous_end = start + count
                record["_window_offset"] = start
                offsets.append(offsets[-1] + count)
            if np.any(windows[:, 0] < 0) or np.any(windows[:, 1] <= windows[:, 0]):
                raise ValueError(f"invalid compact window bounds in sidecar: {path}")
            if np.any(windows[:, 1] - windows[:, 0] != self.num_frames):
                raise ValueError(f"sidecar windows must all contain {self.num_frames} frames: {path}")
            self._compact_windows = windows
            self._compact_window_offsets = np.asarray(offsets, dtype=np.int64)
            self._compact_base_length = int(offsets[-1])
            logical_length = self._compact_base_length * self._compact_repeat
            if self._compact_limit > 0:
                logical_length = min(logical_length, self._compact_limit)
            self._compact_length = logical_length
            return

        offsets = [0]
        starts = []
        ends = []
        for record_index, record in enumerate(self.records):
            raw_windows = record.pop("windows", None)
            if raw_windows is None:
                raise ValueError(
                    "compact_window_index requires a windows list in every record; "
                    f"missing at compact record {record_index}"
                )
            windows = np.asarray(raw_windows, dtype=np.int64)
            if windows.ndim != 2 or windows.shape[1] != 2 or len(windows) == 0:
                raise ValueError(
                    f"compact windows must be a non-empty (N,2) array, got "
                    f"{windows.shape} at compact record {record_index}"
                )
            if np.any(windows[:, 0] < 0) or np.any(windows[:, 1] <= windows[:, 0]):
                raise ValueError(f"invalid compact window bounds at record {record_index}")
            if np.any(windows[:, 1] - windows[:, 0] != self.num_frames):
                raise ValueError(
                    f"compact windows must all contain {self.num_frames} frames at record {record_index}"
                )
            starts.append(windows[:, 0])
            ends.append(windows[:, 1])
            offsets.append(offsets[-1] + len(windows))
        if not starts:
            raise ValueError("compact metadata contains no records")
        self._compact_window_offsets = np.asarray(offsets, dtype=np.int64)
        self._compact_window_starts = np.concatenate(starts).astype(np.int64, copy=False)
        self._compact_window_ends = np.concatenate(ends).astype(np.int64, copy=False)
        self._compact_base_length = len(self._compact_window_starts)
        logical_length = self._compact_base_length * self._compact_repeat
        if self._compact_limit > 0:
            logical_length = min(logical_length, self._compact_limit)
        self._compact_length = logical_length

    def _resolve_sample(self, index: int) -> tuple[dict, tuple[int, int] | None]:
        if not self.compact_window_index:
            return self.records[index], None
        base_index = index % self._compact_base_length
        assert self._compact_window_offsets is not None
        record_index = int(np.searchsorted(self._compact_window_offsets, base_index, side="right") - 1)
        if self._compact_windows is not None:
            local_index = base_index - int(self._compact_window_offsets[record_index])
            sidecar_index = int(self.records[record_index]["_window_offset"]) + local_index
            window = tuple(map(int, self._compact_windows[sidecar_index]))
        else:
            assert self._compact_window_starts is not None
            assert self._compact_window_ends is not None
            window = (
                int(self._compact_window_starts[base_index]),
                int(self._compact_window_ends[base_index]),
            )
        return self.records[record_index], window

    def __len__(self):
        if self.compact_window_index:
            return max(self._compact_length, 1)
        return max(len(self.records), 1)

    # ------------------------------------------------------------------
    # window helpers
    # ------------------------------------------------------------------
    def _window(self, record, override: tuple[int, int] | None = None):
        """根据 start_id/end_id 与 num_frames 解析采样窗口 [s, e)。

        - start_id 缺省=0; end_id 缺省 = start_id + num_frames (与 build/window 脚本一致)。
        - 截取后若长度 > num_frames, 取前 num_frames; 若不足, 末帧 pad (在各 loader 内做)。
        - 不按视频真实帧数截短 e: 若视频本身短于 end_id, video loader 会复制最后一帧补齐。
        """
        if override is not None:
            s, e = override
        else:
            s = int(record.get("start_id", 0) or 0)
            e = record.get("end_id", None)
            e = int(e) if e not in (None, "", "None") else s + self.num_frames
        s = max(0, s)
        e = max(s, e)
        return s, e

    # ------------------------------------------------------------------
    # modality loaders
    # ------------------------------------------------------------------
    def _read_video(self, path: str, s: int, e: int):
        """读 [s:e] 帧并对齐到 num_frames, 返回 (video (C,T,H,W) ∈[-1,1], fps, avail)。

        优先 decord（快速随机读）, 失败回退 PyAV（支持 av1/hevc 等所有编码）,
        两者均失败则抛出让调用方跳过该条数据。
        avail = 窗口 [s,e) 内视频真实拥有的帧数, 用于跨模态一致性检查。
        """
        clip, total, fps = self._decode_clip(str(path), s, e)
        source_hw = tuple(clip.shape[1:3])
        avail = max(0, min(e, total) - s)
        clip = self._maybe_resize(clip)
        video = clip.astype(np.float32) / 255.0 * 2 - 1
        video = rearrange(video, "T H W C -> C T H W")
        return video, fps, avail, total, source_hw

    def _read_action_map(self, path: str, s: int, e: int, record: dict | None = None):
        path_obj = Path(path)
        if not path_obj.is_file() or path_obj.name.startswith(".") or path_obj.name.endswith(".tmp.mp4"):
            raise FileNotFoundError(f"invalid action_map file: {path}")
        self._validate_action_map_resize_mode(path_obj, record)
        suffix = path_obj.suffix.lower()
        if suffix == ".mp4":
            clip, total, fps = self._decode_clip(str(path_obj), s, e)
            source_hw = tuple(clip.shape[1:3])
            self._validate_action_map_size(source_hw, path_obj)
            avail = max(0, min(e, total) - s)
            action_map = rearrange(clip.astype(np.float32) / 255.0 * 2 - 1, "T H W C -> C T H W")
            return action_map, fps, avail, total, source_hw
        if suffix == ".npy":
            raw = np.load(path_obj, mmap_mode="r")
        elif suffix in {".pt", ".pth"}:
            raw = torch.load(path_obj, map_location="cpu", weights_only=True)
            if isinstance(raw, dict):
                raw = raw.get("action_map")
            if raw is None:
                raise KeyError(f"tensor file has no action_map tensor: {path_obj}")
            raw = raw.detach().cpu().numpy() if torch.is_tensor(raw) else np.asarray(raw)
        else:
            raise ValueError(f"unsupported action_map format {suffix}: {path_obj}")
        raw = np.asarray(raw)
        if raw.ndim != 4 or raw.shape[0] != 3:
            raise ValueError(f"action_map tensor must be [3,N,H,W], got {raw.shape}: {path_obj}")
        if raw.dtype != np.float32:
            raise ValueError(f"action_map tensor must be float32, got {raw.dtype}: {path_obj}")
        if not np.isfinite(raw).all() or raw.min() < -1.0001 or raw.max() > 1.0001:
            raise ValueError(f"action_map tensor must be finite and in [-1,1]: {path_obj}")
        source_hw = tuple(raw.shape[-2:])
        self._validate_action_map_size(source_hw, path_obj)
        total = raw.shape[1]
        read_s = min(s, total - 1)
        read_e = min(e, total)
        if read_e <= read_s:
            read_e = read_s + 1
        action_map = np.asarray(raw[:, read_s:read_e], dtype=np.float32)[:, : self.num_frames]
        if action_map.shape[1] < self.num_frames:
            action_map = np.concatenate(
                [action_map, np.repeat(action_map[:, -1:], self.num_frames - action_map.shape[1], axis=1)],
                axis=1,
            )
        avail = max(0, min(e, total) - s)
        return action_map, None, avail, total, source_hw

    @staticmethod
    def _resize_mode_from_text(text: str) -> str | None:
        """Extract a renderer resize tag from an MP4 comment or metadata field."""
        for key in ("resize_mode", "gesim_resize_mode"):
            match = re.search(
                rf"(?:^|;){re.escape(key)}=(stretch|crop)(?:;|$)",
                str(text),
            )
            if match:
                return match.group(1)
        return None

    @classmethod
    def _resize_mode_from_record(cls, record: dict | None) -> str | None:
        if not isinstance(record, dict):
            return None
        for key in ("action_map_resize_mode", "action_map_renderer_id", "renderer_id"):
            value = record.get(key)
            if value in (None, "", "None"):
                continue
            if key == "action_map_resize_mode" and str(value) in ("stretch", "crop"):
                return str(value)
            mode = cls._resize_mode_from_text(str(value))
            if mode is not None:
                return mode
        return None

    def _probe_action_map_resize_mode(self, path: Path) -> str | None:
        """Read the embedded renderer mode once per immutable Action Map file."""
        stat = path.stat()
        cache_key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
        if cache_key in self._action_map_resize_mode_cache:
            return self._action_map_resize_mode_cache[cache_key]

        mode = None
        if path.suffix.lower() == ".mp4":
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format_tags=comment",
                    "-of",
                    "default=nw=1:nk=1",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            mode = self._resize_mode_from_text(result.stdout.strip())
        self._action_map_resize_mode_cache[cache_key] = mode
        return mode

    def _validate_action_map_resize_mode(self, path: Path, record: dict | None = None) -> None:
        """Reject a crop/RGB and Action Map mode mismatch before model input."""
        if not self.strict_action_map_resize_mode:
            return

        expected = self.resize_mode
        actual = self._probe_action_map_resize_mode(path)
        if actual is None:
            actual = self._resize_mode_from_record(record)
        if actual is None:
            return
        if actual != expected:
            raise ActionMapResizeModeMismatchError(
                f"Action Map resize_mode={actual!r} does not match configured "
                f"RGB resize_mode={expected!r}: {path}"
            )

    def _validate_action_map_size(self, source_hw: tuple[int, int], path: Path) -> None:
        target_hw = (self.height, self.width)
        if source_hw != target_hw:
            raise ActionMapSizeMismatchError(
                f"action_map source size must exactly match configured train size {target_hw}; "
                f"got {source_hw}: {path}. Action maps are read at native resolution and are never resized."
            )

    def _decode_clip(self, path: str, s: int, e: int):
        """用 decord → PyAV 依次尝试解码, 均失败则 raise。
        返回 (clip: ndarray T H W C uint8, total: int, fps: float)。
        """
        last_exc = None

        # --- 主路径: decord (快速随机读, 支持 h264/vp9 等) ---
        vr = None
        try:
            import decord

            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(path, ctx=decord.cpu(0))
            total = len(vr)
            if total <= 0:
                raise ValueError("empty video")
            fps = float(vr.get_avg_fps())
            clip = self._slice_clip_decord(vr, total, s, e)
            return clip, total, fps
        except Exception as exc:
            last_exc = exc
        finally:
            # decord.VideoReader 持有 native decoder/buffer; 显式断开引用,
            # 避免 DataLoader worker 中对象生命周期拖到后续 sample。
            if vr is not None:
                close = getattr(vr, "close", None)
                if close is not None:
                    close()
                del vr

        # --- 回退: PyAV (libdav1d 软解, 覆盖 av1/hevc 等所有编码) ---
        try:
            import av

            av.logging.set_level(av.logging.PANIC)
            clip, total, fps = self._slice_clip_pyav(path, s, e)
            return clip, total, fps
        except Exception as exc:
            last_exc = exc

        raise RuntimeError(f"decord 与 PyAV 均无法解码视频 {path}: {last_exc}")

    def _slice_clip_decord(self, vr, total: int, s: int, e: int) -> np.ndarray:
        """从 decord.VideoReader 取 [s,e) 帧并 pad 到 num_frames。"""
        read_s = min(s, total - 1)
        read_e = min(e, total)
        if read_e <= read_s:
            read_e = read_s + 1
        idx = list(range(read_s, read_e))[: self.num_frames]
        batch = vr.get_batch(idx)
        clip = batch.asnumpy()  # (T, H, W, C) uint8
        del batch
        if clip.shape[0] < self.num_frames:
            pad = np.repeat(clip[-1:], self.num_frames - clip.shape[0], axis=0)
            clip = np.concatenate([clip, pad], axis=0)
        return clip

    def _slice_clip_pyav(self, path: str, s: int, e: int):
        """用 PyAV 顺序解码取 [s,e) 帧, 返回 (clip T H W C uint8, total, fps)。"""
        import av

        frames = []
        total = 0
        fps = 25.0
        container = None
        frame = None
        try:
            container = av.open(path)
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 25)
            total = stream.frames or 0
            for i, frame in enumerate(container.decode(video=0)):
                total = max(total, i + 1)
                if s <= i < e:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    if len(frames) >= self.num_frames:
                        break
                elif i >= e:
                    break
        finally:
            if container is not None:
                container.close()
            del frame
            del container
        if not frames:
            raise ValueError(f"no frames decoded in [{s},{e})")
        clip = np.stack(frames)  # (T, H, W, C)
        frames.clear()
        del frames
        if clip.shape[0] < self.num_frames:
            pad = np.repeat(clip[-1:], self.num_frames - clip.shape[0], axis=0)
            clip = np.concatenate([clip, pad], axis=0)
        return clip, total, fps

    def _maybe_resize(self, clip: np.ndarray) -> np.ndarray:
        """对齐到目标 (height, width)。

        resize_mode:
          - "stretch": 直接 bilinear resize 到目标尺寸 (不裁切, 默认)。
        """
        if not self.resize:
            if "action_map" in self.load_keys and clip.shape[1:3] != (self.height, self.width):
                raise ValueError(
                    f"resize=False with action_map requires source size {(self.height, self.width)}, "
                    f"got {tuple(clip.shape[1:3])}"
                )
            return clip
        T, H, W, C = clip.shape
        if H == self.height and W == self.width:
            return clip
        return resize_frames_numpy(clip, (self.height, self.width), self.resize_mode)

    def _load_camera(self, record, s: int, e: int, source_hw=None):
        """读 camera.npz → (pose (T,3,4), x_fov, xi, avail), 对齐窗口与 num_frames。

        avail = 窗口 [s,e) 内真实 pose 帧数 (供跨模态一致性 check); 无 camera 字段时
        返回单位位姿且 avail=None (表示无真实文件, 不参与一致性检查)。
        end_id 超出 pose 真实长度时切片自动截到末尾, _pad_pose 末帧补齐到 num_frames。

        x_fov/xi 优先级 (从高到低):
          1. npz 内的 'x_fov'/'xi' 字段
          2. npz 内的 'intrinsic' 字段 (归一化或像素单位 3x3 矩阵, 自动计算 x_fov)
          3. metadata 记录顶层的 'x_fov'/'xi'
          4. 构造参数 default_x_fov/default_xi
        """
        cam_path = record.get("camera")
        target_hw = (self.height, self.width)
        source = str(record.get("source", ""))
        intrinsic_source_hw = self.intrinsic_source_hw_by_source.get(source, record.get("source_hw", source_hw))
        # force_default_fov: 强制用默认 x_fov/xi, 忽略 metadata 顶层 / npz x_fov 字段 / intrinsic 计算。
        if self.force_default_fov:
            x_fov = self.default_x_fov
            xi = self.default_xi
        else:
            x_fov = float(record.get("x_fov", self.default_x_fov))
            xi = float(record.get("xi", self.default_xi))
        if cam_path in (None, "", "None"):
            if not self.force_default_fov and self.resize and source_hw is not None:
                x_fov = resize_x_fov_for_mode(
                    x_fov,
                    source_hw,
                    target_hw,
                    self.resize_mode,
                )
            return self._identity_pose(), x_fov, xi, None, None

        cam_path = Path(cam_path)
        intrinsic = None
        if cam_path.suffix == ".npz":
            blob = np.load(cam_path)
            if "pose" in blob:
                pose = blob["pose"].astype(np.float32)
            elif "extrinsics" in blob:
                pose = blob["extrinsics"].astype(np.float32)
            elif "extrinsic" in blob:
                pose = blob["extrinsic"].astype(np.float32)
            elif "c2w" in blob:
                pose = blob["c2w"].astype(np.float32)
            else:
                raise KeyError(f"camera npz {cam_path} 缺 pose/extrinsics/extrinsic/c2w 字段")

            # K 与 x_fov/xi 的开关独立：force_default_fov 只强制后两者，
            # 完整内参仍需进入射线构造。
            if "intrinsics" in blob:
                intrinsic = np.asarray(blob["intrinsics"], dtype=np.float32)
            elif "intrinsic" in blob:
                intrinsic = np.asarray(blob["intrinsic"], dtype=np.float32)

            if not self.force_default_fov:
                # 优先级1: 显式的 x_fov/xi 字段
                if "x_fov" in blob:
                    x_fov = float(np.asarray(blob["x_fov"]).reshape(-1)[0])
                if "xi" in blob:
                    xi = float(np.asarray(blob["xi"]).reshape(-1)[0])

        else:  # 兼容裸 .npy 外参
            pose = np.load(cam_path).astype(np.float32)

        # Align axes and translation scale before computing relative poses.
        source = record.get("source")
        if source == "sekai":
            if self.sekai_flip_world_y and pose.shape[-2] == 4:
                pose = _flip_world_y_up_to_down(pose)
            if self.sekai_translation_scale != 1.0:
                pose = pose.copy()
                pose[..., :3, 3] *= self.sekai_translation_scale

        near_depth = record.get("near_depth")
        if near_depth not in (None, "", "None"):
            near_depth = float(near_depth)
            if near_depth > 0:
                pose = pose.copy()
                pose[..., 3] /= near_depth

        avail = max(0, min(e, pose.shape[0]) - s)  # 窗口内真实 pose 帧数
        pose = pose[s:e]
        if self.relativize_pose:
            pose = _relativize_pose(pose)
        elif pose.shape[-2] == 4:
            pose = pose[:, :3]
        if self.zero_first_yaw and pose.shape[0] > 0:
            pose = _normalize_pose_zero_first_yaw(pose)
        pose = self._pad_pose(pose)
        if intrinsic is not None:
            if intrinsic.shape == (3, 3):
                intrinsic = np.repeat(intrinsic[None], self.num_frames, axis=0)
            elif intrinsic.ndim == 3 and intrinsic.shape[-2:] == (3, 3):
                intrinsic = intrinsic[s:e][: self.num_frames]
                if intrinsic.shape[0] == 0:
                    raise ValueError(f"camera intrinsic has no frames in [{s},{e}): {cam_path}")
                if intrinsic.shape[0] < self.num_frames:
                    intrinsic = np.concatenate(
                        [intrinsic, np.repeat(intrinsic[-1:], self.num_frames - intrinsic.shape[0], axis=0)],
                        axis=0,
                    )
            else:
                raise ValueError(
                    f"camera intrinsic must be [3,3] or [T,3,3], got {intrinsic.shape}: {cam_path}"
                )
            if intrinsic_source_hw is None:
                raise ValueError(f"camera intrinsic requires source video resolution: {cam_path}")
            if (
                abs(float(intrinsic[..., 0, 2].reshape(-1)[0])) <= 2.0
                and float(intrinsic[..., 0, 0].reshape(-1)[0]) <= 10.0
            ):
                intrinsic = intrinsic.copy()
                intrinsic[..., 0, :] *= intrinsic_source_hw[1]
                intrinsic[..., 1, :] *= intrinsic_source_hw[0]
            if not self.force_default_fov:
                fov_intrinsic = intrinsic[0] if intrinsic.ndim == 3 else intrinsic
                x_fov = horizontal_fov_from_intrinsic(fov_intrinsic, intrinsic_source_hw[1])
            intrinsic_target_hw = target_hw if self.resize else source_hw
            if intrinsic_target_hw is None:
                raise ValueError(f"camera intrinsic requires output video resolution: {cam_path}")
            if tuple(intrinsic_source_hw) != tuple(intrinsic_target_hw):
                intrinsic = resize_intrinsics_for_mode(
                    intrinsic,
                    intrinsic_source_hw,
                    intrinsic_target_hw,
                    self.resize_mode,
                )
                if not self.force_default_fov:
                    fov_intrinsic = intrinsic[0] if intrinsic.ndim == 3 else intrinsic
                    x_fov = horizontal_fov_from_intrinsic(fov_intrinsic, intrinsic_target_hw[1])
        elif not self.force_default_fov and self.resize and source_hw is not None:
            x_fov = resize_x_fov_for_mode(
                x_fov,
                source_hw,
                target_hw,
                self.resize_mode,
            )
        # print(f"+++++++++++++++++ x_fov:{x_fov} ==================")
        return pose.astype(np.float32), x_fov, xi, avail, intrinsic

    def _load_action(self, record, s: int, e: int):
        """读取已处理好的 20D head-camera EEF delta action 并按配置归一化。

        输入每行固定为 left 10D + right 10D，每臂布局为
        delta_xyz(3) + delta_rot6d(6) + gripper_next(1)。这里只做窗口裁剪、
        应用 `(action-action_mean)/action_std`，再零填充并放入统一布局的 [32:52]。
        """
        raw = np.asarray(np.load(record["action"]), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != REAL_ACTION_DIM:
            raise ValueError(
                f"action must have shape (N, {REAL_ACTION_DIM}), got {raw.shape}: {record['action']}"
            )
        if not np.isfinite(raw).all():
            raise ValueError(f"action contains non-finite values: {record['action']}")
        raw = (raw - self.action_mean) / self.action_std
        avail = max(0, min(e, raw.shape[0]) - s)  # 窗口内真实 action 帧数
        real_action = raw[s:e][: self.num_frames - 1]
        out = np.zeros((self.num_frames - 1, self.action_dim), dtype=np.float32)
        out[: real_action.shape[0], REAL_ACTION_SLICE] = real_action
        return out, avail

    def _identity_pose(self) -> np.ndarray:
        pose = np.zeros((self.num_frames, 3, 4), dtype=np.float32)
        pose[:, 0, 0] = pose[:, 1, 1] = pose[:, 2, 2] = 1.0
        return pose

    def _pad_pose(self, pose: np.ndarray) -> np.ndarray:
        if pose.shape[0] >= self.num_frames:
            return pose[: self.num_frames]
        pad = np.repeat(pose[-1:], self.num_frames - pose.shape[0], axis=0)
        return np.concatenate([pose, pad], axis=0)

    # ------------------------------------------------------------------
    # skip logging
    # ------------------------------------------------------------------
    def _log_skip(self, reason: str, record: dict) -> None:
        """打印并追加写入 skip 日志 (元数据文件同目录下的 .skip_log 文件)。"""
        video_path = record.get("video", "")
        msg = f"[UnifiedRobotDataset] SKIP {reason} | video={video_path}"
        print(msg)
        log_path = self.metadata_path.with_suffix(".skip_log")
        try:
            with open(log_path, "a") as f:
                f.write(msg + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # main
    # ------------------------------------------------------------------
    def _maybe_collect_worker_gc(self):
        if self._worker_gc_every <= 0 or get_worker_info() is None:
            return
        self._worker_sample_count += 1
        if self._worker_sample_count % self._worker_gc_every == 0:
            gc.collect()

    def __getitem__(self, idx):
        # 最多向后尝试 min(50, len) 条, 避免无限递归
        for attempt in range(min(50, len(self))):
            cur_idx = (idx + attempt) % len(self)
            record, window = self._resolve_sample(cur_idx)
            try:
                result = self._load_record(record, window)
                self._maybe_collect_worker_gc()
                return result
            except (ActionMapSizeMismatchError, ActionMapResizeModeMismatchError):
                raise
            except Exception as exc:
                self._log_skip(str(exc), record)
        # 全部失败则抛出, 让 DataLoader 处理
        raise RuntimeError(f"[UnifiedRobotDataset] 连续 50 条数据均加载失败, 起始 idx={idx}")

    def _load_record(self, record: dict, window: tuple[int, int] | None = None) -> dict:
        """加载单条记录并做跨模态长度一致性校验。

        一致性规则: load_keys 中 video / camera(真实文件) / action(真实文件) 三者
        窗口内真实可用帧数 (avail) 必须相同; 不一致则抛出 ValueError。
        """
        s, e = self._window(record, window)
        data = {
            "source": str(record.get("source", "")),
            "video_id": self._video_id(record),
            "fps": float(record.get("fps", 16.0)),
        }

        avails: dict[str, int] = {}  # modality -> avail (只收录有真实文件的模态)
        video_info = None

        if "video" in self.load_keys:
            video, fps, avail, total, source_hw = self._read_video(record["video"], s, e)
            avails["video"] = avail
            data["fps"] = fps
            data["video"] = video
            data["input_image"] = video[:, 0]
            video_info = (fps, avail, total, source_hw, video.shape)

        if "action_map" in self.load_keys:
            action_map_path = record.get("action_map")
            if action_map_path in (None, "", "None"):
                raise KeyError("load_keys includes action_map but record has no action_map path")
            if video_info is None:
                _, fps, avail, total, source_hw = self._read_video(record["video"], s, e)
                video_info = (fps, avail, total, source_hw, None)
            action_map, map_fps, map_avail, map_total, map_hw = self._read_action_map(
                action_map_path, s, e, record
            )
            video_fps, _, video_total, video_hw, video_shape = video_info
            if video_total != map_total:
                raise ValueError(
                    f"video/action_map total frames differ: video={record['video']} ({video_total}), "
                    f"action_map={action_map_path} ({map_total}), window=[{s},{e})"
                )
            if self.strict_action_map_source_size and self.resize_mode == "stretch" and video_hw != map_hw:
                raise ValueError(
                    f"video/action_map source size differs: video={record['video']} {video_hw}, "
                    f"action_map={action_map_path} {map_hw}, window=[{s},{e})"
                )
            if map_fps is not None and abs(video_fps - map_fps) > 1e-3:
                print(f"[WARN] video/action_map FPS differs: {video_fps} vs {map_fps}", flush=True)
            if action_map.shape != (3, self.num_frames, self.height, self.width):
                raise ValueError(
                    f"bad action_map output shape {action_map.shape}: video={record['video']}, "
                    f"action_map={action_map_path}, window=[{s},{e})"
                )
            if video_shape is not None and video_shape[1:] != action_map.shape[1:]:
                raise ValueError(
                    f"video/action_map output differs: video={video_shape}, action_map={action_map.shape}, "
                    f"window=[{s},{e})"
                )
            avails["action_map"] = map_avail
            data["action_map"] = action_map.astype(np.float32, copy=False)

        if "prompt" in self.load_keys:
            data["prompt"] = str(record.get("prompt", "") or "")

        if "camera" in self.load_keys:
            if video_info is None:
                _, fps, avail_video, total, source_hw = self._read_video(record["video"], s, e)
                video_info = (fps, avail_video, total, source_hw, None)
            pose, x_fov, xi, avail, intrinsic = self._load_camera(record, s, e, source_hw=video_info[3])
            if avail is not None:  # None = 无真实文件, 不参与 check
                avails["camera"] = avail
            data["camera"] = pose
            data["x_fov"] = np.float32(x_fov)
            data["xi"] = np.float32(xi)
            if intrinsic is not None:
                data["intrinsic"] = intrinsic.astype(np.float32, copy=False)

        if "action" in self.load_keys:
            if record.get("action") in (None, "", "None"):
                data["action"] = np.zeros((self.num_frames - 1, self.action_dim), dtype=np.float32)
            else:
                action, avail = self._load_action(record, s, e)
                avails["action"] = avail
                data["action"] = action

        # 跨模态一致性 check: 所有有真实文件的模态 avail 必须相同
        unique_avails = set(avails.values())
        if len(unique_avails) > 1:
            detail = ", ".join(f"{k}={v}" for k, v in avails.items())
            raise ValueError(f"跨模态长度不一致 ({detail})")

        return data

    @staticmethod
    def _video_id(record) -> str:
        """生成稳定可读的 video_id: <source>/<stem>[-s<start>]。

        如果文件名是 rgb.mp4（常见于 UE 数据），则加上父目录名避免重名。
        例如: /path/to/ModularBuilding_ep12/rgb.mp4 -> ModularBuilding_ep12_rgb
        """
        video_path = Path(record["video"])
        stem = video_path.stem

        # 如果文件名是 rgb，加上父目录名避免重名
        if stem == "rgb":
            parent_dir = video_path.parent.name
            stem = f"{parent_dir}_{stem}"

        src = record.get("source", "")
        start = record.get("start_id", None)
        vid = f"{src}/{stem}" if src else stem
        if start not in (None, "", "None") and int(start) > 0:
            vid = f"{vid}-s{int(start):06d}"
        return vid

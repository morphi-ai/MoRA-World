"""Render Conv3D RGB controls from absolute head-camera end-effector poses."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
from matplotlib import cm

# Training renderer unit_action_map_v3_visible_radius_floor (17af3d2c5db7).
# Keep its float precision, rounding, marker visibility and draw order.
BACKGROUND = 50
EEF_DIM = 20
AXIS_LENGTH_M = 0.1
LINE_WIDTH_PX = 8
DEFAULT_RADIUS_NEAR_M = 0.1865
DEFAULT_RADIUS_FAR_M = 1.0275
DEFAULT_RADIUS_MIN_PX = 32.0
DEFAULT_RADIUS_MAX_PX = 100.0
RENDERER_VERSION = "unit_action_map_v3_visible_radius_floor"
LEFT_AXIS_COLORS = ((0, 0, 255), (255, 255, 0), (0, 255, 255))
RIGHT_AXIS_COLORS = ((255, 0, 255), (255, 0, 0), (0, 255, 0))


def load_intrinsics(path: Path, frames: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        if "intrinsics" in payload.files:
            intrinsics = np.asarray(payload["intrinsics"], dtype=np.float32)
        elif "intrinsic" in payload.files:
            intrinsics = np.asarray(payload["intrinsic"], dtype=np.float32)
        else:
            raise KeyError(f"camera file has no intrinsic(s): {path}")
    if intrinsics.shape == (3, 3):
        intrinsics = np.broadcast_to(intrinsics, (frames, 3, 3)).copy()
    if intrinsics.shape != (frames, 3, 3):
        raise ValueError(f"intrinsics must be (3,3) or ({frames},3,3), got {intrinsics.shape}: {path}")
    if not np.isfinite(intrinsics).all():
        raise ValueError(f"non-finite intrinsics: {path}")
    return intrinsics


def scale_intrinsics(
    intrinsics: np.ndarray,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    output = np.asarray(intrinsics, dtype=np.float32).copy()
    output[:, 0, :] *= output_width / source_width
    output[:, 1, :] *= output_height / source_height
    output[:, 2, :] = (0.0, 0.0, 1.0)
    return output


def rot6d_to_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    first = values[:, :3]
    second_raw = values[:, 3:6]
    first_norm = np.linalg.norm(first, axis=1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("degenerate first rot6d column")
    first = first / first_norm
    second = second_raw - np.sum(first * second_raw, axis=1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("degenerate second rot6d column")
    second = second / second_norm
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1).astype(np.float32)


def gripper_colors(grip: np.ndarray, palette, mode: str) -> np.ndarray:
    values = np.clip(np.asarray(grip, dtype=np.float32), 0.0, 1.0)
    if mode == "legacy_35_120":
        coordinate = (values * 85.0 + 35.0) / 120.0
    elif mode == "direct_0_1":
        coordinate = values
    else:
        raise ValueError(f"unsupported gripper color mode: {mode}")
    return np.rint(np.asarray(palette(coordinate)[:, :3]) * 255.0).astype(np.uint8)


def project_points(points: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected = (intrinsic @ points.T).T
    depth = projected[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = projected[:, :2] / depth[:, None]
    return uv, depth


def marker_radii(
    distance: np.ndarray,
    radius_near_m: float = DEFAULT_RADIUS_NEAR_M,
    radius_far_m: float = DEFAULT_RADIUS_FAR_M,
    radius_min_px: float = DEFAULT_RADIUS_MIN_PX,
    radius_max_px: float = DEFAULT_RADIUS_MAX_PX,
) -> np.ndarray:
    values = np.asarray(distance, dtype=np.float32)
    coordinate = np.clip((radius_far_m - values) / (radius_far_m - radius_near_m), 0.0, 1.0)
    return np.maximum(radius_min_px, radius_max_px * coordinate)


def rasterized_marker_radii(
    distance: np.ndarray,
    radius_near_m: float = DEFAULT_RADIUS_NEAR_M,
    radius_far_m: float = DEFAULT_RADIUS_FAR_M,
    radius_min_px: float = DEFAULT_RADIUS_MIN_PX,
    radius_max_px: float = DEFAULT_RADIUS_MAX_PX,
) -> np.ndarray:
    return np.rint(
        marker_radii(
            distance,
            radius_near_m,
            radius_far_m,
            radius_min_px,
            radius_max_px,
        )
    ).astype(np.int32)


def render_chunk(
    eef: np.ndarray,
    intrinsics: np.ndarray,
    height: int,
    width: int,
    tool_offset: np.ndarray,
    gripper_color_mode: str,
    radius_near_m: float = DEFAULT_RADIUS_NEAR_M,
    radius_far_m: float = DEFAULT_RADIUS_FAR_M,
    radius_min_px: float = DEFAULT_RADIUS_MIN_PX,
    radius_max_px: float = DEFAULT_RADIUS_MAX_PX,
) -> np.ndarray:
    source = np.asarray(eef, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] != EEF_DIM:
        raise ValueError(f"absolute head EEF must be (T,{EEF_DIM}), got {source.shape}")
    if not np.isfinite(source).all():
        raise ValueError("absolute head EEF contains NaN or inf")
    grips = source[:, (9, 19)]
    if np.any(grips < -1e-5) or np.any(grips > 1.00001):
        raise ValueError(f"gripper must use 0=closed,1=open in [0,1], got [{grips.min()}, {grips.max()}]")

    positions = (source[:, 0:3], source[:, 10:13])
    rotations = (rot6d_to_matrix(source[:, 3:9]), rot6d_to_matrix(source[:, 13:19]))
    colors = (
        gripper_colors(source[:, 9], cm.Greens, gripper_color_mode),
        gripper_colors(source[:, 19], cm.Reds, gripper_color_mode),
    )
    axis_colors = (LEFT_AXIS_COLORS, RIGHT_AXIS_COLORS)
    points_by_arm = []
    radii = []
    for position, rotation in zip(positions, rotations, strict=True):
        base = position + np.einsum("tij,j->ti", rotation, tool_offset)
        axes = np.stack((rotation[:, :, 0], rotation[:, :, 1], rotation[:, :, 2]), axis=1)
        points_by_arm.append(np.concatenate((base[:, None], base[:, None] + axes * AXIS_LENGTH_M), axis=1))
        distance = np.linalg.norm(position, axis=1)
        radii.append(
            rasterized_marker_radii(
                distance,
                radius_near_m,
                radius_far_m,
                radius_min_px,
                radius_max_px,
            )
        )

    output = np.full((len(source), height, width, 3), BACKGROUND, dtype=np.uint8)
    projected = []
    valid_origins = []
    for points in points_by_arm:
        arm_uv = []
        arm_valid = []
        for frame in range(len(source)):
            uv, depth = project_points(points[frame], intrinsics[frame])
            arm_uv.append(uv)
            arm_valid.append(
                bool(
                    np.isfinite(uv[0]).all()
                    and depth[0] > 1e-6
                    and 0 <= uv[0, 0] < width
                    and 0 <= uv[0, 1] < height
                )
            )
        projected.append(arm_uv)
        valid_origins.append(arm_valid)

    for frame, canvas in enumerate(output):
        for arm in range(2):
            if not valid_origins[arm][frame]:
                continue
            origin = tuple(np.rint(projected[arm][frame][0]).astype(int))
            radius = int(radii[arm][frame])
            if radius > 0:
                cv2.circle(canvas, origin, radius, tuple(map(int, colors[arm][frame])), -1)
        for axis in range(3):
            for arm in range(2):
                if not valid_origins[arm][frame]:
                    continue
                uv = projected[arm][frame]
                if not np.isfinite(uv[axis + 1]).all():
                    continue
                origin = tuple(np.rint(uv[0]).astype(int))
                endpoint = tuple(np.rint(uv[axis + 1]).astype(int))
                cv2.line(
                    canvas,
                    origin,
                    endpoint,
                    axis_colors[arm][axis],
                    LINE_WIDTH_PX,
                )
    return output


def video_info(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        frames = stream.frames or sum(1 for _ in container.decode(video=0))
        if not frames or not rate or rate <= 0:
            raise ValueError(f"Missing video frames or frame rate in {path}")
        return frames, stream.width, stream.height, rate


def delta_actions(eef):
    """Convert absolute camera-frame poses into the training reader's padded actions."""
    out = np.zeros_like(eef, dtype=np.float32)
    for i in (0, 10):
        rotations = rot6d_to_matrix(eef[:, i + 3 : i + 9])
        delta = rotations[1:] @ rotations[:-1].transpose(0, 2, 1)
        out[:-1, i : i + 3] = np.diff(eef[:, i : i + 3], axis=0)
        out[:-1, i + 3 : i + 9] = delta[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
        out[:-1, i + 9] = eef[1:, i + 9]
    return out


def render_video(video, camera, eef_path, output, tool_offset):
    frames, width, height, rate = video_info(video)
    if output.exists():
        raise FileExistsError(output)
    eef = np.load(eef_path, allow_pickle=False, mmap_mode="r")
    if eef.shape != (frames, EEF_DIM):
        raise ValueError(f"Expected {frames} absolute EEF rows of width 20, got {eef.shape}")
    offset = np.asarray(tool_offset, dtype=np.float32)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Expected a finite XYZ tool offset in metres")
    k = load_intrinsics(camera, frames)
    if np.any(k[:, (0, 1), (0, 1)] <= 10):
        raise ValueError("Use positive focal lengths in source pixels, not normalized intrinsics")
    k = scale_intrinsics(k, width, height, 832, 480)
    mode = "legacy_35_120"
    comment = (
        f"{RENDERER_VERSION};color={mode};resize_mode=stretch;tool_offset_xyz_m={','.join(map(str, offset))}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "control.mp4"
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            "832x480",
            "-r",
            str(rate),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            "-metadata",
            f"comment={comment}",
            str(path),
        ]
        visible = False
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for start in range(0, frames, 32):
                s = slice(start, start + 32)
                rgb = render_chunk(eef[s], k[s], 480, 832, offset, mode)
                visible |= bool(np.any(rgb != BACKGROUND))
                process.stdin.write(rgb.tobytes())
        if process.returncode:
            raise RuntimeError(f"FFmpeg failed with exit code {process.returncode}")
        if not visible:
            raise ValueError("No visible grippers. Check camera-frame EEF poses, intrinsics and offset.")
        if video_info(path) != (frames, 832, 480, rate):
            raise ValueError("Rendered action map does not match the source timing or target size")
        path.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "camera", "eef", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tool-offset", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    render_video(args.video, args.camera, args.eef, args.output, args.tool_offset)
    print(args.output)


if __name__ == "__main__":
    main()

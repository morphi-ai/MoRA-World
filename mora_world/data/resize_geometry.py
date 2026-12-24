"""Half-pixel resize geometry for reference RGB and action maps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

VALID_RESIZE_MODES = ("stretch",)


@dataclass(frozen=True)
class ResizeGeometry:
    source_height: int
    source_width: int
    target_height: int
    target_width: int
    mode: str
    resize_height: int
    resize_width: int
    crop_top: int
    crop_left: int
    scale_x: float
    scale_y: float
    translation_x: float
    translation_y: float
    pixel_center_convention: str

    @property
    def affine(self) -> np.ndarray:
        return np.asarray(
            [
                [self.scale_x, 0.0, self.translation_x],
                [0.0, self.scale_y, self.translation_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["affine"] = self.affine.tolist()
        return result


def normalize_resize_mode(mode: str) -> str:
    value = str(mode).strip().lower()
    if value not in VALID_RESIZE_MODES:
        raise ValueError(f"resize mode must be one of {VALID_RESIZE_MODES}, got {mode!r}")
    return value


def centered_intrinsic_from_x_fov(
    source_hw: tuple[int, int] | list[int],
    x_fov_degrees: float,
    *,
    fy_equals_fx: bool = True,
) -> np.ndarray:
    """Build a virtual centered pinhole K when only horizontal FOV is known."""

    source_height, source_width = _validate_hw(source_hw, "source_hw")
    x_fov = float(x_fov_degrees)
    if not 0.0 < x_fov < 180.0:
        raise ValueError(f"x_fov_degrees must be in (0,180), got {x_fov_degrees}")
    fx = (source_width * 0.5) / np.tan(np.deg2rad(x_fov * 0.5))
    fy = fx if fy_equals_fx else fx
    return np.asarray(
        [
            [fx, 0.0, source_width * 0.5],
            [0.0, fy, source_height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def horizontal_fov_from_intrinsic(
    intrinsic,
    width: int,
) -> float:
    """Return the horizontal FOV represented by a pixel-space pinhole K."""

    values = np.asarray(intrinsic)
    if values.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsic must end in (3,3), got {values.shape}")
    k = values.reshape(-1, 3, 3)[0]
    fx = abs(float(k[0, 0]))
    if fx <= 0.0:
        raise ValueError(f"intrinsic fx must be positive, got {k[0, 0]}")
    cx = float(k[0, 2])
    return float(np.rad2deg(np.arctan2(cx + 0.5, fx) + np.arctan2(float(width) - cx - 0.5, fx)))


def resize_x_fov_for_mode(
    x_fov_degrees: float,
    source_hw: tuple[int, int] | list[int],
    target_hw: tuple[int, int] | list[int],
    mode: str = "stretch",
    *,
    pixel_center_convention: str | None = None,
) -> float:
    """Transform pinhole field of view using the same pixel centers as RGB."""
    convention = pixel_center_convention or "half_pixel"
    intrinsic = centered_intrinsic_from_x_fov(source_hw, x_fov_degrees)
    intrinsic = resize_intrinsics(
        intrinsic,
        source_hw,
        target_hw,
        mode,
        pixel_center_convention=convention,
    )
    return horizontal_fov_from_intrinsic(intrinsic, int(target_hw[1]))


def _validate_hw(value: tuple[int, int] | list[int], name: str) -> tuple[int, int]:
    if len(value) != 2:
        raise ValueError(f"{name} must be (height,width), got {value!r}")
    height, width = (int(value[0]), int(value[1]))
    if height <= 0 or width <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return height, width


def compute_resize_geometry(
    source_hw: tuple[int, int] | list[int],
    target_hw: tuple[int, int] | list[int],
    mode: str = "stretch",
    *,
    pixel_center_convention: str = "half_pixel",
) -> ResizeGeometry:
    """Match bilinear interpolation with align_corners=False."""
    source_height, source_width = _validate_hw(source_hw, "source_hw")
    target_height, target_width = _validate_hw(target_hw, "target_hw")
    mode = normalize_resize_mode(mode)
    if pixel_center_convention != "half_pixel":
        raise ValueError("Reference inputs require half-pixel alignment")
    resize_height, resize_width = target_height, target_width
    crop_left = crop_top = 0
    scale_x, scale_y = target_width / source_width, target_height / source_height
    translation_x, translation_y = (scale_x - 1) * 0.5, (scale_y - 1) * 0.5
    return ResizeGeometry(
        source_height=source_height,
        source_width=source_width,
        target_height=target_height,
        target_width=target_width,
        mode=mode,
        resize_height=resize_height,
        resize_width=resize_width,
        crop_top=crop_top,
        crop_left=crop_left,
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        translation_x=float(translation_x),
        translation_y=float(translation_y),
        pixel_center_convention=pixel_center_convention,
    )


def transform_intrinsics(
    intrinsic,
    geometry: ResizeGeometry,
):
    """Apply the image affine to one or more pinhole intrinsic matrices."""

    shape = tuple(intrinsic.shape)
    if len(shape) < 2 or shape[-2:] != (3, 3):
        raise ValueError(f"intrinsic must end in [3,3], got {shape}")

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.is_tensor(intrinsic):
        result = intrinsic.clone()
        result[..., 0, :] = result[..., 0, :] * geometry.scale_x + result[..., 2, :] * geometry.translation_x
        result[..., 1, :] = result[..., 1, :] * geometry.scale_y + result[..., 2, :] * geometry.translation_y
        result[..., 2, :] = result[..., 2, :].new_tensor((0.0, 0.0, 1.0))
        return result

    result = np.array(intrinsic, copy=True)
    result[..., 0, :] = result[..., 0, :] * geometry.scale_x + result[..., 2, :] * geometry.translation_x
    result[..., 1, :] = result[..., 1, :] * geometry.scale_y + result[..., 2, :] * geometry.translation_y
    result[..., 2, :] = np.asarray((0.0, 0.0, 1.0), dtype=result.dtype)
    return result


def resize_intrinsics(
    intrinsic,
    source_hw: tuple[int, int] | list[int],
    target_hw: tuple[int, int] | list[int],
    mode: str = "stretch",
    *,
    pixel_center_convention: str = "half_pixel",
):
    geometry = compute_resize_geometry(
        source_hw,
        target_hw,
        mode,
        pixel_center_convention=pixel_center_convention,
    )
    return transform_intrinsics(intrinsic, geometry)


def resize_frames_numpy(
    frames: np.ndarray,
    target_hw: tuple[int, int] | list[int],
    mode: str = "stretch",
    *,
    interpolation: str = "bilinear",
) -> np.ndarray:
    """Resize uint8 THWC frames with the same resize geometry."""

    source = np.asarray(frames)
    if source.ndim != 4 or source.shape[-1] != 3:
        raise ValueError(f"frames must have shape [T,H,W,3], got {source.shape}")
    if source.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {source.dtype}")
    geometry = compute_resize_geometry(
        (source.shape[1], source.shape[2]),
        target_hw,
        mode,
        pixel_center_convention="half_pixel",
    )
    if (
        source.shape[1] == geometry.target_height
        and source.shape[2] == geometry.target_width
        and mode == "stretch"
    ):
        return source

    import torch
    import torch.nn.functional as F

    tensor = torch.from_numpy(source).float().permute(0, 3, 1, 2)
    torch_mode = "bilinear" if interpolation == "bilinear" else interpolation
    tensor = F.interpolate(
        tensor,
        size=(geometry.resize_height, geometry.resize_width),
        mode=torch_mode,
        align_corners=False if torch_mode in {"bilinear", "bicubic"} else None,
    )
    tensor = tensor.clamp(0, 255).round().to(torch.uint8)
    return tensor.permute(0, 2, 3, 1).contiguous().numpy()

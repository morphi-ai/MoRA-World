"""Geometry for the W6/M5 field-of-view retrieval score."""

from __future__ import annotations

from typing import Any

import numpy as np


def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    if name == "pose":
        if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError("pose must be homogeneous global c2w")
        rotation = result[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
            raise ValueError("pose rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-3):
            raise ValueError("pose rotation must have determinant +1")
    else:
        if result[0, 0] <= 0 or result[1, 1] <= 0:
            raise ValueError("K focal lengths must be positive")
        if not np.allclose(result[2], [0, 0, 1], atol=1e-7):
            raise ValueError("K must use pinhole homogeneous coordinates")
        if abs(np.linalg.det(result)) < 1e-12:
            raise ValueError("K must be invertible")
    result.setflags(write=False)
    return result


def _size(value: Any) -> tuple[int, int]:
    if len(value) != 2 or any(int(v) != v or v <= 0 for v in value):
        raise ValueError("image_size must be positive integer (height, width)")
    return int(value[0]), int(value[1])


def sample_frustum(
    pose: Any,
    K: Any,
    image_size: tuple[int, int],
    near: float,
    far: float,
    grid: tuple[int, int, int] = (5, 7, 5),
) -> np.ndarray:
    """Stratified deterministic samples, approximately uniform in 3D volume."""
    pose = _matrix(pose, (4, 4), "pose")
    K = _matrix(K, (3, 3), "K")
    height, width = _size(image_size)
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        raise ValueError("require finite 0 < near < far")
    if len(grid) != 3 or any(int(v) != v or v <= 0 for v in grid):
        raise ValueError("grid must contain three positive integers")
    ny, nx, nz = map(int, grid)
    y = (np.arange(ny) + 0.5) * height / ny
    x = (np.arange(nx) + 0.5) * width / nx
    yy, xx = np.meshgrid(y, x, indexing="ij")
    pixels = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=-1)
    rays = pixels @ np.linalg.inv(K).T
    # A pinhole frustum's cross-section scales with z**2.
    z = (near**3 + (np.arange(nz) + 0.5) / nz * (far**3 - near**3)) ** (1 / 3)
    camera_points = (rays[None] * z[:, None, None]).reshape(-1, 3)
    return camera_points @ pose[:3, :3].T + pose[:3, 3]

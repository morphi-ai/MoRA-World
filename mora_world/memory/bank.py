"""Vectorized visibility scoring on prefiltered observed entries only."""

import math

import numpy as np

from mora_world.memory.geometry import _size, sample_frustum


def _prepare(candidates, image_size, near, far):
    height, width = _size(image_size)
    p = np.asarray([e["pose"] for e in candidates], dtype=np.float64)
    k = np.asarray([e["K"] for e in candidates], dtype=np.float64)
    if p.shape != (len(candidates), 4, 4) or k.shape != (len(candidates), 3, 3):
        raise ValueError("Incorrect camera shape")
    if not np.isfinite(p).all() or not np.isfinite(k).all():
        raise ValueError("Nonfinite camera")
    rot = p[:, :3, :3]
    if (
        not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=2e-3)
        or not np.allclose(np.linalg.det(rot), 1.0, atol=2e-3)
    ):
        raise ValueError("Invalid c2w pose")
    if (
        (k[:, 0, 0] <= 0).any()
        or (k[:, 1, 1] <= 0).any()
        or not np.allclose(k[:, 2], [0, 0, 1], atol=1e-7)
        or (np.abs(np.linalg.det(k)) < 1e-12).any()
    ):
        raise ValueError("Invalid camera intrinsics")
    # Match the original 5x7x5 grid and operation order. Batch only over candidates.
    yy, xx = np.meshgrid((np.arange(5) + 0.5) * height / 5, (np.arange(7) + 0.5) * width / 7, indexing="ij")
    pix = np.stack((xx.ravel(), yy.ravel(), np.ones(xx.size)), axis=-1)
    rays = pix @ np.linalg.inv(k).transpose(0, 2, 1)
    z = (near**3 + (np.arange(5) + 0.5) / 5 * (far**3 - near**3)) ** (1 / 3)
    points = (rays[:, None, :, :] * z[None, :, None, None]).reshape(len(p), -1, 3)
    centers = p[:, None, :3, 3]
    clouds = points @ rot.transpose(0, 2, 1) + centers

    def hits(points, indices):
        xyz = (points - centers[indices]) @ rot[indices]
        z = xyz[..., 2]
        screen = xyz @ k[indices].swapaxes(-1, -2)
        den = np.where(np.abs(screen[..., 2]) > 1e-12, screen[..., 2], 1e-12)
        u, v = screen[..., 0] / den, screen[..., 1] / den
        return (
            (z >= near - 1e-8) & (z <= far + 1e-8) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        ).mean(-1)

    return hits, clouds


def select(
    entries,
    query_poses,
    query_K,
    *,
    image_size,
    current_frame,
    observed_cutoff,
    history_start,
    fps,
    policy="fov_time",
    read_k=4,
    min_overlap=0.05,
    time_weight=0.05,
    time_tau=30.0,
    near=0.1,
    far=5.0,
):
    if policy not in ("none", "fov_time"):
        raise ValueError("Unknown retrieval policy")
    if not 0 <= read_k <= 5 or fps <= 0 or time_tau <= 0 or not 0 <= time_weight <= 0.25:
        raise ValueError("Invalid Memory retrieval parameters")
    if observed_cutoff > current_frame:
        raise ValueError("Observed prefix reaches future")
    if history_start > current_frame:
        raise ValueError("History starts after query")
    candidates = []
    for e in entries:
        if e["frame"] >= observed_cutoff:
            raise ValueError("Bank contains post-cut observation")
        if e.get("available_end", e["frame"] + 1) > observed_cutoff:
            raise ValueError("Bank block crosses observed cutoff")
        if e["frame"] < history_start and e.get("available_end", e["frame"] + 1) <= history_start:
            candidates.append(e)
    if policy == "none":
        return [], []
    if not candidates:
        return [], []
    queries = np.asarray(query_poses)
    ks = np.asarray(query_K)
    if queries.shape[0] != ks.shape[0] or not len(queries):
        raise ValueError("Empty/misaligned query cameras")
    query_clouds = [sample_frustum(q, k, image_size, near, far) for q, k in zip(queries, ks)]
    hits, clouds = _prepare(candidates, image_size, near, far)
    count = len(candidates)
    # Bound projection temporaries even for long trajectories.
    groups = [slice(i, min(i + 256, count)) for i in range(0, count, 256)]
    ov = np.stack([np.concatenate([hits(points, g) for g in groups]) for points in query_clouds])
    allowed = ov.max(axis=0) >= min_overlap
    overlap = ov.mean(axis=0)
    redundancy = np.zeros(count)
    covered = np.zeros(len(queries))
    # Keep original input precision for the translation distances and tie breaking.
    distance = np.zeros(count)
    temporal = np.zeros(count)
    age = np.zeros(count)
    for i in np.flatnonzero(allowed):
        e = candidates[i]
        distance[i] = float(min(np.linalg.norm(e["pose"][:3, 3] - q[:3, 3]) for q in queries) / far)
        age[i] = (current_frame - e["frame"]) / fps
        if policy == "fov_time":
            temporal[i] = time_weight * math.exp(-age[i] / time_tau)
    chosen = []
    trace = []
    best = None
    while allowed.any() and len(chosen) < read_k:
        if best is not None:
            for g in groups:
                redundancy[g] = np.maximum(
                    redundancy[g], np.minimum(hits(clouds[g], best), hits(clouds[best], g))
                )
        gain = np.maximum(covered[:, None], ov).mean(axis=0) - covered.mean()
        scores = gain + 0.25 * overlap - 0.05 * np.minimum(distance, 1) - 0.20 * redundancy + temporal
        peak = scores[allowed].max()
        best = int(
            max(
                np.flatnonzero(allowed & (scores == peak)),
                key=lambda i: (candidates[i]["frame"], candidates[i]["id"]),
            )
        )
        e = candidates[best]
        detail = dict(
            id=e["id"],
            frame=int(e["frame"]),
            score=float(scores[best]),
            coverage_gain=float(gain[best]),
            overlap=float(overlap[best]),
            redundancy=float(redundancy[best]),
            age_seconds=float(age[best]),
            time_bonus=float(temporal[best]),
            policy=policy,
        )
        for key in ("latent_index", "available_end", "block_start"):
            if key in e:
                detail[key] = int(e[key])
        chosen.append(e)
        trace.append(detail)
        allowed[best] = False
        covered = np.maximum(covered, ov[:, best])
    return chosen, trace

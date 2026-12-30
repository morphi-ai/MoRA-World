"""Camera-frame EEFs. Each hand stores XYZ, rotation columns 1 and 2, then openness."""

import numpy as np


def rot6d_to_matrix(v):
    a1, a2 = v[..., :3], v[..., 3:]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def matrix_to_rot6d(m):
    return np.concatenate((m[..., :, 0], m[..., :, 1]), axis=-1)


def make_transform(xyz, rot6d):
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot6d_to_matrix(np.asarray(rot6d, dtype=np.float32))
    m[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return m


POS_DIMS = np.array([0, 1, 2, 10, 11, 12])


def poses_to_deltas(poses):
    """poses: (T,20) absolute [xyz, rot6d, gripper] per side -> (T-1,20) deltas."""
    poses = np.asarray(poses, dtype=np.float32)
    out = np.zeros((len(poses) - 1, 20), dtype=np.float32)
    for off in (0, 10):
        R = rot6d_to_matrix(poses[:, off + 3 : off + 9])
        d = R[1:] @ np.swapaxes(R[:-1], -1, -2)
        out[:, off : off + 3] = poses[1:, off : off + 3] - poses[:-1, off : off + 3]
        out[:, off + 3 : off + 9] = matrix_to_rot6d(d)
        out[:, off + 9] = poses[1:, off + 9]
    return out


def deltas_to_poses(deltas, p0=None, R0=None, g0=None):
    """Inverse of poses_to_deltas: integrate deltas into absolute poses."""
    deltas = np.asarray(deltas, dtype=np.float32)
    T = len(deltas) + 1
    poses = np.zeros((T, 20), dtype=np.float32)
    for off in (0, 10):
        p = (
            np.zeros(3, dtype=np.float32)
            if p0 is None
            else np.asarray(p0[off // 10], dtype=np.float32)
        )
        R = (
            np.eye(3, dtype=np.float32)
            if R0 is None
            else np.asarray(R0[off // 10], dtype=np.float32)
        )
        g = 0.0 if g0 is None else float(g0[off // 10])
        poses[0, off : off + 3] = p
        poses[0, off + 3 : off + 9] = matrix_to_rot6d(R)
        poses[0, off + 9] = g
        for t in range(len(deltas)):
            p = p + deltas[t, off : off + 3]
            R = rot6d_to_matrix(deltas[t, off + 3 : off + 9]) @ R
            g = deltas[t, off + 9]
            poses[t + 1, off : off + 3] = p
            poses[t + 1, off + 3 : off + 9] = matrix_to_rot6d(R)
            poses[t + 1, off + 9] = g
    return poses

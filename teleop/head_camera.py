"""Head pose conditioning in metres, OpenCV axes, camera-to-session transforms.

The session frame is the first image's camera frame. The relay keeps arm targets in the current
camera frame. camera_hands is available for fixed-frame sources.
No image capture, future-pose prediction, or extra model forward is required.
"""

import math

import numpy as np

from . import action_codec as C
from .motion_filter import bounded, rotation, rotvec, valid_hand

FRAME_INDICES = np.array(
    [b + o for b in range(0, 73, 17) for o in (0, 1, 5, 9, 13) if b + o < 73]
)


def valid_transform(value):
    try:
        v = np.asarray(value, dtype=np.float32)
        return (
            v.shape == (4, 4)
            and np.isfinite(v).all()
            and np.allclose(v[3], [0, 0, 0, 1], atol=1e-5)
            and np.allclose(v[:3, :3].T @ v[:3, :3], np.eye(3), atol=2e-3)
            and abs(np.linalg.det(v[:3, :3]) - 1) < 2e-3
        )
    except (ValueError, TypeError):
        return False


def head_transform(head, frame="world"):
    if frame != "world" or not isinstance(head, dict) or not head.get("tracked", True):
        return None
    try:
        hand = np.r_[head.get("xyz_m", []), head.get("rotation_6d", []), 1.0]
        if not valid_hand(hand):
            return None
        return C.make_transform(hand[:3], hand[3:9])
    except (ValueError, TypeError):
        return None


def inverse(t):
    out = np.zeros_like(t)
    out[..., :3, :3] = np.swapaxes(t[..., :3, :3], -1, -2)
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", out[..., :3, :3], t[..., :3, 3])
    out[..., 3, 3] = 1
    return out


def interpolate_camera(a, b, weight):
    out = np.eye(4, dtype=np.float32)
    out[:3, 3] = (1 - weight) * a[:3, 3] + weight * b[:3, 3]
    out[:3, :3] = rotation(weight * rotvec(b[:3, :3] @ a[:3, :3].T)) @ a[:3, :3]
    return out


def camera_views(cameras):
    """Training's FP32 relative SE(3), using H3's exact 0,1,5,9,13 sampling."""
    selected = np.asarray(cameras, np.float32)[FRAME_INDICES]
    relative = inverse(selected[:1])[0] @ selected
    relative[0] = np.eye(4, dtype=np.float32)
    return inverse(relative)


def camera_hands(poses, cameras):
    """Fixed session-frame EEF poses -> per-frame camera-frame EEF poses."""
    out = np.asarray(poses, np.float32).copy()
    views = inverse(np.asarray(cameras, np.float32))
    for off in (0, 10):
        out[:, off : off + 3] = (
            np.einsum("nij,nj->ni", views[:, :3, :3], poses[:, off : off + 3])
            + views[:, :3, 3]
        )
        out[:, off + 3 : off + 9] = C.matrix_to_rot6d(
            views[:, :3, :3] @ C.rot6d_to_matrix(poses[:, off + 3 : off + 9])
        )
    return out


class HeadController:
    """Relative head control; invalid tracking requires explicit re-alignment.

    Recenter/hold never resets the commanded camera to the first-frame camera.
    The raw-to-model basis is frozen with the reference, even if the hands rebase.
    """

    def __init__(self, scale=0.5, radius=None, angle_degrees=None):
        # radius / angle_degrees: optional range limit around the first-frame camera (metres /
        # degrees); None = unlimited
        self.scale, self.radius = scale, radius
        self.angle = None if angle_degrees is None else math.radians(angle_degrees)
        self.held = False
        self.recenter()

    def recenter(self, target=None):
        self.pose = (
            np.eye(4, dtype=np.float32)
            if target is None
            else np.asarray(target, np.float32).copy()
        )
        self.origin = self.basis = self.previous = self.last_t = None
        self.blocked = False
        self.limited = False

    def hold(self, held):
        self.held = bool(held)
        self.origin = self.previous = self.last_t = None

    def update(self, sample, basis):
        t = sample["t"]
        if t == self.last_t:
            return self.pose.copy()
        raw = head_transform(sample.get("head"), sample.get("frame"))
        dt = None if self.last_t is None else t - self.last_t
        self.last_t = t
        if raw is None or (dt is not None and not 0 < dt <= 0.25):
            self.blocked = True
        if raw is not None and self.previous is not None and dt is not None and dt > 0:
            jump = np.linalg.norm(raw[:3, 3] - self.previous[:3, 3]) > min(
                0.12, 0.03 + 2 * dt
            ) or np.linalg.norm(rotvec(raw[:3, :3] @ self.previous[:3, :3].T)) > min(
                math.pi / 2, math.radians(15 + 720 * dt)
            )
            self.blocked = bool(self.blocked or jump)
        self.previous = raw
        if self.held or self.blocked or raw is None:
            return self.pose.copy()
        if self.origin is None:
            self.origin, self.target, self.basis = (
                raw.copy(),
                self.pose.copy(),
                np.asarray(basis).copy(),
            )
        delta = self.scale * (self.basis @ (raw[:3, 3] - self.origin[:3, 3]))
        p = self.target[:3, 3] + delta
        r = (
            self.basis
            @ raw[:3, :3]
            @ self.origin[:3, :3].T
            @ self.basis.T
            @ self.target[:3, :3]
        )
        rv = rotvec(r)
        self.limited = (
            self.radius is not None and np.linalg.norm(p) > self.radius
        ) or (self.angle is not None and np.linalg.norm(rv) > self.angle)
        self.pose[:3, 3] = p if self.radius is None else bounded(p, self.radius)
        self.pose[:3, :3] = rotation(
            rv if self.angle is None else bounded(rv, self.angle)
        )
        return self.pose.copy()


def stick_axes(inputs):
    """Validated PICO axes in left/right order, with +Y for a stick pushed up."""
    try:
        axes = np.array([(hand["sx"], hand["sy"]) for hand in inputs], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return (
        np.clip(axes, -1, 1)
        if axes.shape == (2, 2) and np.isfinite(axes).all()
        else None
    )


class JoystickController:
    """Integrate translation in the session's level plane and look in yaw/pitch."""

    def __init__(self, speed=0.12, angular_speed=math.pi / 4, deadzone=0.15):
        self.speed, self.angular_speed, self.deadzone = speed, angular_speed, deadzone
        self.held = False
        self.down = np.array([0.0, 1.0, 0.0])
        self.recenter()

    def recenter(self, target=None, down=None):
        self.pose = np.eye(4) if target is None else np.array(target, dtype=np.float64)
        if down is not None:
            self.down = down / np.linalg.norm(down)
        self.last_t = None

    def hold(self, held):
        self.held = held
        self.last_t = None

    def control_axes(self, axes):
        """Apply the radial dead zone and scale each stick to unit magnitude."""
        magnitude = np.linalg.norm(axes, axis=1)
        gain = np.clip(
            (magnitude - self.deadzone) / (1 - self.deadzone), 0.0, 1.0
        ) / np.maximum(magnitude, 1e-12)
        return axes * gain[:, None]

    def update(self, t, axes):
        if t == self.last_t:
            return self.pose.copy()
        dt = 0 if self.last_t is None else t - self.last_t
        self.last_t = t if axes is not None and not self.held else None
        if self.last_t is None or not 0 < dt <= 0.25:
            return self.pose.copy()

        (yaw, look_up), (strafe, forward) = self.control_axes(axes)
        if not (yaw or look_up or strafe or forward):
            return self.pose.copy()

        orient = (
            rotation(self.down * (yaw * self.angular_speed * dt)) @ self.pose[:3, :3]
        )
        right = np.cross(self.down, orient[:, 2])
        if np.linalg.norm(right) < 1e-8:
            right = orient[:, 0] - np.dot(orient[:, 0], self.down) * self.down
        right /= np.linalg.norm(right)
        level_forward = np.cross(right, self.down)
        elevation = math.atan2(
            -np.dot(self.down, orient[:, 2]), np.dot(level_forward, orient[:, 2])
        )
        limit = math.radians(80)
        pitch_step = float(
            np.clip(
                look_up * self.angular_speed * dt,
                min(-limit - elevation, 0.0),
                max(limit - elevation, 0.0),
            )
        )
        self.pose[:3, :3] = rotation(right * pitch_step) @ orient
        self.pose[:3, 3] += (right * strafe + level_forward * forward) * (
            self.speed * dt
        )
        return self.pose.copy()


class CameraLimiter:
    """One causal SO(3) limiter on the same frame grid as the hands."""

    def __init__(
        self, pose=None, speed=0.12, angular_speed=math.pi / 4, *, incremental=False
    ):
        self.pose = np.eye(4, dtype=np.float32) if pose is None else pose.copy()
        self.speed, self.angular_speed = speed, angular_speed
        self.incremental = incremental
        self.previous = self.pose.copy()

    def rebase(self):
        self.previous = None

    def advance(self, target, dt):
        if valid_transform(target):
            before = self.previous if self.incremental else self.pose
            if before is not None and not np.array_equal(before, target):
                step = target[:3, 3] - before[:3, 3]
                turn = rotvec(target[:3, :3] @ before[:3, :3].T)
                self.pose[:3, 3] += bounded(step, self.speed * dt)
                self.pose[:3, :3] = (
                    rotation(bounded(turn, self.angular_speed * dt)) @ self.pose[:3, :3]
                )
            if self.incremental:
                self.previous = target.copy()
        return self.pose.copy()

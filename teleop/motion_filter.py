"""Causal controller gating and bounded model-frame motion (NumPy only)."""

import math

import numpy as np

from . import action_codec as C


def bounded(v, limit):
    """Clamp vector v to length limit. A non-positive limit means no workspace bound
    (work with the controller's own range instead of a sphere around the anchor)."""
    v = np.asarray(v, dtype=np.float64)
    if not (limit > 0):
        return v
    return v * min(1.0, limit / max(float(np.linalg.norm(v)), 1e-12))


def valid_hand(hand):
    h = np.asarray(hand)
    if h.shape != (10,) or not np.isfinite(h).all() or np.max(np.abs(h[:3])) > 100:
        return False
    a, b = h[3:6], h[6:9]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return bool(0.5 < na < 1.5 and 0.5 < nb < 1.5 and abs(np.dot(a, b)) < 0.5 * na * nb)


def rotvec(r):
    """SO(3) logarithm, including rotations near pi."""
    angle = math.acos(float(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-6:
        return skew / 2
    if math.pi - angle < 1e-4:
        values, vectors = np.linalg.eigh((r + r.T) / 2)
        axis = vectors[:, np.argmax(values)]
        if np.dot(axis, skew) < 0:
            axis = -axis
        return angle * axis
    return skew * (angle / (2 * math.sin(angle)))


def rotation(v):
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(v) / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def interpolate(a, b, weight):
    out = (1 - weight) * a + weight * b
    for off in (0, 10):
        r0 = C.rot6d_to_matrix(a[off + 3 : off + 9])
        r1 = C.rot6d_to_matrix(b[off + 3 : off + 9])
        out[off + 3 : off + 9] = C.matrix_to_rot6d(
            rotation(weight * rotvec(r1 @ r0.T)) @ r0
        )
    return out.astype(np.float32)


class RelativeController:
    """Each grip acts as a clutch; tracking discontinuities require release/regrip.

    update receives unscaled poses in a fixed model-oriented coordinate frame.
    It never predicts motion. Only the trigger controls gripper opening.
    """

    def __init__(self, scale=0.5, radius=0.35, rot_gain=1.0):
        # rot_gain: wrist rotation of a clutch stroke is scaled by this (1 = 1:1)
        self.scale, self.radius, self.rot_gain = scale, radius, float(rot_gain)
        self.rejected = [0, 0]
        self.reset(None)

    def reset(self, target):
        self.pose = (
            None if target is None else np.asarray(target, dtype=np.float64).copy()
        )
        self.home = None if self.pose is None else self.pose.copy()
        self.ref = [None, None]
        self.previous = [None, None]
        self.active = [False, False]
        self.blocked = [False, False]
        self.last_t = None

    def update(self, t, poses, inputs, tracked, view=None):
        """view: optional 3x3 rotation, camera -> pose frame. Each clutch stroke freezes the view
        at the press and maps the hand's motion into that camera frame ("push right" = right in
        the picture). None = identity (the pose frame itself)."""
        if self.pose is None:
            raise ValueError("Controller must be anchored before processing")
        if self.last_t is not None and t == self.last_t:
            return self.pose.astype(np.float32)
        dt = 1 / 45 if self.last_t is None else t - self.last_t
        gap = dt <= 0 or dt > 0.25
        self.last_t = t
        for i, off in enumerate((0, 10)):
            hand = np.asarray(poses[off : off + 10], dtype=np.float64)
            controls = inputs[i] or {}
            grip = controls.get("g", -1)
            grip = (
                float(grip)
                if isinstance(grip, (int, float)) and np.isfinite(grip) and grip >= 0
                else float(bool(controls.get("gb")))
            )
            pressed = grip >= (0.4 if self.active[i] else 0.6)
            good = bool(tracked[i]) and valid_hand(hand)
            jump = False
            old = self.previous[i]
            if good and old is not None and not gap:
                angle = np.linalg.norm(
                    rotvec(C.rot6d_to_matrix(hand[3:9]) @ C.rot6d_to_matrix(old[3:9]).T)
                )
                jump = np.linalg.norm(hand[:3] - old[:3]) > min(
                    0.12, 0.03 + 2 * dt
                ) or angle > min(math.pi / 2, math.radians(15 + 720 * dt))
            self.previous[i] = hand.copy() if good else None
            if not good or gap or jump:
                self.blocked[i] = True
                self.active[i] = False
                self.ref[i] = None
                self.rejected[i] += 1
                continue
            if not pressed:
                self.active[i] = False
                self.blocked[i] = False
                self.ref[i] = None
            elif not self.blocked[i]:
                if not self.active[i]:
                    V = (
                        np.eye(3)
                        if view is None
                        else np.asarray(view, dtype=np.float64)
                    )
                    self.ref[i] = (hand.copy(), self.pose[off : off + 10].copy(), V)
                    self.active[i] = True
                origin, target, V = self.ref[i]
                pos = target[:3] + self.scale * (V.T @ (hand[:3] - origin[:3]))
                home = self.home[off : off + 3]
                self.pose[off : off + 3] = home + bounded(pos - home, self.radius)
                turn = C.rot6d_to_matrix(hand[3:9]) @ C.rot6d_to_matrix(origin[3:9]).T
                if self.rot_gain != 1.0:
                    turn = rotation(self.rot_gain * rotvec(turn))
                r = V.T @ turn @ V @ C.rot6d_to_matrix(target[3:9])
                self.pose[off + 3 : off + 9] = C.matrix_to_rot6d(r)
            if not self.blocked[i]:
                trigger = controls.get("t", -1)
                if (
                    isinstance(trigger, (int, float))
                    and np.isfinite(trigger)
                    and trigger >= 0
                ):
                    self.pose[off + 9] = 1 - np.clip(trigger, 0, 1)
                else:
                    self.pose[off + 9] = 1 - float(bool(controls.get("tb")))
        return self.pose.astype(np.float32)

    def status(self):
        return {
            "active": list(self.active),
            "blocked": list(self.blocked),
            "rejected": list(self.rejected),
            "scale": self.scale,
            "rot_gain": self.rot_gain,
            "workspace_radius_m": self.radius,
        }


class MotionLimiter:
    """Persistent position/velocity feedback, never a prediction of controller motion.

    Targets are already observed commands. Bounds apply to vector norms, not
    individual axes. Acceleration is retained across chunk boundaries. A sudden
    stop can have a small braking overshoot instead of an instantaneous velocity
    change. Invalid targets hold the last accepted target.
    """

    def __init__(
        self,
        pose,
        max_speed=0.12,
        max_accel=0.6,
        max_angular_speed=math.pi / 2,
        max_angular_accel=2 * math.pi,
        grip_rate=3.0,
    ):
        self.pose = np.asarray(pose, dtype=np.float64).copy()
        self.target = self.pose.copy()
        self.velocity = np.zeros((2, 3))
        self.angular_velocity = np.zeros((2, 3))
        self.max_speed, self.max_accel = max_speed, max_accel
        self.max_angular_speed, self.max_angular_accel = (
            max_angular_speed,
            max_angular_accel,
        )
        self.grip_rate = grip_rate
        self.limited = 0

    def advance(self, target, dt):
        if not 0 < dt <= 0.1:
            raise ValueError("Use the model frame interval, at most 100 ms")
        omega = 8.0
        for i, off in enumerate((0, 10)):
            if valid_hand(target[off : off + 10]):
                self.target[off : off + 10] = target[off : off + 10]
            goal = self.target[off : off + 10]
            error = goal[:3] - self.pose[off : off + 3]
            acc = omega**2 * error - 2 * omega * self.velocity[i]
            self.limited += int(np.linalg.norm(acc) > self.max_accel)
            v = self.velocity[i] + bounded(acc, self.max_accel) * dt
            self.velocity[i] = bounded(v, self.max_speed)
            self.pose[off : off + 3] += self.velocity[i] * dt
            r0 = C.rot6d_to_matrix(self.pose[off + 3 : off + 9])
            r1 = C.rot6d_to_matrix(goal[3:9])
            error_r = rotvec(r1 @ r0.T)
            acc_r = omega**2 * error_r - 2 * omega * self.angular_velocity[i]
            self.limited += int(np.linalg.norm(acc_r) > self.max_angular_accel)
            w = self.angular_velocity[i] + bounded(acc_r, self.max_angular_accel) * dt
            self.angular_velocity[i] = bounded(w, self.max_angular_speed)
            self.pose[off + 3 : off + 9] = C.matrix_to_rot6d(
                rotation(self.angular_velocity[i] * dt) @ r0
            )
            self.pose[off + 9] += np.clip(
                np.clip(goal[9], 0, 1) - self.pose[off + 9],
                -self.grip_rate * dt,
                self.grip_rate * dt,
            )
        return self.pose.astype(np.float32)


class ObservedMotionLimiter:
    """Apply bounded increments from the current sample, dropping excess motion."""

    def __init__(self, pose, max_speed, max_angular_speed, radius, grip_rate=3.0):
        self.pose = np.asarray(pose, dtype=np.float64).copy()
        self.home = self.pose.copy()
        self.previous = self.pose.copy()
        self.max_speed = max_speed
        self.max_angular_speed = max_angular_speed
        self.radius = radius
        self.grip_rate = grip_rate
        self.limited = 0

    def rebase(self):
        self.home = self.pose.copy()
        self.previous = None

    def advance(self, target, dt):
        if self.previous is None:
            self.previous = np.asarray(target, dtype=np.float64).copy()
        for off in (0, 10):
            hand = target[off : off + 10]
            if not valid_hand(hand):
                continue
            pose = self.pose[off : off + 10]
            prev = self.previous[off : off + 10]
            step = hand[:3] - prev[:3]
            if step.any():
                limit = self.max_speed * dt
                self.limited += int(np.linalg.norm(step) > limit)
                home = self.home[off : off + 3]
                pose[:3] = home + bounded(
                    pose[:3] + bounded(step, limit) - home, self.radius
                )
            if not np.array_equal(hand[3:9], prev[3:9]):
                current = C.rot6d_to_matrix(hand[3:9])
                before = C.rot6d_to_matrix(prev[3:9])
                turn = rotvec(current @ before.T)
                limit = self.max_angular_speed * dt
                self.limited += int(np.linalg.norm(turn) > limit)
                orientation = C.rot6d_to_matrix(pose[3:9])
                pose[3:9] = C.matrix_to_rot6d(
                    rotation(bounded(turn, limit)) @ orientation
                )
            pose[9] += np.clip(
                np.clip(hand[9], 0, 1) - pose[9],
                -self.grip_rate * dt,
                self.grip_rate * dt,
            )
            prev[:] = hand
        return self.pose.astype(np.float32)

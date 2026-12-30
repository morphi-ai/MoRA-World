"""Map clutch-relative controller motion to camera-frame commands."""

from dataclasses import dataclass

import numpy as np

from . import action_codec as C
from .head_camera import HeadController, interpolate_camera
from .motion_filter import RelativeController, interpolate, valid_hand
from .uplink import Uplink

FRAMES = 153
FPS = 24
# Synthetic tool centres. Use a calibrated starting pose for a real scene.
HOME = np.array(
    [x for side in (-1, 1) for x in (side * 0.22, 0.11, 0.65, 0, 0, 1, -1, 0, 0, 1)],
    np.float32,
)


def initial_pose(value):
    pose = np.asarray(value, np.float32)
    if (
        pose.shape != (20,)
        or not all(valid_hand(pose[o : o + 10]) for o in (0, 10))
        or not all(0 <= pose[i] <= 1 for i in (9, 19))
    ):
        raise ValueError("Expected two valid ten-component starting transforms")
    return pose.copy()


def basis(head):
    """Gravity-aligned yaw, then Unity Y-up to OpenCV Y-down."""
    r = C.rot6d_to_matrix(np.asarray(head["rotation_6d"], np.float32))
    fwd = r[:, 2].copy()
    if abs(fwd[1]) > 1e-3:
        fwd -= np.sign(fwd[1]) * r[:, 1]
    fwd[1] = 0
    if np.linalg.norm(fwd) < 1e-3:
        fwd[:] = [0, 0, 1]
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 1, 0], np.float32)
    return np.stack([np.cross(up, fwd), -up, fwd])


@dataclass
class Frame:
    t: float
    pose: np.ndarray
    camera: np.ndarray


def commands(packets, home=HOME, follow=True, notify=None):
    """A aligns/resumes, B pauses, Y ends. Paused time is excluded."""
    up = Uplink()
    arms = RelativeController(scale=1.0, radius=0.35)
    arms.reset(initial_pose(home))
    head = HeadController()
    axes = None
    previous = set()
    paused = False
    elapsed = 0.0
    last = None
    for packet in packets:
        if not up.push(packet):
            raise ValueError("Invalid or out-of-order controller observation")
        s = up.snapshot()
        pressed = s["buttons"] - previous
        previous = s["buttons"]
        if "y" in pressed:
            return
        if "b" in pressed and axes is not None and not paused:
            paused = True
            if notify:
                notify("pause")
        if "a" in pressed and s["head"] is not None:
            if axes is not None and notify:
                notify("resume" if paused else "recenter")
            axes = basis(s["head"])
            arms.reset(arms.pose)
            head.recenter(head.pose)
            paused = False
        if axes is None or paused:
            last = s["t"]
            continue
        if last is not None and "a" not in pressed:
            dt = s["t"] - last
            if dt > 0.25:
                raise ValueError("Tracking gap over 250 ms. Start a new session.")
            elapsed += dt
        elif last is not None and elapsed > 0:
            elapsed += min(s["t"] - last, 1 / 72)
        last = s["t"]
        raw = s["pose"].copy()
        for o in (0, 10):
            raw[o : o + 3] = axes @ raw[o : o + 3]
            r = C.rot6d_to_matrix(raw[o + 3 : o + 9])
            raw[o + 3 : o + 9] = C.matrix_to_rot6d(axes @ r @ axes.T)
        camera = head.update(s, axes) if follow else head.pose.copy()
        if follow and head.blocked:
            raise ValueError("Head tracking interrupted. Start a new session.")
        pose = arms.update(s["t"], raw, s["inputs"], s["tracked"], camera[:3, :3])
        yield Frame(elapsed, pose, camera)


def window(frames):
    """Resample a single observed interval, without extrapolation or repeated padding."""
    poses, cameras = [], []
    prev = None
    for cur in frames:
        if prev is None:
            prev = cur
        while len(poses) / FPS <= cur.t + 1e-8:
            t = len(poses) / FPS
            if cur.t == prev.t:
                w = 0.0
            else:
                w = np.clip((t - prev.t) / (cur.t - prev.t), 0.0, 1.0)
            poses.append(interpolate(prev.pose, cur.pose, w))
            cameras.append(interpolate_camera(prev.camera, cur.camera, w))
            if len(poses) == FRAMES:
                return np.array(poses, np.float32), np.array(cameras, np.float32)
        prev = cur
    raise ValueError(
        f"Capture stopped at {len(poses)}/{FRAMES} frames. No clip written."
    )

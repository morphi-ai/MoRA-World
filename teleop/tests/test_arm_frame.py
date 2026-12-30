"""Head-follow arm frame (ARM_FRAME=camera): arm targets live in the moving top-camera frame.

* no clutch + head (camera) motion -> controller output constant -> EEF deltas the model sees = 0
* a clutch stroke moves the arm along the CURRENT view (frozen at the press), not the A-press frame
* the legacy world frame still re-expresses fixed targets in the moving camera (non-zero deltas)
"""

import unittest

import numpy as np

from teleop import action_codec as C
from teleop.head_camera import camera_hands
from teleop.motion_filter import RelativeController


def yaw(deg):
    a = np.deg2rad(deg)  # rotation about the camera's y (down) axis = turning the head
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def hands(dx=0.0):
    p = np.zeros(20, np.float32)
    p[[3, 7, 13, 17]] = 1  # identity rot6d
    p[[2, 12]] = 0.5
    p[0] += dx
    p[10] += dx
    return p


def grip(on):
    return [{"g": 1.0 if on else 0.0, "t": 0.0} for _ in range(2)]


class ArmFrameTests(unittest.TestCase):
    def setUp(self):
        self.ctl = RelativeController(scale=0.5, radius=10.0)
        self.ctl.reset(hands())
        self.t = 0.0

    def step(self, hand, clutch, view):
        self.t += 1 / 45
        return self.ctl.update(self.t, hand, grip(clutch), [True, True], view)

    def test_no_clutch_head_turn_gives_zero_delta(self):
        outs = [self.step(hands(), False, yaw(a)) for a in np.linspace(0, 90, 40)]
        d = C.poses_to_deltas(np.stack(outs))
        self.assertLess(float(np.abs(d[:, [0, 1, 2, 10, 11, 12]]).max()), 1e-7)
        rot = d[:, [3, 4, 5, 6, 7, 8]] - np.array([1, 0, 0, 0, 1, 0])
        self.assertLess(float(np.abs(rot).max()), 1e-6)

    def test_clutch_stroke_follows_current_view(self):
        V = yaw(90)  # head turned 90 deg before gripping
        self.step(hands(0.0), True, V)  # press: stroke frame frozen here
        for k in range(1, 11):  # hand +10 cm along the A-press x axis, 1 cm / sample
            out = self.step(
                hands(0.01 * k), True, yaw(0)
            )  # (later head turns don't bend the stroke)
        moved = out[0:3] - hands()[0:3]
        np.testing.assert_allclose(moved, 0.5 * V.T @ np.array([0.10, 0, 0]), atol=1e-6)
        # after this turn the camera looks along the old +x, so the same push is now "forward" (+z)
        self.assertAlmostEqual(float(moved[2]), 0.05, places=6)

    def test_identity_view_is_the_old_behaviour(self):
        self.step(hands(0.0), True, None)
        for k in range(1, 11):
            out = self.step(hands(0.01 * k), True, None)
        np.testing.assert_allclose(out[0:3] - hands()[0:3], [0.05, 0, 0], atol=1e-6)

    def test_world_frame_head_turn_gives_nonzero_delta(self):
        fixed = np.repeat(hands()[None], 10, 0)
        cams = np.repeat(np.eye(4)[None], 10, 0).astype(np.float32)
        for i, a in enumerate(np.linspace(0, 45, 10)):
            cams[i, :3, :3] = yaw(a)
        d = C.poses_to_deltas(camera_hands(fixed, cams))
        self.assertGreater(float(np.abs(d[:, 0:3]).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()

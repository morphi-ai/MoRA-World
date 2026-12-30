"""Geometry, tracking, and camera frame-grid regressions."""

import unittest

import numpy as np

from teleop import action_codec as C
from teleop.head_camera import (
    FRAME_INDICES,
    CameraLimiter,
    HeadController,
    JoystickController,
    camera_hands,
    camera_views,
    head_transform,
    interpolate_camera,
    inverse,
    valid_transform,
)
from teleop.motion_filter import rotation
from teleop.uplink import Uplink


def sample(t=1.0, xyz=(0, 0, 0), rv=(0, 0, 0)):
    return {
        "t": t,
        "frame": "world",
        "head": {
            "xyz_m": list(xyz),
            "tracked": True,
            "rotation_6d": C.matrix_to_rot6d(rotation(np.array(rv))).tolist(),
        },
    }


def hands():
    p = np.tile([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2).astype(
        np.float32
    )
    p[0], p[10] = -0.2, 0.2
    return p


class CameraTests(unittest.TestCase):
    def test_joystick_tilted_start_turn_and_level_translation(self):
        c = JoystickController(speed=1.0, angular_speed=np.pi / 2)
        level = rotation([0.4, 0, 0])
        c.recenter(down=level[:, 1])
        look_up_and_right = np.array([[1.0, 1.0], [0.0, 0.0]])
        c.update(0.0, look_up_and_right)
        turned = c.update(0.2, look_up_and_right)
        self.assertGreater(turned[0, 2], 0)
        self.assertLess(turned[1, 2], 0)
        np.testing.assert_array_equal(turned[:3, 3], [0, 0, 0])
        np.testing.assert_array_equal(c.update(0.3, np.full((2, 2), 0.05)), turned)

        moved = c.update(0.5, np.array([[0.0, 0.0], [0.0, 1.0]]))
        step = moved[:3, 3] - turned[:3, 3]
        forward = turned[:3, 2] - level[:, 1] * (level[:, 1] @ turned[:3, 2])
        np.testing.assert_allclose(
            step, 0.2 * forward / np.linalg.norm(forward), atol=1e-8
        )
        self.assertAlmostEqual(float(level[:, 1] @ step), 0.0)
        strafed = c.update(0.7, np.array([[0.0, 0.0], [1.0, 0.0]]))
        np.testing.assert_allclose(
            strafed[:3, 3] - moved[:3, 3], np.cross(level[:, 1], step), atol=1e-8
        )
        returned = c.update(0.9, np.array([[0.0, 0.0], [-1.0, 0.0]]))
        np.testing.assert_allclose(returned, moved, atol=1e-8)
        backed = c.update(1.1, np.array([[0.0, 0.0], [0.0, -1.0]]))
        np.testing.assert_allclose(backed, turned, atol=1e-8)

    def test_camera_moves_beyond_ten_meters(self):
        camera = JoystickController()
        start = np.eye(4)
        start[2, 3] = 10.0
        camera.recenter(start)
        axes = np.array([[0.0, 0.0], [0.0, 1.0]])
        camera.update(0.0, axes)
        target = camera.update(0.1, axes)
        self.assertAlmostEqual(target[2, 3], 10.012)
        self.assertTrue(valid_transform(target))
        limiter = CameraLimiter(start, incremental=True)
        np.testing.assert_allclose(limiter.advance(target, 0.1), target)

    def test_joystick_hold_and_stale_samples_do_not_accumulate_time(self):
        c = JoystickController()
        axes = np.array([[0.0, -1.0], [0.0, 1.0]])
        c.update(0.0, axes)
        moved = c.update(0.1, axes)
        self.assertGreater(moved[1, 2], 0)
        c.hold(True)
        np.testing.assert_array_equal(c.update(1.0, axes), moved)
        c.hold(False)
        for t, sample_axes in (
            (2.0, axes),
            (2.0, axes),
            (3.0, axes),
            (3.1, None),
            (3.2, axes),
        ):
            np.testing.assert_array_equal(c.update(t, sample_axes), moved)
        self.assertGreater(c.update(3.3, axes)[2, 3], moved[2, 3])

    def test_relative_unity_axes_and_no_snap_recenter(self):
        h = HeadController()
        basis = np.diag([1.0, -1.0, 1.0])
        np.testing.assert_array_equal(h.update(sample(), basis), np.eye(4))
        moved = h.update(sample(1.02, (0, 0.02, 0), (0, 0.05, 0)), basis)
        self.assertAlmostEqual(moved[1, 3], -0.01)
        np.testing.assert_allclose(
            moved[:3, :3], basis @ rotation(np.array([0, 0.05, 0])) @ basis
        )
        h.recenter(moved)
        np.testing.assert_allclose(
            h.update(sample(2, (2, 1, 3), (0, 0.4, 0)), basis), moved, atol=1e-6
        )

    def test_hold_resume_and_tracking_recovery(self):
        h = HeadController()
        h.update(sample(), np.eye(3))
        moved = h.update(sample(1.02, (0.02, 0, 0)), np.eye(3))
        h.hold(True)
        np.testing.assert_allclose(h.update(sample(2, (1, 0, 0)), np.eye(3)), moved)
        h.hold(False)
        np.testing.assert_allclose(h.update(sample(3, (1, 0, 0)), np.eye(3)), moved)
        h.update(sample(3.02, (1.9, 0, 0)), np.eye(3))
        self.assertTrue(h.blocked)
        np.testing.assert_allclose(h.pose, moved)
        h.recenter(moved)
        h.update(sample(4, (1.9, 0, 0)), np.eye(3))
        self.assertFalse(h.blocked)
        bad = sample(4.02)
        bad["head"]["tracked"] = False
        h.update(bad, np.eye(3))
        self.assertTrue(h.blocked)

    def test_missing_invalid_duplicate_and_stale(self):
        for x in (
            None,
            {},
            {"xyz_m": [np.nan, 0, 0]},
            {"xyz_m": [0, 0, 0], "rotation_6d": [0] * 6},
        ):
            self.assertIsNone(head_transform(x))
        self.assertIsNone(head_transform(sample()["head"], "head"))
        for x in (None, [], "bad", np.ones((4, 4)), np.diag([-1.0, 1, 1, 1])):
            self.assertFalse(valid_transform(x))
        h = HeadController()
        h.update(sample(), np.eye(3))
        h.update(sample(1, (1, 0, 0)), np.eye(3))
        np.testing.assert_array_equal(h.pose, np.eye(4))
        h.update(sample(2), np.eye(3))
        self.assertTrue(h.blocked)

    def test_no_stale_head_reuse_in_uplink(self):
        u = Uplink()
        side = {"xyz_m": [0, 0, 0.5], "rotation_6d": [1, 0, 0, 0, 1, 0]}
        packet = {
            "left": side,
            "right": side,
            "frame": "world",
            "head": sample()["head"],
            "t_mono_ns": 1e9,
        }
        self.assertTrue(u.push(packet))
        packet.pop("head")
        packet["t_mono_ns"] = 2e9
        self.assertTrue(u.push(packet))
        self.assertIsNone(u.snapshot()["head"])

    def test_so3_sampling_and_episode_reference(self):
        cams = np.repeat(np.eye(4, dtype=np.float32)[None], 73, 0)
        for i in range(73):
            cams[i, :3, :3] = rotation(np.array([0.2, i * 0.002, -0.1]))
            cams[i, :3, 3] = [1 + i * 0.001, 2, 3]
        views = camera_views(cams)
        np.testing.assert_array_equal(views[0], np.eye(4))
        expected = inverse(cams[FRAME_INDICES]) @ cams[0]
        np.testing.assert_allclose(views, expected, atol=1e-6)
        middle = interpolate_camera(cams[0], cams[-1], 0.5)
        self.assertTrue(valid_transform(middle))
        # Starting another episode rebases the camera to its rolling anchor.
        next_cams = np.repeat(cams[-1:], 73, 0)
        np.testing.assert_allclose(
            camera_views(next_cams), np.repeat(np.eye(4)[None], 22, 0), atol=1e-6
        )

    def test_camera_and_hand_conditions_agree(self):
        p = np.repeat(hands()[None], 2, 0)
        cams = np.repeat(np.eye(4, dtype=np.float32)[None], 2, 0)
        cams[1, 0, 3] = 0.01
        out = camera_hands(p, cams)
        np.testing.assert_allclose(out[1, [0, 10]], p[1, [0, 10]] - 0.01, atol=1e-7)
        np.testing.assert_allclose(
            C.poses_to_deltas(out)[0, [0, 10]], [-0.01, -0.01], atol=1e-7
        )
        cams[1, :3, :3] = rotation(np.array([0, 0.1, 0]))
        out = camera_hands(p, cams)
        for off in (0, 10):
            projected = cams[1, :3, :3] @ out[1, off : off + 3] + cams[1, :3, 3]
            np.testing.assert_allclose(projected, p[1, off : off + 3], atol=1e-6)

    def test_incremental_camera_drops_excess_and_holds_on_stop(self):
        dt = 1 / 45
        target = np.eye(4, dtype=np.float32)
        target[0, 3] = 0.2
        target[:3, :3] = rotation([0, 0.7, 0])
        limiter = CameraLimiter(
            speed=0.18, angular_speed=np.deg2rad(60), incremental=True
        )
        moved = limiter.advance(target, dt)
        self.assertAlmostEqual(float(moved[0, 3]), 0.18 * dt)
        self.assertAlmostEqual(
            float(np.arctan2(moved[0, 2], moved[2, 2])), np.deg2rad(60) * dt
        )
        for _ in range(45):
            np.testing.assert_array_equal(limiter.advance(target, dt), moved)
        limiter.rebase()
        np.testing.assert_array_equal(limiter.advance(np.eye(4), dt), moved)


if __name__ == "__main__":
    unittest.main()

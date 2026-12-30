import unittest

import numpy as np

from teleop import action_codec as C
from teleop.motion_filter import (
    MotionLimiter,
    ObservedMotionLimiter,
    RelativeController,
    rotation,
    valid_hand,
)
from teleop.uplink import Uplink


def pose():
    p = np.zeros(20, np.float32)
    p[[3, 7, 13, 17, 9, 19]] = 1
    p[[2, 12]] = 0.5
    return p


def controls(g=1, t=0, tb=False):
    return [{"g": g, "t": t, "tb": tb} for _ in range(2)]


class FilterTests(unittest.TestCase):
    def test_incremental_arm_drops_excess_and_holds_on_stop(self):
        dt = 1 / 45
        start = pose()
        target = start.copy()
        target[0] += 0.2
        target[3:9] = C.matrix_to_rot6d(rotation([0.0, 0.0, 0.7]))
        limiter = ObservedMotionLimiter(start, 0.65, np.deg2rad(225), 0.35)
        moved = limiter.advance(target, dt)
        self.assertAlmostEqual(float(moved[0]), 0.65 * dt)
        for _ in range(45):
            np.testing.assert_array_equal(limiter.advance(target, dt), moved)
        self.assertLess(limiter.advance(start, dt)[0], moved[0])

    def test_clutch_and_trigger_are_independent(self):
        f = RelativeController()
        p = pose()
        f.reset(p)
        f.update(1, p, controls(), [True, True])
        moved = p.copy()
        moved[0] += 0.02
        out = f.update(1.02, moved, controls(t=0.2, tb=True), [True, True])
        self.assertAlmostEqual(float(out[0]), 0.01, places=5)
        self.assertAlmostEqual(float(out[9]), 0.8, places=5)
        held = f.update(1.04, moved, controls(g=0), [True, True])
        moved[0] += 0.02
        np.testing.assert_allclose(
            f.update(1.06, moved, controls(g=0), [True, True])[:9], held[:9]
        )
        np.testing.assert_allclose(
            f.update(1.08, moved, controls(), [True, True])[:9], held[:9]
        )

    def test_spike_tracking_gap_and_recovery(self):
        f = RelativeController()
        p = pose()
        f.reset(p)
        f.update(1, p, controls(), [True, True])
        spike = p.copy()
        spike[10] += 0.932
        out = f.update(1.04, spike, controls(), [True, True])
        np.testing.assert_allclose(out, p)
        self.assertTrue(f.blocked[1])
        f.update(1.06, spike, controls(), [True, True])
        np.testing.assert_allclose(f.pose, p)
        f.update(1.08, spike, controls(g=0), [True, True])
        np.testing.assert_allclose(f.update(1.10, spike, controls(), [True, True]), p)
        f.update(1.12, spike, controls(), [False, True])
        self.assertTrue(f.blocked[0])
        f.update(2.0, spike, controls(), [True, True])
        self.assertTrue(all(f.blocked))

    def test_bad_rotation_and_nonfinite_values(self):
        p = pose()
        p[3:9] = 0
        self.assertFalse(valid_hand(p[:10]))
        p = pose()
        p[0] = np.nan
        self.assertFalse(valid_hand(p[:10]))
        f = RelativeController()
        f.reset(pose())
        self.assertTrue(np.isfinite(f.update(1, p, controls(), [True, True])).all())

    def test_velocity_acceleration_and_rotation_bounds(self):
        rng = np.random.default_rng(7)
        for fps in (15, 30):
            f = MotionLimiter(pose())
            previous = f.pose.copy()
            previous_v = np.zeros((2, 3))
            previous_w = np.zeros((2, 3))
            for k in range(600):
                target = pose()
                target[C.POS_DIMS] += rng.normal(size=6) * 0.5
                for o in (0, 10):
                    target[o + 3 : o + 9] = C.matrix_to_rot6d(
                        rotation(rng.normal(size=3) * 3)
                    )
                    target[o + 9] = rng.uniform(-5, 5)
                out = f.advance(target, 1 / fps)
                v = ((out - previous)[C.POS_DIMS] * fps).reshape(2, 3)
                self.assertLessEqual(np.linalg.norm(v, axis=1).max(), 0.12001)
                self.assertLessEqual(
                    np.linalg.norm(v - previous_v, axis=1).max() * fps, 0.6003
                )
                self.assertLessEqual(
                    np.linalg.norm(f.angular_velocity, axis=1).max(), np.pi / 2 + 1e-7
                )
                self.assertLessEqual(
                    np.linalg.norm(f.angular_velocity - previous_w, axis=1).max() * fps,
                    2 * np.pi + 1e-7,
                )
                for o in (0, 10):
                    r = C.rot6d_to_matrix(out[o + 3 : o + 9])
                    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
                    self.assertTrue(0 <= out[o + 9] <= 1)
                    self.assertLessEqual(
                        abs(out[o + 9] - previous[o + 9]) * fps, 3.00001
                    )
                previous = out
                previous_v = v
                previous_w = f.angular_velocity.copy()

    def test_limiter_settles_without_losing_displacement(self):
        f = MotionLimiter(pose())
        target = pose()
        target[0] = 0.1
        for _ in range(100):
            f.advance(target, 1 / 15)
        self.assertLess(abs(f.pose[0] - 0.1), 1e-5)
        self.assertLess(np.linalg.norm(f.velocity), 1e-5)
        target[:10] = np.nan
        self.assertTrue(np.isfinite(f.advance(target, 1 / 15)).all())

    def test_workspace_radius_zero_means_unbounded(self):
        """H3_WORKSPACE_RADIUS=0 must let the controller's full range through.

        Both clamps read the same convention: bounded() with a non-positive limit returns
        the vector unchanged, so RelativeController(radius=0) and ObservedMotionLimiter(
        radius=0) follow the hand past the old 0.35 m sphere instead of freezing on it.
        """
        # a 1.0 m stroke: well outside the old sphere. Press grip at t=0 to establish the
        # clutch reference, then walk the hand out in small steps (a single 1 m jump is
        # rejected as a tracking discontinuity, which is a different guard).
        origin = pose()
        ctl = RelativeController(scale=1.0, radius=0.0)
        ctl.reset(origin)
        ctl.update(0.0, origin, controls(), [True, True])
        hand, t, out = origin.copy(), 0.0, origin
        for _ in range(50):
            t += 1 / 45
            hand = hand.copy()
            hand[0] += 0.02
            out = ctl.update(t, hand, controls(), [True, True])
        self.assertAlmostEqual(float(out[0] - origin[0]), 1.0, places=4)
        # the same stroke with the historical radius still clamps to 0.35 m
        ctl2 = RelativeController(scale=1.0, radius=0.35)
        ctl2.reset(origin)
        ctl2.update(0.0, origin, controls(), [True, True])
        hand, t, out2 = origin.copy(), 0.0, origin
        for _ in range(50):
            t += 1 / 45
            hand = hand.copy()
            hand[0] += 0.02
            out2 = ctl2.update(t, hand, controls(), [True, True])
        self.assertAlmostEqual(
            float(np.linalg.norm(out2[:3] - origin[:3])), 0.35, places=4
        )

    def test_observed_motion_limiter_zero_radius_is_unbounded(self):
        start = pose()
        lim = ObservedMotionLimiter(
            start, max_speed=10.0, max_angular_speed=10.0, radius=0.0
        )
        far = start.copy()
        far[0] += 2.0
        for _ in range(2):
            out = lim.advance(far, 0.5)
        self.assertAlmostEqual(float(out[0] - start[0]), 2.0, places=4)
        # a positive radius still caps the integrated pose at that distance from home
        lim2 = ObservedMotionLimiter(
            start, max_speed=10.0, max_angular_speed=10.0, radius=0.35
        )
        for _ in range(2):
            out2 = lim2.advance(far, 0.5)
        self.assertAlmostEqual(float(out2[0] - start[0]), 0.35, places=4)

    def test_uplink_timestamp_and_snapshot(self):
        u = Uplink()
        p = pose()

        def side(o):
            return {
                "xyz_m": p[o : o + 3].tolist(),
                "rotation_6d": p[o + 3 : o + 9].tolist(),
                "gripper": 1,
                "tracked": True,
                "valid": True,
                "in": {"g": 0, "t": 0},
            }

        packet = {"left": side(0), "right": side(10), "t_mono_ns": 1000000000, "seq": 1}
        self.assertTrue(u.push(packet))
        self.assertFalse(u.push(packet))
        self.assertEqual(u.snapshot()["seq"], 1)
        packet["t_mono_ns"] = 1020000000
        packet["left"]["rotation_6d"] = [0] * 6
        self.assertFalse(u.push(packet))


if __name__ == "__main__":
    unittest.main()

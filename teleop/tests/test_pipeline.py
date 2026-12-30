"""Hardware-free coverage of the same code paths used by live input."""

import io
import json
import socket
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import av
import numpy as np

from teleop.clip import export, scene
from teleop.session import FPS, FRAMES, HOME, commands, window
from teleop.stream import LIMIT, META, connect, preview_session, receive
from teleop.uplink import Uplink, read_message, synthetic


class SessionTests(unittest.TestCase):
    def test_clip_shape_and_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "clip"
            home, k, image, prompt = scene()
            export(output, commands(synthetic(), home), k, image, prompt)
            poses = np.load(output / "eef.npy", allow_pickle=False)
            actions = np.load(output / "action.npy", allow_pickle=False)
            with np.load(output / "camera.npz", allow_pickle=False) as data:
                self.assertEqual(data["pose"].shape, (FRAMES, 4, 4))
                np.testing.assert_allclose(data["pose"][0], np.eye(4), atol=1e-6)
                np.testing.assert_allclose(data["intrinsics"], k)
                self.assertGreater(np.max(abs(data["pose"][:, 0, 3])), 0.01)
            self.assertEqual(poses.shape, (FRAMES, 20))
            self.assertEqual(poses.dtype, np.float32)
            np.testing.assert_allclose(poses[0], HOME, atol=1e-6)
            np.testing.assert_array_equal(actions[-1], 0)
            for i in (0, 10):
                np.testing.assert_allclose(
                    actions[:-1, i : i + 3],
                    np.diff(poses[:, i : i + 3], axis=0),
                    atol=1e-6,
                )
                np.testing.assert_allclose(actions[:-1, i + 9], poses[1:, i + 9])
                self.assertAlmostEqual(float(poses[-1, i + 9]), 0.0)
            for name in ("video.mp4", "preview.mp4"):
                with av.open(str(output / name)) as container:
                    video = container.streams.video[0]
                    self.assertEqual(
                        (video.width, video.height, video.average_rate), (832, 480, FPS)
                    )
                    self.assertEqual(sum(1 for _ in container.decode(video=0)), FRAMES)
            with self.assertRaises(FileExistsError):
                export(output, iter(()), k, image, prompt)

    def test_fixed_camera(self):
        _, cameras = window(commands(synthetic(), follow=False))
        np.testing.assert_array_equal(
            cameras, np.repeat(np.eye(4)[None], FRAMES, axis=0)
        )

    def test_pause_recenter_and_exit(self):
        incoming = list(islice(synthetic(), 21))
        for i, button in ((4, "b"), (12, "a"), (15, "a"), (18, "y")):
            incoming[i]["buttons"] = {button: True}
        seen = []
        frames = list(commands(incoming, notify=seen.append))
        self.assertEqual(seen, ["pause", "resume", "recenter"])
        self.assertEqual(len(frames), 10)
        self.assertTrue((np.diff([f.t for f in frames]) > 0).all())
        for i in (4, 7):
            np.testing.assert_allclose(
                frames[i].pose[:3], frames[i - 1].pose[:3], atol=1e-6
            )

    def test_early_stop_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short"
            with self.assertRaises(ValueError):
                export(path, commands(islice(synthetic(), 3)), *scene()[1:])
            self.assertFalse(path.exists())

    def test_no_alignment_no_session(self):
        packet = next(synthetic())
        packet["buttons"] = {}
        self.assertEqual(list(commands([packet])), [])
        with self.assertRaisesRegex(ValueError, "alignment"):
            connect([packet], 0, 1, io.BytesIO())

    def test_tracking_gap(self):
        packets = list(islice(synthetic(), 2))
        packets[-1]["t_mono_ns"] = 500_000_000
        with self.assertRaisesRegex(ValueError, "gap"):
            list(commands(packets))

    def test_reject_invalid_controls(self):
        for value in (float("nan"), float("inf"), 2, []):
            sample = next(synthetic())
            sample["left"]["in"]["g"] = value
            self.assertFalse(Uplink().push(sample))


class TransportTests(unittest.TestCase):
    def test_uplink_wire(self):
        data = io.BytesIO((json.dumps(next(synthetic())) + "\n").encode())
        self.assertTrue(Uplink().push(read_message(data)))
        for bad in (b"\n", b"{}", b"x" * 16384 + b"\n", b"[]\n"):
            with self.assertRaises((TypeError, ValueError)):
                read_message(io.BytesIO(bad))

    def test_video_framing(self):
        for bad in (
            b"x",
            struct.pack("<I", LIMIT + 1),
            struct.pack("<I", 5) + b"A",
            struct.pack("<I", 3) + b"bad",
        ):
            with self.assertRaises(ValueError):
                receive(io.BytesIO(bad), io.BytesIO())
        output = io.BytesIO()
        self.assertEqual(
            receive(io.BytesIO(struct.pack("<I", META | 2) + b"{}"), output), 0
        )
        self.assertEqual(output.getvalue(), b"")

    def test_loopback(self):
        out = io.BytesIO()
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(5)

            def run():
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(5)
                    preview_session(conn)

            with ThreadPoolExecutor(max_workers=1) as pool:
                worker = pool.submit(run)
                count = connect(
                    islice(synthetic(), 36), listener.getsockname()[1], 1, out
                )
                worker.result(timeout=8)
        self.assertEqual(count, 12)
        out.seek(0)
        with av.open(out, format="h264") as container:
            frames = list(container.decode(video=0))
            self.assertEqual(len(frames), count)
            self.assertEqual((frames[0].width, frames[0].height), (832, 480))

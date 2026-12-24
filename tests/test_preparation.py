"""CPU regression tests for public single-view data preparation."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mora_world.data.preparation.action_map import delta_actions, render_chunk, scale_intrinsics
from mora_world.data.preparation.h3_temporal import metadata_window_latent_slice
from mora_world.data.preparation.prepare import encode_clip, prepare_record
from mora_world.data.window_condition_stream_io import load_asset_metadata


def poses():
    return np.array([[-0.2, 0, 0.5, 1, 0, 0, 0, 1, 0, 0, 0.2, 0, 0.5, 1, 0, 0, 0, 1, 0, 1]], dtype=np.float32)


class Preparation(unittest.TestCase):
    def test_training_renderer(self):
        k = np.array([[[400, 0, 416], [0, 400, 240], [0, 0, 1]]], dtype=np.float32)
        offset = np.array([0.14308, 0, 0], dtype=np.float32)
        image = render_chunk(poses(), k, 480, 832, offset, "legacy_35_120")
        # Generated with the original v3 training renderer, before H.264 compression.
        self.assertEqual(
            hashlib.sha256(image.tobytes()).hexdigest(),
            "c697862900ec8d04f978a3b91052c29271e70f4cc1b54eb982a9db423ffd1ad0",
        )
        hidden = poses()
        hidden[:, [2, 12]] = -1
        self.assertTrue((render_chunk(hidden, k, 480, 832, offset, "legacy_35_120") == 50).all())
        scaled = scale_intrinsics(k, 416, 480, 832, 480)
        np.testing.assert_array_equal(scaled[:, 0], k[:, 0] * 2)
        np.testing.assert_array_equal(scaled[:, 1], k[:, 1])

    def test_delta_in_camera_frame(self):
        states = np.repeat(poses(), 2, axis=0)
        states[0, 3:9] = [1, 0, 0, 0, 0, 1]
        states[1, 3:9] = [0, 1, 0, 0, 0, 1]
        states[1, 0] += 0.1
        states[1, 9] = 0.7
        actions = delta_actions(states)
        np.testing.assert_allclose(actions[0, :10], [0.1, 0, 0, 0, 1, 0, -1, 0, 0, 0.7])
        np.testing.assert_array_equal(actions[-1], 0)

    def test_alignment_before_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path / "camera.npz", pose=np.broadcast_to(np.eye(4), (153, 4, 4)))
            (path / "prompt.txt").write_text("A tabletop.")
            (path / "action_map.mp4").touch()
            with (
                patch(
                    "mora_world.data.preparation.prepare.video_info",
                    side_effect=[(153, 640, 480, 24), (158, 832, 480, 24)],
                ),
                self.assertRaisesRegex(ValueError, "153 frames"),
            ):
                prepare_record(path, path / "cache", "conv3d", 153, (0, 0, 0))

    def test_cache_roundtrip(self):
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_InputAudioEmbedder

        def silence(pipe, waveform):
            samples, rate = waveform
            self.assertEqual(rate, 32000)
            self.assertEqual(samples.count_nonzero(), 0)
            return {"audio_input_latents": torch.zeros(2, 32, samples.shape[-1] // 800)}

        vae = SimpleNamespace(
            processor=SimpleNamespace(transform_tensor=lambda x: x),
            tiled_encode=lambda x: torch.zeros(1, 48, 5, 2, 2),
        )
        pipe = SimpleNamespace(
            device="cpu",
            torch_dtype=torch.bfloat16,
            video_vae=vae,
            preprocess_video=lambda images, **kwargs: torch.zeros(1),
        )
        for n, tokens, audio in [(153, 45, 255), (158, 47, 263)]:
            with self.subTest(frames=n), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "video.pth"
                row = {
                    "video": "test.mp4",
                    "source": "custom",
                    "video_h3cache": str(path),
                    "h3_asset_key_sha256": "fixture",
                    "video_h3_cache_real_frames": n,
                    "start_id": 0,
                    "end_id": n,
                }
                model = {"num_frames": n, "width": 32, "height": 32, "model_id": "fixture"}
                self.assertEqual(metadata_window_latent_slice(row, n), (0, tokens))
                with (
                    patch("mora_world.data.preparation.prepare.video_chunks", return_value=range(0, n, 17)),
                    patch.object(MiniMaxH3Unit_InputAudioEmbedder, "process", side_effect=silence),
                ):
                    encode_clip(pipe, row, model)
                data = load_asset_metadata(path)["data"]
                self.assertEqual(data["input_latents"].shape, (1, 24, tokens, 2, 2))
                self.assertEqual(data["silent_audio_latents"].shape, (2, 32, audio))
                self.assertEqual(data["latent_frame_spans"][-1][1], n)
                self.assertTrue(torch.isfinite(data["input_latents"].narrow_clone(2, 0, tokens)).all())

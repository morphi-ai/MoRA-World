"""CPU checks for selecting and running RGB-conditioned BI, AR and SGF exports."""

import argparse
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mora_world.ar.rollout import rollout_window
from mora_world.data.windows import WindowAssembler, packed_pipe
from mora_world.dmd.m5_sgf import rollout
from mora_world.inference import CONFIGS, add_model_options, conv3d_config, select_model
from mora_world.memory.packing import slice_inputs
from mora_world.models.action_map_conv import ActionMapConv3d, group_rgb
from mora_world.models.conditioning import CONV3D, resolve_condition_modes


def manifest():
    config = json.loads((CONFIGS / "ar.json").read_text())
    config["conditions"]["action_map"] = CONV3D
    config["model"].update(height=32, width=32, num_frames=153)
    config["ar"]["chunk_sizes"] = [5] * 9
    return {"config": config}


def inputs():
    cfg = manifest()["config"]
    reader = WindowAssembler.__new__(WindowAssembler)
    reader.model = cfg["model"]
    reader.train_num_frames = 153
    reader.condition_modes = resolve_condition_modes(cfg)
    reader.prompt_input_contract = cfg["data"]["prompt_input_contract"]
    reader.cache_modalities = ["video", "text"]
    reader.online_modalities = ["action", "camera", "action_map"]
    maps = torch.linspace(-1, 1, 153)[None, :, None, None].expand(3, 153, 32, 32)
    window = SimpleNamespace(
        metadata_index=0,
        record={},
        cached={"video": {}},
        window_condition={},
        text_policy="window",
        online_sample={
            "action": torch.zeros(152, 52),
            "camera": torch.eye(4).repeat(153, 1, 1),
            "action_map": maps,
            "fps": 24.0,
        },
        input_latents=torch.zeros(1, 24, 45, 2, 2),
        silent_audio=torch.zeros(2, 32, 255),
        keyframe_anchor=torch.zeros(1, 96),
        prompt_embeds=torch.zeros(4, 5120),
        text_token_tags=torch.zeros(4, dtype=torch.long),
    )
    with patch("mora_world.models.action_map_reference.encode_action_map", side_effect=AssertionError):
        x, _ = reader.build_inputs_from_window(window, packed_pipe("cpu"), torch.device("cpu"))
    return x


class Conv3D(unittest.TestCase):
    def test_profiles(self):
        parser = argparse.ArgumentParser()
        add_model_options(parser)
        for stage in ("bi", "ar", "dmd"):
            for mode in ("reference", "conv3d"):
                args = parser.parse_args(["--config", str(CONFIGS / "inference" / (mode + ".json"))])
                path, profile = select_model(args, stage)
                self.assertEqual(path.parent.name, stage)
                self.assertEqual(bool(profile), mode == "conv3d")
        args = parser.parse_args(["--checkpoint", "standalone"])
        path, standalone = select_model(args, "ar")
        self.assertIsNone(standalone)
        self.assertEqual(path.name, "standalone")
        m = manifest()
        self.assertTrue(resolve_condition_modes(conv3d_config(profile, "ar", m)).uses_conv3d)
        with self.assertRaises(ValueError):
            conv3d_config(profile, "dmd", m)
        with self.assertRaisesRegex(ValueError, "Conv3D action map"):
            conv3d_config(profile, "ar", {"config": json.loads((CONFIGS / "ar.json").read_text())})
        m["config"]["distill"] = json.loads((CONFIGS / "dmd.json").read_text())
        m["config"]["sgf_shared"] = {"enabled": True}
        cfg = conv3d_config(profile, "dmd", m)
        self.assertFalse(cfg["distill"]["memory"]["enabled"])
        m["config"]["sgf_plus"] = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "shared SGF"):
            conv3d_config(profile, "dmd", m)

    def test_bidirectional_profile(self):
        from mora_world.bi.infer import parser

        args = parser().parse_args(["--config", str(CONFIGS / "inference/conv3d.json"), "--output", "out"])
        _, profile = select_model(args, "bi")
        profile["model_base"] = "weights"
        m = manifest()
        with self.assertRaisesRegex(ValueError, "BI checkpoint"):
            conv3d_config(profile, "bi", m)
        del m["config"]["ar"]
        cfg = conv3d_config(profile, "bi", m)
        self.assertTrue(resolve_condition_modes(cfg).uses_conv3d)
        self.assertEqual(cfg["model"]["model_base"], "weights")
        self.assertEqual(cfg["stage2"]["metadata"], profile["metadata"])
        self.assertEqual(cfg["model"]["num_frames"], 153)
        self.assertNotIn("ar", cfg)
        self.assertNotIn("distill", cfg)
        with self.assertRaisesRegex(ValueError, "DMD checkpoint"):
            conv3d_config(profile, "dmd", m)

    def test_rgb_groups_and_patch_order(self):
        rgb = torch.arange(3 * 22).float().reshape(3, 22, 1, 1).expand(3, 22, 32, 64)
        grouped = group_rgb(rgb, 7)
        for i, ids in enumerate(
            (
                [0] * 4,
                [1, 2, 3, 4],
                [5, 6, 7, 8],
                [9, 10, 11, 12],
                [13, 14, 15, 16],
                [17] * 4,
                [18, 19, 20, 21],
            )
        ):
            torch.testing.assert_close(grouped[i, :, 0, 0], rgb[:, ids, 0, 0].T.flatten())
        adapter = ActionMapConv3d(4)
        with torch.no_grad():
            adapter.input.weight[0, 0, 0, 0, 0] = 1
            grouped[:, 0, 0, 32] += 100
            rows = adapter(grouped, (7, 2, 4))
        torch.testing.assert_close(rows[:, 0], grouped[:, 0, 0, ::32].flatten())
        with self.assertRaises(ValueError):
            group_rgb(rgb, 6)

    @torch.no_grad()
    def test_ar_and_sgf_control_alignment(self):
        x = inputs()
        self.assertEqual(len(x["packed"]["img_pos"]), 46)
        rgb = x["mobact_conditions"]["action_map_groups"]
        sub = slice_inputs(x, [0, 5, 9, 44])
        torch.testing.assert_close(sub["mobact_conditions"]["action_map_groups"], rgb[[0, 5, 9, 44]])
        x.pop("input_latents")
        seen = []

        def predict(**kw):
            c = kw["mobact_conditions"]
            seen.append(c["action_map_groups"])
            plan = kw["ar_attention"]
            if hasattr(plan, "ctrl"):
                self.assertEqual(len(plan.ctrl), 0)
                n = len(plan.video) if plan.video_only else kw["x"].shape[1]
                q = torch.ones(n, 1, 4)
                z = plan.attend(q, q, q, scale=0.5, cache_key=0)
                self.assertTrue(torch.isfinite(z).all())
            return torch.zeros(5, 96), None

        video, bank, _ = rollout_window(predict, x, None, {}, observed_blocks=0, nfe=1)
        self.assertEqual(video.shape[2], 45)
        self.assertIsNone(bank)
        self.assertEqual(len(seen), 9)
        for i, rows in enumerate(seen):
            torch.testing.assert_close(rows, rgb[max(0, i - 5) * 5 : (i + 1) * 5])
        seen.clear()
        recipe = json.loads((CONFIGS / "dmd.json").read_text())
        recipe.update(_inference=True, memory={"enabled": False})
        sample = rollout(predict, x, torch.Generator().manual_seed(7), config=recipe, exit_index=3)
        self.assertEqual(sample.clean.shape[2], 45)
        self.assertEqual(len(seen), 45)
        for i, rows in enumerate(seen):
            torch.testing.assert_close(rows, rgb[i // 5 * 5 : i // 5 * 5 + 5])

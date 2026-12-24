"""CPU tests for all three pipelines. No model files required."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
from mora_world.data.multiview import FRAME_ROWS, pack_multiview_reference
from mora_world.data.temporal import h3_temporal_groups
from mora_world.models.action_map_reference import reference_frame_indices


def config(stage):
    return json.loads((ROOT / "configs" / (stage + ".json")).read_text())


class Contracts(unittest.TestCase):
    def test_reference(self):
        full = h3_temporal_groups(158)
        self.assertEqual((len(full), full[-1][1]), (47, 158))
        sparse = reference_frame_indices(158, 24, 2)
        self.assertEqual(
            sparse,
            [i for i, (start, end) in enumerate(full) if any(start <= n < end for n in range(0, 158, 12))],
        )
        video = torch.zeros(1, 24, 47, 2, 2 * FRAME_ROWS)
        for groups in (list(range(47)), sparse):
            packed, refs, times = pack_multiview_reference(
                video=video,
                clay=video,
                audio=torch.zeros(1, 16, 32),
                anchor=torch.zeros(FRAME_ROWS, 96),
                tags=torch.zeros(3, dtype=torch.long),
                groups=groups,
            )
            self.assertEqual(times[::FRAME_ROWS].tolist(), [0, *groups])
            self.assertEqual(len(packed["img_pos"]) - len(refs), 47 * FRAME_ROWS)

    def test_camera(self):
        from mora_world.models.camera import camera_payload, frame_indices

        poses = torch.eye(4).repeat(158, 1, 1)
        poses[:, 0, 3] = torch.arange(158) + 10
        cam = camera_payload(poses, num_frames=158, anchor_rows=390, device="cpu")
        self.assertEqual(cam["viewmats"].shape, (47, 4, 4))
        torch.testing.assert_close(cam["viewmats"][0], torch.eye(4))
        torch.testing.assert_close(cam["viewmats"][:, 0, 3], -torch.tensor(frame_indices(158)).float())

    def test_stage(self):
        bi, ar, dmd = map(config, ("bi", "ar", "dmd"))
        for field in ("data", "model", "backbone", "conditions"):
            self.assertEqual(ar[field], bi[field])
        self.assertEqual(bi["conditions"]["action_map"], "actionmap_reference")
        self.assertEqual(ar["ar"]["chunk_sizes"], [5] * 9 + [2])
        from mora_world.ar import checkpoint
        from mora_world.bi import restart_run
        from mora_world.dmd import objectives
        from mora_world.dmd import train as entry
        from mora_world.dmd.exit_schedule import balanced_exit

        with tempfile.TemporaryDirectory() as tmp:
            plan = restart_run.plan_attempt(Path(tmp), None, None, 4, 1)
            self.assertIsNone(plan["checkpoint"])
        self.assertTrue(checkpoint.permits_bi_parent(ar))
        self.assertEqual(ar["memory"]["read_k"], 5)
        recipe = entry.normalize_recipe(dmd)
        self.assertEqual(entry.contract(recipe)["num_denoising_evaluations"], 4)
        self.assertEqual(recipe["alignment"]["chunk_sizes"], ar["ar"]["chunk_sizes"])
        for key, value in recipe["memory"].items():
            if key not in ("enabled", "generated_writeback_training"):
                self.assertEqual(ar["memory"][key], value)
        for role in ("student", "critic"):
            for i in range(0, 20, 4):
                self.assertEqual(sorted(balanced_exit(42, role, i + j) for j in range(4)), list(range(4)))
        self.assertEqual(len(objectives.grid(4, "cpu")), 5)

    def test_imports_and_cli(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from run import main

        for stage in ("ar", "dmd", "bi"):
            actions = ["train", "infer"] + (["check"] if stage == "dmd" else [])
            for action in actions:
                with self.subTest(stage=stage, action=action), redirect_stdout(StringIO()) as text:
                    with self.assertRaises(SystemExit) as result:
                        main([stage, action, "--help"])
                    self.assertEqual(result.exception.code, 0)
                    self.assertIn("usage:", text.getvalue())
                    if (stage, action) == ("dmd", "infer"):
                        self.assertIn("--offload-kv", text.getvalue())

    def test_model_layout(self):
        from mora_world.models.conditioning import resolve_condition_modes
        from mora_world.models.h3 import MoRAWorldDiT

        cfg = config("bi")
        modes = resolve_condition_modes(cfg, scope="training")
        with torch.device("meta"):
            stub = torch.nn.Module()
            stub.hidden_size = 7168
            stub.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            for block in stub.blocks:
                block.attn = torch.nn.Module()
                block.attn.head_dim = 128
            args = dict(
                modes=modes, height=480, width=832, action_adaln_default=cfg["model"]["action_adaln_default"]
            )
            base = MoRAWorldDiT(stub, **args)
            student = MoRAWorldDiT(stub, distillation=True, **args)
        self.assertIsNone(base.ar_checkpoint_scopes)
        self.assertEqual(len(student.ar_checkpoint_scopes), len(stub.blocks))
        self.assertEqual(
            {k: v.shape for k, v in base.state_dict().items()},
            {k: v.shape for k, v in student.state_dict().items()},
        )
        self.assertFalse(base.group_action_rows)
        self.assertTrue(student.group_action_rows)

    def test_backbone_config(self):
        from mora_world.config import normalize_config

        for stage in ("bi", "ar"):
            cfg = config(stage)
            normalized = normalize_config(cfg)
            self.assertEqual(normalized["backbone"], cfg["backbone"])
            self.assertIsNot(normalized["backbone"], cfg["backbone"])
            del cfg["backbone"]
            with self.assertRaisesRegex(ValueError, "backbone"):
                normalize_config(cfg)

    def test_reference_only(self):
        from mora_world.config import normalize_config
        from mora_world.models.conditioning import resolve_condition_modes

        for stage in ("bi", "ar"):
            cfg = config(stage)
            self.assertEqual(normalize_config(cfg), cfg)
            with self.assertRaises(ValueError):
                normalize_config(dict(cfg, training_recipe={"name": "unsupported"}))
            for key, value in (
                ("action", "none"),
                ("camera", "none"),
                ("action_map", "actionmap_reference_1fps"),
            ):
                with self.assertRaises(ValueError):
                    normalize_config(dict(cfg, conditions={**cfg["conditions"], key: value}))
            cfg["conditions"]["action_map"] = "actionmap_reference_2fps"
            if stage == "bi":
                self.assertEqual(resolve_condition_modes(normalize_config(cfg)).action_map_reference_fps, 2)
            else:
                with self.assertRaises(ValueError):
                    normalize_config(cfg)

    def test_parallelism_and_sampling(self):
        from mora_world.training.distributed_config import deepspeed_config
        from mora_world.training.routed_epochs import ROUTES, RoutedMixedEpochPlan

        bi = deepspeed_config(config("bi"), 8, 100)["zero_optimization"]
        ar = deepspeed_config(config("ar"), 8, 100)["zero_optimization"]
        self.assertEqual(bi["offload_param"]["device"], "cpu")
        self.assertNotIn("offload_param", ar)
        self.assertEqual(ar["offload_optimizer"]["device"], "cpu")
        for routes in (
            ROUTES,
            ROUTES + ("magpie", "revisit_behavior", "revisit_galaxea", "revisit_matterport"),
        ):
            branches = {k: [i] for i, k in enumerate(routes[1:])}
            plan = RoutedMixedEpochPlan(dataset_size=1, world_size=1, routes=routes, route_indices=branches)
            self.assertEqual(list(plan.windows_by_route), list(routes))
            self.assertEqual(plan.total_steps, len(routes))
            self.assertEqual(set(plan.order(0)), set(routes))

    def test_revisit_visibility(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from mora_world.data import revisit_data as revisit

        row = dict(
            source=next(iter(revisit.SOURCES)),
            clip_id="a",
            source_episode_id="e",
            cache="cache",
            condition_kind="camera_only",
            history_start=1,
            anchor_frame=0,
            reference_condition="test",
        )
        cache = dict(
            latents=torch.randn(1, 24, 40, 2, 2),
            silent_audio=torch.zeros(1, 2, 1),
            anchor=torch.zeros(1),
            prompt_embeds=torch.zeros(1),
            text_token_tags=torch.zeros(1),
            camera={},
            actions=torch.zeros(1),
            anchor_camera=dict(viewmat=torch.eye(4), intrinsic=torch.eye(3)),
        )
        reader = revisit.RevisitInputAssembler.__new__(revisit.RevisitInputAssembler)
        reader.rows = [row]
        pipe = SimpleNamespace(torch_dtype=torch.float32)
        with (
            patch.object(reader, "encode_reference", return_value=torch.zeros_like(cache["latents"])),
            patch.object(revisit, "validate_cache"),
            patch.object(revisit, "RevisitCatalog"),
            patch.object(revisit, "pack_reference", return_value=({}, None, None)),
        ):
            for observed_only in (False, True):
                reader.observed_only = observed_only
                x, _, _ = reader.build_inputs_from_window(0, cache, pipe, "cpu")
                self.assertEqual("input_latents" in x, not observed_only)
                self.assertEqual("observed_prefix" in x, observed_only)
                if observed_only:
                    torch.testing.assert_close(x["observed_prefix"], cache["latents"][:, :, :25])
                    self.assertNotEqual(x["observed_prefix"].data_ptr(), cache["latents"].data_ptr())

    def test_ar_sampler(self):
        from mora_world.ar.revisit_epochs import RevisitMixedEpochPlan
        from mora_world.training.routed_epochs import ROUTES

        plan = RevisitMixedEpochPlan(
            dataset_size=2,
            world_size=1,
            fold_metadata_sha256="fold",
            route_indices={name: [i] for i, name in enumerate(ROUTES[1:])},
            revisit_indices={
                "magpie": [0],
                "revisit_behavior": [1],
                "revisit_galaxea": [2],
                "revisit_matterport": [3],
            },
        )
        self.assertEqual(plan.windows_by_route["fold"], 2)
        self.assertEqual(plan.total_steps, 11)
        order = plan.order(0)
        self.assertEqual(sorted(plan.index(order, i, 0) for i in range(plan.total_steps)), list(range(11)))

    def test_camera_adapter_and_resize(self):
        from mora_world.data.resize_geometry import resize_frames_numpy, resize_intrinsics
        import numpy as np

        pixels = np.zeros((2, 10, 20, 3), dtype=np.uint8)
        self.assertEqual(resize_frames_numpy(pixels, (5, 10)).shape, (2, 5, 10, 3))
        out = resize_intrinsics(np.eye(3), (10, 20), (5, 10))
        np.testing.assert_allclose(out, [[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]])

    def test_dmd_cpu_history(self):
        from mora_world.dmd.m5_sgf import _CPUHistory

        history = _CPUHistory(torch.device("cpu"))
        self.assertIsNone(history.get(0))
        for length in (5, 10):
            tensors = torch.arange(4 * length, dtype=torch.bfloat16).reshape(2, 2, length)
            pairs = tuple(tuple(side) for side in tensors)
            history[0] = pairs
            torch.testing.assert_close(history.get(0), pairs, rtol=0, atol=0)
        history.clear()
        self.assertIsNone(history.get(0))

    def test_dmd_audio_and_schedule(self):
        from mora_world.dmd.config import normalize_recipe
        from mora_world.dmd.objectives import score_inputs, prepare_student_inputs

        c = normalize_recipe(config("dmd"))
        rng = torch.Generator().manual_seed(7)
        inputs = {"silent_audio_latents": torch.zeros(2, 32, 10)}
        sampled = prepare_student_inputs(inputs, rng, c)
        scored = score_inputs(torch.zeros(1, 24, 5, 2, 2), inputs, rng, c)
        self.assertFalse(torch.equal(sampled["distill_audio"], scored.audio))
        self.assertEqual(scored.noisy.shape[2], 5)

    def test_reference_bundle_schema(self):
        from mora_world.checkpoints.bundle import resolve_checkpoint, SCHEMA

        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "manifest.json"
            for schema in ("unsupported", SCHEMA):
                manifest.write_text(json.dumps({"schema": schema}))
                if schema == SCHEMA:
                    self.assertEqual(resolve_checkpoint(d)[0], manifest)
                else:
                    with self.assertRaises(ValueError):
                        resolve_checkpoint(d)

    def test_reference_window(self):
        """Use synthetic latents in place of a VAE, then run the real H3 packer."""
        from unittest.mock import patch
        from types import SimpleNamespace
        from mora_world.data.windows import WindowAssembler, packed_pipe
        from mora_world.models.conditioning import resolve_condition_modes

        cfg = config("bi")
        cfg["model"].update(width=64, height=64)
        reader = WindowAssembler.__new__(WindowAssembler)
        reader.model = cfg["model"]
        reader.train_num_frames = 158
        reader.prompt_input_contract = cfg["data"]["prompt_input_contract"]
        reader.cache_modalities = ["video", "text"]
        reader.online_modalities = ["action", "camera", "action_map"]
        latent = torch.zeros(1, 24, 47, 4, 4)
        controls = dict(
            action=torch.zeros(157, 52),
            camera=torch.eye(4).repeat(158, 1, 1),
            action_map=torch.zeros(3, 158, 64, 64),
            fps=24.0,
        )
        window = SimpleNamespace(
            metadata_index=0,
            record={},
            cached={"video": {}},
            window_condition={},
            online_sample=controls,
            text_policy="window",
            input_latents=latent,
            silent_audio=torch.zeros(2, 32, 263),
            keyframe_anchor=torch.zeros(4, 96),
            prompt_embeds=torch.zeros(4, 5120),
            text_token_tags=torch.zeros(4, dtype=torch.long),
        )
        pipe = packed_pipe(torch.device("cpu"))
        pipe.video_vae = None
        with patch("mora_world.models.action_map_reference.encode_action_map", return_value=latent):
            for name, count in [("actionmap_reference", 47), ("actionmap_reference_2fps", 14)]:
                cfg["conditions"]["action_map"] = name
                reader.condition_modes = resolve_condition_modes(cfg)
                x, _ = reader.build_inputs_from_window(window, pipe, torch.device("cpu"))
                self.assertEqual(x["mobact_conditions"]["action_groups"].shape, (47, 209))
                self.assertEqual(x["ref_visual_anchor"].shape, ((count + 1) * 4, 96))
                self.assertEqual(len(x["packed"]["img_pos"]), (count + 1 + 47) * 4)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

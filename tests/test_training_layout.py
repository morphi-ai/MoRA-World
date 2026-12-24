"""CPU-only checks for data-driven training configurations."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mora_world.ar.checkpoint import SHARED_SCHEMA
from mora_world.ar.revisit_epochs import RevisitMixedEpochPlan
from mora_world.checkpoints.bundle import SCHEMA, file_digest
from mora_world.dmd import inputs, train
from mora_world.training.layout import prepare_metadata, record_layout
from mora_world.training.routed_epochs import ROUTES, RoutedMixedEpochPlan
from mora_world.training.sequence_parallel import TrainingParallelism

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


class TrainingLayout(unittest.TestCase):
    def test_clip_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("bi", "ar"):
                stage = config(name)["stage2"]
                self.assertEqual(stage["metadata"], "../data/clips.jsonl")
                path = Path(folder) / f"{name}.jsonl"
                stage["metadata"] = str(path)
                with self.assertRaises(FileNotFoundError):
                    prepare_metadata(stage)
                path.touch()
                path.with_suffix(".window_conditions_ready.json").write_text(
                    json.dumps({"source_counts": {"b": 3, "a": 1}})
                )
                prepare_metadata(stage)
                self.assertEqual(stage["metadata"], str(path))
                self.assertEqual(stage["sources"], ["a", "b"])

    def test_plan_and_launch_sizes(self):
        parallel = TrainingParallelism(2, 0, 8, None)
        shared = dict(
            dataset_size=9,
            world_size=parallel.data_world,
            route_indices={r: [i] for i, r in enumerate(ROUTES[1:])},
        )
        bi = RoutedMixedEpochPlan(**shared)
        ar = RevisitMixedEpochPlan(**shared, revisit_indices={"revisit_behavior": [0], "magpie": [1, 2]})
        for name, plan in (("bi", bi), ("ar", ar)):
            cfg = config(name)
            with patch.dict(os.environ, LOCAL_WORLD_SIZE="4"):
                record_layout(cfg, plan, parallel)
            self.assertEqual(cfg["distributed"]["nodes"], 2)
            self.assertEqual(cfg["sampling"]["logical_batch_size"], 4)
            self.assertEqual(cfg["sampling"]["total_steps"], 8 if name == "bi" else 10)
            self.assertEqual(cfg["sampling"]["windows_by_route"], plan.windows_by_route)
        self.assertEqual(cfg["stage2"]["magpie"]["windows"], 2)

    def test_distillation_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bi, ar = config("bi"), config("ar")
            for name in ("clips.jsonl", "conditions_ready.json", "weights", "silence", "extra.jsonl"):
                (root / name).touch()
            for cfg in (bi, ar):
                cfg["backbone"]["base_transformer"] = str(root)
                cfg["stage2"].update(metadata=str(root / "clips.jsonl"), sources=["example"])
                cfg["stage2"]["multiview"].update(
                    preparation_root=str(root), candidates=str(root / "clips.jsonl"),
                    prompt_index=str(root / "clips.jsonl"),
                )
            bi["sampling"]["windows_by_route"] = {"fold": 7}
            ar["sampling"]["windows_by_route"] = {"fold": 7, "magpie": 4}
            teacher, student = root / "teacher.json", root / "student.json"
            components = {key: {"file": "weights"} for key in ("cam_lora", "condition_adapter")}
            teacher.write_text(json.dumps(dict(schema=SCHEMA, config=bi, components=components, step=1)))
            student.write_text(json.dumps(dict(
                schema=SHARED_SCHEMA, parent={"sha256": file_digest(teacher)},
                config=ar, step=2, weight_source="live", file="weights",
            )))
            extra = config("extra_data")
            extra["magpie"].update(manifest=str(root / "extra.jsonl"), silence=str(root / "silence"))
            extra["revisit"]["metadata"] = str(root / "extra.jsonl")
            path = root / "extra.json"
            path.write_text(json.dumps(extra))
            env = dict(NEW_AR_CKPT=str(student), NEW_BI_CKPT=str(teacher), WORLD_SIZE="4")
            with patch.dict(os.environ, env, clear=True), patch.object(inputs, "EXTRA", path):
                recipe, report = train.recipe()
                self.assertEqual(report["effective_batch"], 4)
                self.assertEqual(report["windows"], 11)
                self.assertEqual(inputs.data_config(recipe)["stage2"]["metadata"], bi["stage2"]["metadata"])
                with patch.dict(os.environ, DMD_NNODES="2", DMD_SP="2"):
                    self.assertEqual(train.recipe()[1]["effective_batch"], 16)
                teacher.write_text(teacher.read_text() + " ")
                with self.assertRaisesRegex(ValueError, "parent"):
                    train.recipe()

"""Read cached video clips and controls for distillation."""

import hashlib
import json
import sys
from functools import cached_property
from pathlib import Path

import torch
import torch.distributed as dist

from mora_world.checkpoints.bundle import file_digest
from mora_world.training.routed_epochs import RoutedMixedEpochPlan

BI = Path(__file__).resolve().parents[2] / "configs" / "bi.json"
EXTRA = BI.with_name("extra_data.json")


def extra_config():
    extra = json.loads(EXTRA.read_text())
    for route, field in [("magpie", "manifest"), ("revisit", "metadata")]:
        spec = extra[route]
        if spec.get(field + "_sha256") is None:
            spec[field + "_sha256"] = file_digest(Path(spec[field]))
    return extra


def data_config(recipe):
    cfg = json.loads(BI.read_text())
    extra = extra_config()
    for k in ("magpie", "revisit"):
        cfg["stage2"][k] = extra[k]
    cfg["stage2"].update(metadata=recipe["train_metadata"], sources=recipe["train_sources"])
    cfg["sampling"]["windows_by_route"] = recipe["windows_by_route"]
    cfg["memory"] = {"history_policy": "recent5"}
    return cfg


class Windows:
    def __init__(self, world, seed, *, config, memory=True):
        self.memory = memory
        from mora_world.data.magpie_data import MagpieInputAssembler
        from mora_world.data.multiview_data import MultiviewInputAssembler
        from mora_world.data.revisit_data import RevisitInputAssembler
        from mora_world.data.windows import make_assembler

        self.fold = make_assembler(config, sources="all")
        self.white = MultiviewInputAssembler(config)
        self.white.prepare(None, 0, world)
        routes = self.white.routed_window_indices()
        self.magpie = MagpieInputAssembler(config)
        self.revisit = RevisitInputAssembler(config, observed_only=True)
        self.magpie_start = len(self.fold) + len(self.white)
        self.revisit_start = self.magpie_start + len(self.magpie)
        # All non-Fold indices in RoutedMixedEpochPlan are relative to len(fold).
        routes["magpie"] = range(len(self.white), len(self.white) + len(self.magpie))
        for route, ids in self.revisit.routed_window_indices().items():
            routes[route] = [len(self.white) + len(self.magpie) + i for i in ids]
        digest = hashlib.sha256(
            ":".join(
                (
                    file_digest(config["stage2"]["multiview"]["candidates"]),
                    self.magpie.manifest_sha256,
                    self.revisit.spec["metadata_sha256"],
                )
            ).encode()
        ).hexdigest()
        from mora_world.training.routed_epochs import ROUTES

        self.plan = RoutedMixedEpochPlan(
            routes=ROUTES + ("magpie", "revisit_behavior", "revisit_galaxea", "revisit_matterport"),
            dataset_size=len(self.fold),
            world_size=world,
            seed=seed,
            route_indices=routes,
            fold_metadata_sha256=self.fold.manifest_sha256,
            routes_sha256=digest,
        )
        if self.plan.windows_by_route != config["sampling"]["windows_by_route"]:
            raise ValueError(f"Window counts differ from the checkpoints: {self.plan.windows_by_route}")
        self.order = self.plan.order(0)

    @cached_property
    def fold_sources(self):
        # Read metadata only, once on rank zero. Honor the BI reader's selector.
        distributed = dist.is_initialized()
        data = [None]
        if not distributed or dist.get_rank() == 0:
            with self.fold.manifest.open("rb") as stream:
                labels = [sys.intern(json.loads(line)["source"]) for line in stream]
            if len(labels) != len(self.fold.records):
                raise ValueError("Fold metadata offsets and rows disagree")
            selected = self.fold.selected_indices
            data[0] = labels if selected is None else [labels[i] for i in selected]
        if distributed:
            dist.broadcast_object_list(data, src=0)
        return data[0]

    def source(self, index):
        if index < len(self.fold):
            return self.fold_sources[index]
        if index >= self.revisit_start:
            return self.revisit.rows[index - self.revisit_start]["source"]
        if index >= self.magpie_start:
            return "SolarRendererMagpie"
        return self.white.windows[index - len(self.fold)][0]["source"]

    def route(self, index):
        from mora_world.data.revisit_data import SOURCES

        if index < 0 or index >= self.revisit_start + len(self.revisit):
            raise IndexError(index)
        if index >= self.revisit_start:
            return SOURCES[self.source(index)]
        if index >= self.magpie_start:
            return "magpie"
        if index >= len(self.fold):
            return self.white.windows[index - len(self.fold)][3]["group"]
        return "fold"

    def read(self, draw, rank, device):
        index = self.plan.index(self.order, draw, rank)
        route = self.plan.schedule[draw][0]
        return self.read_index(route, index, device)

    def read_index(self, route, index, device):
        from mora_world.data.windows import packed_pipe

        if self.route(index) != route:
            raise ValueError("Route/index mismatch")
        if route == "magpie":
            local = index - self.magpie_start
            batch, info = self.magpie.build_inputs(local, packed_pipe(device), device)
            check_window(batch)
            return batch, dict(info, index=index, route=route, local_index=local)
        if route.startswith("revisit_"):
            local = index - self.revisit_start
            batch, cat, info = self.revisit.build_inputs(local, packed_pipe(device), device)
            if self.memory:
                batch["revisit_catalog"] = cat
            check_window(batch)
            return batch, dict(info, index=index, route=route, local_index=local)
        reader, local = (self.fold, index) if route == "fold" else (self.white, index - len(self.fold))
        from mora_world.memory.catalog import make_catalog

        window = reader.read_window(local)
        batch, provenance = reader.build_inputs_from_window(window, packed_pipe(device), device)
        if self.memory:
            batch["observed_catalog"] = make_catalog(reader, window, batch, past_only=True)
        check_window(batch)
        return batch, dict(provenance, index=index, route=route, local_index=local)


def check_window(x):
    c = x["mobact_conditions"]
    t, h, w = c["latent_shape"]
    rows = c["tokens_per_frame"]
    camera = c.get("camera_default_prope")
    observed = x.get("observed_prefix")
    if observed is None:
        if (
            t != 47
            or x["input_latents"].shape != (1, 24, t, h, w)
            or x["silent_audio_latents"].shape != (2, 32, 263)
        ):
            raise ValueError("Expected a 158-frame window")
    elif (
        t != 40
        or observed.shape != (1, 24, 25, h, w)
        or "input_latents" in x
        or "memory_anchor_camera" not in c
        or camera is None
    ):
        raise ValueError("Expected 25 observed latents and 15 generated targets")
    if c.get("camera_valid") is False:
        if (
            camera is not None
            or c.get("action_valid") is not False
            or "action_groups" in c
            or "observed_catalog" in x
        ):
            raise ValueError("Magpie must have no geometric bank, camera or action")
    elif (
        camera is None
        or len(c["action_groups"]) != t
        or len(camera["frame_ids"]) != (3 * t if "visual_camera_track_ids" in camera else t)
    ):
        raise ValueError("Camera or action track does not match window")
    if (
        rows != h * w // 4
        or len(x["ref_visual_anchor"]) != (1 + t) * rows
        or len(x["packed"]["img_pos"]) != (1 + 2 * t) * rows
    ):
        raise ValueError("Unexpected dense reference geometry")
    ids = c["visual_reference_frame_ids"].reshape(t + 1, rows)
    if not torch.equal(ids[1:], torch.arange(t, device=ids.device)[:, None].expand(t, rows)):
        raise ValueError("Expected a dense, ordered reference track")
    if ids[0].any() or not torch.equal(x["keyframe_cond_anchor"], x["ref_visual_anchor"][:rows]):
        raise ValueError("Ready anchor does not match packed first frame")

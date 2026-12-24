"""AR M5 retrieval for SGF. Only completed generation can populate this window."""

import hashlib

import numpy as np
import torch

from mora_world.data.multiview import VIEWS
from mora_world.memory.catalog import MemoryCatalog, pixel_K
from mora_world.memory.online import OnlineMemoryBank
from mora_world.memory.packing import row_camera, with_memory
from mora_world.models.camera import invert_se3


class SGFBank:
    def __init__(self, inputs, options, *, training, seed):
        if "input_latents" in inputs:
            raise ValueError("SGF bank cannot access target RGB")
        self.options = options
        self.training = training
        self.seed = seed
        self.observed = cat = inputs["observed_catalog"]
        self.start = cat.window_start
        if any(e["available_end"] > self.start or e["scene"] != cat.scene for e in cat.entries):
            raise ValueError("Illegal pre-window observation")
        c = inputs["mobact_conditions"]
        self.frames = t = c["latent_shape"][0]
        r = c["tokens_per_frame"]
        v, k = row_camera(inputs)
        self.poses = cat.anchor_pose @ invert_se3(v[-t * r :].reshape(t, r, 4, 4).cpu())
        self.K = k[-t * r :].reshape(t, r, 3, 3).cpu()
        rows = (
            [h * w // 4 for h, w, _, _ in VIEWS.values()]
            if "visual_camera_track_ids" in c["camera_default_prope"]
            else [r]
        )
        self.bank = OnlineMemoryBank(
            cat.scene,
            anchor_pose=cat.anchor_pose,
            image_size=cat.image_size,
            fps=cat.fps,
            observed_cutoff=self.start,
            rows_per_view=rows,
        )
        self.records = []
        self.observed_cache = {}
        self.startup = training and self.draw("startup") < options["startup_probability"]

    def draw(self, label):
        key = f"{self.seed}:{self.observed.scene}:{self.start}:{label}"
        return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) / 2**64

    def commit(self, block, value):
        lo = block * 5
        if value.size(2) != 5:
            if lo + value.size(2) != self.frames:
                raise ValueError("Partial middle block")
            return
        frame = self.start + 17 * block
        self.bank.append(
            value.detach(),
            frame,
            self.poses[lo : lo + 5],
            self.K[lo : lo + 5],
            source="generated",
            completed_until=frame + 17,
        )

    def read(self, block):
        cat = self.observed
        current = self.start + 17 * block
        history_start = self.start + 17 * max(0, block - 5)
        dropout = self.training and self.draw(block) < self.options["dropout"]
        candidates = ([] if self.startup else cat.entries) + self.bank.entries
        if any(e["scene"] != cat.scene or e["available_end"] > current for e in candidates):
            raise ValueError("Cross-scene or future memory")

        def selected(items):
            missing = [e for e in items if e["source"] == "observed" and e["id"] not in self.observed_cache]
            if missing:
                values = cat.load_selected(missing) if cat.load_selected else map(cat.loader, missing)
                for e, value in zip(missing, values, strict=True):
                    self.observed_cache[e["id"]] = value
            for e in items:
                yield (self.observed_cache if e["source"] == "observed" else self.bank.payloads)[e["id"]]

        pool = MemoryCatalog(
            cat.scene,
            candidates,
            lambda e: next(selected([e])),
            anchor_pose=cat.anchor_pose,
            image_size=cat.image_size,
            fps=cat.fps,
            window_start=self.start,
        )
        pool.load_selected = selected
        lo = 5 * block
        idx = [i for i in (lo, lo + 2, lo + 4) if i < self.frames]
        if self.frames - lo == 2:
            idx.append(lo + 1)
        q = self.poses[idx, -1].numpy()
        k = np.stack([pixel_K(i.numpy(), cat.image_size) for i in self.K[idx, -1]])
        patches, views, intrinsic, trace = pool.retrieve(
            q,
            k,
            current_frame=current,
            history_start=history_start,
            options=dict(self.options, policy="none") if dropout else self.options,
        )
        if len(trace) > 5 or any(e["available_end"] > history_start for e in trace):
            raise ValueError("M5 overlaps recent history")
        self.records.append(
            dict(
                block=block,
                current=current,
                history_start=history_start,
                startup=self.startup,
                dropout=dropout,
                hits=trace,
            )
        )
        return None if not trace else (patches, views, intrinsic)


def attach(inputs, groups):
    sizes = [0 if group is None else len(group[0]) for group in groups]
    if any(n > 5 for n in sizes):
        raise ValueError("M5 accepts at most five slices per chunk")
    active = [g for g in groups if g is not None]
    if active:
        patches, views, K = [torch.cat(parts) for parts in zip(*active)]
        inputs = with_memory(inputs, patches, views, K, segments=len(groups))
    return dict(inputs, memory_sizes=sizes)


class RevisitBank:
    """The curated bank is fixed at the observation cutoff. W6 handles generated history."""

    def __init__(self, cat, options, training, seed):
        self.cat, self.options, self.training, self.seed = cat, options, training, seed
        self.records = []
        if cat.row["observed_cutoff"] != cat.window_start + 85:
            raise ValueError("Revisit history must contain five observed blocks")

    def read(self, block):
        if not 5 <= block < 8:
            raise ValueError("Only return blocks may retrieve memory")
        current = self.cat.window_start + 17 * block
        key = f"{self.seed}:{self.cat.scene}:{current}"
        draw = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) / 2**64
        drop = self.training and draw < self.options["dropout"]
        options = dict(self.options, policy="none") if drop else self.options
        z, v, k, trace = self.cat.retrieve(
            None, None, current_frame=current, history_start=current - 85, options=options
        )
        if len(trace) > 5 or any(
            e["source"] != "observed"
            or e["available_end"] > min(current - 85, self.cat.row["observed_cutoff"])
            for e in trace
        ):
            raise ValueError("Revisit memory overlaps W6 or a target")
        self.records.append(
            dict(
                block=block,
                current=current,
                history_start=current - 85,
                startup=False,
                dropout=drop,
                hits=trace,
            )
        )
        return (z, v, k) if trace else None


def bank_for_window(inputs, config):
    if not config["memory"]["enabled"] or inputs["mobact_conditions"].get("camera_valid") is False:
        return None
    training = not config.get("_inference")
    seed = inputs.get("draw_seed", config["seed"])
    if "observed_prefix" in inputs:
        return RevisitBank(inputs["revisit_catalog"], config["memory"], training, seed)
    return SGFBank(inputs, config["memory"], training=training, seed=seed)

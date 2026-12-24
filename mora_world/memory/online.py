"""Episode-isolated observed/generated bank with complete-block causal commits."""

import torch
from diffsynth.models.minimax_h3_dit import patchify_video

from mora_world.memory.catalog import MemoryCatalog, homogeneous, pixel_K


class OnlineMemoryBank:
    def __init__(self, scene, *, anchor_pose, image_size, fps, observed_cutoff, rows_per_view, capacity=4096):
        self.scene = str(scene)
        self.anchor_pose = homogeneous(anchor_pose)
        self.image_size = tuple(image_size)
        self.fps = float(fps)
        self.observed_cutoff = int(observed_cutoff)
        self.rows_per_view = list(rows_per_view)
        self.capacity = int(capacity)
        self.entries = []
        self.payloads = {}
        self.next_frame = None
        if not self.scene or self.fps <= 0 or self.capacity < 5:
            raise ValueError("Invalid online bank options")

    def append(self, z, start, poses, intrinsic, *, source, completed_until, scene=None):
        if scene is not None and scene != self.scene:
            raise ValueError("Cross-episode Memory write")
        if source not in ("observed", "generated"):
            raise ValueError("Unknown Memory provenance")
        if z.ndim != 5 or z.shape[:3] != (1, 24, 5) or not torch.isfinite(z).all():
            raise ValueError("Only complete finite 17-frame blocks may enter Memory")
        if self.next_frame is not None and start != self.next_frame:
            raise ValueError("Memory writes must be consecutive")
        if start + 17 > completed_until:
            raise ValueError("Cannot commit an unfinished/future block")
        if source == "observed" and start + 17 > self.observed_cutoff:
            raise ValueError("Observed GT after the startup cutoff is forbidden")
        if source == "generated" and start < self.observed_cutoff:
            raise ValueError("Generated block overlaps observed startup")
        r = sum(self.rows_per_view)
        poses = homogeneous(poses).cpu()
        intrinsic = torch.as_tensor(intrinsic, dtype=torch.float32).cpu()
        if poses.shape != (5, r, 4, 4) or intrinsic.shape != (5, r, 3, 3):
            raise ValueError("Online cameras must align with every patch")
        patches = patchify_video(z.detach().cpu()).reshape(5, r, 96)
        for j, offset in enumerate((0, 1, 5, 9, 13)):
            identity = f"{self.scene}:{start}:{j}"
            frame = start + offset
            self.entries.append(
                dict(
                    id=identity,
                    scene=self.scene,
                    frame=frame,
                    available_end=start + 17,
                    block_start=start,
                    pose=poses[j, -1].numpy(),
                    K=pixel_K(intrinsic[j, -1].numpy(), self.image_size),
                    source=source,
                )
            )
            self.payloads[identity] = (patches[j].clone(), poses[j].clone(), intrinsic[j].clone())
        while len(self.entries) > self.capacity:
            self.payloads.pop(self.entries.pop(0)["id"])
        self.next_frame = start + 17

    def catalog(self, window_start=0):
        return MemoryCatalog(
            self.scene,
            self.entries,
            lambda e: self.payloads[e["id"]],
            anchor_pose=self.anchor_pose,
            image_size=self.image_size,
            fps=self.fps,
            window_start=window_start,
        )

    def state_dict(self):
        entries = [
            {**e, "pose": torch.from_numpy(e["pose"].copy()), "K": torch.from_numpy(e["K"].copy())}
            for e in self.entries
        ]
        return dict(
            schema="ref2va_online_memory_v1",
            scene=self.scene,
            anchor_pose=self.anchor_pose,
            image_size=self.image_size,
            fps=self.fps,
            observed_cutoff=self.observed_cutoff,
            rows_per_view=self.rows_per_view,
            capacity=self.capacity,
            entries=entries,
            payloads=self.payloads,
            next_frame=self.next_frame,
        )

    @classmethod
    def from_state_dict(cls, state, *, scene):
        if state["schema"] != "ref2va_online_memory_v1" or scene != state["scene"]:
            raise ValueError("Memory snapshot/episode mismatch")
        keys = ("anchor_pose", "image_size", "fps", "observed_cutoff", "rows_per_view", "capacity")
        bank = cls(scene, **{key: state[key] for key in keys})
        bank.next_frame = state["next_frame"]
        bank.entries = [{**e, "pose": e["pose"].numpy(), "K": e["K"].numpy()} for e in state["entries"]]
        bank.payloads = state["payloads"]
        if len(bank.entries) > bank.capacity or {e["id"] for e in bank.entries} != set(bank.payloads):
            raise ValueError("Invalid Memory snapshot")
        if any(e["available_end"] > bank.next_frame for e in bank.entries):
            raise ValueError("Snapshot contains future Memory")
        return bank

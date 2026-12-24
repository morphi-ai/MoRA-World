"""Episode-wide, lazy observed-memory catalog for existing Fold/white caches."""

import copy
import hashlib

import numpy as np
import torch
from diffsynth.models.minimax_h3_dit import patchify_video

from mora_world.data.multiview import VIEWS
from mora_world.data.window_condition_stream_io import load_asset_metadata
from mora_world.memory.bank import select
from mora_world.memory.packing import row_camera, slice_inputs, with_memory
from mora_world.models.camera import invert_se3


def pixel_K(normalized, image_size):
    h, w = image_size
    k = np.asarray(normalized, dtype=np.float64).copy()
    k[0, :] *= w
    k[1, :] *= h
    k[0, 2] += w / 2
    k[1, 2] += h / 2
    return k


def homogeneous(poses):
    poses = torch.as_tensor(poses, dtype=torch.float32)
    if poses.shape[-2:] == (3, 4):
        out = torch.eye(4).expand(*poses.shape[:-2], 4, 4).clone()
        out[..., :3, :] = poses
        poses = out
    if poses.shape[-2:] != (4, 4) or not torch.isfinite(poses).all():
        raise ValueError("Invalid camera poses")
    return poses


def clone_slice(value, index):
    return (
        value.narrow_clone(2, index, 1)
        if hasattr(value, "narrow_clone")
        else value[:, :, index : index + 1].clone()
    )


class MemoryCatalog:
    def __init__(self, scene, entries, loader, *, anchor_pose, image_size, fps, window_start):
        self.scene = scene
        self.entries = entries
        self.loader = loader
        self.anchor_pose = homogeneous(anchor_pose)
        self.image_size = image_size
        self.fps = float(fps)
        self.window_start = int(window_start)
        self.load_selected = None

    def retrieve(
        self, query_poses, query_K, *, current_frame, history_start, excluded_blocks=(), options=None
    ):
        opts = options or {}
        # This is an on-disk catalog, NOT an online bank containing future RGB.
        # Only strictly completed past blocks enter retrieval; only selected
        # past payloads are materialized. No target RGB is read for selection.
        past = [
            e
            for e in self.entries
            if e["available_end"] <= current_frame and e["block_start"] not in excluded_blocks
        ]
        chosen, trace = select(
            past,
            query_poses,
            query_K,
            image_size=self.image_size,
            current_frame=current_frame,
            observed_cutoff=current_frame,
            history_start=history_start,
            fps=self.fps,
            policy=opts.get("policy", "fov_time"),
            read_k=opts.get("read_k", 5),
            min_overlap=opts.get("min_overlap", 0.05),
            time_weight=opts.get("time_weight", 0.05),
            time_tau=opts.get("time_tau", 30.0),
        )
        patches = []
        views = []
        intrinsics = []
        values = (
            self.load_selected(chosen) if self.load_selected and len(chosen) > 1 else map(self.loader, chosen)
        )
        for e, item, (z, poses, K) in zip(chosen, trace, values, strict=True):
            if z.shape[-1] != 96 or not torch.isfinite(z).all():
                raise ValueError("Invalid retrieved latent slice")
            patches.append(z)
            views.append(invert_se3(homogeneous(poses)) @ self.anchor_pose)
            intrinsics.append(K)
            item.update(
                scene=self.scene,
                source=e.get("source", "observed"),
                available_end=e["available_end"],
                block_start=e["block_start"],
            )
        return (
            (torch.stack(patches), torch.stack(views), torch.stack(intrinsics), trace)
            if patches
            else (None, None, None, trace)
        )


def make_catalog(reader, window, inputs, *, past_only=False):
    c = inputs["mobact_conditions"]
    r = c["tokens_per_frame"]
    t = c["latent_shape"][0]
    base_views, base_K = row_camera(inputs)
    head_K = base_K[-1].detach().cpu()
    multiview = c["camera_default_prope"].get("visual_camera_track_ids") is not None
    if hasattr(window, "online_sample"):
        record = window.record
        start = int(record.get("start_id", 0))
        video = window.cached["video"]
        spans = video["latent_frame_spans"]
        ds = copy.copy(reader.online_dataset)
        ds.num_frames = max(int(pair[1]) for pair in spans)
        ds.relativize_pose = False
        ds.zero_first_yaw = False
        pose, _, _, available, _ = ds._load_camera(
            record,
            0,
            ds.num_frames,
            source_hw=ds.intrinsic_source_hw_by_source.get(str(record.get("source"))),
        )
        poses = {"head": homogeneous(pose)}
        length = available if available is not None else len(pose)
        tensors = {"head": video["input_latents"]}
        names = ["head"]
        counts = [r]
        scene = str(record.get("video", record.get("video_id")))
        fps = float(window.online_sample["fps"])
        image_size = (reader.model["height"], reader.model["width"])
    else:
        record, _, start, route = reader.windows[window.index]
        spans = record["latent_frame_spans"]
        scene = record["fold_episode_id"]
        fps = record["fps"]
        names = list(VIEWS) if multiview else ["head"]
        counts = [VIEWS[name][0] * VIEWS[name][1] // 4 for name in names]
        poses = {}
        tensors = {}
        for name in names:
            files = record["views"][name]
            with np.load(files["camera"], allow_pickle=False) as f:
                poses[name] = homogeneous(f["pose"])
            tensors[name] = load_asset_metadata(files["rgb_latent_cache"])["data"]["input_latents"]
        length = min(len(p) for p in poses.values())
        image_size = (VIEWS["head"][0] * 16, VIEWS["head"][1] * 16)
    anchor = poses["head"][start]
    pixel = pixel_K(head_K.numpy(), image_size)
    # Verify the global camera gauge against the already audited AR reader.
    expected = invert_se3(poses["head"][start]) @ anchor
    actual = c["camera_default_prope"]["viewmats"][2 * t if multiview else 0].detach().cpu()
    torch.testing.assert_close(expected, actual, atol=2e-4, rtol=2e-4)
    entries = []
    for base in range(0, len(spans) - 4, 5):
        lo, hi = int(spans[base][0]), int(spans[base + 4][1])
        if hi - lo != 17 or hi > length or (past_only and hi > start):
            continue
        for index in range(base, base + 5):
            frame = int(spans[index][0])
            entries.append(
                dict(
                    id=f"{scene}:{index}",
                    scene=scene,
                    frame=frame,
                    latent_index=index,
                    available_end=hi,
                    block_start=lo,
                    pose=poses["head"][frame].numpy(),
                    K=pixel,
                    source="observed",
                )
            )

    def loader(entry, frames=None):
        index = entry["latent_index"]
        frame = entry["frame"]
        parts = []
        pp = []
        kk = []
        for name, count in zip(names, counts):
            frame_tensor = clone_slice(tensors[name], index) if frames is None else frames[name]
            parts.append(patchify_video(frame_tensor).cpu())
            pp.append(poses[name][frame].expand(count, 4, 4))
            kk.append(head_K.expand(count, 3, 3))
        return torch.cat(parts), torch.cat(pp), torch.cat(kk)

    def load_selected(chosen):
        ids = [e["latent_index"] for e in chosen]
        frames = {name: tensors[name].selected_frames(ids) for name in names}
        for i, e in enumerate(chosen):
            yield loader(e, {name: frames[name][i] for name in names})

    cat = MemoryCatalog(
        scene, entries, loader, anchor_pose=anchor, image_size=image_size, fps=fps, window_start=start
    )
    if all(hasattr(tensors[name], "selected_frames") for name in names):
        cat.load_selected = load_selected
    return cat


def history_blocks(target, policy="recent5"):
    if target < 0:
        raise ValueError("Negative target block")
    if policy == "recent5":
        return list(range(max(0, target - 5), target))
    raise ValueError("Unknown history policy")


def build_target(inputs, catalog, target, options, *, seed=0, training=True, startup=False):
    t = inputs["mobact_conditions"]["latent_shape"][0]
    r = inputs["mobact_conditions"]["tokens_per_frame"]
    if (target + 1) * 5 > t:
        raise ValueError("Target must be a complete five-latent block")
    policy = options.get("history_policy", "recent5")
    blocks = history_blocks(target, policy)
    ids = [b * 5 + j for b in blocks + [target] for j in range(5)]
    result = slice_inputs(inputs, ids, include_target=training)
    if catalog is None:
        if inputs["mobact_conditions"].get("camera_valid", True) is not False:
            raise ValueError("Geometric Memory requires a catalog for camera-conditioned samples")
        receipt = dict(
            scene=inputs["scene"],
            target_block=target,
            current_frame=target * 17,
            history_start=blocks[0] * 17 if blocks else target * 17,
            history_blocks=blocks,
            history_policy=policy,
            retrieval=[],
            dropout=False,
            startup=startup,
            bank_candidates=0,
            memory_count=0,
            target_GT_conditioning=training,
            camera_valid=False,
            action_valid=False,
        )
        result["memory_receipt"] = receipt
        return result, receipt
    current = catalog.window_start + target * 17
    recent_first = max(0, target - 5)
    history_start = catalog.window_start + recent_first * 17
    qv, qk = row_camera(inputs)
    ref = (t + 1) * r
    qids = torch.tensor([ref + (target * 5 + j) * r + r - 1 for j in (0, 2, 4)], device=qv.device)
    query_views = qv.index_select(0, qids).cpu()
    query_K = qk.index_select(0, qids).cpu()
    query_poses = (catalog.anchor_pose @ invert_se3(query_views)).numpy()
    query_pixels = np.stack([pixel_K(k.numpy(), catalog.image_size) for k in query_K])
    selected_options = dict(options)
    draw = (
        int(
            hashlib.sha256(f"{seed}:{catalog.scene}:{catalog.window_start}:{target}".encode()).hexdigest()[
                :16
            ],
            16,
        )
        / 2**64
    )
    dropout = training and draw < options.get("dropout", 0.1)
    if startup or dropout:
        selected_options["policy"] = "none"
    excluded = []
    patches, views, K, trace = catalog.retrieve(
        query_poses,
        query_pixels,
        current_frame=current,
        history_start=history_start,
        excluded_blocks=excluded,
        options=selected_options,
    )
    if patches is not None:
        result = with_memory(result, patches.to(inputs["ref_visual_anchor"]), views, K)
    receipt = dict(
        scene=catalog.scene,
        target_block=target,
        current_frame=current,
        history_blocks=blocks,
        history_start=history_start,
        history_policy=policy,
        retrieval=trace,
        dropout=dropout,
        startup=startup,
        bank_candidates=len(catalog.entries),
        memory_count=len(trace),
        target_GT_conditioning=training,
    )
    result["memory_receipt"] = receipt
    return result, receipt

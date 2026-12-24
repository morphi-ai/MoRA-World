"""Load cached observations and controls for camera revisits."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import torch

from mora_world.memory.bank import select
from mora_world.models.action_map_reference import encode_action_map, pack_reference
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.camera import frame_indices, invert_se3
from mora_world.models.pipeline import load_h3_pipeline_components

SOURCES = {
    "behavior1k_2026_challenge_demos": "revisit_behavior",
    "galaxea": "revisit_galaxea",
    "matterport3d_revisit": "revisit_matterport",
}


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cache(row):
    path = Path(row["cache"])
    if path.stat().st_size != row["cache_bytes"] or file_digest(path) != row["cache_sha256"]:
        raise ValueError("Revisit cache checksum or size mismatch: " + str(path))
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    if compressed:
        with gzip.open(path, "rb") as f:
            payload = f.read()
        value = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    else:
        value = torch.load(path, map_location="cpu", weights_only=True)
    validate_cache(value, row)
    return value


def validate_cache(cache, row):
    if (
        cache.get("schema") != "h3_observed_m4_v1"
        or cache.get("memory_representation") != "video_latent_slice_v1"
    ):
        raise ValueError("Unsupported revisit latent representation")
    if cache.get("encoding") != "h3_episode_cache_aligned_full_blocks_and_video_latent_memory":
        raise ValueError("Unknown revisit VAE/block contract")
    if cache.get("camera_contract") != "observed_anchor_origin_v1":
        raise ValueError("Unsupported revisit camera gauge")
    case = cache["case"]
    expected = dict(
        clip_id=row["clip_id"],
        source=row["source"],
        source_episode_id=row["source_episode_id"],
        start=row["anchor_frame"],
        history_start=row["history_start"],
        observed_cutoff=row["observed_cutoff"],
        rollout_chunks=3,
        condition_kind=row["condition_kind"],
    )
    if any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("Revisit cache/manifest identity or aligned times mismatch")
    if (
        cache["observed_cutoff"] != row["observed_cutoff"]
        or row["observed_cutoff"] - row["history_start"] != 85
    ):
        raise ValueError("Expected five real history blocks before the revisit")
    shapes = dict(
        latents=(1, 24, 40, 30, 52),
        anchor=(390, 96),
        actions=(40, 209),
        action_maps=(3, 136, 480, 832),
        raw_poses=(136, 4, 4),
        raw_K=(136, 3, 3),
    )
    for key, shape in shapes.items():
        value = cache[key]
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError("Bad revisit " + key)
    if cache["action_maps"].dtype != torch.uint8:
        raise ValueError("Revisit action maps must be cached RGB uint8")
    if (
        cache["prompt_embeds"].ndim != 2
        or cache["prompt_embeds"].shape[-1] != 5120
        or cache["text_token_tags"].shape != cache["prompt_embeds"].shape[:1]
    ):
        raise ValueError("Bad cached joint text/image embedding")
    if cache["silent_audio"].shape[:2] != (2, 32) or not torch.isfinite(cache["silent_audio"]).all():
        raise ValueError("Bad cached silence")
    cam = cache["camera"]
    n = len(cache["bank_frames"])
    if (
        cam["viewmats"].shape != (40, 4, 4)
        or cam["intrinsic"].shape != (40, 3, 3)
        or not torch.equal(cam["frame_ids"], torch.arange(40))
    ):
        raise ValueError("Bad revisit camera track")
    if cache["bank_patches"].shape != (n, 390, 96) or len(cache["bank_metadata"]) != n or not n:
        raise ValueError("Bad revisit memory bank")
    for key, shape in [
        ("bank_poses", (n, 4, 4)),
        ("bank_K", (n, 3, 3)),
        ("bank_viewmats", (n, 4, 4)),
        ("bank_intrinsic", (n, 3, 3)),
    ]:
        if cache[key].shape != shape or not torch.isfinite(cache[key]).all():
            raise ValueError("Bad " + key)
    for key in ("latents", "anchor", "actions", "prompt_embeds", "bank_patches"):
        if not torch.isfinite(cache[key]).all():
            raise ValueError("Nonfinite revisit input: " + key)
    for frame, entry in zip(cache["bank_frames"], cache["bank_metadata"]):
        if (
            entry["frame"] != frame
            or entry["available_end"] > cache["observed_cutoff"]
            or entry["block_start"] + 17 != entry["available_end"]
        ):
            raise ValueError("Revisit bank contains unavailable/future VAE content")
    if row["condition_kind"] == "camera_only" and torch.count_nonzero(cache["actions"]):
        raise ValueError("Camera-only sample unexpectedly contains robot actions")


class RevisitCatalog:
    """Preserve cached global-camera retrieval, normalized PRoPE, and frozen observed bank."""

    def __init__(self, cache, row):
        # Retrieval has no access to any RGB latents in the supervised span.
        self.cache = {
            key: cache[key]
            for key in (
                "observed_cutoff",
                "raw_poses",
                "raw_K",
                "bank_patches",
                "bank_viewmats",
                "bank_intrinsic",
            )
        }
        self.row = row
        self.scene = row["source"] + ":" + row["source_episode_id"]
        self.window_start = row["history_start"]
        self.fps = float(cache["fps"])
        self.image_size = (480, 832)
        self.anchor_pose = cache["raw_poses"][0] @ cache["camera"]["viewmats"][0]
        expected = invert_se3(cache["raw_poses"][frame_indices(136)]) @ self.anchor_pose
        torch.testing.assert_close(expected, cache["camera"]["viewmats"], atol=2e-3, rtol=1e-4)
        expected_bank = invert_se3(cache["bank_poses"]) @ self.anchor_pose
        torch.testing.assert_close(expected_bank, cache["bank_viewmats"], atol=2e-3, rtol=1e-4)
        self.entries = []
        for i, (frame, meta) in enumerate(zip(cache["bank_frames"], cache["bank_metadata"])):
            if frame == row["anchor_frame"]:
                continue
            self.entries.append(
                dict(
                    id=f"{row['clip_id']}:{frame}",
                    frame=frame,
                    slot=i,
                    block_start=meta["block_start"],
                    available_end=meta["available_end"],
                    pose=cache["bank_poses"][i].numpy(),
                    K=cache["bank_K"][i].numpy(),
                    source="observed",
                )
            )

    def retrieve(
        self, query_poses, query_K, *, current_frame, history_start, excluded_blocks=(), options=None
    ):
        options = options or {}
        offset = current_frame - self.window_start
        if (
            current_frame not in [self.row["observed_cutoff"] + 17 * j for j in range(3)]
            or history_start != current_frame - 85
        ):
            raise ValueError("Revisit target must use the cached aligned K3 / recent5 windows")
        if excluded_blocks:
            raise ValueError("Revisit adapter currently uses recent5; no synthetic clip-first sink")
        q = [offset + d for d in (0, 8, 16)]
        cache = self.cache
        chosen, trace = select(
            self.entries,
            cache["raw_poses"][q].numpy(),
            cache["raw_K"][q].numpy(),
            image_size=self.image_size,
            current_frame=current_frame,
            observed_cutoff=cache["observed_cutoff"],
            history_start=history_start,
            fps=self.fps,
            policy=options.get("policy", "fov_time"),
            read_k=options.get("read_k", 5),
            min_overlap=options.get("min_overlap", 0.05),
            time_weight=options.get("time_weight", 0.05),
            time_tau=options.get("time_tau", 30.0),
        )
        if not chosen:
            return None, None, None, trace
        ids = [e["slot"] for e in chosen]
        for e, record in zip(chosen, trace):
            record.update(
                scene=self.scene,
                source="observed",
                available_end=e["available_end"],
                block_start=e["block_start"],
            )
        r = 390
        return (
            cache["bank_patches"][ids],
            cache["bank_viewmats"][ids, None].expand(-1, r, -1, -1),
            cache["bank_intrinsic"][ids, None].expand(-1, r, -1, -1),
            trace,
        )


class RevisitInputAssembler:
    def __init__(self, config, *, observed_only=False):
        self.observed_only = observed_only
        self.config = config
        self.spec = config["stage2"]["revisit"]
        if config["memory"]["history_policy"] != "recent5":
            raise ValueError("Curated revisit adapter requires recent5")
        path = Path(self.spec["metadata"])
        if file_digest(path) != self.spec["metadata_sha256"]:
            raise ValueError("Curated revisit index changed")
        self.rows = [json.loads(line) for line in path.open()]
        if not self.rows or len({r["clip_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Empty/duplicate revisit index")
        if any(r["sample_type"] != "revisit" or r["source"] not in SOURCES for r in self.rows):
            raise ValueError("Non-revisit row in dedicated index")
        self._vae = None
        self._neutral = None

    def __len__(self):
        return len(self.rows)

    def routed_window_indices(self):
        result = {route: [] for route in SOURCES.values()}
        for i, row in enumerate(self.rows):
            result[SOURCES[row["source"]]].append(i)
        return {k: v for k, v in result.items() if v}

    def read_window(self, index):
        return load_cache(self.rows[index])

    @torch.no_grad()
    def encode_reference(self, cache, pipe, camera_only):
        if camera_only and self._neutral is not None:
            return self._neutral.to(pipe.device, dtype=pipe.torch_dtype)
        if self._vae is None:
            loaded = load_h3_pipeline_components(
                resolve_model_bundle(self.config["model"]["model_id"]),
                model_base=self.config["model"]["model_base"],
                components=("video_vae",),
                device=pipe.device,
                with_processor=False,
            )
            self._vae = loaded.video_vae
        if self._vae.clip_length != 17 or self._vae.tokens_chunk_size != 5:
            raise ValueError("Unexpected H3 VAE temporal codec")
        pipe.video_vae = self._vae
        rgb = (
            torch.full((3, 136, 1, 1), 50, dtype=torch.uint8).expand(3, 136, 480, 832)
            if camera_only
            else cache["action_maps"]
        )
        original_drop = self._vae.token_drop
        try:
            # 136=8x17 complete RGB blocks. Keep all 40 latent groups, instead
            # of the public 17n+5 interface's three-token tail drop.
            self._vae.token_drop = 0
            latent = encode_action_map(
                pipe, rgb.float() / 127.5 - 1, model=self.config["model"], target_shape=cache["latents"].shape
            )
        finally:
            self._vae.token_drop = original_drop
        if camera_only:
            self._neutral = latent.cpu().clone()
        return latent

    def build_inputs_from_window(self, index, cache, pipe, device):
        row = self.rows[index]
        validate_cache(cache, row)
        camera_only = row["condition_kind"] == "camera_only"
        maps = self.encode_reference(cache, pipe, camera_only)
        if maps.shape != cache["latents"].shape or not torch.isfinite(maps).all():
            raise ValueError("Bad dense revisit reference latents")

        def to(value):
            return value.to(device, dtype=pipe.torch_dtype)

        # AR trains on target latents. DMD only sees the 25 observed groups.
        if self.observed_only:
            video = maps
            payload = {"observed_prefix": to(cache["latents"][:, :, :25].contiguous()).detach().clone()}
        else:
            video = to(cache["latents"])
            payload = {"input_latents": video}
        audio = to(cache["silent_audio"])
        anchor = to(cache["anchor"])
        prompt = to(cache["prompt_embeds"])
        packed, refs, times = pack_reference(
            pipe,
            prompt_embeds=prompt,
            text_token_tags=cache["text_token_tags"],
            video_latents=video,
            audio_latents=audio,
            keyframe_anchor=anchor,
            map_latents=to(maps),
            map_frame_ids=list(range(40)),
        )
        cam = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cache["camera"].items()}
        actions = to(cache["actions"])
        if camera_only:
            actions = torch.zeros_like(actions)  # validity=0: no invented robot action label
        conditions = dict(
            latent_shape=tuple(maps.shape[2:]),
            tokens_per_frame=390,
            action_groups=actions,
            visual_reference_frame_ids=times,
            camera_default_prope=cam,
            memory_anchor_camera=dict(
                viewmats=cache["anchor_camera"]["viewmat"].to(device).expand(390, 4, 4),
                intrinsic=cache["anchor_camera"]["intrinsic"].to(device).expand(390, 3, 3),
            ),
        )
        inputs = dict(
            **payload,
            packed=packed,
            prompt_embeds=prompt,
            silent_audio_latents=audio,
            ref_visual_anchor=refs,
            keyframe_cond_anchor=anchor,
            mobact_conditions=conditions,
            ar_window_chunks=6,
        )
        provenance = dict(
            index=index,
            source=row["source"],
            group=SOURCES[row["source"]],
            clip_id=row["clip_id"],
            source_episode_id=row["source_episode_id"],
            sample_type="revisit",
            cache=row["cache"],
            first_target_block=5,
            allow_startup=False,
            window_start=row["history_start"],
            anchor_frame=row["anchor_frame"],
            reference_groups=40,
            source_RGB_frames=136,
            condition_kind=row["condition_kind"],
            reference_condition=row["reference_condition"],
            temporal_positions="native local cache grid; camera retains original clip-anchor gauge",
            reference_encoding="frozen_H3_VAE_complete_17_frame_blocks",
        )
        return inputs, RevisitCatalog(cache, row), provenance

    def build_inputs(self, index, pipe, device):
        return self.build_inputs_from_window(index, self.read_window(index), pipe, device)

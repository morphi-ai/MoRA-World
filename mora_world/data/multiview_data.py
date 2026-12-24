"""Read 158-frame controls and the corresponding first-frame anchors."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from mora_world.data.action_normalization import action_normalization_values
from mora_world.data.multiview import (
    FRAME_ROWS,
    VIEWS,
    multiview_camera,
    pack_multiview_reference,
    pack_views,
)
from mora_world.data.preparation.h3_temporal import (
    h3_window_latent_slice,
    iter_jsonl,
)
from mora_world.data.temporal import H3_ACTION_DIM, group_h3_actions
from mora_world.data.window_condition_io import load_window_condition
from mora_world.data.window_condition_stream_io import (
    io_slot,
    load_asset_metadata,
    retry_remote_io,
)
from mora_world.models.action_map_reference import (
    pack_reference,
    reference_frame_indices,
)
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.camera import camera_payload, frame_indices

WINDOW = 158
AUDIO_FRAMES = round(WINDOW / 24 * 40)
VIDEO_SCHEMA = "mobactworld_h3_multiview_video_latents_v1"
CLAY_KINDS = ("clay", "clay_robot_only", "clay_scene")
SOURCE_ROUTES = {
    "AgiBotWorld2025": {"agi_head", "agi_multi", "mobile_head"},
    "galaxea": {"mobile_head"},
    "maniparena_mobile": {"mobile_head"},
    "RoboTwin": {"robotwin_head", "robotwin_multi"},
}


def _file_version(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _vae(config, component):
    model = config["model"]
    bundle = resolve_model_bundle(model["model_id"])
    pattern = {"video_vae": bundle.video_vae_pattern, "audio_vae": bundle.audio_vae_pattern}[component]
    return Path(model["model_base"]) / "MiniMax-H3" / pattern


@dataclass(frozen=True)
class MultiviewWindow:
    index: int
    num_frames: int
    video: torch.Tensor
    clay: torch.Tensor
    poses: dict[str, torch.Tensor]
    anchor: torch.Tensor
    audio: torch.Tensor
    action_groups: torch.Tensor
    prompt: torch.Tensor
    tags: torch.Tensor


class MultiviewInputAssembler:
    def __init__(self, config):
        self.config = config
        self.model = config["model"]
        spec = config["stage2"]["multiview"]
        if self.model["num_frames"] != WINDOW:
            raise ValueError("The multiview index contains 158-frame windows")
        self.episodes = list(iter_jsonl(Path(spec["candidates"])))
        keys = {row["fold_episode_id"] for row in self.episodes}
        if not keys or len(keys) != len(self.episodes):
            raise ValueError("Expected a nonempty multiview index with unique episodes")
        for row in self.episodes:
            if row["cache_schema"] != VIDEO_SCHEMA or row["source"] not in SOURCE_ROUTES:
                raise ValueError(f"Unexpected multiview cache for {row['fold_episode_id']}")
            starts = row["window_starts_158f"]
            if not starts or starts != sorted(set(starts)) or set(row["views"]) not in (set(VIEWS), {"head"}):
                raise ValueError(f"Incomplete windows or views for {row['fold_episode_id']}")
            kinds = {row.get("clay_kind", "clay")}
            routes = row.get("window_routes")
            if routes is not None:
                if set(routes) != {str(start) for start in starts}:
                    raise ValueError(f"Incomplete training routes for {row['fold_episode_id']}")
                for entries in routes.values():
                    groups = {route["group"] for route in entries}
                    if (
                        not groups
                        or len(groups) != len(entries)
                        or not groups <= SOURCE_ROUTES[row["source"]]
                    ):
                        raise ValueError(f"Invalid training routes for {row['fold_episode_id']}")
                    kinds.update(route["clay_kind"] for route in entries)
            for clay_kind in kinds:
                if clay_kind not in CLAY_KINDS or any(
                    not view.get(f"{clay_kind}_latent_cache") for view in row["views"].values()
                ):
                    raise ValueError(f"Missing {clay_kind} cache for {row['fold_episode_id']}")
            if row["source"] == "RoboTwin":
                windows = row.get("window_prompt_cache", {})
                if (
                    (0 in starts and not row.get("text_h3cache"))
                    or set(windows) != {str(start) for start in starts if start}
                    or (windows and not row.get("window_prompt_encoding_id"))
                ):
                    raise ValueError(f"Incomplete RoboTwin window prompts for {row['fold_episode_id']}")
        self.windows = [
            (row, position, start, route)
            for row in self.episodes
            for position, start in enumerate(row["window_starts_158f"])
            for route in row.get("window_routes", {}).get(str(start), ({},))
        ]
        self.root = Path(spec["cache"])
        audio_version = _file_version(_vae(config, "audio_vae"))
        silence_name = f"silence-{_signature((AUDIO_FRAMES, audio_version))}.safetensors"
        self.silence = self.root / silence_name
        normalization = action_normalization_values(config)
        self.mean = np.asarray(normalization["action_mean"], dtype=np.float32)
        self.std = np.asarray(normalization["action_std"], dtype=np.float32)
        self.prompt_index = Path(spec["prompt_index"])
        self.prompts = None
        self.windows = [
            (row, row["reuse_anchor_positions"][str(start)], start, route)
            for row, _, start, route in self.windows
        ]

    def __len__(self):
        return len(self.windows)

    def routed_window_indices(self):
        indices = defaultdict(list)
        for i, (_, _, _, route) in enumerate(self.windows):
            indices[route["group"]].append(i)
        return dict(indices)

    def anchor_path(self, row):
        return Path(row["reuse_anchor_path"])

    def prepare(self, device, rank, world):
        # Every first-frame condition is reused. No encoder is constructed.
        from pathlib import Path

        work = Path(self.config["stage2"]["multiview"]["preparation_root"])
        if not (work / "conditions_ready.json").is_file():
            raise RuntimeError(
                "Existing anchor/prompt caches have not passed reuse preflight; verify the prepared condition cache"
            )

    def read_prompt(self, episode, start):
        if self.prompts is None:
            self.prompts = json.loads(self.prompt_index.read_text())
        row = self.prompts[episode][str(start)]
        if "episode_cache" in row:
            data = load_asset_metadata(row["episode_cache"])["data"]
            return data["prompt_embeds"].clone(), data["text_token_tags"].clone()
        if "text_cache" in row:

            def read():
                with io_slot(), safe_open(row["text_cache"], framework="pt", device="cpu") as f:
                    if row.get("identity") is not None and f.metadata() != row["identity"]:
                        raise ValueError(f"Wrong Head prompt identity: {episode}/{start}")
                    return f.get_tensor("prompt_embeds"), f.get_tensor("text_token_tags")

            return retry_remote_io(read, path=row["text_cache"], description="read 158f Head prompt")
        values = load_window_condition(row, self.model)
        return values["prompt_embeds"], values["text_token_tags"]

    def read_window(self, index, *, num_frames=WINDOW, silence=None):
        """Load and prepare one window on CPU so it can be prefetched."""
        row, position, start, route = self.windows[index]
        head_only = route.get("group", "").endswith("_head")
        clay_kind = route.get("clay_kind", row.get("clay_kind", "clay"))
        end = start + num_frames
        lo, hi = h3_window_latent_slice(
            cache_frame_spans=row["latent_frame_spans"],
            start_id=start,
            num_frames=num_frames,
        )
        streams = {"rgb": {}, "clay": {}}
        poses = {}
        indices = frame_indices(num_frames)
        for name, (height, width, _, _) in VIEWS.items():
            if head_only and name != "head":
                continue
            files = row["views"][name]
            for kind in streams:
                cache_kind = clay_kind if kind == "clay" else kind
                cache = load_asset_metadata(files[f"{cache_kind}_latent_cache"])
                tensor = cache["data"]["input_latents"]
                expected = (1, 24, row["latent_frames"], height, width)
                if (cache["schema"], cache["kind"], cache["view"], tensor.shape) != (
                    VIDEO_SCHEMA,
                    cache_kind,
                    name,
                    expected,
                ):
                    raise ValueError(f"Bad {cache_kind} cache for {row['fold_episode_id']} {name}")
                streams[kind][name] = tensor.narrow_clone(2, lo, hi - lo)
            with np.load(files["camera"], allow_pickle=False) as camera:
                track = camera["pose"][start:end]
            if track.shape != (num_frames, 4, 4) or not np.isfinite(track).all():
                raise ValueError(f"Bad camera track for {row['fold_episode_id']} {name}")
            poses[name] = torch.from_numpy(track if head_only else track[indices]).float()
        video, clay = [views["head"] if head_only else pack_views(views) for views in streams.values()]
        with safe_open(self.anchor_path(row), framework="pt", device="cpu") as handle:
            anchor = handle.get_slice("anchor")[position]
        with safe_open(silence or self.silence, framework="pt", device="cpu") as handle:
            audio = handle.get_tensor("audio")
        if anchor.shape not in (
            (FRAME_ROWS, 96),
            ((VIEWS["head"][0] * VIEWS["head"][1] // 4 if head_only else FRAME_ROWS), 96),
        ) or audio.shape != (2, 32, round(num_frames / 24 * 40)):
            raise ValueError("Bad multiview anchor or silence cache shape")
        if head_only:
            # Native anchors are packed left wrist, right wrist, then Head.
            anchor = anchor[-(VIEWS["head"][0] * VIEWS["head"][1] // 4) :].contiguous()
        action = np.load(row["action"], allow_pickle=False)[start : end - 1]
        if action.shape != (num_frames - 1, 20) or not np.isfinite(action).all():
            raise ValueError(f"Bad action window for {row['fold_episode_id']}")
        normalized = (action - self.mean) / self.std
        input_action = torch.zeros((num_frames - 1, H3_ACTION_DIM), dtype=torch.float32)
        input_action[:, 32:52] = torch.from_numpy(normalized)
        action_groups = group_h3_actions(input_action, num_frames=num_frames)
        prompt, tags = self.read_prompt(row["fold_episode_id"], start)
        if prompt.ndim != 2 or prompt.shape[-1] != 5120 or tags.shape != prompt.shape[:1]:
            raise ValueError("Bad Head prompt cache shape")
        return MultiviewWindow(
            index, num_frames, video, clay, poses, anchor, audio, action_groups, prompt, tags
        )

    def build_inputs(self, index, pipe, device):
        return self.build_inputs_from_window(self.read_window(index), pipe, device)

    def build_inputs_from_window(self, window, pipe, device):
        index = window.index
        row, _, start, route = self.windows[index]
        head_only = route.get("group", "").endswith("_head")
        video = window.video.to(device, dtype=pipe.torch_dtype)
        clay = window.clay.to(device, dtype=pipe.torch_dtype)
        anchor = window.anchor.to(device, dtype=pipe.torch_dtype)
        audio = window.audio.to(device, dtype=pipe.torch_dtype)
        prompt = window.prompt.to(device, dtype=pipe.torch_dtype)
        groups = list(range(int(video.shape[2])))
        if len(groups) != 47:
            raise ValueError("Full-reference training requires all 47 latent groups")
        if self.config["conditions"]["action_map"] == "actionmap_reference_2fps":
            groups = reference_frame_indices(window.num_frames, float(row["fps"]), 2)
        if head_only:
            packed, references, times = pack_reference(
                pipe,
                prompt_embeds=prompt,
                text_token_tags=window.tags,
                video_latents=video,
                audio_latents=audio,
                keyframe_anchor=anchor,
                map_latents=clay,
                map_frame_ids=groups,
            )
            camera = camera_payload(
                window.poses["head"], num_frames=window.num_frames, anchor_rows=len(anchor), device=device
            )
        else:
            packed, references, times = pack_multiview_reference(
                video=video,
                clay=clay,
                audio=audio,
                anchor=anchor,
                tags=window.tags,
                groups=groups,
            )
            camera = multiview_camera(window.poses, times, device=device)
        conditions = dict(
            latent_shape=tuple(video.shape[2:]),
            tokens_per_frame=len(anchor),
            action_groups=window.action_groups.to(device),
            visual_reference_frame_ids=times,
            camera_default_prope=camera,
        )
        if not head_only:
            conditions["visual_reference_group_ids"] = groups
        return dict(
            input_latents=video,
            packed=packed,
            prompt_embeds=prompt,
            silent_audio_latents=audio,
            ref_visual_anchor=references,
            keyframe_cond_anchor=anchor,
            mobact_conditions=conditions,
        ), dict(
            index=index,
            source=row["source"],
            fold_episode_id=row["fold_episode_id"],
            window_start=start,
            fps=row["fps"],
            layout="h3_head" if head_only else "h3_multiview",
            **route,
        )

"""Assemble Stage-2 H3 inputs from modular caches and online conditions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mora_world.data.dataset import build_dataset, parse_sources
from mora_world.data.io_utils import sha256_file, to_device_tree
from mora_world.data.preparation.h3_temporal import (
    H3_ASSET_CACHE_SCHEMA,
    h3_window_latent_slice,
)
from mora_world.data.temporal import (
    group_h3_actions,
    h3_video_latent_frames,
)
from mora_world.data.window_condition_io import load_window_condition
from mora_world.data.window_condition_stream_io import (
    LazyTensor,
    load_asset_metadata,
)
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.conditioning import resolve_condition_modes


@dataclass(frozen=True)
class Stage2Window:
    index: int
    metadata_index: int
    record: dict[str, Any]
    cached: dict[str, dict]
    window_condition: dict | None
    online_sample: dict | None
    text_policy: str
    input_latents: torch.Tensor
    silent_audio: torch.Tensor
    keyframe_anchor: torch.Tensor
    prompt_embeds: torch.Tensor
    text_token_tags: torch.Tensor


class IndexedJsonl:
    """O(1) JSONL access backed by Stage-1's int64 byte-offset sidecar."""

    def __init__(self, path: Path, offsets_path: Path):
        self.path = path
        self.offsets_path = offsets_path
        self.offsets = np.memmap(offsets_path, mode="r", dtype="<i8")
        if self.offsets.ndim != 1 or self.offsets.size < 2:
            raise ValueError(f"Invalid JSONL offsets: {offsets_path}")

    def __len__(self) -> int:
        return int(self.offsets.size - 1)

    def record(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        with self.path.open("rb") as handle:
            handle.seek(start)
            raw = handle.read(end - start)
        return json.loads(raw)


def parse_cache_modalities(value):
    if value != ["video", "text"]:
        raise ValueError("Reference inputs require video and per-window text caches")
    return value


def _h3_audio_latent_frames(num_frames: int) -> int:
    """Match MiniMaxH3Unit_NoiseInitializer's 24-fps/40-Hz audio contract."""
    return round(num_frames / 24.0 * 40.0)


class Stage2InputAssembler:
    WINDOW_CONDITION_READER_VERSION = 2
    """Merge cache-selected modalities with online Action/Camera processing."""

    def __init__(
        self,
        config: dict,
        *,
        metadata_path: str | Path | None = None,
        sources: str | list[str] | None = None,
        cache_modalities: str | list[str] | None = None,
        verify_manifest_hash: bool = True,
    ):
        self.config = config
        self.model = config["model"]
        self.prompt_input_contract = config["data"]["prompt_input_contract"]
        self.condition_modes = resolve_condition_modes(config)
        if not metadata_path or not config["stage2"].get("require_window_conditions_v2"):
            raise ValueError("Reference training requires prepared Window Conditions V2 metadata")
        self.bundle = resolve_model_bundle(self.model["model_id"])
        self.metadata_path = Path(metadata_path).expanduser().resolve() if metadata_path else None
        self.sources = parse_sources(sources)
        self.cache_modalities = parse_cache_modalities(cache_modalities)
        unsupported = set(self.cache_modalities) - {"video", "text"}
        if unsupported:
            raise ValueError(
                "Metadata-driven H3 cache currently supports only video,text; "
                f"online modalities must not be listed: {sorted(unsupported)}"
            )
        self.train_num_frames = int(self.model["num_frames"])
        h3_video_latent_frames(self.train_num_frames)
        self.manifest = self.metadata_path
        self.offsets = self.metadata_path.with_suffix(".offsets.i64")
        if not self.offsets.is_file():
            raise FileNotFoundError(f"metadata-driven Stage 2 requires offsets sidecar: {self.offsets}")
        ready_path = self.manifest.with_suffix(".window_conditions_ready.json")
        if not ready_path.is_file():
            raise FileNotFoundError(ready_path)
        ready = json.loads(ready_path.read_text())
        stat = self.manifest.stat()
        if (
            ready.get("status") != "ready"
            or ready.get("metadata") != str(self.manifest)
            or ready.get("metadata_size") != stat.st_size
            or ready.get("metadata_mtime_ns") != stat.st_mtime_ns
        ):
            raise ValueError("Repaired metadata changed after finalize")
        self.manifest_sha256 = ready["metadata_sha256"]
        if verify_manifest_hash and sha256_file(self.manifest) != self.manifest_sha256:
            raise ValueError("Repaired metadata SHA256 mismatch")
        self.manifest_summary = {
            "schema": "mobactworld_h3_metadata_cache_v2",
            "manifest": str(self.manifest),
            "offsets": str(self.offsets),
            "manifest_sha256": self.manifest_sha256,
        }
        self.records = IndexedJsonl(self.manifest, self.offsets)
        source_label = ",".join(self.sources) if self.sources is not None else "all"
        source_tag = hashlib.sha256(source_label.encode("utf-8")).hexdigest()[:16]
        selector_path = self.metadata_path.with_name(
            f"{self.metadata_path.name}.{self.manifest_sha256[:16]}.frames-{self.train_num_frames}.sources-{source_tag}.i64"
        )
        if not selector_path.is_file() or selector_path.stat().st_size % 8:
            raise ValueError(f"Build the metadata selector before distributed launch: {selector_path}")
        if selector_path.stat().st_size == 0:
            raise ValueError(f"No metadata rows matched sources={self.sources}")
        self.selected_indices = np.memmap(selector_path, mode="r", dtype="<i8")
        self.online_modalities = ["action", "camera", "action_map"]
        first_manifest = self.metadata_path.with_name(self.metadata_path.stem + ".first.jsonl")
        self.online_dataset = build_dataset(config, first_manifest, self.online_modalities)

    def __len__(self) -> int:
        return len(self.selected_indices) if self.selected_indices is not None else len(self.records)

    def _cache(self, modality, index, record):
        path = Path(record["video_h3cache"])
        try:
            payload = load_asset_metadata(path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Metadata row points to missing {modality} cache: {path}") from exc
        if payload.get("schema") != H3_ASSET_CACHE_SCHEMA:
            raise ValueError(f"Bad metadata-driven {modality} cache {path}: schema")
        if payload.get("model_id") != self.bundle.model_id:
            raise ValueError(f"Bad metadata-driven {modality} cache {path}: model_id")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError(f"Bad metadata-driven {modality} cache {path}: data is not an object")
        # Full-asset video caches carry the source-frame -> latent-frame
        # table inside ``data``.  Do not copy from the top-level payload:
        # doing so would silently replace a valid table with ``[]``.
        if modality == "video" and not data.get("latent_frame_spans"):
            raise ValueError(f"Metadata video cache {path} has no latent_frame_spans")
        if modality == "video":
            contract = payload.get("shape_contract", {})
            for key, expected in (
                ("height", int(self.model["height"])),
                ("width", int(self.model["width"])),
            ):
                if int(contract.get(key, -1)) != expected:
                    raise ValueError(f"Metadata video cache {path} has incompatible {key} contract")
        return payload

    def _check_record_identity(self, record: dict, payload: dict, modality: str, index: int) -> None:
        provenance = payload.get("provenance", {})
        if provenance.get("source", record.get("source")) != record.get("source"):
            raise ValueError(f"Metadata/{modality} cache source mismatch at index {index}")
        if provenance.get("video", record.get("video")) != record.get("video"):
            raise ValueError(f"Metadata/{modality} cache video mismatch at index {index}")
        expected_asset = record.get("h3_asset_key_sha256")
        actual_asset = payload.get("asset_key_sha256")
        if (
            expected_asset not in (None, "", "None")
            and actual_asset not in (None, "", "None")
            and expected_asset != actual_asset
        ):
            raise ValueError(f"Metadata/{modality} cache asset identity mismatch at index {index}")
        return

    def _camera_default_prope_inputs(self, sample, *, device, anchor_rows):
        from mora_world.models.camera import camera_payload

        return camera_payload(
            sample["camera"], num_frames=self.train_num_frames, anchor_rows=anchor_rows, device=device
        )

    def _load_online_sample(self, record: dict) -> dict:
        """Default online path, including the original RGB consistency checks."""
        return self.online_dataset._load_record(record)

    def build_inputs(self, index: int, pipe, device: torch.device) -> tuple[dict, dict]:
        return self.build_inputs_from_window(self.read_window(index), pipe, device)

    def read_window(self, index: int) -> Stage2Window:
        """Read and validate the current window on CPU before device-specific packing."""
        global_index = self.selected_indices[index] if self.selected_indices is not None else index
        record = self.records.record(global_index)
        dataset_index = index
        index = global_index
        window_condition = load_window_condition(record, self.model)
        payload = self._cache("video", index, record)
        self._check_record_identity(record, payload, "video", index)
        video = payload["data"]
        cached = {"video": video}
        text = window_condition
        text_policy = "window_first_frame_joint_embedding_v2"
        online_sample = self._load_online_sample(record)
        latent_t_expected = h3_video_latent_frames(self.train_num_frames)
        latent_h_expected = int(self.model["height"]) // 16
        latent_w_expected = int(self.model["width"]) // 16
        source_input_latents = video["input_latents"]
        spans = video.get("latent_frame_spans")
        if not spans:
            raise ValueError(f"Metadata video cache at index {index} has no latent_frame_spans")
        window_start = int(record.get("start_id", 0) or 0)
        window_end = window_start + self.train_num_frames
        source_end = record.get("end_id")
        if source_end not in (None, "", "None") and window_end > int(source_end):
            raise ValueError(
                f"Metadata H3 training window [{window_start},{window_end}) exceeds "
                f"source segment end_id={source_end} at index {index}"
            )
        try:
            latent_start, latent_end = h3_window_latent_slice(
                cache_frame_spans=[tuple(map(int, span)) for span in spans],
                start_id=window_start,
                num_frames=window_end - window_start,
            )
        except ValueError as exc:
            raise ValueError(f"Invalid metadata H3 window at index {index}: {exc}") from exc
        input_latents = (
            source_input_latents.narrow_clone(2, latent_start, latent_end - latent_start)
            if isinstance(source_input_latents, LazyTensor)
            else source_input_latents[:, :, latent_start:latent_end].contiguous()
        )
        if input_latents.shape[2] != latent_t_expected:
            raise ValueError(
                f"Metadata H3 cache slice has latent_t={input_latents.shape[2]}, "
                f"expected {latent_t_expected} at index {index}"
            )
        target_audio_t = _h3_audio_latent_frames(self.train_num_frames)
        source_silent_audio = video["silent_audio_latents"]
        # A metadata-driven cache is for the complete asset, so its audio
        # stream is normally much longer than the selected training
        # window. Training adds noise after loading this silence context.
        if (
            source_silent_audio.ndim != 3
            or tuple(source_silent_audio.shape[:2]) != (2, 32)
            or source_silent_audio.shape[-1] < target_audio_t
        ):
            raise ValueError(
                f"Bad metadata source silent audio shape at index {index}: "
                f"{tuple(source_silent_audio.shape)}; expected (2,32,>= {target_audio_t})"
            )
        silent_audio = (
            source_silent_audio.narrow_clone(2, 0, target_audio_t)
            if isinstance(source_silent_audio, LazyTensor)
            else source_silent_audio[..., :target_audio_t].contiguous()
        )
        keyframe_anchor = window_condition["keyframe_cond_anchor"]
        if isinstance(keyframe_anchor, LazyTensor):
            keyframe_anchor = keyframe_anchor.clone()
        prompt_embeds = text["prompt_embeds"]
        text_token_tags = text["text_token_tags"]
        video_shape = (1, 24, latent_t_expected, latent_h_expected, latent_w_expected)
        keyframe_shape = ((latent_h_expected // 2) * (latent_w_expected // 2), 96)
        if tuple(input_latents.shape) != video_shape:
            raise ValueError(f"Bad video latent shape at index {index}: {tuple(input_latents.shape)}")
        if tuple(keyframe_anchor.shape) != keyframe_shape:
            raise ValueError(f"Bad keyframe anchor shape at index {index}: {tuple(keyframe_anchor.shape)}")
        if silent_audio.ndim != 3 or tuple(silent_audio.shape[:2]) != (2, 32):
            raise ValueError(f"Bad silent audio shape at index {index}: {tuple(silent_audio.shape)}")
        if (
            prompt_embeds.ndim != 2
            or prompt_embeds.shape[-1] != 5120
            or tuple(text_token_tags.shape) != (prompt_embeds.shape[0],)
        ):
            raise ValueError(f"Bad text cache shape at index {index}")
        for name, tensor in (
            ("input_latents", input_latents),
            ("silent_audio_latents", silent_audio),
            ("keyframe_cond_anchor", keyframe_anchor),
            ("prompt_embeds", prompt_embeds),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite {name} at index {index}")
        return Stage2Window(
            index=dataset_index,
            metadata_index=index,
            record=record,
            cached=cached,
            window_condition=window_condition,
            online_sample=online_sample,
            text_policy=text_policy,
            input_latents=input_latents,
            silent_audio=silent_audio,
            keyframe_anchor=keyframe_anchor,
            prompt_embeds=prompt_embeds,
            text_token_tags=text_token_tags,
        )

    def build_inputs_from_window(self, window: Stage2Window, pipe, device: torch.device) -> tuple[dict, dict]:
        index = window.metadata_index
        record = window.record
        cached = window.cached
        window_condition = window.window_condition
        online_sample = window.online_sample
        text_policy = window.text_policy
        input_latents, silent_audio = window.input_latents, window.silent_audio
        keyframe_anchor = window.keyframe_anchor
        prompt_embeds, text_token_tags = window.prompt_embeds, window.text_token_tags
        action_groups = group_h3_actions(
            torch.as_tensor(online_sample["action"], dtype=torch.float32),
            num_frames=int(self.model["num_frames"]),
        ).to(torch.bfloat16)
        anchor_rows = (int(self.model["height"]) // 32) * (int(self.model["width"]) // 32)
        camera_default_prope = self._camera_default_prope_inputs(
            online_sample, device=device, anchor_rows=anchor_rows
        )
        latent_t, latent_h, latent_w = input_latents.shape[2:]
        tokens_per_frame = (int(latent_h) // 2) * (int(latent_w) // 2)
        action_map_rgb = torch.as_tensor(online_sample["action_map"], dtype=torch.float32).contiguous()
        expected_rgb_shape = (
            3,
            self.train_num_frames,
            int(self.model["height"]),
            int(self.model["width"]),
        )
        if tuple(action_map_rgb.shape) != expected_rgb_shape:
            raise ValueError(
                f"Bad online action_map RGB shape at index {index}: "
                f"{tuple(action_map_rgb.shape)} != {expected_rgb_shape}"
            )
        if not torch.isfinite(action_map_rgb).all():
            raise ValueError(f"Non-finite online action_map RGB at index {index}")
        if action_map_rgb.min().item() < -1.0001 or action_map_rgb.max().item() > 1.0001:
            raise ValueError(f"Online action_map RGB is outside [-1, 1] at index {index}")
        from mora_world.models.action_map_reference import (
            encode_action_map,
            pack_reference,
            reference_frame_indices,
        )

        map_frame_ids = None
        reference_fps = self.condition_modes.action_map_reference_fps
        if reference_fps is not None:
            map_frame_ids = reference_frame_indices(
                self.train_num_frames, online_sample["fps"], reference_fps
            )
        map_latents = None
        if not self.condition_modes.uses_conv3d:
            if getattr(self, "_reference_vae", None) is not None:
                pipe.video_vae = self._reference_vae
            map_latents = encode_action_map(
                pipe, action_map_rgb, model=self.model, target_shape=input_latents.shape
            )
            self._reference_vae = pipe.video_vae
        packed, ref_visual_anchor, reference_frame_ids = pack_reference(
            pipe,
            prompt_embeds=prompt_embeds,
            text_token_tags=text_token_tags,
            video_latents=input_latents,
            audio_latents=silent_audio,
            keyframe_anchor=keyframe_anchor,
            map_latents=map_latents,
            map_frame_ids=map_frame_ids,
        )
        expected: dict[str, tuple[int, ...]] = {}
        values: dict[str, torch.Tensor | None] = {}
        expected["action_groups"] = (int(latent_t), 209)
        values["action_groups"] = action_groups
        for name, shape in expected.items():
            value = values[name]
            if value is None or tuple(value.shape) != shape:
                actual = None if value is None else tuple(value.shape)
                raise ValueError(f"Bad {name} shape at index {index}: {actual} != {shape}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite {name} at index {index}")

        # The wrapper validates this explicit latent grid instead of inferring
        # it from packed sequence positions (which also contain text/audio).
        mobact_conditions: dict[str, Any] = {
            "latent_shape": (int(latent_t), int(latent_h), int(latent_w)),
            "tokens_per_frame": tokens_per_frame,
        }
        mobact_conditions.update(
            action_groups=action_groups,
            visual_reference_frame_ids=reference_frame_ids,
            camera_default_prope=camera_default_prope,
        )
        if self.condition_modes.uses_conv3d:
            from mora_world.models.action_map_conv import group_rgb

            mobact_conditions["action_map_groups"] = group_rgb(action_map_rgb, latent_t)
        else:
            mobact_conditions["action_map_rgb"] = action_map_rgb
        inputs = {
            "input_latents": input_latents,
            "silent_audio_latents": silent_audio,
            "packed": packed,
            "prompt_embeds": prompt_embeds,
            "keyframe_cond_anchor": keyframe_anchor,
            "imgvid_cond_noise_aug": float(window_condition.get("imgvid_cond_noise_aug", 0.999)),
            "use_gradient_checkpointing": True,
            "use_gradient_checkpointing_offload": False,
            "mobact_conditions": mobact_conditions,
        }
        inputs["ref_visual_anchor"] = ref_visual_anchor
        provenance = {
            "index": index,
            "source": record.get("source", ""),
            "video": record.get("video", ""),
            "video_id": cached["video"].get("video_id", record.get("video", "")),
            "start_id": int(record.get("start_id", 0) or 0),
            "end_id": int(record.get("end_id", 0) or 0),
            "cache_modalities": self.cache_modalities,
            "online_modalities": self.online_modalities,
            "text_policy": text_policy,
            "prompt_input_contract": self.prompt_input_contract,
            "keyframe_policy": "window_first_frame_joint_embedding_v2",
            "condition_modes": self.condition_modes.as_dict(),
            "train_num_frames": self.train_num_frames,
        }
        device_inputs = to_device_tree(inputs, device, torch.bfloat16)
        if ref_visual_anchor is not None:
            # Keep native rotary coordinate precision; generic tensor transfer
            # converts other floating conditions to the model compute dtype.
            device_inputs["packed"]["img_position_ids"] = packed["img_position_ids"].to(device)
        camera = mobact_conditions["camera_default_prope"]
        device_inputs["mobact_conditions"]["camera_default_prope"] = {
            key: value.to(device=device, dtype=torch.float32)
            if key in {"viewmats", "intrinsic"}
            else value.to(device=device, dtype=torch.long)
            if key == "frame_ids"
            else value
            for key, value in camera.items()
        }
        return device_inputs, provenance

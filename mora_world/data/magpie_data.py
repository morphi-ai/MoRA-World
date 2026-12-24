"""Single-view Magpie route with explicitly unavailable robot conditions."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from mora_world.checkpoints.bundle import file_digest
from mora_world.models.action_map_reference import pack_reference


@dataclass
class MagpieWindow:
    index: int
    row: dict
    video: torch.Tensor
    condition: torch.Tensor
    anchor: torch.Tensor
    prompt: torch.Tensor
    tags: torch.Tensor
    audio: torch.Tensor


class MagpieInputAssembler:
    def __init__(self, config):
        spec = config["stage2"]["magpie"]
        self.root = Path(spec["root"])
        manifest = Path(spec["manifest"])
        self.manifest_sha256 = file_digest(manifest)
        if self.manifest_sha256 != spec["manifest_sha256"]:
            raise ValueError("Magpie manifest checksum changed")
        with manifest.open() as f:
            self.rows = [json.loads(line) for line in f]
        self.silence = Path(spec["silence"])
        if not self.rows or ("windows" in spec and len(self.rows) != spec["windows"]):
            raise ValueError("Unexpected Magpie route size")

    def __len__(self):
        return len(self.rows)

    def read_window(self, index):
        row = self.rows[index]
        if row.get("action_valid") is not False or row.get("camera_valid") is not False:
            raise ValueError("Magpie must explicitly declare missing action and camera")
        with safe_open(row["prompt_cache"], framework="pt", device="cpu") as f:
            if f.metadata()["encoding_id"] != row["prompt_encoding_id"]:
                raise ValueError("Wrong prompt cache")
            prompt, tags, anchor = [
                f.get_tensor(k) for k in ["prompt_embeds", "text_token_tags", "keyframe_cond_anchor"]
            ]
        p = Path(row["video_latent_cache"])
        marker = json.loads(p.with_suffix(".ready.json").read_text())
        if marker["size"] != p.stat().st_size:
            raise ValueError("Incomplete paired video cache")
        with safe_open(p, framework="pt", device="cpu") as f:
            if f.metadata()["media_contract"] != row["media_contract"]:
                raise ValueError("Wrong media cache")
            video, condition = [f.get_tensor(k) for k in ["video", "condition"]]
        with safe_open(self.silence, framework="pt", device="cpu") as f:
            audio = f.get_tensor("audio")
        if video.shape != condition.shape or tuple(video.shape) != (1, 24, 47, 30, 52):
            raise ValueError("Bad Magpie latent grid")
        if audio.shape != (2, 32, 263):
            raise ValueError("Bad Magpie silence duration")
        if anchor.shape != (390, 96):
            raise ValueError("Bad Magpie keyframe grid")
        return MagpieWindow(index, row, video, condition, anchor, prompt, tags, audio)

    def build_inputs(self, index, pipe, device):
        return self.build_inputs_from_window(self.read_window(index), pipe, device)

    def build_inputs_from_window(self, window, pipe, device):
        video, condition, anchor, prompt, audio = [
            v.to(device, dtype=pipe.torch_dtype)
            for v in [window.video, window.condition, window.anchor, window.prompt, window.audio]
        ]
        packed, refs, times = pack_reference(
            pipe,
            prompt_embeds=prompt,
            text_token_tags=window.tags,
            video_latents=video,
            audio_latents=audio,
            keyframe_anchor=anchor,
            map_latents=condition,
            map_frame_ids=list(range(video.shape[2])),
        )
        inputs = dict(
            scene=window.row["scene"],
            input_latents=video,
            packed=packed,
            prompt_embeds=prompt,
            silent_audio_latents=audio,
            ref_visual_anchor=refs,
            keyframe_cond_anchor=anchor,
            mobact_conditions=dict(
                latent_shape=tuple(video.shape[2:]),
                tokens_per_frame=len(anchor),
                visual_reference_frame_ids=times,
                action_valid=False,
                camera_valid=False,
            ),
        )
        return inputs, dict(
            index=window.index,
            source="SolarRendererMagpie",
            group="magpie",
            clip_id=window.row["clip_id"],
            layout="magpie_single_view",
            reference_policy="all_47_latents",
            action_valid=False,
            camera_valid=False,
            fps=24,
        )

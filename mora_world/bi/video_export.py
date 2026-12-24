"""Per-sample video decoding and GT / GEN / GEN+action_map export."""

import gc
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from diffsynth.utils.data import save_video

from mora_world.bi.video_helpers import (
    _create_action_map_overlay,
    _output_name,
    _verify_video,
)
from mora_world.checkpoints.bundle import atomic_json
from mora_world.data.dataset import build_dataset
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.pipeline import load_h3_pipeline_components


def output_paths(root, record, index):
    source = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(record.get("source", "unknown"))) or "unknown"
    name = _output_name(record, index, 0)
    return {
        **{
            kind: Path(root) / "predict" / kind / source / (name + ".mp4")
            for kind in ("combined", "i2v", "reference")
        },
        "receipt": Path(root) / "reports" / source / (name + ".json"),
        "latent": Path(root) / "latents" / source / (name + ".pt"),
    }


def completed_case(root, record, index, *, signature, seed):
    paths = output_paths(root, record, index)
    if not paths["receipt"].is_file():
        return None
    receipt = json.loads(paths["receipt"].read_text())
    if receipt["run_signature_sha256"] != signature or receipt["seed"] != seed:
        raise ValueError(f"Existing sample {index} belongs to different inputs or weights")
    if not all(paths[k].is_file() and paths[k].stat().st_size for k in ("combined", "i2v", "reference")):
        raise ValueError(f"Committed sample {index} has missing video files")
    return receipt


def existing_case(root, record, index, *, signature, seed, policy, config):
    """Decide a selected video's fate without relying on historical run files.

    Skipped videos keep their original provenance, or explicitly unknown
    provenance. Never assign today's checkpoint/seed to an unverified video.
    """
    if policy not in ("skip", "overwrite", "error"):
        raise ValueError("Existing-video policy must be skip, overwrite, or error")
    paths = output_paths(root, record, index)
    kinds = ("combined", "i2v", "reference")
    present = [kind for kind in kinds if paths[kind].exists()]
    if not present or policy == "overwrite":
        return None
    if policy == "error":
        raise FileExistsError(f"Sample {index} already has videos; use --existing skip or overwrite")
    if paths["receipt"].with_suffix(".incomplete.json").exists() or len(present) != len(kinds):
        raise ValueError(
            f"Sample {index} has an incomplete video set; use --existing overwrite to regenerate"
        )
    model = config["model"]
    try:
        for kind in kinds:
            _verify_video(
                paths[kind],
                frames=int(model["num_frames"]),
                height=int(model["height"]),
                width=int(model["width"]) * (3 if kind == "combined" else 1),
            )
    except Exception as error:
        raise ValueError(
            f"Sample {index} has an invalid existing video; use --existing overwrite to regenerate"
        ) from error
    receipt = None
    if paths["receipt"].is_file():
        try:
            value = json.loads(paths["receipt"].read_text())
            if isinstance(value, dict):
                receipt = value
        except (ValueError, UnicodeError):
            pass
    known = (
        receipt is not None
        and receipt.get("run_signature_sha256") is not None
        and receipt.get("seed") is not None
    )
    verified = known and receipt["run_signature_sha256"] == signature and receipt["seed"] == seed
    reason = (
        "matching_receipt" if verified else ("different_settings" if known else "metadata_missing_or_invalid")
    )
    return dict(
        index=index,
        source=record.get("source", "unknown"),
        outcome="skipped",
        existing_reason=reason,
        configuration_verified=bool(verified),
        run_signature_sha256=receipt.get("run_signature_sha256") if known else None,
        seed=receipt.get("seed") if known else None,
        full_decode_passed=True,
        **{kind: str(paths[kind].relative_to(root)) for kind in kinds},
    )


class VideoExporter:
    def __init__(self, config, metadata, output, *, device="cuda:0"):
        self.config = config
        self.root = Path(output)
        self.device = torch.device(device)
        self.video_dataset = build_dataset(config, Path(metadata), ["video"])
        self.map_dataset = build_dataset(config, Path(metadata), ["action_map"])
        self.pipe = None

    def decode(self, latent):
        """Caller must move the DiT to CPU first, to keep decoding within GPU memory."""
        if not torch.isfinite(latent).all():
            raise ValueError("Generated latent contains non-finite values")
        if self.pipe is None:
            model = self.config["model"]
            self.pipe = load_h3_pipeline_components(
                resolve_model_bundle(model["model_id"]),
                model_base=model["model_base"],
                components=("video_vae",),
                device=self.device,
                with_processor=False,
            )
        else:
            self.pipe.video_vae.to(self.device)
        try:
            with torch.no_grad():
                decoded = self.pipe.video_vae.decode_video(
                    latent.to(self.device, dtype=torch.bfloat16),
                    dtype=torch.bfloat16,
                    tiled=True,
                    tile_size=256,
                    tile_overlap=64,
                )
            frames = self.pipe.vae_output_to_video(decoded, min_value=0, max_value=1)
            model = self.config["model"]
            if len(frames) != model["num_frames"] or any(
                f.size != (model["width"], model["height"]) for f in frames
            ):
                raise ValueError("Decoded video has the wrong frame count or canvas")
            del decoded
            return frames
        finally:
            self.pipe.video_vae.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

    def export(self, index, record, generated, *, action_map=None, signature, seed, provenance=None):
        paths = output_paths(self.root, record, index)
        for path in paths.values():
            if path != paths["latent"]:
                path.parent.mkdir(parents=True, exist_ok=True)
        sample = self.video_dataset._load_record(record)
        value = np.asarray(sample["video"])
        model = self.config["model"]
        shape = (3, model["num_frames"], model["height"], model["width"])
        if value.shape != shape:
            raise ValueError(f"GT shape {value.shape} != {shape}")
        reference = np.clip((value.transpose(1, 2, 3, 0) + 1.0) * 127.5, 0, 255).round().astype(np.uint8)
        if action_map is None:
            action_map = self.map_dataset._load_record(record)["action_map"]
        if isinstance(action_map, torch.Tensor):
            action_map = action_map.detach().float().cpu().numpy()
        action_map = np.asarray(action_map, dtype=np.float32)
        if action_map.shape != shape or not np.isfinite(action_map).all():
            raise ValueError(f"Invalid action_map canvas: {action_map.shape}; expected {shape}")
        generated = np.asarray([np.asarray(frame) for frame in generated])
        if generated.shape != reference.shape:
            raise ValueError("GT and GEN must use the same canvas and frame count")
        overlay = _create_action_map_overlay(generated, action_map, alpha=0.85)
        combined = np.concatenate([reference, generated, overlay], axis=2)
        fps = int(self.config.get("inference", {}).get("fps", 24))
        prepared = []
        for kind, frames in (("i2v", generated), ("reference", reference), ("combined", combined)):
            temporary = paths[kind].with_suffix(".incomplete.mp4")
            save_video(
                frames,
                str(temporary),
                fps=fps,
                quality=8,
                ffmpeg_params=["-pix_fmt", "yuv420p", "-threads", "2"],
            )
            _verify_video(temporary, frames=len(frames), width=frames.shape[2], height=frames.shape[1])
            prepared.append((temporary, paths[kind]))
        # Prepare/validate all three videos before replacing any old result.
        # A persistent marker detects an interruption during the three-file commit.
        pending = paths["receipt"].with_suffix(".incomplete.json")
        atomic_json(pending, dict(index=index, run_signature_sha256=signature))
        paths["receipt"].unlink(missing_ok=True)
        for temporary, target in prepared:
            temporary.replace(target)
        receipt = dict(
            index=index,
            source=record.get("source", "unknown"),
            seed=seed,
            run_signature_sha256=signature,
            frames=len(generated),
            width=generated.shape[2],
            height=generated.shape[1],
            combined_width=combined.shape[2],
            fps=fps,
            combined_layout=["gt", "generated", "generated_with_action_map_overlay"],
            same_generated_frames_for_middle_and_overlay=True,
            full_decode_passed=True,
            action_map_sha256=hashlib.sha256(action_map.tobytes()).hexdigest(),
            **{kind: str(paths[kind].relative_to(self.root)) for kind in ("combined", "i2v", "reference")},
            provenance=provenance or {},
        )
        atomic_json(paths["receipt"], receipt)
        pending.unlink()
        print(f"VIDEO_READY index={index} combined={paths['combined']}", flush=True)
        return receipt

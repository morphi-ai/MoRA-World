from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from diffsynth.utils.data import save_video

from mora_world.data.io_utils import atomic_json_dump, load_yaml, sha256_file
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.pipeline import load_h3_pipeline_components


def _probe_video(path: Path) -> dict:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,nb_frames,nb_read_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(probe.stdout)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        check=True,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return payload


def decode(config: dict) -> dict:
    model_cfg, inference_cfg = config["model"], config["inference"]
    bundle = resolve_model_bundle(model_cfg["model_id"])
    if bundle.family != "minimax_h3":
        raise ValueError("H3 decoder requires the MiniMax-H3 model_id")
    latent_path = Path(inference_cfg["latent_path"]).expanduser().resolve()
    output_path = Path(inference_cfg["output_path"]).expanduser().resolve()
    if not latent_path.is_file():
        raise FileNotFoundError(latent_path)
    payload = torch.load(latent_path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "mobactworld_h3_modular_inference_latent_v1":
        raise ValueError("Expected a reference video latent bundle")
    expected = (
        1,
        24,
        ((int(model_cfg["num_frames"]) - 5) // 17) * 5 + 2,
        int(model_cfg["height"]) // 16,
        int(model_cfg["width"]) // 16,
    )
    latents = payload["video_latents"]
    if tuple(latents.shape) != expected:
        raise ValueError(f"Latent shape {tuple(latents.shape)} != {expected}")
    if not torch.isfinite(latents).all():
        raise ValueError("Inference latent contains non-finite values")

    device = torch.device(inference_cfg.get("decode_device", "cuda:0"))
    started = time.perf_counter()
    pipe = load_h3_pipeline_components(
        bundle,
        model_base=model_cfg["model_base"],
        components=("video_vae",),
        device=device,
        with_processor=False,
    )
    latents = latents.to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        decoded = pipe.video_vae.decode_video(
            latents,
            dtype=torch.bfloat16,
            tiled=True,
            tile_size=int(inference_cfg.get("decode_tile_size", 256)),
            tile_overlap=int(inference_cfg.get("decode_tile_overlap", 64)),
        )
    frames = pipe.vae_output_to_video(decoded, min_value=0, max_value=1)
    if len(frames) != int(model_cfg["num_frames"]):
        raise ValueError(f"Decoded {len(frames)} frames, expected {model_cfg['num_frames']}")
    if any(frame.size != (int(model_cfg["width"]), int(model_cfg["height"])) for frame in frames):
        raise ValueError("Decoded frame dimensions do not match the configured canvas")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output_path.stem}.", suffix=".mp4", dir=output_path.parent)
    os.close(fd)
    os.unlink(temp_name)
    temp_path = Path(temp_name)
    try:
        save_video(
            frames,
            str(temp_path),
            fps=int(inference_cfg.get("fps", 24)),
            quality=8,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        temp_probe = _probe_video(temp_path)
        video_streams = [stream for stream in temp_probe["streams"] if stream.get("codec_type") == "video"]
        audio_streams = [stream for stream in temp_probe["streams"] if stream.get("codec_type") == "audio"]
        if len(video_streams) != 1:
            raise ValueError(f"Expected one video stream, got {len(video_streams)}")
        stream = video_streams[0]
        decoded_frames = int(stream.get("nb_read_frames") or stream.get("nb_frames") or -1)
        if decoded_frames != int(model_cfg["num_frames"]):
            raise ValueError(f"Strict decoder saw {decoded_frames} frames")
        if (int(stream["width"]), int(stream["height"])) != (
            int(model_cfg["width"]),
            int(model_cfg["height"]),
        ):
            raise ValueError("Encoded dimensions mismatch")
        if inference_cfg.get("audio_output_policy", "drop") == "drop" and audio_streams:
            raise ValueError("Audio policy is drop, but the MP4 contains an audio stream")
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    final_probe = _probe_video(output_path)
    report = {
        "schema": "mobactworld_h3_decode_report_v1",
        "status": "success",
        "model_id": bundle.model_id,
        "latent_path": str(latent_path),
        "latent_sha256": sha256_file(latent_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "output_bytes": output_path.stat().st_size,
        "frames": len(frames),
        "width": int(model_cfg["width"]),
        "height": int(model_cfg["height"]),
        "fps": int(inference_cfg.get("fps", 24)),
        "audio_output_policy": inference_cfg.get("audio_output_policy", "drop"),
        "ffprobe": final_probe,
        "ffmpeg_xerror_full_decode": True,
        "elapsed_seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    report_path = output_path.parent / "decode_report.json"
    atomic_json_dump(report, report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    decode(load_yaml(args.config))


if __name__ == "__main__":
    main()

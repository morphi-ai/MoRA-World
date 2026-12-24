"""Prepare single-view clips, H3 video/silence latents and window conditions."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mora_world.data.io_utils import atomic_torch_save
from mora_world.data.preparation.action_map import delta_actions, render_video, video_info
from mora_world.data.preparation.h3_temporal import H3_ASSET_CACHE_SCHEMA, asset_key_sha256
from mora_world.data.temporal import h3_temporal_groups
from mora_world.models.bundles import resolve_model_bundle
from mora_world.models.conditioning import CONV3D

ROOT = Path(__file__).resolve().parents[3]


def validate_grip(values, path):
    grip = values[:, [9, 19]]
    if np.any(grip < -1e-5) or np.any(grip > 1.00001):
        raise ValueError(f"{path} requires gripper values between 0 (closed) and 1 (open)")


def prepare_record(folder, cache, profile, frames, tool_offset):
    folder = folder.resolve()
    video, camera = folder / "video.mp4", folder / "camera.npz"
    n, width, height, rate = video_info(video)
    if n != frames:
        raise ValueError(f"{video} has {n} frames, expected {frames}. Trim all inputs together.")
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Empty prompt in {folder}")
    with np.load(camera, allow_pickle=False) as data:
        poses = data["pose"]
        if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
            raise ValueError(f"{camera} requires finite camera-to-world pose [{n},4,4]")
    cache.mkdir(parents=True, exist_ok=True)
    eef = folder / "eef.npy"
    control = folder / ("action_map.mp4" if profile == "conv3d" else "reference_render.mp4")
    if profile == "conv3d" and not control.exists():
        control = cache / "action_map.mp4"
        render_video(video, camera, eef, control, tool_offset)
    count, w, h, fps = video_info(control)
    if (count, w, h) != (n, 832, 480) or abs(float(fps - rate)) > 1e-3:
        raise ValueError(f"{control} must have {n} frames at {rate} fps and 832x480")
    action = folder / "action.npy"
    if not action.exists():
        states = np.load(eef, allow_pickle=False)
        if states.shape != (n, 20) or not np.isfinite(states).all():
            raise ValueError(f"{eef} requires finite absolute poses [{n},20]")
        validate_grip(states, eef)
        action = cache / "action.npy"
        np.save(action, delta_actions(states))
    actions = np.load(action, allow_pickle=False)
    if actions.shape != (n, 20) or not np.isfinite(actions).all():
        raise ValueError(f"{action} requires finite actions [{n},20] including a final padding row")
    validate_grip(actions[:-1], action)
    row = {
        "source": "custom",
        "source_hw": [height, width],
        "video": str(video),
        "fps": float(rate),
        "action": str(action),
        "camera": str(camera),
        "action_map": str(control),
        "prompt": prompt,
        "action_map_resize_mode": "stretch",
        "start_id": 0,
        "end_id": n,
        "video_original_frames": n,
        "video_h3_cache_real_frames": n,
        "h3_train_num_frames": n,
        "video_h3cache": str(cache / "video.pth"),
    }
    row["h3_asset_key_sha256"] = asset_key_sha256(row)
    return row


def video_chunks(path, frames, size):
    import decord

    reader = decord.VideoReader(str(path), num_threads=2)
    if len(reader) != frames:
        raise ValueError(f"Decoder found {len(reader)} frames in {path}, expected {frames}")
    for start in range(0, frames, 17):
        indices = list(range(start, min(start + 17, frames)))
        chunk = [
            Image.fromarray(x).resize(size, Image.Resampling.LANCZOS)
            for x in reader.get_batch(indices).asnumpy()
        ]
        yield chunk + [chunk[-1]] * (17 - len(chunk))


@torch.no_grad()
def encode_clip(pipe, row, model):
    from diffsynth.models.minimax_h3_video_vae import _VIDEO_LATENTS_MEAN, _VIDEO_LATENTS_STD
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_InputAudioEmbedder

    frames = model["num_frames"]
    spans = h3_temporal_groups(frames)
    size = (model["width"], model["height"])
    # Match the training VAE's image transform and posterior mean. The public
    # encode_video drops three tokens unconditionally, including on 17n clips.
    mean = torch.tensor(_VIDEO_LATENTS_MEAN, device=pipe.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(_VIDEO_LATENTS_STD, device=pipe.device).view(1, -1, 1, 1, 1)
    chunks = []
    for images in video_chunks(row["video"], frames, size):
        pixels = pipe.preprocess_video(images, torch_dtype=torch.float32, min_value=0, device=pipe.device)
        pixels = pipe.video_vae.processor.transform_tensor(pixels).to(pipe.torch_dtype)
        moments = pipe.video_vae.tiled_encode(pixels)
        z = moments.chunk(2, dim=1)[0]
        chunks.append(((z.float() - mean) / std).to(torch.bfloat16).cpu())
    # Keep all five tokens of complete chunks, only two for a five-frame tail.
    video = torch.cat(chunks, dim=2)[:, :, : len(spans)].contiguous()
    audio_t = round(frames / 24 * 40)
    silence = torch.zeros((2, 800 * audio_t), dtype=torch.float32)
    audio = (
        MiniMaxH3Unit_InputAudioEmbedder()
        .process(pipe, (silence, 32000))["audio_input_latents"]
        .to(device="cpu", dtype=torch.bfloat16)
        .contiguous()
    )
    for x, shape in [(video, (1, 24, len(spans), size[1] // 16, size[0] // 16)), (audio, (2, 32, audio_t))]:
        if tuple(x.shape) != shape or not torch.isfinite(x).all():
            raise ValueError(f"Invalid H3 cache tensor {tuple(x.shape)}, expected finite {shape}")
    payload = {
        "schema": H3_ASSET_CACHE_SCHEMA,
        "kind": "video_h3cache",
        "model_id": model["model_id"],
        "asset_key_sha256": row["h3_asset_key_sha256"],
        "provenance": {"video": row["video"], "source": row["source"]},
        "shape_contract": {
            "width": size[0],
            "height": size[1],
            "cache_frames": frames,
            "latent_frames": len(spans),
        },
        "data": {
            "input_latents": video,
            "silent_audio_latents": audio,
            "latent_frame_spans": spans,
            "latent_frame_spans_coordinate_system": "source_video_absolute",
            "silent_audio_policy": "encoded_clean_silence",
        },
    }
    atomic_torch_save(payload, row["video_h3cache"])


def encode_assets(rows, model):
    from mora_world.models.pipeline import load_h3_pipeline_components

    pipe = load_h3_pipeline_components(
        resolve_model_bundle(model["model_id"]),
        model_base=model["model_base"],
        components=("video_vae", "audio_vae"),
        device="cuda:0",
        with_processor=False,
    )
    pipe.scheduler.set_timesteps(1000, training=True)
    if hasattr(pipe, "scheduler_audio"):
        pipe.scheduler_audio.set_timesteps(1000, training=True)
    for row in rows:
        print("Encoding", row["video"], flush=True)
        encode_clip(pipe, row, model)


def prepare(args):
    from mora_world.data.preparation import h3_window_conditions as windows
    from mora_world.data.windows import make_assembler

    output = args.output.resolve()
    targets = [
        output,
        output.with_suffix(".offsets.i64"),
        output.with_suffix(".first.jsonl"),
        output.with_suffix(".window_conditions_ready.json"),
        Path(str(output) + ".compact"),
    ]
    if output.suffix != ".jsonl" or any(path.exists() for path in targets):
        raise ValueError("Choose a new .jsonl output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=output.stem + "-cache-", dir=output.parent))
    cfg = json.loads((ROOT / "configs/bi.json").read_text())
    frames = args.num_frames or (153 if args.profile == "conv3d" else 158)
    if args.profile == "reference" and frames != 158:
        raise ValueError("Reference requires 158 frames")
    if args.profile == "conv3d":
        cfg["conditions"]["action_map"] = CONV3D
        cfg["sampling"].pop("reference_policy", None)
    cfg["model"].update(num_frames=frames, model_base=str(args.model_base.resolve()))
    rows = [
        prepare_record(folder, work / str(i), args.profile, frames, args.tool_offset)
        for i, folder in enumerate(args.input)
    ]
    config = work / "config.json"
    config.write_text(json.dumps(cfg))
    metadata = work / "assets.jsonl"
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows))
    phases = argparse.Namespace(
        plan=work / "plan",
        cache_root=work / "conditions",
        metadata=metadata,
        config=config,
        job_windows=256,
        pack_windows=32,
        output=output,
        verify_sha=True,
        skip_pack_validation=False,
        sources="all",
    )
    windows.plan(phases)
    encode_assets(rows, cfg["model"])
    gc.collect()
    torch.cuda.empty_cache()
    windows.worker(phases)
    windows.finalize(phases, write_training_config=False)
    try:
        phases.metadata = output
        windows.preflight(phases)
        reader = make_assembler(cfg, metadata=output, sources="all")
        for index in range(len(rows)):
            reader.read_window(index)
    except Exception:
        output.with_suffix(".window_conditions_ready.json").unlink(missing_ok=True)
        raise
    print(f"Verified {len(rows)} {args.profile} clips: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One directory per clip")
    parser.add_argument("--profile", choices=("conv3d", "reference"), required=True)
    parser.add_argument("--num-frames", type=int, choices=(153, 158))
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl path")
    parser.add_argument("--model-base", type=Path, default=Path("../models"))
    parser.add_argument("--tool-offset", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()

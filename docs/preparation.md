# Prepare single-view inputs

Run the [weight download and preparation commands](../README.md#prepare-your-clips) from the repository root. The renderer runs on CPU with FFmpeg and libx264. Cache extraction uses a single CUDA GPU and the FL2VA processor, text encoder, video VAE and audio VAE for both profiles. It does not load the transformer or an adapter.

## Align the files

Give each clip its own directory. All streams start at frame zero. Use the same constant frame rate and exactly `N` rows or frames across the clip. Reference takes 158 frames. Conv3D defaults to 153 and also supports `--num-frames 158` with `num_frames` set to 158 in the [inference profile](../configs/inference/conv3d.json). Trim the video, poses, actions and control together before preparing a shorter clip.

| File | Contents |
| --- | --- |
| `video.mp4` | The complete RGB source clip. Frames are stretched to 832 × 480 with Lanczos resampling. |
| `prompt.txt` | A nonempty UTF-8 scene description. The text encoder also sees the first RGB frame. |
| `camera.npz` | `pose` contains camera-to-world matrices `[N,4,4]`. For rendering, also include `intrinsics` as a pinhole matrix `[3,3]` or per-frame matrices `[N,3,3]` in source image pixels. |
| `eef.npy` | Absolute left and right end-effector poses in the current head camera, float32 `[N,20]`. Used to generate missing Conv3D maps and missing actions. |
| `action.npy` | Optional when `eef.npy` is available. Raw per-frame actions, float32 `[N,20]`. The loader applies checkpoint normalization. |
| `action_map.mp4` | Optional pre-rendered Conv3D gripper map at 832 × 480. When present it takes precedence over rendering and the tool offset. |
| `reference_render.mp4` | Required for Reference. Supply your synchronized 832 × 480 robot or scene render with matching camera geometry. The gripper renderer only generates Conv3D controls. |

Use metres and an OpenCV camera frame with X right, Y down and Z forward. For world-frame poses, compute `inverse(camera_to_world[t]) @ end_effector_to_world[t]` before saving `eef.npy`. The renderer uses the resulting camera-frame poses directly.

Each absolute pose row stores the left arm followed by the right arm. Each arm uses ten values, in order.

1. XYZ position in metres.
2. First rotation matrix column, then the second column, three values each.
3. Gripper openness from 0 (closed) to 1 (open).

For `action.npy`, replace XYZ with `p[t+1] - p[t]`, use the first two columns of `R[t+1] @ R[t].T` and store the **next** gripper openness. Pad the last row with zeros. The reader consumes the first `N-1` transitions. A delta sequence alone lacks the absolute starting positions needed to draw the grippers.

## Render an action map on CPU

The [renderer](../mora_world/data/preparation/action_map.py) uses the training rasterizer `unit_action_map_v3_visible_radius_floor`. To inspect the controls before GPU extraction, run the following command once. It writes a new file and refuses to replace an existing one.

```bash
clip=../data/conv3d
python -m mora_world.data.preparation.action_map \
  --video "$clip/video.mp4" --camera "$clip/camera.npz" \
  --eef "$clip/eef.npy" --output "$clip/action_map.mp4" \
  --tool-offset 0.14308 0 0
```

The example uses the AgiBot wrist offset in local tool coordinates. Omit `--tool-offset` for poses already measured at the desired marker origin. The offset moves the marker to `p + R @ offset` and leaves the numeric actions unchanged. The renderer scales the two rows of the source intrinsics independently to the stretched image.

Look for green left and red right markers on RGB (50, 50, 50). Gripper openness selects the color through the training palette coordinate `(85 * openness + 35) / 120`. The radius varies with distance from 32 to 100 pixels. Three colored axes per arm are 10 cm long with 8-pixel strokes. Markers outside the camera view disappear. An entirely blank clip fails validation. A dense scene render can cause grid artifacts with Conv3D.

## Extract and verify caches

Pass multiple directories after `--input` to prepare a batch in that order. Use a new output name on each run. The following example uses GPU 0 and the default zero marker offset.

```bash
CUDA_VISIBLE_DEVICES=0 python -m mora_world.data.preparation.prepare \
  --profile conv3d --input ../data/clip-a ../data/clip-b \
  --model-base ../models --output ../data/clips-153.jsonl
```

The [preparation command](../mora_world/data/preparation/prepare.py) stores generated controls, actions and VAE tensors in a cache directory beside the JSONL. It runs the [window encoder](../mora_world/data/preparation/h3_window_conditions.py) for the anchor and prompt, builds the offsets, selector and readiness files, checks their digests and reads each window through the inference loader. Wait for `Verified` before inference.

| Frames | Video latent shape | Encoded silence shape | First-frame anchor | Prompt |
| ---: | --- | --- | --- | --- |
| 153 | `[1,24,45,30,52]` | `[2,32,255]` | `[390,96]` | `[L,5120]` |
| 158 | `[1,24,47,30,52]` | `[2,32,263]` | `[390,96]` | `[L,5120]` |

Each 17-frame chunk contributes five temporal groups spanning 1, 4, 4, 4 and 4 frames. A final five-frame tail contributes two groups. H3 encodes clean stereo silence at the model's fixed 24 fps time base, regardless of the MP4 playback rate.

Keep the original files, JSONL, cache directory and sidecars together at their original paths. The reader checks absolute paths and file metadata. After moving the inputs or changing frame counts, rerun preparation from the raw directories with a fresh output name and point inference to that list. For BI use `--cases`. For Conv3D DMD set `metadata` in the inference profile. Reference DMD uses `../data/clips.jsonl` by default.

# Pass a captured window to MoRA-World

These commands assume `teleop/` sits at the root of the [MoRA-World repository](https://github.com/morphi-ai/MoRA-World). Install that project's dependencies before rendering. Use an isolated environment and follow the upstream model access and license terms.

## Inspect an action map on CPU

```bash
python -m teleop demo --output runs/check
python -m mora_world.data.preparation.action_map --video runs/check/video.mp4 --camera runs/check/camera.npz --eef runs/check/eef.npy --output runs/check/action_map.mp4
```

The official renderer projects absolute camera-frame poses at 832 × 480. Green denotes left and red denotes right. Its colors, radii and pose axes differ from the diagnostic overlay. An existing `action_map.mp4` takes precedence during preparation. Never rename `preview.mp4` to `action_map.mp4`.

## Start from a calibrated image

The synthetic board and home poses are for plumbing checks. To capture with your own starting frame, provide one directory with the four files below. Use an image and motion that you have permission to process.

- `start.png` is an 832 × 480 RGB seed with both grippers visible. Keep the same pixel geometry as the intrinsics.
- `prompt.txt` contains its UTF-8 description.
- `intrinsics.npy` contains a 3 × 3 pinhole matrix in pixels.
- `eef0.npy` contains 20 floats describing the two end effectors in the initial camera. Use the desired tool centre as the origin. No additional tool offset is applied.

```bash
python -m teleop capture --scene my-scene --output runs/take-02
```

Camera coordinates use metres with X right, Y down and Z forward. The world origin is the first camera. Each hand stores XYZ, the first then second column of its rotation matrix, and openness from 0 to 1. The left hand comes first. Each transition uses the position difference, rotation `R_next @ R_current.T` and next openness. Actions remain unnormalized. Poses use the current camera frame, so moving the camera alone does not create an arm command. With the side grip pressed, the view at engagement defines the direction of that stroke.

## Offline inference with the released model

Use the [Conv3D instructions](https://github.com/morphi-ai/MoRA-World/blob/main/docs/inference.md#conv3d) to obtain the FL2VA backbone, preprocessing components and Action Map DMD weights. Run with a CUDA GPU and a new clip list. The repository profile expects `../data/clips-153.jsonl`. If this file already exists, choose a new path and change `metadata` in a local copy of the profile.

```bash
python -m mora_world.data.preparation.prepare --profile conv3d --model-base ../models --input runs/take-02 --output ../data/clips-153.jsonl
python run.py dmd infer --config configs/inference/conv3d.json --index 0 --seed 42 --offload-kv --output ../outputs/teleop-dmd.safetensors
```

Wait for cache verification before inference. The DMD command produces latents for decoding as described in the upstream documentation. It does not listen for live controller commands. Keep the generated cache, clip list and source data private. They can contain absolute paths and derived scene data.

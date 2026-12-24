# Inference profiles

Choose a profile with `--config` to switch between Reference and Conv3D. Run the commands from the repository root. Set the paths for the stages you plan to use. BI and DMD each load their own checkpoint independently.

| Profile | Backbone | Visual controls | AR and DMD history |
| --- | --- | --- | --- |
| [Reference](../configs/inference/reference.json) | H3 Ref2VA | VAE-encoded reference frames | Recent chunks and retrieved views |
| [Conv3D](../configs/inference/conv3d.json) | H3 FL2VA | RGB action maps projected onto video patches | Up to five recent chunks |

## Conv3D

For **Action Map BI**, request [access on Hugging Face](https://huggingface.co/morphi-data/MoRA-World), sign in with `hf auth login` and download the FL2VA backbone and adapter. For **Action Map DMD**, change `conv3d/bi/*` to `conv3d/dmd/*`.

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir ../models/MiniMax-H3 \
  --include 'FL2VA/transformer/*.safetensors' 'FL2VA/video_vae/source/model.safetensors' LICENSE
hf download morphi-data/MoRA-World --local-dir ../models \
  --include 'conv3d/bi/*' conv3d/inference.json LICENSE NOTICE
```

The examples below use the repository profile, which matches the downloaded BI and DMD folders. To use your own checkpoints, edit [conv3d.json](../configs/inference/conv3d.json).

Set `base_transformer` to the FL2VA transformer directory and `model_base` to the directory containing `MiniMax-H3/` for video decoding. Point `bi`, `dmd` or `ar` to the corresponding manifest. Each export contains its own camera LoRA and condition adapter.

Use [Prepare your clips](../README.md#prepare-your-clips) to create `../data/clips-153.jsonl` from raw inputs. The [renderer](preparation.md#render-an-action-map-on-cpu) projects the grippers into the head camera. Using a full-scene Reference render as a Conv3D map can produce grid artifacts. Set `metadata` in the profile if you choose another output path. Match `num_frames` to the clip length. The default 153 frames form nine chunks of 17 frames. Each chunk maps to five latent groups covering 1, 4, 4, 4 and 4 RGB frames. For a 158-frame clip, AR generates nine complete chunks and DMD also generates the final five frames.

### Bidirectional video

BI processes the entire clip at once. This example runs 29 denoising steps on the first clip.

```bash
python run.py bi infer \
  --config configs/inference/conv3d.json --indices 0 --seed 42 \
  --num-steps 29 --gpus 0 --output ../outputs/conv3d-bi
```

Open `../outputs/conv3d-bi/predict/i2v/` for the generated MP4. Set `fps` in the profile to change the playback rate from 24 fps. Use `--cases` to override the clip list.

### Four-step DMD

Use a **shared SGF** checkpoint. The student runs four denoising steps per chunk, then uses the same weights to write the result into history.

```bash
python run.py dmd infer \
  --config configs/inference/conv3d.json --index 0 --seed 42 --offload-kv \
  --output ../outputs/conv3d-dmd.safetensors
```

Decode the `latents` tensor with the H3 video VAE.

### AR

```bash
torchrun --standalone --nproc-per-node=2 run.py ar infer \
  --config configs/inference/conv3d.json --index 0 --observed-blocks 0 \
  --output ../outputs/conv3d-ar
```

Open `rollout.pt` for the latents. Set `--observed-blocks 1` to seed the rollout with the first 17 frames.

## Reference

For the Hugging Face adapters, use `--config ../models/reference/inference.json` as shown in the [BI](../README.md#generate-a-video) and [DMD](../README.md#four-step-rollout) examples. For BI, also pass `--cases ../data/clips.jsonl`.

For locally trained checkpoints, edit the paths in [reference.json](../configs/inference/reference.json) and use `--config configs/inference/reference.json`, or pass the manifest directly with `--checkpoint`.

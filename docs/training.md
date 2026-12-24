# Training MoRA-World

[Quickstart](../README.md#quickstart) · [Models and data](#models-and-data) · [BI](#1-train-the-bidirectional-model) · [AR](#2-fine-tune-the-autoregressive-model) · [DMD](#3-distill-a-four-step-student)

Train BI on full clips, then fine-tune AR with viewpoint memory. Distribution matching distillation (DMD) uses BI as the teacher and AR as the initial student.

## Models and data

Run from the repository root. Use the same paths for `../models/`, `../data/` and `../outputs/` on every worker.

### Weights

| Task | Files to prepare |
| --- | --- |
| Load the backbone | [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) Ref2VA shards in `../models/MiniMax-H3/Ref2VA/transformer/` |
| Decode video | `../models/MiniMax-H3/FL2VA/video_vae/source/model.safetensors` |
| Prepare prompts and anchors | FL2VA processor, text encoder and VAE files under `../models/MiniMax-H3/`. See the [file patterns](../mora_world/models/bundles.py). |
| Initialize BI training | [SolarWM H3 Stage 0.5 camera EMA](https://huggingface.co/junchaoh-cs/SolarWM-H3-33B/tree/main/SolarWM-h3-33B-bid-stage0p5-158f) at `../models/SolarWM-H3-33B/stage0p5/ema.pt` (158 frames, 10,500 updates) |
| Run a locally trained model | A checkpoint bundle in `../models/bi/`, `../models/ar/` or `../models/dmd/`. AR also loads the BI parent named in its manifest. |

Pass the local bundle’s `manifest.json` to `--checkpoint`. For the published adapters, follow the [Reference](../README.md#download-weights) or [Action Map](inference.md#conv3d) download instructions and use `--config`.

### Video clips

For the [BI example](../README.md#generate-a-video), create one JSONL entry per 158-frame clip. Include the source video, start frame, camera poses, robot actions, action map and cached H3 video latents.

Run `plan`, `worker` and `finalize` in the [preparation tool](../mora_world/data/preparation/h3_window_conditions.py) to generate prompts and first-frame anchors. Keep the indices and caches with the finalized clip list.

Use the same clip list for `--metadata` below and `--cases` during BI inference.

```bash
python -m mora_world.data.preparation.h3_window_conditions preflight \
  --metadata ../data/clips.jsonl --config configs/bi.json --sources all --verify-sha
```

### Training inputs

In [bi.json](../configs/bi.json) and [ar.json](../configs/ar.json), set `stage2.metadata` to the single-view clip list and `stage2.multiview` to the [multi-camera inputs](../mora_world/data/multiview_data.py).

Configure additional inputs in [ar.json](../configs/ar.json) for AR and [extra_data.json](../configs/extra_data.json) for [DMD](../configs/dmd.json). DMD reads the clip list from BI and checks sample counts against both checkpoints.

## Distributed setup

Install the [dependencies](../README.md#install) on each node. The examples use eight GPUs per node with NCCL and DeepSpeed ZeRO-3.

Set `NNODES` to the node count and `NODE_RANK` to each node’s zero-based rank. Share `MASTER_ADDR` and `MASTER_PORT` across nodes. Define this Bash array on each node.

```bash
dist=(
  --nnodes="$NNODES"
  --nproc-per-node=8
  --node-rank="$NODE_RANK"
  --master-addr="$MASTER_ADDR"
  --master-port="$MASTER_PORT"
)
```

## 1. Train the bidirectional model

[BI training](../mora_world/bi/train.py) starts from MiniMax H3 and the SolarWM camera weights.

```bash
torchrun "${dist[@]}" run.py bi train --output ../outputs/bi
```

For AR fine-tuning, keep the default full visual references. For standalone BI, `--reference 2fps` samples visual guidance twice per second.

## 2. Fine-tune the autoregressive model

[AR](../mora_world/ar/train.py) predicts each chunk from recent frames and [earlier views retrieved by camera pose](../mora_world/memory/catalog.py).

Copy a full-reference BI bundle from `../outputs/bi/attempts/attempt-*/checkpoints/step*/` into `../models/bi/` so that `manifest.json` sits directly inside it.

```bash
export NEW_BI_CKPT=../models/bi/manifest.json
torchrun "${dist[@]}" run.py ar train \
  --parent "$NEW_BI_CKPT" --output ../outputs/ar
```

## 3. Distill a four-step student

Use the same BI checkpoint that initialized AR as the teacher. For the student, copy the **live AR checkpoint** from `../outputs/ar/attempts/attempt-*/checkpoints/step*/` to `../models/ar/`.

```bash
export NEW_BI_CKPT=../models/bi/manifest.json
export NEW_AR_CKPT=../models/ar/manifest.json
export DMD_NNODES="$NNODES"
python run.py dmd check
```

Check the teacher and student steps and the GPU count, then launch [DMD training](../mora_world/dmd/train.py) on each node.

```bash
torchrun "${dist[@]}" run.py dmd train
```

For [four-step inference](../README.md#four-step-rollout), select a manifest under `../outputs/dmd/train/student/checkpoints/`. The `student_ema/` directory holds moving-average weights.

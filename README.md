<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/MoRA-World-dark.webp">
    <img src="assets/brand/MoRA-World.gif" alt="MoRA-World" width="354">
  </picture>
</h1>

<p align="center">
  <a href="https://morphi-ai.github.io/world-engine/"><img height="28" src="assets/readme/project.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/pdf/2612.40964"><img height="28" src="assets/readme/paper.svg" alt="Technical Report"></a>
  <a href="#models"><img height="28" src="assets/readme/models.svg" alt="Model Zoo"></a>
  <a href="#demos"><img height="28" src="assets/readme/demos.svg" alt="Demos"></a>
  <a href="https://huggingface.co/morphi-data/MoRA-World"><img height="28" src="assets/readme/huggingface.svg" alt="Hugging Face"></a>
  <a href="#quickstart"><img height="28" src="assets/readme/start.svg" alt="Quickstart"></a>
  <a href="docs/training.md"><img height="28" src="assets/readme/train.svg" alt="Training"></a>
</p>

<p align="center">
  <a href="https://morphi-ai.github.io/world-engine/#cover">
    <img src="assets/demos/mahjong.webp" width="960" alt="Two robot grippers arrange nine mahjong tiles to spell MORAWORLD.">
  </a>
</p>

**MoRA-World** is a world model for robot manipulation. It predicts video from a starting image, robot actions and camera motion. Guide the gripper with an RGB action map or control object motion with a simulated 3D scene.

## <a name="news"></a>📰 News

- <img src="assets/readme/code.svg" alt="Code" align="top"> &nbsp; **Dec 23, 2026** · Released the [technical report](https://arxiv.org/pdf/2612.40964), [four adapters](#models) on Hugging Face, and code for [inference](#inference) and [training](docs/training.md).
- <img src="assets/readme/blog.svg" alt="Blog" align="top"> &nbsp; **Nov 30, 2026** · Published [MoRA-World: A World Robots Can Practice In](https://morphi-ai.github.io/world-engine/) with interactive demos.

## <a name="models"></a><a name="model-zoo"></a>🧩 Model Zoo

**[BI](#generate-a-video)** generates a full clip at once. **[DMD](#four-step-rollout)** generates one chunk at a time with four denoising steps per chunk.

| Visual input | Bidirectional | Distilled |
| :--- | :--- | :--- |
| RGB action maps<br><sub>FL2VA · 6.35&nbsp;GB</sub> | [Action Map BI](https://huggingface.co/morphi-data/MoRA-World/tree/main/conv3d/bi) | [Action Map DMD](https://huggingface.co/morphi-data/MoRA-World/tree/main/conv3d/dmd) |
| 3D reference renders<br><sub>Ref2VA · 5.18&nbsp;GB</sub> | [Reference BI](https://huggingface.co/morphi-data/MoRA-World/tree/main/reference/bi) | [Reference DMD](https://huggingface.co/morphi-data/MoRA-World/tree/main/reference/dmd) |

[Request access on Hugging Face](https://huggingface.co/morphi-data/MoRA-World), then download one adapter and its [MiniMax H3 backbone](#download-weights). Sizes are per adapter.

**Autoregressive (AR)** retrieves earlier views as the camera moves. [Run](#autoregressive-rollout) · [Config](configs/ar.json) · [Train](docs/training.md#2-fine-tune-the-autoregressive-model)

## <a name="demos"></a>🎬 Demos

<img src="assets/readme/vr.svg" alt="Real-time VR" align="top"> &nbsp; The operator on the left steers the car. MoRA-World generates the driver's view on the right.

![A VR operator steers on the left. MoRA-World generates the driver's view on the right.](assets/demos/vr-control.webp)

[Teleoperation guide](teleop/README.md) · Capture PICO controller and head motion, preview gripper poses on CPU, or export a clip for offline inference. Live video generation requires a separate streaming backend.

| <img src="assets/readme/single.svg" alt="Single arm" align="middle"> | <img src="assets/readme/dual.svg" alt="Dual arms" align="middle"> | <img src="assets/readme/mobile.svg" alt="Mobile robot" align="middle"> |
| :---: | :---: | :---: |
| [![A gripper picks up a sunflower](assets/demos/sunflower.webp)](https://morphi-ai.github.io/world-engine/assets/embodiments/embodiments/favorites/sunflower.mp4) | [![Two arms unfold a yellow shirt](assets/demos/yellow-shirt.webp)](https://morphi-ai.github.io/world-engine/assets/embodiments/embodiments/favorites/yellow-shirt.mp4) | [![A robot opens a washing machine](assets/demos/washing-machine.webp)](https://morphi-ai.github.io/world-engine/assets/embodiments/embodiments/favorites/washing-machine.mp4) |
| Pick up a sunflower | Unfold a shirt | Open a washing machine |

<p align="center">
  <a href="https://morphi-ai.github.io/world-engine/#control-demo">Compare visual controls</a> ·
  <a href="https://morphi-ai.github.io/world-engine/#memory-demo">Explore viewpoint memory</a> ·
  <a href="https://morphi-ai.github.io/world-engine/#long-horizon">Watch longer rollouts</a>
</p>

## <a name="quickstart"></a>🚀 Quickstart

### Install

Run the commands from the repository root on Linux with Git, FFmpeg and ffprobe. The training environment used Python 3.10, CUDA 12.8 and PyTorch 2.11. Install the CUDA build of PyTorch for your system first.

```bash
python -m pip install -r requirements.txt
python run.py --help
```

<details>
<summary>Check the installation on CPU</summary>

```bash
python -B -m unittest discover -s tests -v
```

</details>

### Download weights

Start with **Reference BI**. Sign in with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) after requesting [model access](https://huggingface.co/morphi-data/MoRA-World). Both Reference models use the [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) Ref2VA transformer and FL2VA video VAE.

```bash
hf auth login
hf download MiniMaxAI/MiniMax-H3 --local-dir ../models/MiniMax-H3 \
  --include 'Ref2VA/transformer/*.safetensors' 'FL2VA/video_vae/source/model.safetensors' LICENSE
hf download morphi-data/MoRA-World --local-dir ../models \
  --include 'reference/bi/*' reference/inference.json LICENSE NOTICE
```

For RGB action maps, follow the [Action Map download and inference guide](docs/inference.md#conv3d).

### Prepare your clips

Use one directory per synchronized clip. The [input guide](docs/preparation.md) describes the camera and robot coordinates, tool offsets and [standalone action map renderer](docs/preparation.md#render-an-action-map-on-cpu).

| Profile | Frames | Files in the input directory |
| --- | ---: | --- |
| Reference | 158 | `video.mp4`, `camera.npz`, `prompt.txt`, `action.npy`, `reference_render.mp4` |
| Conv3D | 153 | `video.mp4`, `camera.npz`, `prompt.txt`, `eef.npy` with absolute gripper poses |

For raw clips, download the H3 preprocessing components once. Skip this step if you already have a complete prepared clip list and its caches.

```bash
hf download MiniMaxAI/MiniMax-H3 --local-dir ../models/MiniMax-H3 \
  --include 'FL2VA/video_vae/source/model.safetensors' 'FL2VA/audio_vae/model.safetensors' \
            'FL2VA/text_encoder/*' 'FL2VA/processor/*' LICENSE
```

Run the command for your profile on one GPU. The tool builds the video and silent audio caches, encodes the first frame and prompt, writes the indices and reads each result back through the inference loader.

```bash
# Reference with a synchronized 3D render
python -m mora_world.data.preparation.prepare --profile reference \
  --input ../data/reference --output ../data/clips.jsonl

# Conv3D with the marker at the recorded tool origin
python -m mora_world.data.preparation.prepare --profile conv3d \
  --input ../data/conv3d --output ../data/clips-153.jsonl
```

Conv3D renders sparse RGB gripper markers and derives delta actions from `eef.npy`. For the AgiBot wrist convention, add `--tool-offset 0.14308 0 0`. Keep the source directories and generated cache folders in place. Continue with [Conv3D inference](docs/inference.md#conv3d) or run Reference below.

### Generate a video

Run **Reference BI** on the first clip using GPU 0.

```bash
python run.py bi infer --config ../models/reference/inference.json \
  --cases ../data/clips.jsonl --indices 0 --gpus 0 \
  --output ../outputs/bi-video
```

Open `../outputs/bi-video/predict/i2v/` for the generated MP4. The `combined/` folder next to it shows the source clip, the prediction and the action map overlay side by side.

## <a name="inference"></a>🎥 Inference

### Four-step rollout

**Reference DMD** uses the same H3 files and clip list as [Reference BI](#download-weights). Download the DMD adapter and run the first clip on one GPU.

```bash
hf download morphi-data/MoRA-World --local-dir ../models \
  --include 'reference/dmd/*' reference/inference.json LICENSE NOTICE
python run.py dmd infer --config ../models/reference/inference.json \
  --index 0 --offload-kv --output ../outputs/dmd-rollout.safetensors
```

Decode the `latents` tensor with the H3 video VAE. Choose a new output file for each run.

`--offload-kv` saves GPU memory by keeping the attention cache in CPU memory between layers. Omit it when the cache fits on the GPU to avoid the extra transfers.

For three-view rollouts, split the latents into head, left wrist and right wrist views with [`unpack_views`](mora_world/data/multiview.py) before decoding each view with the H3 video VAE.

### Autoregressive rollout

Use your [trained AR checkpoint](docs/training.md#2-fine-tune-the-autoregressive-model) with its parent BI bundle and an empty output directory. This example takes the middle clip from the default three-view dataset and generates all nine chunks.

```bash
torchrun --standalone --nproc-per-node=2 run.py ar infer \
  --checkpoint ../models/ar/manifest.json \
  --observed-blocks 0 \
  --output ../outputs/ar-rollout
```

`rollout.pt` contains the latents and memory bank. Open `retrieval.json` to see which past views the model used for each chunk.

Set `--observed-blocks 1` to start from 17 observed frames. For a different dataset or camera setup, run `python run.py ar infer --help` to see the available `--route` options.

## <a name="training"></a>🛠️ Training

Train the Reference models in three stages.

1. [Train BI](docs/training.md#1-train-the-bidirectional-model) to follow actions and camera motion using [bi.json](configs/bi.json).
2. [Fine-tune AR](docs/training.md#2-fine-tune-the-autoregressive-model) from BI with viewpoint memory using [ar.json](configs/ar.json).
3. [Distill a four-step model](docs/training.md#3-distill-a-four-step-student) with [dmd.json](configs/dmd.json). Distribution matching distillation (DMD) uses BI as the teacher and AR as the initial student.

[Prepare data](docs/training.md#video-clips) · [Set up distributed training](docs/training.md#distributed-setup) · [Full training guide](docs/training.md)

## <a name="acknowledgements"></a>🤗 Acknowledgements

MoRA-World builds on [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3), [SolarWM](https://github.com/Junchao-cs/SolarWM) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). See [upstream projects and licenses](docs/credits.md) for source revisions, credits and license terms.

## <a name="license"></a>⚖️ License

The original MoRA-World source code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party licenses](docs/credits.md#licensing) for upstream attributions and terms.

[Model weights](https://huggingface.co/morphi-data/MoRA-World#license) follow the MiniMax H3 Community License Agreement and applicable upstream terms, including territorial restrictions.

## <a name="citation"></a><a name="bibtex"></a>📖 BibTeX

```bibtex
@misc{fang2026moraworldworldrobotspractice,
  title={MoRA-World: A World Robots Can Practice In},
  author={Ye Fang and Shuai Yang and Xin Ma and Yixuan Li and Dongzhou Cheng and Gengxiong Zhuang and Weizhi Xue and Taoran Yi and Owen Cheng and Xingwu Zhang and Maoke Yang and Weizhi Chen and Yuxi Wei and Fan Feng and Xiruo Wang and Yikai Kang and Biyin Feng and Yao Li and Chufeng Tang and Jiaxing Huang and Jie Gui and Wenyao Jin and Siyuan Dong and Tianwei Lin and Xiaoqing Ye and Tai Wang and Qingqiu Huang and Tong Wu},
  year={2026},
  eprint={2612.40964},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.40964},
}
```

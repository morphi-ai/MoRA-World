# Upstream projects and licenses

[MoRA-World](../README.md) · [Training guide](training.md)

## Model and training

| Project | Contribution | License and notices |
| --- | --- | --- |
| [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3/tree/199b7d0e1fd95e7b3eafa8c15eca692534142427) | Video backbone and reference Python implementation | [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [SolarWM](https://github.com/Junchao-cs/SolarWM/tree/ce1da4e7705391eda8eeda6016c0fd3f614b975e) | H3 [camera constants](../mora_world/vendor/prope/camera.py) and SGF reference | [Apache-2.0](https://github.com/Junchao-cs/SolarWM/blob/ce1da4e7705391eda8eeda6016c0fd3f614b975e/LICENSE) · [Notice](https://github.com/Junchao-cs/SolarWM/blob/ce1da4e7705391eda8eeda6016c0fd3f614b975e/NOTICE) |
| [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/e9883843a9b646677703783bb7b118a2a5fe9ee3) | [H3 transformer](https://github.com/modelscope/DiffSynth-Studio/blob/e9883843a9b646677703783bb7b118a2a5fe9ee3/diffsynth/models/minimax_h3_dit.py) adapted in [dit.py](../mora_world/models/dit.py), sequence packing and pipeline APIs | [Apache-2.0](https://github.com/modelscope/DiffSynth-Studio/blob/e9883843a9b646677703783bb7b118a2a5fe9ee3/LICENSE) |
| [Stable Video Infinity](https://github.com/vita-epfl/Stable-Video-Infinity/tree/557afca50d5766514c67ae39000b03e0dd66d6e5) | Reference for [error replay](../mora_world/ar/error_replay.py) in AR training | [MIT](https://github.com/vita-epfl/Stable-Video-Infinity/blob/557afca50d5766514c67ae39000b03e0dd66d6e5/LICENSE) · [Copyright notice](../licenses/SVI-MIT.txt) |
| [PRoPE](https://github.com/liruilong940607/prope) | [Camera operator](../mora_world/vendor/prope/torch_prope.py) adapted by SolarWM | [Apache-2.0](../LICENSE) and [MIT](../licenses/PRoPE-MIT.txt) |
| [SolarRenderer](https://github.com/Enderfga/SolarRenderer/tree/41e136e64b30d4aa0095070ce055ff00ae90fe3b) | Visual conditioning reference | [Apache-2.0](https://github.com/Enderfga/SolarRenderer/blob/41e136e64b30d4aa0095070ce055ff00ae90fe3b/LICENSE) |

## Licensing

The original MoRA-World source code is licensed under [Apache 2.0](../LICENSE). See [NOTICE](../NOTICE) and the [original SolarWM notice](../licenses/SolarWM-NOTICE.txt) for attribution.

### Model weights and datasets

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [SolarWM-H3](https://huggingface.co/junchaoh-cs/SolarWM-H3-33B) weights are subject to the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and applicable upstream terms. Territorial restrictions apply to model use, distribution and the display of generated outputs.

The original third-party datasets are not redistributed as part of this release. Obtain them from their publishers and follow each dataset’s license, terms of use and attribution requirements.

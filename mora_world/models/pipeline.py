from __future__ import annotations

from pathlib import Path

import torch
from diffsynth.core import ModelConfig
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

from mora_world.models.bundles import ModelBundle


def component_config(bundle: ModelBundle, model_base: str | Path, pattern: str) -> ModelConfig:
    return ModelConfig(
        model_id="MiniMax-H3",
        origin_file_pattern=pattern,
        local_model_path=str(Path(model_base).expanduser().resolve()),
        skip_download=True,
    )


def processor_config(bundle: ModelBundle, model_base: str | Path) -> ModelConfig:
    if bundle.processor_pattern is None:
        raise ValueError("Bundle has no processor")
    path = Path(model_base).expanduser().resolve() / "MiniMax-H3" / bundle.processor_pattern
    return ModelConfig(path=str(path), skip_download=True)


def load_h3_pipeline_components(
    bundle: ModelBundle,
    *,
    model_base: str | Path,
    components: tuple[str, ...],
    device: str | torch.device,
    with_processor: bool,
) -> MiniMaxH3Pipeline:
    pattern_by_component = {
        "dit": bundle.transformer_pattern,
        "text_encoder": bundle.text_encoder_pattern,
        "video_vae": bundle.video_vae_pattern,
        "audio_vae": bundle.audio_vae_pattern,
    }
    configs = []
    for name in components:
        pattern = pattern_by_component.get(name)
        if pattern is None:
            raise ValueError(f"Unknown or unavailable H3 component: {name}")
        configs.append(component_config(bundle, model_base, pattern))
    return MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=str(device),
        model_configs=configs,
        processor_config=processor_config(bundle, model_base) if with_processor else None,
    )

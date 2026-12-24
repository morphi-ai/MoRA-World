from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

H3_MODEL_ID = "MiniMax/MiniMax-H3"


@dataclass(frozen=True)
class ModelBundle:
    model_id: str
    family: str
    transformer_pattern: str | None
    text_encoder_pattern: str | None
    video_vae_pattern: str | None
    audio_vae_pattern: str | None
    processor_pattern: str | None
    recommended_strategy: str
    time_division_factor: int
    time_division_remainder: int

    def validate_local_h3_weights(self, model_base: str | Path) -> dict[str, list[Path]]:
        if self.family != "minimax_h3":
            raise ValueError("Local H3 weight validation only applies to MiniMax-H3 bundles")
        base = Path(model_base) / "MiniMax-H3"
        patterns = {
            "transformer": self.transformer_pattern,
            "text_encoder": self.text_encoder_pattern,
            "video_vae": self.video_vae_pattern,
            "audio_vae": self.audio_vae_pattern,
            "processor": self.processor_pattern,
        }
        resolved: dict[str, list[Path]] = {}
        for name, pattern in patterns.items():
            if pattern is None:
                continue
            matches = sorted(base.glob(pattern.rstrip("/") + ("/*" if pattern.endswith("/") else "")))
            if not matches:
                raise FileNotFoundError(f"Missing {name} files: {base / pattern}")
            incomplete = [path for path in matches if path.name.endswith(".incomplete")]
            if incomplete:
                raise ValueError(f"Incomplete {name} files: {incomplete[:3]}")
            resolved[name] = matches
        return resolved


_H3_BUNDLE = ModelBundle(
    model_id=H3_MODEL_ID,
    family="minimax_h3",
    transformer_pattern="FL2VA/transformer/model*.safetensors",
    text_encoder_pattern="FL2VA/text_encoder/model*.safetensors",
    video_vae_pattern="FL2VA/video_vae/source/model.safetensors",
    audio_vae_pattern="FL2VA/audio_vae/model.safetensors",
    processor_pattern="FL2VA/processor/",
    recommended_strategy="deepspeed_zero3",
    time_division_factor=17,
    time_division_remainder=5,
)


def resolve_model_bundle(model_id: str) -> ModelBundle:
    if model_id != H3_MODEL_ID:
        raise ValueError(f"Expected {H3_MODEL_ID}, got {model_id!r}")
    return _H3_BUNDLE

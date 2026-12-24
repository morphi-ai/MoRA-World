"""NanoWM-style, per-block six-way action AdaLN with low-rank projections.

H3 retains its native timestep projections and attention architecture. Only
target-video block modulation receives action; the final head is unchanged.
"""

from __future__ import annotations

import json

import torch
from torch import nn


def action_default_settings(settings=None):
    settings = {} if settings is None else dict(settings)
    if set(settings) - {"rank"}:
        raise ValueError(f"Unknown action_adaln_default options: {set(settings) - {'rank'}}")
    rank = settings.get("rank", 256)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("action_adaln_default.rank must be a positive integer")
    return {"rank": rank}


def action_default_contract(settings=None):
    return {
        "schema": "h3_nanowm_adaln_lowrank_v1",
        **action_default_settings(settings),
        "action_dim": 52,
        "slots": 4,
        "encoder_input_dim": 208,
        "encoder": "linear_silu_linear_shared",
        "projection": "silu_linear_no_bias_linear_bias_per_block",
        "components": ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"],
        "count_usage": "boolean_valid_mask_after_projection",
        "time_injection": False,
        "final_head_injection": False,
        "target": "target_video_only",
        "action_alignment": "existing_h3_groups_no_extra_shift",
        "initialization": "xavier_encoder_down_zero_up",
    }


def validate_action_contract(saved, model):
    expected = getattr(model, "action_condition_contract", None)
    actual = saved.get("action_condition_contract")
    if isinstance(actual, str):
        actual = json.loads(actual)
    if actual != expected:
        raise ValueError("Action condition contract mismatch (method/rank/architecture)")


class ActionAdaLNDefault(nn.Module):
    def __init__(self, hidden_size, num_layers, settings=None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = action_default_settings(settings)["rank"]
        self.encoder = nn.Sequential(
            nn.Linear(208, self.hidden_size), nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size)
        )
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.rank, bias=False),
                nn.Linear(self.rank, 6 * self.hidden_size, bias=True),
            )
            for _ in range(num_layers)
        )
        # Keep the encoder/down factors nonzero, otherwise zero up projections
        # would also block their own learning signal. Never touch base weights.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for projection in self.projections:
            nn.init.zeros_(projection[-1].weight)
            nn.init.zeros_(projection[-1].bias)

    def encode(self, groups):
        if groups.ndim != 2 or groups.shape[-1] != 209:
            raise ValueError("adaln_default action_groups must be [T,209]")
        weight = self.encoder[0].weight
        values = groups.to(device=weight.device, dtype=weight.dtype)
        # Count is metadata, not a learned input or amplitude multiplier.
        valid = values[:, -1:] > 0
        return self.encoder(values[:, :208]), valid

    def project(self, encoded, layer_index):
        embedding, valid = encoded
        affine = self.projections[layer_index](embedding)
        affine = affine * valid.to(device=affine.device, dtype=affine.dtype)
        return affine.reshape(embedding.shape[0], 6, self.hidden_size)

    def is_zero_initialized(self):
        return all(
            torch.count_nonzero(layer[-1].weight).item() == 0
            and torch.count_nonzero(layer[-1].bias).item() == 0
            for layer in self.projections
        )


def add_six_way_modulation(native, affine, *, modalities):
    """Add independent action components to native [time,modality,D] tables."""
    if len(native) != 6 or modalities < 1:
        raise ValueError("adaln_default requires six native block modulation tables")
    rows, width = native[0].shape
    if affine.ndim != 3 or tuple(affine.shape[1:]) != (6, width):
        raise ValueError("adaln_default affine must be [latent_frames,6,hidden_size]")
    if rows % modalities or any(value.shape != (rows, width) for value in native):
        raise ValueError("adaln_default native modulation table shape mismatch")
    times, frames = rows // modalities, affine.shape[0]
    return tuple(
        (
            value.reshape(times, modalities, width)[:, None] + affine[:, index].to(value)[None, :, None]
        ).reshape(times * frames * modalities, width)
        for index, value in enumerate(native)
    )


def action_modulation_indices(
    base_indices: torch.Tensor, *, frames: int, tokens_per_frame: int, modalities: int
) -> torch.Tensor:
    """Map target-video rows into [timestep, frame, modality] projection tables."""
    frame = torch.arange(frames, device=base_indices.device).repeat_interleave(tokens_per_frame)
    if base_indices.shape != frame.shape:
        raise ValueError("adaln target rows do not match the H3 latent grid")
    return ((base_indices // modalities) * frames + frame) * modalities + base_indices % modalities

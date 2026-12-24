"""Checkpoint-owned FP32 projections survive DeepSpeed's parameter BF16 casting."""

import torch
from torch import nn
from torch.nn import functional as F


class FrozenFP32Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        if linear.weight.dtype != torch.float32:
            raise ValueError("FP32 projection was downcast before preservation")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("weight", linear.weight.detach())
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.float(), self.weight, self.bias)


class DtypeLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


def preserve_precision(backbone):
    names = (
        "video_patch_proj",
        "audio_patch_proj",
        "time_embedder.proj_in",
        "time_embedder.proj_out",
        "final_layer.video_out",
        "final_layer.audio_out",
    )
    for name in names:
        parent, _, leaf = name.rpartition(".")
        owner = backbone.get_submodule(parent) if parent else backbone
        setattr(owner, leaf, FrozenFP32Linear(getattr(owner, leaf)))
    for module in [*[b.adaln_proj for b in backbone.blocks], backbone.final_layer.adaln_proj]:
        # Cast AFTER FP32 SiLU, exactly like the native mixed-precision module.
        module.linear.__class__ = DtypeLinear
    return names

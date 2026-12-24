"""Rank-384 branches in native order; freezing is an explicit training policy."""

import torch
from torch import nn
from torch.nn import functional as F

from mora_world.config import JOINT_SCOPE


class SolarLoRALinear(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(a.to(torch.bfloat16), requires_grad=False)
        self.lora_B = nn.Parameter(b.to(torch.bfloat16), requires_grad=False)
        self.in_features, self.out_features = base.in_features, base.out_features

    def forward(self, x):
        # alpha=rank=384, scaling exactly 1.0. Preserve PEFT base + B(A(x)).
        result = self.base(x)
        dtype = result.dtype
        result = result + F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return result.to(dtype)


class NativeQKV(nn.Module):
    def __init__(self, fused, heads, head_dim, branches):
        super().__init__()
        weight = fused.weight.detach().view(heads, 3, head_dim, -1)
        self.heads, self.head_dim = heads, head_dim
        self.projections = nn.ModuleList()
        for index in range(3):
            w = weight[:, index].reshape(heads * head_dim, -1).contiguous()
            base = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
            base.weight = nn.Parameter(w, requires_grad=False)
            self.projections.append(SolarLoRALinear(base, *branches[index]))

    def forward(self, x):
        qkv = [p(x).unflatten(-1, (self.heads, self.head_dim)) for p in self.projections]
        return torch.stack(qkv, dim=-2).flatten(-3)


class NativeMLP(nn.Module):
    def __init__(self, old, first, second):
        super().__init__()
        # DiffSynth [gate,up] -> native diffusers [up,gate], including LoRA B rows.
        w = old.fc1.weight.detach()
        half = w.shape[0] // 2
        old.fc1.weight = nn.Parameter(torch.cat((w[half:], w[:half])), requires_grad=False)
        self.fc1 = SolarLoRALinear(old.fc1, *first)
        self.fc2 = SolarLoRALinear(old.fc2, *second)

    def forward(self, x):
        up, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(up * F.silu(gate))


def attach_lora(backbone, shadow):
    normalized = {}
    for name, value in shadow.items():
        key = (
            name.replace("base_model.model.", "")
            .replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
        )
        if key in normalized:
            raise ValueError(f"Duplicate LoRA key {key}")
        normalized[key] = value
    used = set()

    def pair(prefix, base):
        keys = [prefix + f".lora_{side}.default.weight" for side in ("A", "B")]
        a, b = [normalized[k] for k in keys]
        if a.shape != (384, base.in_features) or b.shape != (base.out_features, 384):
            raise ValueError(f"Bad rank-384 LoRA shapes at {prefix}: {a.shape}, {b.shape}")
        used.update(keys)
        return a, b

    for source, blocks in (
        ("transformer_blocks", backbone.blocks),
        ("token_refiner.refiner_blocks", backbone.token_refiner.blocks),
    ):
        for i, block in enumerate(blocks):
            stem = f"{source}.{i}"

            class Shape:
                pass

            qshape = Shape()
            qshape.in_features = block.attn.qkv_proj.in_features
            qshape.out_features = block.attn.num_heads * block.attn.head_dim
            branches = [pair(stem + ".attn.to_" + key, qshape) for key in ("q", "k", "v")]
            block.attn.qkv_proj = NativeQKV(
                block.attn.qkv_proj, block.attn.num_heads, block.attn.head_dim, branches
            )
            block.attn.out_proj = SolarLoRALinear(
                block.attn.out_proj, *pair(stem + ".attn.to_out.0", block.attn.out_proj)
            )
            first = pair(stem + ".ff.net.0.proj", block.mlp.fc1)
            second = pair(stem + ".ff.net.2", block.mlp.fc2)
            block.mlp = NativeMLP(block.mlp, first, second)
    if used != normalized.keys():
        raise ValueError(f"Unmapped EMA weights: {set(normalized) - used}")
    return dict(tensors=len(used), targets=len(used) // 2, rank=384, alpha=384, scale=1.0)


LORA_ELEMENTS = 2_075_394_048


def native_lora_parameters(backbone):
    """Canonical upstream EMA names, with all 50 main + 2 refiner blocks."""
    result = {}
    for source, blocks in (
        ("transformer_blocks", backbone.blocks),
        ("token_refiner.refiner_blocks", backbone.token_refiner.blocks),
    ):
        for i, block in enumerate(blocks):
            targets = {
                f"attn.to_{key}": layer
                for key, layer in zip(("q", "k", "v"), block.attn.qkv_proj.projections)
            }
            targets.update(
                {
                    "attn.to_out.0": block.attn.out_proj,
                    "ff.net.0.proj": block.mlp.fc1,
                    "ff.net.2": block.mlp.fc2,
                }
            )
            for suffix, layer in targets.items():
                for side in ("A", "B"):
                    result[f"{source}.{i}.{suffix}.lora_{side}.default.weight"] = getattr(
                        layer, f"lora_{side}"
                    )
    count = sum(getattr(p, "ds_numel", p.numel()) for p in result.values())
    if len(result) != 624 or count != LORA_ELEMENTS:
        raise ValueError(f"Stage0.5 LoRA topology mismatch: {len(result)} tensors, {count} elements")
    return result


def configure_training(model, config, *, inference=False):
    scope = config["training"]["train_scope"]
    if scope != JOINT_SCOPE:
        raise ValueError("Only joint reference training is supported")
    if not config["backbone"].get("freeze_base", True):
        raise ValueError("Reference training requires a frozen H3 base")
    if config["backbone"]["freeze_lora"]:
        raise ValueError("Camera LoRA must be trainable")
    model.requires_grad_(False)
    lora = native_lora_parameters(model.backbone)
    if not inference:
        model.condition_adapter.requires_grad_(True)
        for parameter in lora.values():
            parameter.requires_grad_(True)
    allowed = {id(p) for p in model.condition_adapter.parameters()}
    allowed.update(id(p) for p in lora.values())
    actual = {id(p) for p in model.parameters() if p.requires_grad}
    if actual != (set() if inference else allowed):
        raise AssertionError("Trainable parameters differ from the selected scope")
    return dict(
        scope=scope,
        lora_elements=LORA_ELEMENTS,
        condition_adapter_elements=sum(p.numel() for p in model.condition_adapter.parameters()),
        lora_tensors=624,
        inference=inference,
    )

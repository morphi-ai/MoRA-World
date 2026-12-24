"""Shared camera LoRA and action adapter parameters for causal training."""

from mora_world.models.lora import SolarLoRALinear

SHARED = "shared_camera"


def parameters(model):
    return {
        name: p
        for name, p in model.named_parameters()
        if name.startswith("condition_adapter.") or name.endswith((".lora_A", ".lora_B"))
    }


def configure_shared(model, *, train=True, require_targets=312):
    """Reuse the existing camera LoRA and action adapter; add no parameters."""
    targets = sum(isinstance(m, SolarLoRALinear) for m in model.backbone.modules())
    if require_targets is not None and targets != require_targets:
        raise ValueError(f"Expected {require_targets} native LoRA targets, got {targets}")
    names_before = tuple(model.state_dict())
    model.requires_grad_(False)
    model.memory_adaptation = SHARED
    params = parameters(model)
    if not params or not any(n.startswith("condition_adapter.") for n in params):
        raise ValueError("Shared training requires camera LoRA and condition adapter parameters")
    for p in params.values():
        p.requires_grad_(train)
    assert tuple(model.state_dict()) == names_before
    assert {id(p) for p in model.parameters() if p.requires_grad} == (
        {id(p) for p in params.values()} if train else set()
    )
    return dict(
        adaptation=SHARED,
        targets=targets,
        tensors=len(params),
        elements=sum(p.numel() for p in params.values()),
        added_parameters=0,
        trainable_groups=["camera_lora", "condition_adapter"],
        camera_elements=sum(p.numel() for n, p in params.items() if n.endswith((".lora_A", ".lora_B"))),
        adapter_elements=sum(p.numel() for n, p in params.items() if n.startswith("condition_adapter.")),
    )

"""Check which parameters change during an optimizer step."""

import torch

from mora_world.checkpoints.save import frozen_digest, trainable_digests


def validation_bool(value):
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("1", "true", "yes"):
        return True
    if str(value).lower() in ("0", "false", "no"):
        return False
    raise ValueError("Training validation flags must be true/false or 1/0")


def resolve_validation_options(config, *, parameter_updates=None):
    training = config.get("training", {})
    return {
        key: validation_bool(training.get(key, False) if override is None else override)
        for key, override in [
            ("validate_parameter_updates", parameter_updates),
        ]
    }


def capture_parameter_state(model, *, enabled):
    if not enabled:
        return None
    return dict(frozen=frozen_digest(model), trainable=trainable_digests(model))


def check_parameter_updates(model, before, *, device):
    if before is None:
        return dict(
            status="skipped",
            reason="disabled by configuration",
            frozen_before=None,
            frozen_after=None,
            changed_local_parameters=None,
        )
    frozen_after = frozen_digest(model)
    adapter_after = trainable_digests(model)
    changed = [name for name, digest in before["trainable"].items() if digest != adapter_after[name]]
    changed_action = any(".action_default." in name for name in changed)
    changed_lora = any(name.endswith((".lora_A", ".lora_B")) for name in changed)
    # Reference maps use the shared projections, with no separate adapter.
    checks = [before["frozen"] != frozen_after, changed_action, changed_lora]
    flags = torch.tensor(checks, device=device, dtype=torch.int32)
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
    if bool(flags[0]):
        raise AssertionError("Frozen parameters/buffers changed")
    if not bool(flags[1:].all()):
        raise AssertionError("Every selected training group must update")
    return dict(
        status="passed",
        frozen_before=before["frozen"],
        frozen_after=frozen_after,
        changed_local_parameters=changed,
    )

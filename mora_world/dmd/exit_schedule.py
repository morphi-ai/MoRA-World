"""One shared denoising exit per optimizer update. No mutable sampler state."""

import random

import torch
import torch.distributed as dist

from mora_world.dmd.sampling import ROLES, role_seed

POLICY = "global_balanced_v1"


def balanced_exit(seed, role, completed):
    """Zero-based exit for the next update after 'completed' role updates."""
    if role not in ROLES or completed < 0:
        raise ValueError((role, completed))
    group, slot = divmod(completed, 4)
    order = list(range(4))
    random.Random(role_seed(seed, role, f"exit/{group}")).shuffle(order)
    return order[slot]


def for_update(config, state, role, device):
    if config.get("exit_policy") != POLICY:
        return config
    completed = state[role + "_updates"]
    choice = balanced_exit(config["seed"], role, completed)
    if dist.is_initialized():
        # Always use the global process group, never a local SP group.
        value = torch.tensor(choice, device=device, dtype=torch.long)
        dist.broadcast(value, src=0)
        choice = int(value.item())
    return dict(config, _update_exit=choice)

"""Release unused initialization/previous-shape blocks before the next forward."""

import torch


def configure_cuda_memory(config):
    """Keep an explicit allocator budget for NCCL/context and shape variation."""
    fraction = float(config["training"].get("cuda_memory_fraction", 1.0))
    if not 0 < fraction <= 1:
        raise ValueError("training.cuda_memory_fraction must be in (0, 1]")
    torch.cuda.set_per_process_memory_fraction(fraction)
    return fraction


def prepare_cuda_step(config):
    threshold = float(config["training"]["cuda_cache_trim_gib"]) * 2**30
    unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if unused > threshold:
        torch.cuda.empty_cache()
    return unused / 2**30

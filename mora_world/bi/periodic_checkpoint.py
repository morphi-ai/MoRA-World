"""Periodic model checkpoints without dependencies on validation samples."""

import json
import time
from pathlib import Path

import torch

from mora_world.checkpoints.save import save


def resolve_save_ckpt_steps(config, override=None):
    value = config["training"].get("save_ckpt_steps", 200) if override is None else override
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("save_ckpt_steps must be an integer >= 0 (0 disables periodic saves)")
    return value


def periodic_checkpoint_due(step, total_steps, interval):
    # Final saving has its own path, including at an exact interval boundary.
    return interval > 0 and 0 < step < total_steps and step % interval == 0


def save_training_checkpoint(engine, output, config, step, report, generator, *, device, kind):
    """Every distributed rank must enter this function at the same optimizer step."""
    output = Path(output)
    rank = torch.distributed.get_rank()
    started = time.monotonic()
    target = output
    # Do not run a forward pass or load evaluation metadata here. The same
    # path serves periodic and final saves, with local ZeRO state.
    save(engine, target, config, step, report, generator)
    if rank == 0:
        event = dict(
            optimizer_step=step,
            kind=kind,
            elapsed_seconds=time.monotonic() - started,
            deepspeed_saved=config["training"].get("save_deepspeed_checkpoint", False),
        )
        with (output / "checkpoint_events.jsonl").open("a") as handle:
            handle.write(json.dumps(event) + "\n")
    # Rank zero publishes the latest pointer after save()'s last internal barrier.
    # Do not let another rank resume work/read the checkpoint before publication.
    torch.distributed.barrier()

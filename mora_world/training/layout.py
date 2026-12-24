"""Resolve data and launch metadata without pinning a particular training run."""

import json
import os
from pathlib import Path


def prepare_metadata(stage):
    """Read the available sources from the configured clip list's metadata."""
    if "sources" not in stage:
        ready = Path(stage["metadata"]).with_suffix(".window_conditions_ready.json")
        stage["sources"] = sorted(json.loads(ready.read_text())["source_counts"])


def distributed_layout(parallel):
    """Describe the running process group for checkpoint metadata."""
    local = int(os.environ.get("LOCAL_WORLD_SIZE", parallel.world))
    return dict(
        data_parallel_size=parallel.data_world,
        gpus_per_node=local,
        nodes=parallel.world // local,
        sequence_parallel_size=parallel.size,
        world_size=parallel.world,
    )


def record_layout(config, plan, parallel):
    """Use the same plan for restart decisions, exported metadata and training."""
    config["distributed"] = distributed_layout(parallel)
    config["sampling"].update(
        windows_by_route=plan.windows_by_route,
        total_steps=plan.total_steps,
        logical_batch_size=parallel.data_world,
    )
    if "magpie" in plan.windows_by_route:
        config["stage2"]["magpie"]["windows"] = plan.windows_by_route["magpie"]

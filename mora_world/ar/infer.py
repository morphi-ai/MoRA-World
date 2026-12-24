"""Run an AR rollout with reference or Conv3D controls."""

import argparse
import json
import os
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist

from mora_world.ar.checkpoint import SHARED_SCHEMA, load_bundle, load_parent
from mora_world.ar.lora import parameters
from mora_world.ar.rollout import rollout_window
from mora_world.checkpoints.bundle import atomic_json
from mora_world.data.multiview_data import MultiviewInputAssembler
from mora_world.data.windows import make_assembler, packed_pipe
from mora_world.inference import add_model_options, load_conv3d, select_model
from mora_world.memory.catalog import make_catalog
from mora_world.training.distributed_config import deepspeed_config
from mora_world.training.memory_policy import configure_cuda_memory
from mora_world.training.sequence_parallel import init_training_parallelism


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_options(p)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--route",
        choices=["fold", "agi_head", "agi_multi", "robotwin_head", "robotwin_multi", "mobile_head"],
        default=None,
    )
    p.add_argument("--index", type=int)
    p.add_argument("--nfe", type=int, default=29)
    p.add_argument("--observed-blocks", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    path, profile = select_model(args, "ar")
    args.route = args.route or ("fold" if profile else "agi_multi")
    if profile and args.route != "fold":
        p.error("Conv3D uses single-view RGB action maps (--route fold)")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    deepspeed.init_distributed("nccl")
    sp = init_training_parallelism(dist.get_world_size())
    if sp.size not in (1, 2, 4):
        raise ValueError("Run one SP1/2/4 group for inference")
    if profile:
        model, cfg, weights = load_conv3d(path, profile, "ar")
    else:
        from mora_world.config import normalize_config

        path = path / "manifest.json" if path.is_dir() else path
        manifest = json.loads(path.read_text())
        if manifest.get("schema") != SHARED_SCHEMA:
            raise ValueError("Use a Ref2VA Memory bundle")
        cfg = normalize_config(manifest["config"])
        model, weights = load_parent(cfg, manifest["parent"]["manifest"])
        load_bundle(model, path, weights)
    configure_cuda_memory(cfg)
    model.set_training_parallelism(sp)
    ds = deepspeed_config(cfg, sp.world, 100)
    if profile:
        engine, _, _, _ = deepspeed.initialize(model=model, config=ds)
    else:
        params = list(parameters(model).values())
        optimizer = torch.optim.AdamW(params, lr=cfg["training"]["learning_rate"])
        engine, _, _, _ = deepspeed.initialize(
            model=model, optimizer=optimizer, config=ds, model_parameters=params
        )
    engine.eval()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    if args.route == "fold":
        reader = make_assembler(cfg, sources="all")
        index = len(reader) // 2 if args.index is None else args.index
    else:
        reader = MultiviewInputAssembler(cfg)
        indices = reader.routed_window_indices()[args.route]
        index = indices[len(indices) // 2] if args.index is None else args.index
        if index not in indices:
            raise ValueError("Index is not in the requested route")
    window = reader.read_window(index)
    inputs, provenance = reader.build_inputs_from_window(window, packed_pipe(device), device)
    catalog = None if profile else make_catalog(reader, window, inputs)
    options = cfg["memory"]
    generated, bank, trace = rollout_window(
        engine, inputs, catalog, options, observed_blocks=args.observed_blocks, nfe=args.nfe, seed=args.seed
    )
    if sp.rank == 0:
        torch.save(
            {"latents": generated.cpu(), "bank": bank.state_dict() if bank is not None else None},
            output / "rollout.pt",
        )
        atomic_json(output / "retrieval.json", trace)
        atomic_json(
            output / "result.json",
            dict(
                status="complete",
                memory="off" if profile else "on",
                nfe=args.nfe,
                adaptation="conv3d" if profile else cfg["memory"]["adaptation"],
                observed_blocks=args.observed_blocks,
                generated_blocks=len(trace),
                output_rgb_frames=generated.shape[2] // 5 * 17,
                checkpoint=str(path.resolve()),
                **{"weights" if profile else "parent": weights},
                provenance=provenance,
                control_frames=cfg["model"]["num_frames"],
                scope=(
                    "Single-view Conv3D rollout with five history chunks"
                    if profile
                    else "153-frame latent rollout from a 158-frame control window; final 5 RGB frames not generated"
                ),
            ),
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

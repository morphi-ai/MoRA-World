"""Sample the exported four-step shared student on one prepared control window."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from mora_world.checkpoints.bundle import load_checkpoint
from mora_world.data.multiview_data import MultiviewInputAssembler
from mora_world.data.windows import make_assembler, packed_pipe
from mora_world.dmd.m5_sgf import rollout
from mora_world.dmd.strategy_model import SharedStudent
from mora_world.inference import add_model_options, load_conv3d, select_model
from mora_world.memory.catalog import make_catalog
from mora_world.training.sequence_parallel import TrainingParallelism


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--route", choices=("fold", "multiview"), default="fold")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offload-kv", action="store_true", help="Keep persistent W6 history in CPU memory between layers"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device("cuda", 0)
    path, profile = select_model(args, "dmd")
    if profile:
        if args.route != "fold":
            parser.error("Conv3D uses single-view RGB action maps (--route fold)")
        student, cfg, _ = load_conv3d(path, profile, "dmd")
    else:
        student, cfg, _ = load_checkpoint(path, device="cpu", distillation=True)
    if not isinstance(student, SharedStudent):
        raise ValueError("Supply a shared DMD student bundle")
    recipe = dict(cfg["distill"], _inference=True)
    recipe["_offload_kv"] = args.offload_kv
    if not profile and recipe["replay_impl"] != "packed_m5_sgf_kv_first_v2":
        raise ValueError("Expected KV-first SGF")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = recipe[
        "bf16_reduced_precision_reduction"
    ]
    model = student.denoiser
    model.set_training_parallelism(TrainingParallelism(1, 0, 1, None))
    model.cache_time_projection = recipe["cache_time_projection"]
    model.group_action_rows = recipe["group_action_rows"]
    student.to(device).eval()
    if args.route == "fold":
        reader = make_assembler(cfg, sources="all")
    else:
        reader = MultiviewInputAssembler(cfg)
        reader.prepare(None, 0, 1)
    window = reader.read_window(args.index)
    inputs, _ = reader.build_inputs_from_window(window, packed_pipe(device), device)
    if recipe["memory"]["enabled"]:
        catalog = make_catalog(reader, window, inputs, past_only=True)
        catalog.entries = []
        inputs["observed_catalog"] = catalog
    inputs.pop("input_latents")
    rng = torch.Generator(device=device).manual_seed(args.seed)
    frames = inputs["mobact_conditions"]["latent_shape"][0]

    def progress(chunk, calls):
        print(f"Chunk {chunk}/{(frames + 4) // 5}, forward calls {calls}", flush=True)

    sample = rollout(student, inputs, rng, config=recipe, exit_index=3, progress=progress)
    if sample.clean.shape[2] != frames or not torch.isfinite(sample.clean).all():
        raise RuntimeError("Invalid DMD rollout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({"latents": sample.clean.cpu().contiguous()}, str(args.output))


if __name__ == "__main__":
    main()

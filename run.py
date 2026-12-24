"""Train or run inference with MoRA-World BI, AR and DMD models."""

import argparse
import os
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ("bi", "ar", "dmd")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("action", choices=("train", "infer", "check"))
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "check" and args.stage != "dmd":
        parser.error("check is available for DMD only")
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    options = args.options
    if args.stage == "dmd" and args.action != "infer":
        options.insert(0, args.action)
    elif args.action == "train":
        if not any(a.split("=")[0] == "--config" for a in options):
            options.extend(["--config", str(ROOT / "configs" / f"{args.stage}.json")])
        if args.stage == "bi" and not any(a.split("=")[0] == "--output" for a in options):
            options.extend(["--output", "../outputs/bi"])
    action = "train" if args.action == "check" else args.action
    command = import_module(f"mora_world.{args.stage}.{action}")
    command.main(argv=options)


if __name__ == "__main__":
    main()

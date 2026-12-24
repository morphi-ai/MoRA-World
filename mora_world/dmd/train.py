"""Train a shared four-step DMD student or check the teacher and student inputs."""

import argparse
import json
import os
from pathlib import Path

from mora_world.checkpoints.bundle import file_digest
from mora_world.dmd.config import contract, normalize_recipe, student_due
from mora_world.dmd.init_weights import ROOT, manifests


def recipe():
    c = normalize_recipe(json.loads((ROOT / "dmd.json").read_text()))
    for name, key in [("NEW_AR_CKPT", "student"), ("NEW_BI_CKPT", "teacher")]:
        if name in os.environ:
            path = Path(os.environ[name]).resolve()
            c[key] = str(path / "manifest.json" if path.is_dir() else path)
    sp = int(os.getenv("DMD_SP", c["sequence_parallel_size"]))
    if sp not in (1, 2):
        raise ValueError("DMD_SP must be 1 or 2")
    c["sequence_parallel_size"] = sp
    c["offload_inner_mlp"] = os.getenv("DMD_OFFLOAD_INNER", "0") == "1"
    override = os.getenv("DMD_CACHE_CONDITIONS")
    if override is not None:
        if override not in ("0", "1"):
            raise ValueError("DMD_CACHE_CONDITIONS must be 0 or 1")
        c["cache_chunk_conditions"] = override == "1"
    path, ar, bi_path, bi = manifests(c)
    if "DMD_NNODES" in os.environ:
        c["world_size"] = int(os.environ["DMD_NNODES"]) * 8
    elif "world_size" not in c:
        # A standalone check uses the AR launch size unless a new size was requested.
        previous = ar["config"].get("distributed", {}).get("world_size", 8)
        c["world_size"] = int(os.getenv("WORLD_SIZE", previous))
    if c["world_size"] < 1 or c["world_size"] % sp:
        raise ValueError("World size must be a positive multiple of the sequence parallel size")
    c["gradient_accumulation_steps"] = sp
    c["alignment"]["effective_batch"] = c["world_size"] // sp * c["gradient_accumulation_steps"]
    if os.getenv("RUN_DIR"):
        c["output"] = str(Path(os.environ["RUN_DIR"]).resolve() / "train")
    if ar["weight_source"] != "live":
        raise ValueError("Student initialization requires AR LIVE weights")
    if any(
        ar["config"]["memory"][k] != v
        for k, v in c["memory"].items()
        if k not in ("enabled", "generated_writeback_training")
    ):
        raise ValueError("M5 and AR retrieval specifications differ")
    c["manifest_hashes"] = [file_digest(path), file_digest(bi_path)]
    cfg = bi["config"]
    inherited = dict(
        train_metadata=cfg["stage2"]["metadata"],
        train_sources=sorted(cfg["stage2"]["sources"]),
        keyframe_augmentation=cfg["backbone"]["anchor_profile"],
    )
    for key, value in inherited.items():
        c.setdefault(key, value)
    expected = dict(
        stage="cfpp_dmd",
        strategy="sgf",
        training_frames=158,
        training_latents=47,
        history_latents=25,
        video_sink_latents=0,
        replay_impl="packed_m5_sgf_kv_first_v2",
        complete_rollout_steps=False,
        num_denoising_evaluations=4,
        freeze_condition_adapter=False,
        validation=None,
        **inherited,
    )
    for key, value in expected.items():
        if c[key] != value:
            raise ValueError(f"Unsupported {key} = {c[key]}")
    from mora_world.dmd.inputs import extra_config

    extra = extra_config()
    mag, rev = extra["magpie"], extra["revisit"]
    for path, digest in [
        (mag["manifest"], mag["manifest_sha256"]),
        (rev["metadata"], rev["metadata_sha256"]),
    ]:
        if file_digest(path) != digest:
            raise ValueError(f"DMD manifest changed: {path}")
    # Match the BI data and the additional inputs used by the AR student.
    totals = dict(ar["config"]["sampling"]["windows_by_route"])
    totals.update(cfg["sampling"]["windows_by_route"])
    c["windows_by_route"] = totals
    multi = cfg["stage2"]["multiview"]
    for file in (
        mag["silence"],
        multi["candidates"],
        multi["prompt_index"],
        c["train_metadata"],
        Path(multi["preparation_root"]) / "conditions_ready.json",
    ):
        if not Path(file).is_file():
            raise FileNotFoundError(file)
    local = int(os.getenv("LOCAL_WORLD_SIZE", 8))
    return c, dict(
        nodes=(c["world_size"] + local - 1) // local,
        output=c["output"],
        save_every=c["save_every"],
        offload_inner_mlp=c["offload_inner_mlp"],
        windows_by_route=totals,
        windows=sum(totals.values()),
        memory=c["memory"]["enabled"],
        kv_write="clean_without_m5",
        student=ar["step"],
        weights=ar["weight_source"],
        teacher=bi["step"],
        critic=bi["step"],
        strategy=c["strategy"],
        world=c["world_size"],
        sp=sp,
        cache_conditions=c["cache_chunk_conditions"],
        accumulation=c["gradient_accumulation_steps"],
        effective_batch=c["alignment"]["effective_batch"],
        outer=c["max_steps"],
        exit_policy=c["exit_policy"],
        max_nfe=c["num_denoising_evaluations"],
        student_updates=sum(student_due(i, c) for i in range(c["max_steps"])),
        chunks=c["alignment"]["chunk_sizes"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "check"))
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    c, report = recipe()
    from mora_world.dmd import trainer

    contract(c)
    if args.action == "check":
        print(json.dumps(report, indent=2))
        return
    if int(os.environ["WORLD_SIZE"]) != c["world_size"]:
        raise ValueError("Match the torchrun world size to configs/dmd.json")
    trainer.main(c, args.resume)


if __name__ == "__main__":
    main()

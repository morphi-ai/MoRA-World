"""Pin student to its frozen BI lineage and replace every trained AR tensor."""

import copy
import json
from pathlib import Path

import torch

from mora_world.ar.checkpoint import SHARED_SCHEMA
from mora_world.checkpoints import bundle

ROOT = Path(__file__).resolve().parents[2] / "configs"


def manifests(c):
    path = Path(c["student"]).resolve()
    ar = json.loads(path.read_text())
    bi_path, bi = bundle.resolve_checkpoint(c["teacher"])
    if ar["schema"] != SHARED_SCHEMA or bi["schema"] != bundle.SCHEMA:
        raise ValueError("Expected shared-camera AR and v2 BI checkpoints")
    if ar["parent"]["sha256"] != bundle.file_digest(bi_path):
        raise ValueError("The selected teacher is not the student's BI parent")
    from mora_world.config import normalize_config

    ar["config"] = normalize_config(ar["config"])
    bi["config"] = normalize_config(bi["config"])
    for field in ("data", "model", "backbone", "conditions"):
        if ar["config"][field] != bi["config"][field]:
            raise ValueError(f"Incompatible {field} between student, teacher and data")
    if bi["config"].get("ar") or ar["config"]["ar"]["chunk_sizes"] != [5] * 9 + [2]:
        raise ValueError("Expected bidirectional BI and causal 47-latent AR")
    if ar["weight_source"] not in ("ema", "live") or ar["config"]["ar"]["window_chunks"] != 6:
        raise ValueError("Expected W6 live/EMA initialization")
    file = bundle.child_path(path.parent, ar["file"])
    if not file.is_file() or not Path(bi["config"]["backbone"]["base_transformer"]).is_dir():
        raise FileNotFoundError("Missing AR weights or H3 base")
    for comp in bundle.checkpoint_components(bi).values():
        if not bundle.child_path(bi_path.parent, comp["file"]).is_file():
            raise FileNotFoundError(comp["file"])
    return path, ar, bi_path, bi


def load_student(c):
    path, ar, bi_path, bi = manifests(c)
    model, _, parent = bundle.load_checkpoint(bi_path, device="cpu", distillation=True)
    weights = bundle.read_component(path.parent, ar)
    params = {
        n: p
        for n, p in model.named_parameters()
        if n.startswith("condition_adapter.") or n.endswith((".lora_A", ".lora_B"))
    }
    if params.keys() != weights.keys() or len(params) != 778:
        raise ValueError(f"Unexpected AR parameters: {params.keys() ^ weights.keys()}")
    with torch.no_grad():
        for name, param in params.items():
            src = weights[name]
            if src.shape != param.shape or src.dtype != param.dtype:
                raise ValueError(f"Unexpected {name}: {src.shape} {src.dtype} vs {param.shape} {param.dtype}")
            param.copy_(src)
            if bundle.tensor_digest(param) != ar["tensors"][name]["sha256"]:
                raise ValueError(f"AR tensor did not load: {name}")
    cfg = copy.deepcopy(bi["config"])
    cfg["ar"] = dict(
        copy.deepcopy(ar["config"]["ar"]), enabled=True, clean_history="recent5", objective="sgf_dmd_158f_m5"
    )
    cfg["memory"] = copy.deepcopy(c["memory"])
    cfg["training"].update(
        resume_checkpoint=None,
        source_checkpoint=str(path),
        source_checkpoint_step=ar["step"],
        sequence_parallel_size=c["sequence_parallel_size"],
    )
    model.ar_required = True
    receipt = dict(
        manifest=str(path),
        step=ar["step"],
        weight_source=ar["weight_source"],
        parent=parent,
        verified_tensors=len(params),
        schema=ar["schema"],
    )
    model.initialization_report["loaded_checkpoint"] = receipt
    return model, cfg, receipt


if __name__ == "__main__":
    from mora_world.models.lora import configure_training

    student, cfg, report = load_student(json.loads((ROOT / "train.json").read_text()))
    assert not any(p.requires_grad for p in student.parameters())
    report["trainable"] = configure_training(student, cfg)
    print(json.dumps(report, indent=2))

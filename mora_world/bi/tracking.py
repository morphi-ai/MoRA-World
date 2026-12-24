"""Global loss reduction and one W&B writer for the whole distributed job."""

import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from mora_world.checkpoints.bundle import atomic_json
from mora_world.config import normalize_config
from mora_world.data.action_normalization import action_normalization_values


def global_mean_loss(loss):
    """Each rank has one equally sized window; never modify the backward tensor."""
    value = loss.detach().to(dtype=torch.float64).clone()
    if value.numel() != 1:
        raise ValueError("Expected a scalar per-rank mean loss")
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite global mean loss")
    return result


def wandb_options(config, output, environ=None):
    env = os.environ if environ is None else environ
    options = config.get("wandb", {})
    mode = env.get("WANDB_MODE", options.get("mode", "disabled"))
    if not options.get("enabled", True):
        mode = "disabled"
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("WANDB_MODE must be online, offline, or disabled")
    output = Path(output)
    return dict(
        entity=env.get("WANDB_ENTITY", options.get("entity")),
        project=env.get("WANDB_PROJECT", options.get("project", "mora-world")),
        name=env.get("WANDB_RUN_NAME")
        or env.get("TRAIN_RUN_NAME")
        or options.get("name")
        or f"mora_bi_{output.parent.name}_{output.name}",
        mode=mode,
        requested_id=env.get("WANDB_RUN_ID"),
    )


def public_run_config(config, world_size, origin):
    """Upload training settings, without raw paths, data records, or credentials."""
    config = normalize_config(config)
    training, model = config["training"], config["model"]
    result = {
        key: training[key]
        for key in (
            "learning_rate",
            "weight_decay",
            "max_steps",
            "max_epochs",
            "max_steps_limit",
            "epoch_plan",
            "seed",
            "train_scope",
            "gradient_accumulation_steps",
            "save_ckpt_steps",
            "save_deepspeed_checkpoint",
            "initialization_mode",
            "source_checkpoint_step",
            "sources",
            "source_counts",
        )
        if key in training
    }
    result.update({key: model[key] for key in ("model_id", "height", "width", "num_frames") if key in model})
    result.update(action_normalization_values(config))
    sp_size = training.get("sequence_parallel_size", 1)
    result.update(
        world_size=world_size,
        global_batch_size=world_size // sp_size,
        sequence_parallel_size=sp_size,
        data_parallel_size=world_size // sp_size,
        condition_modes=config.get("conditions", {}),
        logging_origin=origin,
        loss_reduction="mean_of_all_ranks_equal_size_windows",
    )
    return result


class TrainingTracker:
    def __init__(self, config, output, *, origin="live_training"):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.output = Path(output)
        self.options = wandb_options(config, output)
        self.run = None
        self.info = self._on_rank_zero(lambda: self._initialize(config, origin))

    def _on_rank_zero(self, operation):
        # All ranks receive init/log failures together instead of hanging in the next reduction.
        payload = [None]
        if self.rank == 0:
            try:
                payload[0] = dict(ok=True, value=operation())
            except Exception as error:
                payload[0] = dict(ok=False, error_type=type(error).__name__)
        if dist.is_initialized():
            dist.broadcast_object_list(payload, src=0)
        if not payload[0]["ok"]:
            raise RuntimeError(
                "W&B rank-0 operation failed: "
                + payload[0]["error_type"]
                + "; check rank-0 W&B logs and login/network settings"
            )
        return payload[0]["value"]

    def _initialize(self, config, origin):
        options = self.options
        if options["mode"] == "disabled":
            print("[WANDB] disabled; global mean loss is still computed locally", flush=True)
            return dict(mode="disabled", last_logged_step=0)
        import wandb

        self.output.mkdir(parents=True, exist_ok=True)
        record = self.output / "wandb_run.json"
        previous = json.loads(record.read_text()) if record.exists() else {}
        same_destination = all(previous.get(k) == options[k] for k in ("entity", "project", "mode"))
        run_id = (
            options["requested_id"]
            or (previous.get("id") if same_destination else None)
            or wandb.util.generate_id()
        )
        resuming = same_destination and previous.get("id") == run_id
        self.run = wandb.init(
            entity=options["entity"],
            project=options["project"],
            name=options["name"],
            id=run_id,
            mode=options["mode"],
            dir=str(self.output),
            resume="allow" if options["mode"] == "online" else None,
            config=public_run_config(config, self.world, origin),
            settings=wandb.Settings(
                init_timeout=90,
                console="auto",
                disable_git=True,
                disable_code=True,
                x_disable_stats=True,
                x_disable_meta=True,
            ),
        )
        self.run.define_metric("train/global_step")
        self.run.define_metric("train/*", step_metric="train/global_step")
        info = dict(
            id=self.run.id,
            url=self.run.url,
            entity=options["entity"],
            project=options["project"],
            name=options["name"],
            mode=options["mode"],
            logging_origin=origin,
            last_logged_step=previous.get("last_logged_step", 0) if resuming else 0,
        )
        atomic_json(record, info)
        print("[WANDB] " + json.dumps(info), flush=True)
        return info

    def log(
        self,
        *,
        step,
        loss_local,
        loss_global_mean,
        grad_norm,
        learning_rate,
        epoch=None,
    ):
        values = {
            "train/global_step": int(step),
            "train/loss_local_rank0": float(loss_local),
            "train/loss_global_mean": float(loss_global_mean),
            "train/grad_norm": float(grad_norm),
            "train/learning_rate": float(learning_rate),
        }
        if epoch is not None:
            values["train/epoch"] = float(epoch)
        if not all(math.isfinite(value) for value in values.values()):
            raise FloatingPointError("Nonfinite training metric")
        if self.options["mode"] == "disabled":
            return

        def upload():
            if step <= self.info["last_logged_step"]:
                return
            self.run.log(values, step=int(step))
            self.info["last_logged_step"] = int(step)
            atomic_json(self.output / "wandb_run.json", self.info)

        self._on_rank_zero(upload)

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type is None:
            self._on_rank_zero(lambda: self.run.finish(exit_code=0) if self.run is not None else None)
        elif self.rank == 0 and self.run is not None:
            # An exception may be rank-local; do not add a collective on that path.
            try:
                self.run.finish(exit_code=1)
            except Exception:
                pass
        return False

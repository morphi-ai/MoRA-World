"""FP32 sharded EMA with explicit start policy and reversible live/EMA swap."""

from contextlib import contextmanager

import torch


def partition(engine):
    owner = getattr(engine.optimizer, "parameter_offload", engine.optimizer)
    if hasattr(owner, "partition_all_parameters"):
        owner.partition_all_parameters()


class ShardedEMA:
    def __init__(self, student, config, target=None):
        self.student = student
        self.target = target
        self.config = config
        self.values = {}
        self.updates = 0
        if config["stage"] == "cfpp_cm" or (
            config["stage"] == "cfpp_dmd"
            and config["ema_start_outer_step"] == 0
            and config["ema_start_student_update"] == 0
        ):
            self.initialize()

    @property
    def ready(self):
        return bool(self.values)

    def initialize(self):
        partition(self.student)
        self.values = {
            n: p.ds_tensor.detach().float().cpu().clone()
            for n, p in self.student.module.named_parameters()
            if p.requires_grad
        }
        if self.target is not None:
            self.copy_to_target()

    @torch.no_grad()
    def copy_to_target(self):
        partition(self.target)
        targets = dict(self.target.module.named_parameters())
        for name, value in self.values.items():
            if targets[name].ds_tensor.shape != value.shape:
                raise ValueError("EMA shard shape mismatch")
            targets[name].ds_tensor.copy_(value.to(targets[name].ds_tensor))

    @torch.no_grad()
    def update(self, *, student_updates, outer_step):
        if (
            student_updates < self.config["ema_start_student_update"]
            or outer_step < self.config["ema_start_outer_step"]
        ):
            return
        if not self.ready:
            # CF++ creates EMA at the end of an outer iteration, not here
            # after the first eligible generator update. Initialization is
            # not counted as a moving-average update.
            if self.config["stage"] == "cfpp_dmd":
                return
            self.initialize()
            self.updates = 1
            return
        partition(self.student)
        params = dict(self.student.module.named_parameters())
        decay = self.config["ema_decay"]
        for n, v in self.values.items():
            v.mul_(decay).add_(params[n].ds_tensor.detach().float().cpu(), alpha=1.0 - decay)
        self.updates += 1
        if self.target is not None:
            self.copy_to_target()

    @torch.no_grad()
    def on_outer_step_end(self, *, student_updates, outer_step):
        # Official CF++ / LongLive: create after critic.step and incrementing
        # the outer counter, even when this iteration did not update student.
        if (
            self.config["stage"] == "cfpp_dmd"
            and not self.ready
            and student_updates >= self.config["ema_start_student_update"]
            and outer_step >= self.config["ema_start_outer_step"]
        ):
            self.initialize()

    @contextmanager
    def applied(self):
        if not self.ready:
            raise ValueError("EMA has not reached its configured start")
        partition(self.student)
        params = dict(self.student.module.named_parameters())
        saved = {n: params[n].ds_tensor.detach().cpu().clone() for n in self.values}
        try:
            with torch.no_grad():
                for n, v in self.values.items():
                    params[n].ds_tensor.copy_(v.to(params[n].ds_tensor))
            yield
        finally:
            partition(self.student)
            with torch.no_grad():
                for n, v in saved.items():
                    params[n].ds_tensor.copy_(v.to(params[n].ds_tensor))

    def state_dict(self):
        return {"values": self.values, "updates": self.updates}

    def load_state_dict(self, state):
        self.values = state["values"]
        self.updates = state["updates"]
        if self.ready and self.target is not None:
            self.copy_to_target()

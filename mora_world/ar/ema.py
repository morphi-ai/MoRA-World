"""FP32 EMA of ZeRO-3 local live-weight shards; never swaps training weights.

Matches SolarWM H3 Stage1: decay=.999, initialized at step 0, update every
successful optimizer step. CPU storage accommodates this trainer's CPU
parameter offload. Only checkpoint export gathers shards.
"""

import os
from pathlib import Path

import torch
import torch.distributed as dist

SCHEMA = "mobact_zero3_ema_v1"


def validate_options(options):
    expected = dict(
        enabled=True,
        decay=0.999,
        start_step=0,
        update_every_steps=1,
        dtype="float32",
        device="cpu",
        sharded=True,
        trainable_only=True,
    )
    if options != expected:
        raise ValueError(f"Unsupported EMA contract: expected {expected}")
    return dict(expected)


class Zero3EMA:
    def __init__(self, module, options):
        self.options = validate_options(options)
        self.decay = self.options["decay"]
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        if not self.named:
            raise ValueError("EMA has no trainable parameters")
        self.names = {id(p): n for n, p in self.named}
        self.layout = {}
        self.shadow = {}
        for name, p in self.named:
            if not hasattr(p, "ds_tensor") or not hasattr(p, "ds_shape"):
                raise ValueError("EMA requires ZeRO-3 partitioned parameters")
            shard = p.ds_tensor
            if shard.numel() != (p.ds_numel + self.world - 1) // self.world:
                raise ValueError("Unexpected ZeRO-3 partition layout: " + name)
            self.layout[name] = dict(
                shape=list(p.ds_shape), numel=p.ds_numel, local_numel=shard.numel(), dtype=str(p.dtype)
            )
            self.shadow[name] = shard.detach().to(device="cpu", dtype=torch.float32).clone()
            valid = self._valid(name)
            if valid < shard.numel():
                self.shadow[name].view(-1)[valid:].zero_()
        self.num_updates = 0

    @torch.no_grad()
    def update(self, step):
        if step != self.num_updates + 1:
            raise ValueError("EMA must update exactly once per optimizer step")
        for name, p in self.named:
            live = p.ds_tensor.detach().to(device="cpu", dtype=torch.float32)
            if live.shape != self.shadow[name].shape:
                raise ValueError("EMA shard layout changed: " + name)
            self.shadow[name].mul_(self.decay).add_(live, alpha=1 - self.decay)
            if self.rank == self.world - 1:
                self.shadow[name].view(-1)[self._valid(name) :].zero_()
        self.num_updates = step

    def summary(self):
        return dict(
            **self.options,
            num_updates=self.num_updates,
            local_elements=sum(t.numel() for t in self.shadow.values()),
            weight_source="ema_of_live_after_optimizer_step",
        )

    def save_state(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ema_rank{self.rank}.pt"
        temporary = path.with_suffix(".pt.incomplete")
        state = dict(
            schema=SCHEMA,
            rank=self.rank,
            world_size=self.world,
            options=self.options,
            num_updates=self.num_updates,
            layout=self.layout,
            shadow=self.shadow,
        )
        torch.save(state, temporary)
        os.replace(temporary, path)

    def _valid(self, name):
        spec = self.layout[name]
        width = spec["local_numel"]
        if width != (spec["numel"] + self.world - 1) // self.world:
            raise ValueError("Invalid ZeRO shard width: " + name)
        return min(width, max(0, spec["numel"] - self.rank * width))

    @torch.no_grad()
    def normalize_resumed_shards(self, zero):
        # Offsets follow the actual ZeRO subgroups, never dict iteration order.
        total = 0
        seen = set()
        for group, master in zip(zero.fp16_groups, zero.fp32_partitioned_groups_flat, strict=True):
            offset = 0
            for p in group:
                name = self.names[id(p)]
                width = self.layout[name]["local_numel"]
                valid = self._valid(name)
                if p.ds_tensor.numel() != width or name in seen:
                    raise ValueError("Unexpected optimizer layout: " + name)
                seen.add(name)
                if valid < width:
                    master.view(-1)[offset + valid : offset + width].zero_()
                    p.ds_tensor.view(-1)[valid:].zero_()
                    total += width - valid
                offset += width
            if offset != master.numel() or not torch.isfinite(master).all():
                raise ValueError(f"Invalid ZeRO master after padding cleanup on rank {self.rank}")
        if seen != set(self.layout):
            raise ValueError("ZeRO optimizer parameters do not match EMA")
        if total:
            print(f"ZERO_PADDING_NORMALIZED rank={self.rank} elements={total}", flush=True)

    def load_state(self, directory, step):
        path = Path(directory) / f"ema_rank{self.rank}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key, expected in dict(
            schema=SCHEMA,
            rank=self.rank,
            world_size=self.world,
            options=self.options,
            num_updates=step,
            layout=self.layout,
        ).items():
            if state.get(key) != expected:
                raise ValueError("EMA resume mismatch: " + key)
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA resume parameter names differ")
        for name, value in state["shadow"].items():
            if value.shape != self.shadow[name].shape or value.dtype != torch.float32:
                raise ValueError("Invalid EMA resume shape or dtype: " + name)
            valid = self._valid(name)
            if not torch.isfinite(value.view(-1)[:valid]).all():
                raise ValueError(f"Invalid EMA resume tensor: {name} (rank={self.rank}, valid={valid})")
            self.shadow[name].copy_(value)
            if valid < value.numel():
                self.shadow[name].view(-1)[valid:].zero_()
        self.num_updates = step

    @torch.no_grad()
    def gather_parameter(self, parameter):
        """Collect an EMA tensor without changing a live parameter or optimizer."""
        name = self.names[id(parameter)]
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )
        local = self.shadow[name].to(device=device).contiguous().view(-1)
        full = torch.empty(local.numel() * self.world, device=device, dtype=torch.float32)
        dist.all_gather_into_tensor(full, local)
        if self.rank == 0:
            result = full[: parameter.ds_numel].reshape(parameter.ds_shape)
            # Match the live export's model dtype; the resumable EMA stays FP32.
            return result.to(device="cpu", dtype=parameter.dtype).contiguous()
        return None

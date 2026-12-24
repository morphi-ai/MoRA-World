"""Ulysses for contiguous, equal-sized shards of the padded H3 sequence."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TrainingParallelism:
    size: int
    rank: int
    world: int
    group: dist.ProcessGroup | None

    @property
    def data_rank(self):
        return self.rank // self.size

    @property
    def data_world(self):
        return self.world // self.size

    def bounds(self, rows):
        local, remainder = divmod(rows, self.size)
        if remainder or not local:
            raise ValueError(f"Padded H3 sequence rows {rows} must divide into {self.size} nonempty shards")
        start = (self.rank % self.size) * local
        return start, start + local


def init_training_parallelism(size):
    rank, world = dist.get_rank(), dist.get_world_size()
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if type(size) is not int or size not in (1, 2, 4):
        raise ValueError("training.sequence_parallel_size must be 1, 2 or 4")
    if local_world <= 0 or world % size or local_world % size or world % local_world:
        raise ValueError("Ulysses groups must fit within a node and divide the world")
    group = None
    if size > 1:
        # All world ranks create the groups in the same order.
        for start in range(0, world, size):
            ranks = list(range(start, start + size))
            peer_group = dist.new_group(ranks)
            if rank in ranks:
                group = peer_group
    return TrainingParallelism(size, rank, world, group)


def _exchange(value, group, to_heads):
    size = dist.get_world_size(group)
    rows, heads, width = value.shape
    if to_heads:
        if heads % size:
            raise ValueError(f"Attention heads {heads} must divide across {size} Ulysses ranks")
        send = value.reshape(rows, size, heads // size, width).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        return recv.reshape(size * rows, heads // size, width)
    if rows % size:
        raise ValueError(f"Attention rows {rows} must divide across {size} Ulysses ranks")
    send = value.reshape(size, rows // size, heads, width).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.transpose(0, 1).reshape(rows // size, size * heads, width)


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group, to_heads):
        ctx.group, ctx.to_heads = group, to_heads
        return _exchange(value, group, to_heads)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, ctx.group, not ctx.to_heads), None, None


def exchange_heads(value, group):
    return _Exchange.apply(value, group, True)


def exchange_rows(value, group):
    return _Exchange.apply(value, group, False)


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        ctx.local_shape = value.shape
        size = dist.get_world_size(group)
        output = value.new_empty((size * value.size(0), *value.shape[1:]))
        dist.all_gather_into_tensor(output, value.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx, grad):
        # The loss is replicated within each SP group. The sum here cancels the
        # SP factor in ZeRO-3's subsequent gradient average over physical ranks.
        local = grad.new_empty(ctx.local_shape)
        dist.reduce_scatter_tensor(local, grad.contiguous(), group=ctx.group)
        return local, None


def gather_rows(value, group):
    return _GatherRows.apply(value, group)

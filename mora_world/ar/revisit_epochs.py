"""One pass through all existing routes and every eligible revisit clip; no upsampling."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

import torch

from mora_world.training.epochs import EpochPlan
from mora_world.training.routed_epochs import ROUTES


@dataclass(frozen=True)
class RevisitMixedEpochPlan(EpochPlan):
    route_indices: dict = field(default_factory=dict)
    revisit_indices: dict = field(default_factory=dict)
    fold_metadata_sha256: str = ""
    routes_sha256: str = ""
    revisit_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.max_epochs != 1 or set(self.route_indices) != set(ROUTES[1:]):
            raise ValueError("Expected the existing complete six-route epoch")
        for groups in (self.route_indices, self.revisit_indices):
            flat = [i for values in groups.values() for i in values]
            if not flat or len(set(flat)) != len(flat) or set(flat) != set(range(len(flat))):
                raise ValueError("Route indices must partition their reader")

    @cached_property
    def all_indices(self):
        branches = {"fold": list(range(self.dataset_size))}
        branches.update(
            {route: [self.dataset_size + i for i in self.route_indices[route]] for route in ROUTES[1:]}
        )
        offset = self.dataset_size + sum(len(v) for v in self.route_indices.values())
        branches.update(
            {
                route: [offset + i for i in self.revisit_indices[route]]
                for route in sorted(self.revisit_indices, key=lambda name: (name == "magpie", name))
            }
        )
        return branches

    @cached_property
    def windows_by_route(self):
        return {k: len(v) for k, v in self.all_indices.items()}

    @cached_property
    def steps_by_route(self):
        return {k: (n + self.world_size - 1) // self.world_size for k, n in self.windows_by_route.items()}

    @cached_property
    def schedule(self):
        points = [
            (Fraction(2 * b + 1, 2 * count), ordinal, route, b)
            for ordinal, (route, count) in enumerate(self.steps_by_route.items())
            for b in range(count)
        ]
        return tuple((route, b) for _, _, route, b in sorted(points))

    @property
    def steps_per_epoch(self):
        return len(self.schedule)

    def order(self, epoch):
        gen = torch.Generator().manual_seed(self.seed + epoch)
        return {
            name: [values[i] for i in torch.randperm(len(values), generator=gen).tolist()]
            for name, values in self.all_indices.items()
        }

    def index(self, order, step, rank):
        if not 0 <= step < self.total_steps or not 0 <= rank < self.world_size:
            raise ValueError("Sampler coordinates out of range")
        route, b = self.schedule[step]
        values = order[route]
        return values[(b * self.world_size + rank) % len(values)]

    def as_dict(self):
        result = super().as_dict()
        padding = {k: self.steps_by_route[k] * self.world_size - n for k, n in self.windows_by_route.items()}
        result.update(
            sampler_schema="shared_ar_memory_revisit_natural_v1",
            windows_by_route=self.windows_by_route,
            steps_by_route=self.steps_by_route,
            padded_windows_by_route=padding,
            padded_windows_per_epoch=sum(padding.values()),
            fold_metadata_sha256=self.fold_metadata_sha256,
            routes_sha256=self.routes_sha256,
            revisit_sha256=self.revisit_sha256,
            sampling="each existing route sample and curated revisit clip once, except route-tail batch padding",
        )
        return result

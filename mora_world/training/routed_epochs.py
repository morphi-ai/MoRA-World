"""Deterministic batching over the named routes of a given training recipe."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

import torch

from mora_world.training.epochs import EpochPlan

ROUTES = ("fold", "mobile_head", "agi_head", "agi_multi", "robotwin_head", "robotwin_multi")


@dataclass(frozen=True)
class RoutedMixedEpochPlan(EpochPlan):
    routes: tuple[str, ...] = ROUTES
    route_indices: dict = field(default_factory=dict)
    fold_metadata_sha256: str = ""
    routes_sha256: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.max_epochs != 1 or set(self.route_indices) != set(self.routes[1:]):
            raise ValueError("Expected one epoch with the declared routes")
        size = sum(len(indices) for indices in self.route_indices.values())
        flat = {index for indices in self.route_indices.values() for index in indices}
        if not all(self.route_indices.values()) or len(flat) != size or flat != set(range(size)):
            raise ValueError("Non-Fold indices must form a distinct, exhaustive partition")

    @cached_property
    def windows_by_route(self):
        return {
            route: self.dataset_size if route == "fold" else len(self.route_indices[route])
            for route in self.routes
        }

    @cached_property
    def steps_by_route(self):
        return {
            route: (size + self.world_size - 1) // self.world_size
            for route, size in self.windows_by_route.items()
        }

    @cached_property
    def schedule(self):
        # Merge evenly spaced batches. Each global step has one branch on all ranks.
        positions = [
            (Fraction(2 * batch + 1, 2 * count), ordinal, route, batch)
            for ordinal, (route, count) in enumerate(self.steps_by_route.items())
            for batch in range(count)
        ]
        return tuple((route, batch) for _, _, route, batch in sorted(positions))

    @property
    def steps_per_epoch(self):
        return len(self.schedule)

    def order(self, epoch):
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = {"fold": torch.randperm(self.dataset_size, generator=generator).tolist()}
        for route in self.routes[1:]:
            indices = self.route_indices[route]
            permutation = torch.randperm(len(indices), generator=generator).tolist()
            order[route] = [self.dataset_size + indices[index] for index in permutation]
        return order

    def index(self, order, step, rank):
        if not 0 <= step < self.total_steps or not 0 <= rank < self.world_size:
            raise ValueError("Step or rank is outside the training plan")
        route, batch = self.schedule[step]
        branch = order[route]
        return branch[(batch * self.world_size + rank) % len(branch)]

    def as_dict(self):
        plan = super().as_dict()
        padding = {
            route: self.steps_by_route[route] * self.world_size - size
            for route, size in self.windows_by_route.items()
        }
        plan.update(
            sampler_schema="fold_native_white_routes_padded_v2",
            padded_windows_per_epoch=sum(padding.values()),
            padded_windows_by_route=padding,
            fold_metadata_sha256=self.fold_metadata_sha256,
            routes_sha256=self.routes_sha256,
            windows_by_route=dict(self.windows_by_route),
            steps_by_route=dict(self.steps_by_route),
        )
        return plan

    def validate_resume(self, completed, previous=None):
        super().validate_resume(completed, previous)
        current = self.as_dict()
        for key in ("fold_metadata_sha256", "routes_sha256", "windows_by_route", "steps_by_route"):
            if (previous or {}).get(key) != current[key]:
                raise ValueError(f"Resume routed data-order mismatch: {key}")

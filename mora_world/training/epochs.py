"""Epoch boundaries and deterministic padded sampling for equal-work DDP ranks."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EpochPlan:
    dataset_size: int
    world_size: int
    max_epochs: int = 1
    max_steps: int | None = None
    seed: int = 42

    def __post_init__(self):
        for name in ("dataset_size", "world_size", "max_epochs"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_steps is not None and (
            not isinstance(self.max_steps, int) or isinstance(self.max_steps, bool) or self.max_steps < 1
        ):
            raise ValueError("max_steps must be null or a positive integer")

    @property
    def steps_per_epoch(self):
        return (self.dataset_size + self.world_size - 1) // self.world_size

    @property
    def total_steps(self):
        epoch_steps = self.max_epochs * self.steps_per_epoch
        return epoch_steps if self.max_steps is None else min(epoch_steps, self.max_steps)

    def order(self, epoch):
        return torch.randperm(
            self.dataset_size, generator=torch.Generator().manual_seed(self.seed + epoch)
        ).tolist()

    def index(self, order, step, rank):
        # Repeat the start of this epoch only for the incomplete final global batch.
        if not 0 <= rank < self.world_size or not 0 <= step < self.total_steps:
            raise ValueError("Step or rank is outside this training plan")
        return order[((step % self.steps_per_epoch) * self.world_size + rank) % self.dataset_size]

    def as_dict(self):
        return dict(
            sampler_schema="epoch_seed_padded_v1",
            dataset_size=self.dataset_size,
            world_size=self.world_size,
            seed=self.seed,
            max_epochs=self.max_epochs,
            max_steps_limit=self.max_steps,
            steps_per_epoch=self.steps_per_epoch,
            total_steps=self.total_steps,
            padded_windows_per_epoch=self.steps_per_epoch * self.world_size - self.dataset_size,
        )

    def validate_resume(self, completed, previous=None):
        if not 0 <= completed < self.total_steps:
            raise ValueError("Resume step already reaches the requested epoch/step limit")
        if previous is not None:
            current = self.as_dict()
            for key in ("sampler_schema", "dataset_size", "world_size", "seed", "steps_per_epoch"):
                if previous.get(key) != current[key]:
                    raise ValueError("Resume data-order mismatch: " + key)


def resolve_epoch_plan(config, dataset_size, world_size, *, max_epochs=None, max_steps=None):
    training = config["training"]
    if int(training.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError("This trainer supports gradient_accumulation_steps=1")
    return EpochPlan(
        dataset_size,
        world_size,
        training.get("max_epochs", 1) if max_epochs is None else max_epochs,
        training.get("max_steps") if max_steps is None else max_steps,
        int(training.get("seed", 42)),
    )

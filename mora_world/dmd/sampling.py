"""Role-local, reproducible sampling for H3 SGF. One route per logical batch."""

import json
import random
from collections import Counter, defaultdict
from hashlib import sha256

from mora_world.dmd.config import student_due

ROLES = ("student", "critic")
SCHEMA = "independent_stratified_v1"


def role_seed(seed, role, stream):
    return int.from_bytes(sha256(f"{seed}/{role}/{stream}".encode()).digest()[:8], "big")


def quotas(weights, count):
    """Round proportional counts with a lower bound of one per populated stratum."""
    if not weights or min(weights.values()) <= 0 or count < len(weights):
        raise ValueError(f"Cannot cover {len(weights)} nonempty strata in {count} draws")
    total = sum(weights.values())
    result = {k: max(1, count * w // total) for k, w in weights.items()}

    def deficit(k):
        return count * weights[k] - result[k] * total

    while sum(result.values()) < count:
        result[max(result, key=deficit)] += 1
    while sum(result.values()) > count:
        result[min((k for k in result if result[k] > 1), key=deficit)] -= 1
    return result


def route_schedule(counts, seed):
    # One random position in the middle half of every equal-width interval.
    rng = random.Random(seed)
    slots = [((i + rng.uniform(0.25, 0.75)) / n, route) for route, n in counts.items() for i in range(n)]
    return [route for _, route in sorted(slots)]


def update_counts(c, steps):
    return dict(student=sum(student_due(s, c) for s in range(steps)), critic=steps)


class RoleSampler:
    def __init__(self, windows, c):
        self.width = windows.plan.world_size
        self.accum = c["gradient_accumulation_steps"]
        self.batch = self.width * self.accum
        self.seed = c["seed"]
        self.max_steps = c["max_steps"]
        self.cfg = c
        if self.width * c["sequence_parallel_size"] != c["world_size"]:
            raise ValueError("DP width does not match SP topology")
        if c["sampling_policy"] != SCHEMA:
            raise ValueError("Unknown DMD sampling policy")
        self.batches = {role: [] for role in ROLES}
        self._stratify(windows, c)
        fingerprint = sha256()
        for key in (SCHEMA, windows.plan.fold_metadata_sha256, windows.plan.routes_sha256, self.batches):
            fingerprint.update(json.dumps(key, sort_keys=True).encode())
        self.signature = fingerprint.hexdigest()

    def _stratify(self, windows, c):
        # The base order is a seeded random permutation per route. Splitting
        # from opposite ends keeps the two roles disjoint, even on a joint step.
        pools = {route: defaultdict(list) for route in windows.order}
        for route, order in windows.order.items():
            for index in order:
                pools[route][windows.source(index)].append(index)
        capacities = windows.plan.windows_by_route
        updates = update_counts(c, self.max_steps)
        self.quotas = {role: quotas(capacities, n) for role, n in updates.items()}
        queues = {role: {} for role in ROLES}
        for route, pool in pools.items():
            weights = {key: len(pool[key]) for key in sorted(pool)}
            sizes = {role: quotas(weights, self.quotas[role][route] * self.batch) for role in ROLES}
            by_role = {role: [] for role in ROLES}
            for source in weights:
                a, b = (sizes[role][source] for role in ROLES)
                if a + b > weights[source]:
                    raise ValueError(
                        f"{route}/{source} needs {a + b} distinct indices, only {weights[source]} available"
                    )
                by_role["student"].extend(pool[source][:a])
                by_role["critic"].extend(pool[source][-b:])
            for role, queue in by_role.items():
                random.Random(role_seed(self.seed, role, route)).shuffle(queue)
                queues[role][route] = iter(queue)
        for role in ROLES:
            schedule = route_schedule(self.quotas[role], role_seed(self.seed, role, "routes"))
            for route in schedule:
                for _ in range(self.accum):
                    indices = [next(queues[role][route]) for _ in range(self.width)]
                    self.batches[role].append((route, indices, None))

    def route_counts(self):
        return {r: dict(Counter(item[0] for item in items)) for r, items in self.batches.items()}

    def validate_state(self, state):
        steps = state.get("outer_step", 0)
        if not 0 <= steps <= self.max_steps or state.get("sampler_sha256") != self.signature:
            raise ValueError("Sampling plan or training horizon changed")
        expected = update_counts(self.cfg, steps)
        for role, n in expected.items():
            if state[role + "_updates"] != n or state["role_draws"][role] != n * self.accum:
                raise ValueError(f"Bad {role} sampling cursor")
        if state["samples_consumed_per_rank"] != sum(state["role_draws"].values()):
            raise ValueError("Inconsistent per-rank sampling total")

    def select(self, role, draw, rank):
        if role not in ROLES or not 0 <= rank < self.width or not 0 <= draw < len(self.batches[role]):
            raise IndexError((role, draw, rank))
        route, indices, _ = self.batches[role][draw]
        seed = role_seed(self.seed, role, draw * self.width + rank)
        return route, indices[rank], seed

    def read(self, windows, state, role, rank, device):
        draw = state["role_draws"][role]
        route, index, seed = self.select(role, draw, rank)
        inputs, info = windows.read_index(route, index, device)
        inputs["draw_seed"] = seed
        state["role_draws"][role] += 1
        state["samples_consumed_per_rank"] += 1
        return inputs, dict(info, role=role, role_draw=draw)

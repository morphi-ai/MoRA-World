"""SVI-style error recycling adapted to H3's v = clean - noise convention.

Training-only CPU replay state; separate from the scene Memory bank. Buffers
store paired one-step residuals, never ground-truth videos or model graphs.
SP peers use a private identical RNG and a leader-broadcast residual. Different
DP replicas keep independent banks; no global warmup all-gather is required.
"""

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

SCHEMA = "h3_svi_error_replay_v1"
DEFAULTS = dict(
    enabled=True,
    mode="full",
    grid_points=30,
    video_shift=12.0,
    capacity_per_bin=8,
    max_bytes=268435456,
    warmup_updates=50,
    clean_probability=0.5,
    history_probability=0.9,
    latent_probability=0.9,
    noise_probability=0.01,
    history_blocks=1,
    intensity_min=0.5,
    intensity_max=1.0,
    max_error_rms=2.0,
    replacement="fifo",
    seed=2026121017,
)


def settings(config):
    if not config or not config.get("enabled", False):
        return None
    c = {**DEFAULTS, **config}
    unknown = set(c) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown error replay settings: " + str(unknown))
    if c["mode"] != "full" or c["replacement"] != "fifo":
        raise ValueError("Unsupported error replay mode/policy")
    for name in ("grid_points", "capacity_per_bin", "max_bytes", "history_blocks", "seed"):
        if type(c[name]) is not int or c[name] < 1:
            raise ValueError("Invalid replay " + name)
    if not 2 <= c["grid_points"] <= 100 or not 1 <= c["history_blocks"] <= 5:
        raise ValueError("Invalid replay grid/history size")
    if type(c["warmup_updates"]) is not int or c["warmup_updates"] < 0:
        raise ValueError("Invalid replay warmup")
    for name in ("clean_probability", "history_probability", "latent_probability", "noise_probability"):
        if not 0 <= c[name] <= 1:
            raise ValueError("Invalid replay probability " + name)
    if (
        not 0 <= c["intensity_min"] <= c["intensity_max"] <= 2
        or not 0 < c["max_error_rms"] <= 10
        or c["video_shift"] != 12.0
    ):
        raise ValueError("Invalid H3 replay strength/schedule")
    return c


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ErrorReplay:
    def __init__(self, config, *, data_rank=0):
        self.config = settings(config)
        if self.config is None:
            raise ValueError("Construct ErrorReplay only when enabled")
        self.data_rank = int(data_rank)
        self.rng = torch.Generator(device="cpu").manual_seed(self.config["seed"] + self.data_rank)
        base = torch.linspace(1.0, 0.0, self.config["grid_points"], dtype=torch.float32)
        shift = self.config["video_shift"]
        self.times = (1 - shift * base / (1 + (shift - 1) * base))[:-1]
        self.banks = {}
        self.serial = 0
        self.bytes = 0
        self.collected = 0
        self.rejected = 0
        self.calls = 0

    def draw(self):
        return float(torch.rand((), generator=self.rng))

    def choose(self, items):
        return items[int(torch.randint(len(items), (1,), generator=self.rng))]

    def grid(self, t):
        return int((self.times - float(t)).abs().argmin())

    def key(self, target, layout):
        if target.ndim != 5 or target.shape[0] != 1 or target.shape[1] != 24 or target.shape[2] != 5:
            raise ValueError("Replay expects exactly one H3 5-latent target")
        if layout not in ("head", "multiview", "magpie"):
            raise ValueError("Unknown SVI replay layout")
        return layout + ":" + ",".join(map(str, target.shape))

    def sample(self, key, grid, scene, kind, device):
        # Residuals are transferable augmentations, but do not draw from the
        # current scene (including its earlier/later K3 targets or revisits).
        eligible = [
            entry
            for (k, g), entries in self.banks.items()
            if k == key and (grid is None or grid == g)
            for entry in entries
            if entry["scene"] != scene
        ]
        if not eligible:
            return None
        entry = self.choose(eligible)
        scale = (
            self.config["intensity_min"]
            + (self.config["intensity_max"] - self.config["intensity_min"]) * self.draw()
        )
        return entry[kind].to(device=device, dtype=torch.float32) * scale

    def prepare(self, target, noise, history, t, *, scene, layout, optimizer_step):
        if not scene:
            raise ValueError("Replay requires a scene identity for same-scene exclusion")
        key = self.key(target, layout)
        grid = self.grid(t)
        c = self.config
        self.calls += 1
        if (
            noise.shape != target.shape
            or history.shape[:2] != target.shape[:2]
            or history.shape[3:] != target.shape[3:]
            or history.shape[2] % 5
        ):
            raise ValueError("Replay history/noise layout mismatch")
        info = dict(
            enabled=True,
            mode=c["mode"],
            grid=grid,
            clean=True,
            warmup=optimizer_step < c["warmup_updates"],
            latent_injected=False,
            noise_injected=False,
            history_blocks_injected=0,
            bank_bytes=self.bytes,
            bank_entries=sum(map(len, self.banks.values())),
            collected=self.collected,
            rejected=self.rejected,
        )
        x = target
        n = noise
        hist = history
        if not info["warmup"] and self.draw() >= c["clean_probability"]:
            info["clean"] = False
            for prob, kind in [("latent_probability", "video"), ("noise_probability", "noise")]:
                if self.draw() < c[prob]:
                    e = self.sample(key, grid, scene, kind, target.device)
                    if e is not None:
                        if kind == "video":
                            x = target + e
                            info["latent_injected"] = True
                        else:
                            n = noise + e
                            info["noise_injected"] = True
            if history.shape[2] and self.draw() < c["history_probability"]:
                hist = history.clone()
                count = min(c["history_blocks"], history.shape[2] // 5)
                for b in range(count):
                    e = self.sample(key, None, scene, "video", target.device)
                    if e is not None:
                        end = history.shape[2] - 5 * b
                        hist[:, :, end - 5 : end] += e
                        info["history_blocks_injected"] += 1
        # Paper Eq.6: retain CLEAN target endpoint in the supervisory velocity.
        # Do not train toward (target + recycled_error) - perturbed_noise.
        state = t * x + (1 - t) * n
        velocity = target - n
        return state, velocity, hist, info

    @torch.no_grad()
    def collect(self, prediction, velocity, t, *, scene, layout, sp=None):
        key = self.key(prediction, layout)
        grid = self.grid(t)
        delta = (prediction.detach().float() - velocity.detach().float()).contiguous()
        if sp is not None and sp.size > 1:
            # Avoid SP peer drift even if redundant model outputs differ in their
            # last bits. No independent per-physical-rank sampling/collection.
            dist.broadcast(delta, src=sp.rank - sp.rank % sp.size, group=sp.group)
        if not torch.isfinite(delta).all():
            self.rejected += 1
            return False
        # Difference of predicted vs reference ONE-STEP endpoints (SVI Eq.4).
        # For injected video errors the reference endpoint is not simply x;
        # subtracting x directly would re-bank the injected error itself.
        ev = (1 - float(t)) * delta
        en = -float(t) * delta
        rms = max(float(ev.square().mean().sqrt()), float(en.square().mean().sqrt()))
        if rms > self.config["max_error_rms"]:
            self.rejected += 1
            return False
        ev = ev.to(device="cpu", dtype=torch.bfloat16).clone()
        en = en.to(device="cpu", dtype=torch.bfloat16).clone()
        size = ev.numel() * ev.element_size() + en.numel() * en.element_size()
        if size > self.config["max_bytes"]:
            self.rejected += 1
            return False
        bucket = self.banks.setdefault((key, grid), [])
        if len(bucket) >= self.config["capacity_per_bin"]:
            self.bytes -= bucket.pop(0)["bytes"]
        while self.bytes + size > self.config["max_bytes"]:
            candidates = [
                (entry["serial"], k, i) for k, values in self.banks.items() for i, entry in enumerate(values)
            ]
            _, oldkey, index = min(candidates)
            self.bytes -= self.banks[oldkey].pop(index)["bytes"]
        entry = dict(video=ev, noise=en, scene=str(scene), serial=self.serial, bytes=size)
        self.serial += 1
        self.collected += 1
        self.bytes += size
        bucket.append(entry)
        return True

    def state_dict(self):
        return dict(
            schema=SCHEMA,
            config=self.config,
            data_rank=self.data_rank,
            rng=self.rng.get_state(),
            banks=self.banks,
            serial=self.serial,
            bytes=self.bytes,
            collected=self.collected,
            rejected=self.rejected,
            calls=self.calls,
        )

    def load_state_dict(self, state):
        if (
            state["schema"] != SCHEMA
            or state["config"] != self.config
            or state["data_rank"] != self.data_rank
        ):
            raise ValueError("Replay checkpoint schema/config/DP rank mismatch")
        total = 0
        serials = []
        for (key, grid), entries in state["banks"].items():
            if not 0 <= grid < len(self.times) or len(entries) > self.config["capacity_per_bin"]:
                raise ValueError("Invalid saved replay bucket")
            for e in entries:
                ev = e["video"]
                en = e["noise"]
                if (
                    ev.device.type != "cpu"
                    or en.device.type != "cpu"
                    or ev.dtype != torch.bfloat16
                    or en.dtype != ev.dtype
                    or en.shape != ev.shape
                ):
                    raise ValueError("Invalid saved replay tensor")
                if (
                    self.key(ev, key.split(":")[0]) != key
                    or not torch.isfinite(ev).all()
                    or not torch.isfinite(en).all()
                ):
                    raise ValueError("Invalid saved replay shape/value")
                size = 2 * ev.numel() * ev.element_size()
                if size != e["bytes"] or not e["scene"]:
                    raise ValueError("Invalid saved replay entry")
                total += size
                serials.append(e["serial"])
        if total != state["bytes"] or total > self.config["max_bytes"] or len(serials) != len(set(serials)):
            raise ValueError("Invalid saved replay accounting")
        if serials and max(serials) >= state["serial"]:
            raise ValueError("Invalid saved replay sequence")
        self.banks = state["banks"]
        self.bytes = total
        for k in ("serial", "collected", "rejected", "calls"):
            setattr(self, k, int(state[k]))
        self.rng.set_state(state["rng"])

    def save(self, directory, sp):
        if sp.rank % sp.size:
            return
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / f"error_replay_dp{self.data_rank:04d}.pt"
        temp = file.with_suffix(".pt.tmp")
        with temp.open("wb") as f:
            torch.save(self.state_dict(), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, file)
        from mora_world.checkpoints.bundle import atomic_json

        atomic_json(
            file.with_suffix(".json"),
            dict(
                schema=SCHEMA,
                data_rank=self.data_rank,
                sha256=file_hash(file),
                bytes=file.stat().st_size,
                buffer_bytes=self.bytes,
                config=self.config,
            ),
        )

    def load(self, directory):
        file = Path(directory) / f"error_replay_dp{self.data_rank:04d}.pt"
        receipt = json.loads(file.with_suffix(".json").read_text())
        if (
            receipt["schema"] != SCHEMA
            or receipt["config"] != self.config
            or receipt["data_rank"] != self.data_rank
        ):
            raise ValueError("Replay sidecar mismatch")
        if file.stat().st_size != receipt["bytes"] or file_hash(file) != receipt["sha256"]:
            raise ValueError("Replay state checksum mismatch")
        self.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))


def verify_saved(directory, config, world, *, full=False):
    c = settings(config["memory"].get("error_replay"))
    if c is None:
        return []
    sp = config["training"]["sequence_parallel_size"]
    required = []
    if world % sp:
        raise ValueError("Invalid replay checkpoint mesh")
    for rank in range(world // sp):
        file = Path(directory) / f"error_replay_dp{rank:04d}.pt"
        sidecar = file.with_suffix(".json")
        receipt = json.loads(sidecar.read_text())
        if receipt["schema"] != SCHEMA or receipt["config"] != c or receipt["data_rank"] != rank:
            raise ValueError("Replay sidecar identity mismatch")
        if file.stat().st_size != receipt["bytes"] or (full and file_hash(file) != receipt["sha256"]):
            raise ValueError("Replay checkpoint file mismatch")
        required.extend((file, sidecar))
    return required

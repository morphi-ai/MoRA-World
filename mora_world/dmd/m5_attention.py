"""SGF: same W6+M5 graph for incremental KV sampling and differentiable replay."""

import torch
from torch.nn import functional as F

from mora_world.dmd.group_attention import attend_groups
from mora_world.dmd.h3_cost import block_flops


def rows(x):
    c, p = x["mobact_conditions"], x["packed"]
    r = c["tokens_per_frame"]
    n = r * c["latent_shape"][0]
    img = p["img_pos"]
    fixed = torch.cat((p["text_pos"], img[:r]))
    audio = p["audio_pos"]
    return r, n, fixed, audio, img[r : len(c["visual_reference_frame_ids"])], p.get("memory_pos", img[:0])


class ChunkKV:
    """Q/K/V have absolute RoPE and PRoPE applied before storage."""

    supports_cache_key = True

    def __init__(self, x, cache, previous, *, write=False):
        self.cache = cache
        self._write = write
        self.reuse = False
        self.video_only = False
        self.prefix_kv = {}
        self.previous = previous
        r, n, fixed, audio, ctrl, mem = rows(x)
        video = x["packed"]["img_pos"][-n:]
        if write and (len(mem) or "memory_camera" in x["mobact_conditions"]):
            raise ValueError("Persistent W6 KV must be written from a clean input without M5")
        self.ctrl, self.video = ctrl, video
        self.rows_per_latent = r
        prefix = torch.cat((fixed, audio))
        # Each part is a group of local indices, or one bank of prior K/V.
        self.groups = [(fixed, (fixed,)), (audio, (prefix,)), (ctrl, (fixed, 0, ctrl))]
        if len(mem):
            self.groups.append((mem, (fixed, mem, 1)))
        self.groups.append((video, (prefix, 0, ctrl, 1, video, mem)))
        count = sum(len(query) for query, _ in self.groups)
        pairs = sum(
            len(query) * sum(previous * r if isinstance(i, int) else len(i) for i in keys)
            for query, keys in self.groups
        )
        self.flops = block_flops(count, pairs)
        self.tokens = count
        self.local = torch.cat((prefix, ctrl, mem))
        self.lengths = (len(prefix), len(ctrl), len(mem))
        self.video_flops = block_flops(n, n * (count + 2 * previous * r))
        self.video_tokens = n

    @property
    def write(self):
        return self._write

    def attend(self, q, k, v, *, scale, cache_key):
        if self.write and (self.reuse or self.video_only or self.prefix_kv):
            raise RuntimeError("A clean writer cannot reuse a denoising prefix")
        if torch.is_grad_enabled():
            raise RuntimeError("Sampling KV cannot replace the differentiable replay")
        past = self.cache.get(cache_key)
        if bool(self.previous) != (past is not None):
            raise ValueError("KV history and chunk offset disagree")
        if self.video_only:
            # Fixed, control and memory queries cannot attend current video.
            # Reuse them for the three remaining denoising calls only.
            fixed = self.prefix_kv[cache_key]

            def prepare(t, kind):
                prefix, control, memory = fixed[kind].split(self.lengths)
                if past is None:
                    keys = (prefix, control, t, memory)
                else:
                    keys = (prefix, past[0][kind], control, past[1][kind], t, memory)
                return torch.cat(keys)

            keys = prepare(k, 0)
            values = prepare(v, 1)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                keys.transpose(0, 1)[None],
                values.transpose(0, 1)[None],
                dropout_p=0.0,
                scale=scale,
            )[0].transpose(0, 1)
            return out
        if self.reuse:
            self.prefix_kv[cache_key] = (k.index_select(0, self.local), v.index_select(0, self.local))
        result = torch.zeros_like(q)
        for query, keys in self.groups:
            if not len(query):
                continue

            def fetch(t, kind):
                parts = [
                    past[idx][kind] if isinstance(idx, int) else t.index_select(0, idx)
                    for idx in keys
                    if not isinstance(idx, int) or past is not None
                ]
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

            y = F.scaled_dot_product_attention(
                q.index_select(0, query).transpose(0, 1)[None],
                fetch(k, 0).transpose(0, 1)[None],
                fetch(v, 1).transpose(0, 1)[None],
                dropout_p=0.0,
                scale=scale,
            )[0].transpose(0, 1)
            result.index_copy_(0, query, y)
        if self.write and len(self.video) == 5 * self.rows_per_latent:
            # The terminal 2-latent tail has no consumer. It must not evict
            # complete blocks or change the persistent cache budget.
            def append(t, ids, side, kind):
                new = t.index_select(0, ids)
                if past is None:
                    return new
                return torch.cat((past[side][kind][-4 * len(ids) :], new))

            self.cache[cache_key] = tuple(
                (append(k, ids, i, 0), append(v, ids, i, 1)) for i, ids in enumerate((self.ctrl, self.video))
            )
        return result


class ReplayPlan:
    def __init__(self, x):
        p = x["packed"]
        r, n, fixed, audio, ctrl, mem = rows(x)
        clean, noisy = p["img_pos"][-2 * n :].split(n)
        self.clean = clean
        self.mem = mem
        prefix = torch.cat((fixed, audio))
        groups = [(fixed, fixed), (audio, prefix)]
        chunks = mem.split([r * k for k in x["memory_sizes"]])
        if len(chunks) != (n + 5 * r - 1) // (5 * r):
            raise ValueError("Memory boundaries disagree with target timeline")
        for i, m in enumerate(chunks):
            lo, hi = i * 5 * r, min((i + 1) * 5 * r, n)
            begin = max(0, lo - 25 * r)
            past = clean[begin:lo]
            groups.append((ctrl[lo:hi], torch.cat((fixed, ctrl[begin:hi]))))
            if len(m):
                groups.append((m, torch.cat((fixed, m, past))))
            shared = (prefix, ctrl[begin:hi], past)
            # M5 is a per-query read. Clean history and control rows must
            # remain independent of it at every layer, including recompute.
            clean_block, noisy_block = clean[lo:hi], noisy[lo:hi]
            groups.append((clean_block, torch.cat((*shared, clean_block))))
            groups.append((noisy_block, torch.cat((*shared, noisy_block, m))))
        used = sum(len(a) for a, _ in groups)
        self.pairs = sum(len(a) * len(b) for a, b in groups)
        self.tokens = used
        if used < p["seq_len"]:
            pad = torch.arange(used, p["seq_len"], device=clean.device)
            groups.append((pad, pad))
        self.groups = [(a, b, None, None) for a, b in groups if len(a)]
        if not torch.equal(
            torch.cat([a for a, *_ in self.groups]).sort().values,
            torch.arange(p["seq_len"], device=clean.device),
        ):
            raise ValueError("Uncovered or repeated query rows")

    def attend(self, q, k, v, *, scale):
        return attend_groups(q, k, v, scale, self.groups)

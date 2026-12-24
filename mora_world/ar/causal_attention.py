"""Only the supervised current block reads Memory; no target-to-prefix leak."""

import torch

from mora_world.ar.attention import ARAttentionPlan


def build_attention(inputs):
    p = inputs["packed"]
    c = inputs["mobact_conditions"]
    t = c["latent_shape"][0]
    r = c["tokens_per_frame"]
    if t % 5 or not 5 <= t <= 30:
        raise ValueError("Memory uses up to five history blocks and one complete target")
    img = p["img_pos"]
    mem = p.get("memory_pos", img.new_empty(0))
    ref = len(c["visual_reference_frame_ids"])
    if img.numel() != ref + mem.numel() + t * r:
        raise ValueError("Memory/Ref2VA/video packed size mismatch")
    fixed = torch.cat((p["text_pos"], img[:r]))
    audio = p["audio_pos"]
    prefix = torch.cat((fixed, audio))
    references = img[r:ref]
    video = img[-t * r :]
    history = video[: -5 * r]
    groups = [(fixed, fixed)]
    if len(audio):
        groups.append((audio, prefix))
    if len(mem):
        groups.append((mem, torch.cat((fixed, mem, history))))
    for start in range(0, t * r, 5 * r):
        stop = start + 5 * r
        context = torch.cat((prefix, references[:stop]))
        if len(references):
            groups.append((references[start:stop], torch.cat((fixed, references[:stop]))))
        keys = torch.cat((context, video[:stop]))
        if stop == t * r and len(mem):
            keys = torch.cat((keys, mem))
        groups.append((video[start:stop], keys))
    used = torch.cat((prefix, references, mem, video)).numel()
    size = int(p["seq_len"])
    if used < size:
        pad = torch.arange(used, size, device=img.device)
        groups.append((pad, pad))
    order = torch.cat([q for q, _ in groups])
    if not torch.equal(order.sort().values, torch.arange(size, device=img.device)):
        raise ValueError("Memory attention does not partition packed rows")
    return ARAttentionPlan(
        size, tuple(groups), order.argsort(), inner_checkpoint=inputs.get("inner_checkpoint", True)
    )

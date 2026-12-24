"""Crop AR inputs and insert independent, camera-aligned memories."""

import torch


def row_camera(inputs):
    c = inputs["mobact_conditions"]
    cam = c["camera_default_prope"]
    t = c["latent_shape"][0]
    r = c["tokens_per_frame"]
    ids = cam.get("visual_camera_track_ids")
    if ids is None:
        ids = torch.cat(
            (
                c["visual_reference_frame_ids"],
                torch.arange(t, device=cam["viewmats"].device).repeat_interleave(r),
            )
        )
    views = cam["viewmats"].index_select(0, ids)
    intrinsic = cam["intrinsic"].index_select(0, ids)
    anchor = c.get("memory_anchor_camera")
    if anchor is not None:
        # A revisit anchor can precede the recent history by many blocks.
        # Its camera must not silently become the first history-frame camera.
        views[:r] = anchor["viewmats"].to(views)
        intrinsic[:r] = anchor["intrinsic"].to(intrinsic)
    return views, intrinsic


def slice_inputs(inputs, latent_ids, *, include_target=True):
    """Keep native spatial/time RoPE; relabel only local action/camera indices."""
    p = inputs["packed"]
    c = inputs["mobact_conditions"]
    t, h, w = c["latent_shape"]
    r = c["tokens_per_frame"]
    if p.get("memory_pos") is not None:
        raise ValueError("Slice before injecting Memory")
    ids = torch.as_tensor(latent_ids, dtype=torch.long, device=p["img_pos"].device)
    if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= t or not torch.all(ids[1:] > ids[:-1]):
        raise ValueError("Expected increasing unique latent indices")
    n = len(ids)
    img = p["img_pos"]
    ref = len(c["visual_reference_frame_ids"])
    direct = "action_map_groups" in c
    if ref != (r if direct else (t + 1) * r):
        raise ValueError("AR expects one anchor and either RGB controls or dense references")
    take = torch.arange(r, device=ids.device)
    if not direct:
        take = torch.cat((take, (r + ids[:, None] * r + take).flatten()))
    selected_img = torch.cat(
        (img[:ref].index_select(0, take), img[ref:].view(t, r).index_select(0, ids).flatten())
    )
    selected = torch.cat((p["text_pos"], p["audio_pos"], selected_img)).sort().values
    if selected.unique().numel() != selected.numel():
        raise ValueError("Duplicate packed rows")
    used = len(selected)
    size = (used + 63) // 64 * 64
    remap = torch.full((int(p["seq_len"]),), -1, dtype=torch.long, device=ids.device)
    remap[selected] = torch.arange(used, device=ids.device)
    positions = p["img_position_ids"].new_zeros((1, size, 3))
    positions[:, :used] = p["img_position_ids"].index_select(1, selected)
    tags = p["token_tags"].new_full((size,), -1)
    tags[:used] = p["token_tags"].index_select(0, selected)
    packed = {
        **p,
        "seq_len": size,
        "img_pos": remap[selected_img],
        "audio_pos": remap[p["audio_pos"]],
        "text_pos": remap[p["text_pos"]],
        "img_position_ids": positions,
        "token_tags": tags,
        "cu_seqlens": torch.tensor([0, used, size], dtype=torch.int32, device=ids.device),
    }
    frame_ids = torch.zeros(r, dtype=torch.long, device=ids.device)
    if not direct:
        frame_ids = torch.cat((frame_ids, torch.arange(n, device=ids.device).repeat_interleave(r)))
    condition = {
        **c,
        "latent_shape": (n, h, w),
        "memory_modulation_chunk_rows": 1024,
        "visual_reference_frame_ids": frame_ids,
    }
    if c.get("camera_valid", True) is False:
        if c.get("camera_default_prope") is not None or c.get("action_groups") is not None:
            raise ValueError("Unexpected robot conditions on a camera-free sample")
    else:
        oldcam = c["camera_default_prope"]
        views = 3 if oldcam.get("visual_camera_track_ids") is not None else 1
        tracks = torch.cat([ids + v * t for v in range(views)])
        cam = {
            **oldcam,
            "viewmats": oldcam["viewmats"].index_select(0, tracks),
            "intrinsic": oldcam["intrinsic"].index_select(0, tracks),
            "frame_ids": torch.arange(n * views, device=ids.device),
        }
        if views == 3:
            oldids = oldcam["visual_camera_track_ids"]
            sel = torch.cat((take, (ref + ids[:, None] * r + torch.arange(r, device=ids.device)).flatten()))
            view = oldids.index_select(0, sel) // t
            cam["visual_camera_track_ids"] = view * n + torch.cat(
                (frame_ids, torch.arange(n, device=ids.device).repeat_interleave(r))
            )
        av, ak = row_camera(inputs)
        condition.update(
            action_groups=c["action_groups"].index_select(0, ids),
            camera_default_prope=cam,
            memory_anchor_camera={"viewmats": av[:r], "intrinsic": ak[:r]},
        )
    if direct:
        condition["action_map_groups"] = c["action_map_groups"].index_select(0, ids)
    condition.pop("action_map_rgb", None)
    condition.pop("visual_reference_group_ids", None)
    result = {
        **inputs,
        "packed": packed,
        "mobact_conditions": condition,
        "ref_visual_anchor": inputs["ref_visual_anchor"].index_select(0, take),
        "ar_window_chunks": 6,
    }
    if include_target and "input_latents" in inputs:
        result["input_latents"] = inputs["input_latents"].index_select(2, ids)
    else:
        result.pop("input_latents", None)
    return result


def with_memory(inputs, patches, viewmats, intrinsic, *, segments=1):
    """K synchronized time slices; multiview retains its per-patch cameras."""
    c = inputs["mobact_conditions"]
    p = inputs["packed"]
    r = c["tokens_per_frame"]
    if patches.ndim != 3 or patches.shape[1:] != (r, 96) or not 0 <= len(patches) <= 5 * segments:
        raise ValueError("Memory expects at most five per query [patches,96] latent slices")
    if not len(patches):
        return inputs
    k = len(patches)
    count = k * r
    dev = p["img_pos"].device
    ref = len(c["visual_reference_frame_ids"])
    if viewmats.shape != (k, r, 4, 4) or intrinsic.shape != (k, r, 3, 3):
        raise ValueError("Memory per-patch camera mismatch")
    insertion = int(p["img_pos"][ref - 1]) + 1
    old_used = int(p["cu_seqlens"][1])
    used = old_used + count
    size = (used + 63) // 64 * 64

    def shift(x):
        return x + (x >= insertion).to(x.dtype) * count

    mem = torch.arange(insertion, insertion + count, device=dev)
    positions = p["img_position_ids"].new_zeros((1, size, 3))
    positions[:, :insertion] = p["img_position_ids"][:, :insertion]
    positions[:, insertion + count : used] = p["img_position_ids"][:, insertion:old_used]
    anchor = p["img_position_ids"].index_select(1, p["img_pos"][:r]).clone()
    anchor[:, :, 0] = -1
    positions[:, insertion : insertion + count] = anchor.repeat(1, k, 1)
    tags = p["token_tags"].new_full((size,), -1)
    tags[:insertion] = p["token_tags"][:insertion]
    tags[insertion : insertion + count] = 0
    tags[insertion + count : used] = p["token_tags"][insertion:old_used]
    packed = {
        **p,
        "img_pos": torch.cat((p["img_pos"][:ref], mem, shift(p["img_pos"][ref:]))),
        "text_pos": shift(p["text_pos"]),
        "audio_pos": shift(p["audio_pos"]),
        "memory_pos": mem,
        "seq_len": size,
        "img_position_ids": positions,
        "token_tags": tags,
        "cu_seqlens": torch.tensor([0, used, size], device=dev, dtype=torch.int32),
    }
    return {
        **inputs,
        "packed": packed,
        "ref_visual_anchor": torch.cat(
            (inputs["ref_visual_anchor"], patches.flatten(0, 1).to(inputs["ref_visual_anchor"]))
        ),
        "mobact_conditions": {
            **c,
            "memory_camera": {
                "viewmats": viewmats.flatten(0, 1).to(dev),
                "intrinsic": intrinsic.flatten(0, 1).to(dev),
            },
        },
    }

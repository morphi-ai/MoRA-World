"""Bounded rollout over a supplied control window, with generated Memory writes.

This API accepts control/reference data for the whole window. Target RGB is
removed before the first generated block; only the declared observed prefix
seeds history. It can export a bank snapshot for the next caller-owned window.
"""

import torch

from mora_world.ar.flow import generate_chunk
from mora_world.data.multiview import VIEWS
from mora_world.memory.catalog import build_target, history_blocks
from mora_world.memory.online import OnlineMemoryBank
from mora_world.memory.packing import row_camera, slice_inputs
from mora_world.models.camera import invert_se3


@torch.no_grad()
def rollout_window(model, inputs, source_catalog, options, *, observed_blocks=1, nfe=29, seed=42):
    frames = inputs["mobact_conditions"]["latent_shape"][0]
    r = inputs["mobact_conditions"]["tokens_per_frame"]
    blocks = frames // 5
    if not 0 <= observed_blocks < blocks:
        raise ValueError("Observed prefix must leave at least one target")
    if observed_blocks and "input_latents" not in inputs:
        raise ValueError("Observed seed is missing")
    source = inputs.get("input_latents")
    generated = [source[:, :, i * 5 : (i + 1) * 5].detach().clone() for i in range(observed_blocks)]
    # The inference call chain below has no handle to the target RGB tensor.
    controls = {k: v for k, v in inputs.items() if k != "input_latents"}
    del source
    if "action_map_groups" in controls["mobact_conditions"]:
        # FL2VA W6 uses only the last five complete chunks, without retrieved views.
        trace = []
        for target in range(observed_blocks, blocks):
            first = max(0, target - 5)
            sub = slice_inputs(controls, range(first * 5, (target + 1) * 5), include_target=False)
            h, w = sub["mobact_conditions"]["latent_shape"][1:]
            history = (
                torch.cat(generated[first:target], 2)
                if target
                else torch.empty((1, 24, 0, h, w), device=sub["keyframe_cond_anchor"].device)
            )
            generated.append(generate_chunk(model, sub, history, seed=seed + target, nfe=nfe))
            trace.append({"target": target, "history": list(range(first, target)), "nfe": nfe})
        return torch.cat(generated, 2), None, trace
    multi = controls["mobact_conditions"]["camera_default_prope"].get("visual_camera_track_ids") is not None
    rows = [h * w // 4 for h, w, _, _ in VIEWS.values()] if multi else [r]
    bank = OnlineMemoryBank(
        source_catalog.scene,
        anchor_pose=source_catalog.anchor_pose,
        image_size=source_catalog.image_size,
        fps=source_catalog.fps,
        observed_cutoff=source_catalog.window_start + observed_blocks * 17,
        rows_per_view=rows,
    )
    base_v, base_K = row_camera(controls)
    ref = (frames + 1) * r

    def camera(block):
        start = ref + block * 5 * r
        views = base_v[start : start + 5 * r].cpu().reshape(5, r, 4, 4)
        return source_catalog.anchor_pose @ invert_se3(views), base_K[start : start + 5 * r].cpu().reshape(
            5, r, 3, 3
        )

    for i, value in enumerate(generated):
        poses, K = camera(i)
        start = source_catalog.window_start + i * 17
        bank.append(value, start, poses, K, source="observed", completed_until=start + 17)
    trace = []
    for target in range(observed_blocks, blocks):
        sub, receipt = build_target(
            controls, bank.catalog(source_catalog.window_start), target, options, training=False
        )
        history_ids = history_blocks(target, options.get("history_policy", "recent5"))
        h, w = sub["mobact_conditions"]["latent_shape"][1:]
        history = (
            torch.cat([generated[i] for i in history_ids], 2)
            if history_ids
            else torch.empty((1, 24, 0, h, w), device=sub["keyframe_cond_anchor"].device)
        )
        result = generate_chunk(model, sub, history, seed=seed + target, nfe=nfe)
        generated.append(result)
        poses, K = camera(target)
        start = source_catalog.window_start + target * 17
        bank.append(result, start, poses, K, source="generated", completed_until=start + 17)
        receipt.update(
            nfe=nfe, bank_size=len(bank.entries), generated_writeback=True, target_GT_conditioning=False
        )
        trace.append(receipt)
    return torch.cat(generated, 2), bank, trace

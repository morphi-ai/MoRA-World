"""Pack three native H3 video grids into one dense, time-major token sequence."""

import torch
from diffsynth.models.minimax_h3_dit import patchify_video, unpatchify_video
from diffsynth.pipelines.minimax_h3_audio_video import (
    MiniMaxH3Unit_PackedSequenceBuilder,
)

from mora_world.models.camera import SCHEMA, invert_se3
from mora_world.models.h3_camera_prope import fixed_focal_K

# (latent height, latent width, patch row offset, patch column offset)
VIEWS = {"left_wrist": (18, 24, 0, 0), "right_wrist": (18, 24, 0, 12), "head": (36, 40, 9, 2)}
FRAME_ROWS = sum(height * width // 4 for height, width, _, _ in VIEWS.values())
LAYOUT_HEIGHT, LAYOUT_WIDTH = 54, 48


def pack_views(views):
    """Store compact rows in a reversible H3 latent strip for the existing flow."""
    frames = views["head"].shape[2]
    parts = []
    for name, (height, width, _, _) in VIEWS.items():
        value = views[name]
        if value.shape != (1, 24, frames, height, width):
            raise ValueError(f"Unexpected {name} H3 latent shape: {tuple(value.shape)}")
        parts.append(patchify_video(value).reshape(frames, height * width // 4, 96))
    return unpatchify_video(torch.cat(parts, dim=1).flatten(0, 1), frames, 2, 2 * FRAME_ROWS)


def unpack_views(video):
    """Restore native latent shapes for independent VAE decoding."""
    frames = video.shape[2]
    rows = patchify_video(video).reshape(frames, FRAME_ROWS, 96)
    parts = rows.split([height * width // 4 for height, width, _, _ in VIEWS.values()], dim=1)
    return {
        name: unpatchify_video(part.reshape(-1, 96), frames, height, width)
        for (name, (height, width, _, _)), part in zip(VIEWS.items(), parts)
    }


def pack_multiview_reference(*, video, clay, audio, anchor, tags, groups):
    builder = MiniMaxH3Unit_PackedSequenceBuilder()
    frames = video.shape[2]
    keyframes = [0] * (1 + len(groups))
    packed = builder._build_packed_fl2va(len(tags), *video.shape[2:], audio.shape[-1], keyframes)
    packed["token_tags"][packed["text_pos"]] = tags.cpu()
    # Keep native FL2VA RoPE spacing from the virtual T layout. The 72 blank
    # positions are used to calculate coordinates and never enter the sequence.
    dense = builder._build_packed_fl2va(
        len(tags),
        frames,
        LAYOUT_HEIGHT,
        LAYOUT_WIDTH,
        audio.shape[-1],
        keyframes,
    )
    spatial = []
    for height, width, y, x in VIEWS.values():
        row = torch.arange(y, y + height // 2)[:, None]
        col = torch.arange(x, x + width // 2)
        spatial.append((row * (LAYOUT_WIDTH // 2) + col).flatten())
    columns = torch.cat(spatial)
    ids = dense["img_position_ids"][0]
    frame_grids = ids[dense["img_pos"]].reshape(-1, LAYOUT_HEIGHT * LAYOUT_WIDTH // 4, 3)
    compact_grids = frame_grids.index_select(1, columns)
    target = compact_grids[1 + len(groups) :]
    visual = torch.cat((compact_grids[:1], target[groups], target), dim=0).flatten(0, 1)
    positions = packed["img_position_ids"][0]
    positions[packed["img_pos"]] = visual.to(positions)
    positions[packed["audio_pos"]] = ids[dense["audio_pos"]].to(positions)
    packed = builder._to_device(packed, video.device)
    selected = torch.tensor(groups, device=video.device, dtype=torch.long)
    references = torch.cat((anchor, patchify_video(clay.index_select(2, selected))), dim=0)
    times = torch.cat((selected.new_zeros(FRAME_ROWS), selected.repeat_interleave(FRAME_ROWS)))
    return packed, references, times


def multiview_camera(poses, times, *, device):
    """Build camera-track indices for anchor, reference and RGB tokens."""
    c2w = torch.stack([poses[name] for name in VIEWS])
    frames = c2w.shape[1]
    relative = invert_se3(c2w) @ poses["head"][0]
    relative[list(VIEWS).index("head"), 0] = torch.eye(4)
    viewmats = relative.flatten(0, 1).to(device)
    view = torch.cat(
        [
            torch.full((height * width // 4,), index, device=device, dtype=torch.long)
            for index, (height, width, _, _) in enumerate(VIEWS.values())
        ]
    )
    target_times = torch.arange(frames, device=device).repeat_interleave(FRAME_ROWS)
    visual_times = torch.cat((times, target_times))
    camera_ids = visual_times + view.repeat(visual_times.numel() // FRAME_ROWS) * frames
    return dict(
        schema=SCHEMA,
        viewmats=viewmats,
        intrinsic=fixed_focal_K(viewmats[:, :3, :3]),
        frame_ids=torch.arange(len(viewmats), device=device),
        anchor_rows=FRAME_ROWS,
        visual_camera_track_ids=camera_ids,
    )

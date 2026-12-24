"""SolarWM camera geometry and full-sequence PRoPE."""

import torch

from mora_world.vendor.prope.camera import WAN_FIXED_FX, WAN_FIXED_FY
from mora_world.vendor.prope.torch_prope import prope_qkv

SCHEMA = "solarwm_h3_stage0p5_camera_v1"


def frame_indices(num_frames):
    return [
        base + offset
        for base in range(0, num_frames, 17)
        for offset in (0, 1, 5, 9, 13)
        if base + offset < num_frames
    ]


def invert_se3(value):
    result = torch.zeros_like(value)
    rotation = value[..., :3, :3].transpose(-1, -2)
    result[..., :3, :3] = rotation
    result[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, value[..., :3, 3])
    result[..., 3, 3] = 1
    return result


def camera_payload(absolute_c2w, *, num_frames, anchor_rows, device):
    # Artifact preprocessing is FP32 on CPU, in the upstream operation order.
    poses = torch.as_tensor(absolute_c2w, dtype=torch.float32, device="cpu")
    if poses.shape[0] != num_frames or poses.shape[-2:] not in ((3, 4), (4, 4)):
        raise ValueError(f"Expected {num_frames} absolute c2w poses, got {poses.shape}")
    c2w = torch.eye(4).expand(num_frames, 4, 4).clone()
    c2w[:, :3] = poses[:, :3]
    c2w = c2w[frame_indices(num_frames)]
    if not torch.isfinite(c2w).all():
        raise ValueError("Non-finite c2w")
    relative = torch.matmul(invert_se3(c2w[:1])[0].unsqueeze(0), c2w)
    relative[0] = torch.eye(4)
    views = invert_se3(relative).contiguous()
    intrinsic = torch.eye(3).expand(len(views), 3, 3).clone()
    intrinsic[:, 0, 0], intrinsic[:, 1, 1] = WAN_FIXED_FX, WAN_FIXED_FY
    return dict(
        schema=SCHEMA,
        viewmats=views.to(device),
        intrinsic=intrinsic.to(device),
        frame_ids=torch.arange(len(views), device=device),
        anchor_rows=anchor_rows,
        source_pixel_indices=frame_indices(num_frames),
        translation_transform="logd4_in_attention",
    )


def full_sequence_prope(q, k, v, payload, positions, frame_ids):
    # q/k/v: [S,H,128]. Identity camera on all other rows, fixed focal K on ALL rows.
    sequence = q.shape[0]
    views = torch.eye(4, device=q.device, dtype=q.dtype).expand(1, sequence, 4, 4).clone()
    intrinsic = torch.eye(3, device=q.device, dtype=q.dtype).expand(1, sequence, 3, 3).clone()
    selected_v = payload["viewmats"].index_select(0, frame_ids).to(q.dtype).unsqueeze(0)
    selected_k = payload["intrinsic"].index_select(0, frame_ids).to(q.dtype).unsqueeze(0)
    views = views.index_copy(1, positions, selected_v)
    intrinsic = intrinsic.index_copy(1, positions, selected_k)
    qs, ks, vs, restore = prope_qkv(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        viewmats=views,
        Ks=intrinsic,
    )
    return (qs[0].transpose(0, 1), ks[0].transpose(0, 1), vs[0].transpose(0, 1), restore)

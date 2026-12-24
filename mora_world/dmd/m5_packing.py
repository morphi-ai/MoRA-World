import torch


def double_stream_packed(packed, frames, rows, reference_rows):
    """Append noisy video with identical native position IDs; retain one prefix."""
    images = packed["img_pos"]
    if images.numel() != frames * rows + reference_rows:
        raise ValueError("Expected one anchor and canonical video positions")
    video = images[reference_rows:]
    used = int(video[-1]) + 1
    if not torch.equal(video, torch.arange(used - frames * rows, used, device=video.device)):
        raise ValueError("Video must be the contiguous packed suffix")
    total = used + frames * rows
    aligned = ((total + 63) // 64) * 64
    shape = list(packed["img_position_ids"].shape)
    shape[1] = aligned
    positions = packed["img_position_ids"].new_zeros(shape)
    positions[:, :used] = packed["img_position_ids"][:, :used]
    positions[:, used:total] = packed["img_position_ids"].index_select(1, video)
    tags = packed["token_tags"].new_full((aligned,), -1)
    tags[:used] = packed["token_tags"][:used]
    tags[used:total] = packed["token_tags"].index_select(0, video)
    return {
        **packed,
        "img_pos": torch.cat((images, torch.arange(used, total, device=video.device))),
        "img_position_ids": positions,
        "token_tags": tags,
        "seq_len": aligned,
        "cu_seqlens": torch.tensor([0, total, aligned], dtype=torch.int32, device=video.device),
    }

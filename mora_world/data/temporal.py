from __future__ import annotations

import torch

H3_FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)
H3_ACTION_DIM = 52
H3_MAX_ACTIONS_PER_TOKEN = 4


def h3_video_latent_frames(num_frames: int) -> int:
    if num_frames > 0 and num_frames % 17 == 0:
        return num_frames // 17 * 5
    if num_frames < 5 or num_frames % 17 != 5:
        raise ValueError(f"MiniMax-H3 num_frames must be 17n or 17n+5, got {num_frames}")
    return ((num_frames - 5) // 17) * 5 + 2


def h3_temporal_groups(num_frames: int) -> list[tuple[int, int]]:
    """Return causal source-frame intervals [start, end) for every H3 latent frame."""
    latent_frames = h3_video_latent_frames(num_frames)
    groups: list[tuple[int, int]] = []
    cursor = 0
    for token_index in range(latent_frames):
        span = H3_FRAMES_PER_TOKEN[token_index % len(H3_FRAMES_PER_TOKEN)]
        groups.append((cursor, cursor + span))
        cursor += span
    if cursor != num_frames:
        raise RuntimeError(f"H3 temporal grouping covered {cursor} frames, expected {num_frames}")
    return groups


def h3_camera_frame_indices(num_frames: int, *, causal: bool = True) -> torch.Tensor:
    groups = h3_temporal_groups(num_frames)
    if causal:
        indices = [end - 1 for _, end in groups]
    else:
        indices = [(start + end - 1) // 2 for start, end in groups]
    return torch.tensor(indices, dtype=torch.long)


def group_h3_actions(
    action: torch.Tensor,
    *,
    num_frames: int,
    action_dim: int = H3_ACTION_DIM,
    max_actions_per_token: int = H3_MAX_ACTIONS_PER_TOKEN,
) -> torch.Tensor:
    """Pack frame transitions into H3's non-uniform causal latent-frame groups.

    Output is [latent_T, max_actions_per_token * action_dim + 1]. The last value is
    the normalized number of valid transitions. Every one of the T-1 input
    transitions appears exactly once; the first latent token has no incoming action.
    """
    action = torch.as_tensor(action)
    if action.ndim != 2 or action.shape[1] != action_dim:
        raise ValueError(f"action must be [T-1,{action_dim}], got {tuple(action.shape)}")
    if action.shape[0] != num_frames - 1:
        raise ValueError(f"action length must be num_frames-1={num_frames - 1}, got {action.shape[0]}")
    groups = h3_temporal_groups(num_frames)
    packed = action.new_zeros((len(groups), max_actions_per_token * action_dim + 1))
    previous_end_frame = 0
    consumed: list[int] = []
    for token_index, (_, end_frame) in enumerate(groups):
        if token_index == 0:
            previous_end_frame = end_frame - 1
            continue
        current_end_frame = end_frame - 1
        transition_start = previous_end_frame
        transition_end = current_end_frame
        chunk = action[transition_start:transition_end]
        if chunk.shape[0] > max_actions_per_token:
            raise RuntimeError(
                f"H3 token {token_index} needs {chunk.shape[0]} actions, max={max_actions_per_token}"
            )
        packed[token_index, : chunk.numel()] = chunk.reshape(-1)
        packed[token_index, -1] = float(chunk.shape[0]) / float(max_actions_per_token)
        consumed.extend(range(transition_start, transition_end))
        previous_end_frame = current_end_frame
    if consumed != list(range(num_frames - 1)):
        raise RuntimeError("H3 action grouping did not consume every transition exactly once")
    return packed

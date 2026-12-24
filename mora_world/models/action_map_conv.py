"""Direct RGB control on the H3 patch grid, without extra attention rows."""

import torch
from torch import nn
from torch.nn import functional as F

from mora_world.data.temporal import H3_FRAMES_PER_TOKEN


def group_rgb(rgb, frames):
    """Map [3,F,H,W] to [T,12,H,W] before any history or chunk slicing."""
    if rgb.ndim != 4 or rgb.shape[0] != 3 or any(d % 32 for d in rgb.shape[-2:]):
        raise ValueError("Expected RGB controls [3,F,H,W] with H and W divisible by 32")
    spans = [H3_FRAMES_PER_TOKEN[i % len(H3_FRAMES_PER_TOKEN)] for i in range(frames)]
    if sum(spans) != rgb.shape[1]:
        raise ValueError(f"Expected {sum(spans)} RGB control frames for {frames} video latents")
    groups = rgb.transpose(0, 1).split(spans)
    return torch.stack([g.expand(4, -1, -1, -1) for g in groups]).flatten(1, 2)


class ActionMapConv3d(nn.Module):
    """Add a spatial residual for each temporal group on the native H3 patch grid."""

    def __init__(self, hidden_size):
        super().__init__()
        self.input = nn.Conv3d(12 * 16**2, hidden_size, (1, 2, 2), stride=(1, 2, 2))
        self.conv1 = nn.Conv3d(hidden_size, hidden_size, (1, 3, 3), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(hidden_size, hidden_size, (1, 3, 3), padding=(0, 1, 1))
        for layer in (self.input, self.conv2):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, rgb, latent_shape):
        frames, height, width = latent_shape
        if rgb.shape != (frames, 12, 16 * height, 16 * width):
            raise ValueError(f"Action map groups do not match video grid {latent_shape}")
        pixels = F.pixel_unshuffle(rgb.to(self.input.weight), 16)
        hidden = self.input(pixels.transpose(0, 1).unsqueeze(0))
        hidden = hidden + self.conv2(F.relu(self.conv1(hidden)))
        return hidden[0].permute(1, 2, 3, 0).reshape(-1, hidden.shape[1])

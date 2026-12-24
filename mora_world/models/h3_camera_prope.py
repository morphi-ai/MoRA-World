import torch

WAN_FIXED_FX = 969.6969696969696 / (960.0 * 2.0)
WAN_FIXED_FY = 969.6969696969696 / (540.0 * 2.0)


def fixed_focal_K(reference: torch.Tensor) -> torch.Tensor:
    """Return the normalized focal-only K with ``reference`` shape."""
    if tuple(reference.shape[-2:]) != (3, 3):
        raise ValueError("K reference must end in [3,3]")
    output = torch.zeros_like(reference)
    output[..., 0, 0] = WAN_FIXED_FX
    output[..., 1, 1] = WAN_FIXED_FY
    output[..., 2, 2] = 1.0
    return output

"""SGF+ 1000-point FlowMatchScheduler lookup, in sigma rather than H3 t."""

import torch


def lookup_sigma(requested_sigma, shift):
    raw = torch.linspace(1.0, 0.0, 1001, device=requested_sigma.device)[:-1]
    sigmas = shift * raw / (1 + (shift - 1) * raw)
    # Match the reference's nearest lookup in timestep (=sigma*1000) units.
    idx = (sigmas[:, None] * 1000 - requested_sigma.reshape(1, -1) * 1000).abs().argmin(0)
    return sigmas[idx].reshape(requested_sigma.shape)

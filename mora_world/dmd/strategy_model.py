"""One shared denoiser for clean KV writes and noisy queries."""

import copy

from torch import nn


class SharedStudent(nn.Module):
    def __init__(self, denoiser):
        nn.Module.__init__(self)
        self.denoiser = denoiser
        self.initialization_report = copy.deepcopy(denoiser.initialization_report)
        self.distill_config = copy.deepcopy(getattr(denoiser, "distill_config", None))
        self.ar_required = getattr(denoiser, "ar_required", False)
        self.shared_context_parameters = True
        assert "memory" not in self._modules
        assert len(list(self.parameters())) == len(list(denoiser.parameters()))

    @property
    def backbone(self):
        return self.denoiser.backbone

    @property
    def condition_adapter(self):
        return self.denoiser.condition_adapter

    def forward(self, *args, **kwargs):
        return self.denoiser(*args, **kwargs)

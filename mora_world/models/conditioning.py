"""Action AdaLN, visual controls and H3 PRoPE."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from mora_world.models.action_adaln_default import ActionAdaLNDefault
from mora_world.models.action_map_conv import ActionMapConv3d

CONV3D = "actionmap_dense_convadapter"


@dataclass(frozen=True)
class ConditionModes:
    action: str
    action_map: str
    camera: str
    action_mode: str = "full"
    action_map_mode: str = "full"
    camera_mode: str = "full"

    def __post_init__(self):
        if self.action != "adaln_default" or self.camera != "h3_prope":
            raise ValueError("Expected adaln_default and h3_prope")
        if self.action_map not in ("actionmap_reference", "actionmap_reference_2fps", CONV3D):
            raise ValueError("Expected Conv3D or full/2 fps visual references")
        if (self.action_mode, self.action_map_mode, self.camera_mode) != ("full",) * 3:
            raise ValueError("Conditioning requires full mode")

    @property
    def uses_conv3d(self):
        return self.action_map == CONV3D

    @property
    def action_map_reference_fps(self):
        return 2 if self.action_map_uses_sparse_reference else None

    @property
    def action_map_uses_sparse_reference(self):
        return self.action_map == "actionmap_reference_2fps"

    def as_dict(self):
        return asdict(self)


def resolve_condition_modes(config, *, scope="training"):
    return ConditionModes(
        **config["conditions"],
        **{k: config.get(k, "full") for k in ("action_mode", "action_map_mode", "camera_mode")},
    )


class H3ConditionFusionAdapter(nn.Module):
    """Encode four 52-dimensional actions and their valid count per temporal group."""

    ACTION_GROUP_DIM = 4 * 52 + 1

    def __init__(self, hidden_size, num_layers, modes, *, action_adaln_default=None):
        super().__init__()
        self.modes = modes
        self.action_default = ActionAdaLNDefault(hidden_size, num_layers, action_adaln_default)
        if modes.uses_conv3d:
            self.action_map_dense_convadapter = ActionMapConv3d(hidden_size)

    def action_default_embeddings(self, conditions):
        if conditions.get("action_valid", True) is False:
            if conditions.get("action_groups") is not None:
                raise ValueError("Missing-action samples must not provide synthetic action_groups")
            # Count=0 is the existing explicit invalid-action mask, distinct from
            # a real zero-motion action (whose group count remains positive).
            # Keep the graph connected for distributed mixed-route training.
            weight = self.action_default.encoder[0].weight
            groups = weight.new_zeros((int(conditions["latent_shape"][0]), self.ACTION_GROUP_DIM))
        else:
            groups = torch.as_tensor(conditions["action_groups"])
        return self.action_default.encode(groups)

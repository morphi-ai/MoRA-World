"""Dataset construction for the 158-frame reference readers."""

from pathlib import Path
from typing import Any

from mora_world.data.unified_dataset import UnifiedRobotDataset


def parse_sources(value: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if value is None:
        return None
    raw = list(value) if isinstance(value, (list, tuple)) else str(value).split(",")
    result = [str(item).strip() for item in raw if str(item).strip()]
    if not result or any(item.lower() in ("all", "none") for item in result):
        return None
    return list(dict.fromkeys(result))


def build_dataset(config: dict[str, Any], metadata: Path, load_keys: list[str]) -> UnifiedRobotDataset:
    model, data = config["model"], config.get("data", {})
    # Camera conditioning uses absolute camera-to-world poses.
    absolute_camera = "camera" in load_keys
    return UnifiedRobotDataset(
        metadata_path=metadata,
        load_keys=tuple(load_keys),
        sources=None,
        num_frames=int(model["num_frames"]),
        height=int(model["height"]),
        width=int(model["width"]),
        action_dim=52,
        zero_first_yaw=not absolute_camera,
        relativize_pose=not absolute_camera,
        default_x_fov=float(data.get("default_x_fov", 90.0)),
        default_xi=float(data.get("default_xi", 0.0)),
        force_default_fov=bool(data.get("force_default_fov", False)),
        resize=True,
        resize_mode="stretch",
        intrinsic_source_hw_by_source=data.get("intrinsic_source_hw_by_source"),
        strict_action_map_source_size=bool(data.get("strict_action_map_source_size", False)),
        strict_action_map_resize_mode=bool(data.get("strict_action_map_resize_mode", True)),
        compact_window_index=False,
        action_mean=data.get("action_mean", 0.0),
        action_std=data.get("action_std", 1.0),
    )

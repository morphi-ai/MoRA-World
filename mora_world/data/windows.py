"""Read cached single-view clips with action maps and camera poses."""

from types import SimpleNamespace

import numpy as np
import torch

from mora_world.config import normalize_config
from mora_world.data.action_map_io import retryable_action_map_open
from mora_world.data.stage2_data import Stage2InputAssembler
from mora_world.data.window_condition_stream_io import io_slot, retry_remote_io


class WindowAssembler(Stage2InputAssembler):
    def _load_online_sample(self, record):
        if self.online_dataset.strict_action_map_source_size:
            return super()._load_online_sample(record)
        # RGB supervision, first-frame anchor and prompt already came from the
        # validated caches. Only numeric conditions and action-map pixels are
        # consumed here; never decode the source RGB just to retrieve metadata.
        dataset = self.online_dataset
        start, end = dataset._window(record)
        sample = dict(
            source=str(record.get("source", "")),
            video_id=dataset._video_id(record),
            fps=float(record.get("fps", 16.0)),
        )
        avails = {}
        if "action_map" in dataset.load_keys:
            path = record.get("action_map")
            if path in (None, "", "None"):
                raise KeyError("Cached training still requires an action_map path")

            def read_action_map():
                with io_slot(), retryable_action_map_open(path):
                    return dataset._read_action_map(path, start, end, record)

            action_map, _, avail, _, _ = retry_remote_io(
                read_action_map,
                path=path,
                description="action-map window read",
            )
            expected = (3, self.train_num_frames, int(self.model["height"]), int(self.model["width"]))
            if action_map.shape != expected:
                raise ValueError(f"Bad action_map shape: {action_map.shape}, expected {expected}")
            sample["action_map"] = action_map.astype(np.float32, copy=False)
            avails["action_map"] = avail
        if "camera" in dataset.load_keys:
            source_hw = dataset.intrinsic_source_hw_by_source.get(sample["source"], record.get("source_hw"))
            if source_hw is None:
                raise ValueError(f"Missing configured source resolution for {sample['source']}")
            # Reuse the pose conversion/window/padding semantics. The generic
            # reader's K/FOV outputs are not used by camera_payload(), which
            # constructs fixed K; supplying the known size avoids any RGB read.
            pose, x_fov, xi, avail, intrinsic = dataset._load_camera(record, start, end, source_hw=source_hw)
            sample.update(camera=pose, x_fov=np.float32(x_fov), xi=np.float32(xi))
            if intrinsic is not None:
                sample["intrinsic"] = intrinsic.astype(np.float32, copy=False)
            if avail is not None:
                avails["camera"] = avail
        if "action" in dataset.load_keys:
            if record.get("action") in (None, "", "None"):
                sample["action"] = np.zeros((self.train_num_frames - 1, dataset.action_dim), dtype=np.float32)
            else:
                sample["action"], avails["action"] = dataset._load_action(record, start, end)
        if len(set(avails.values())) > 1:
            raise ValueError(f"Cached training condition lengths differ: {avails}")
        return sample

    def build_inputs_from_window(self, window, pipe, device):
        inputs, provenance = super().build_inputs_from_window(window, pipe, device)
        provenance["index"] = int(provenance["index"])
        provenance["initialization_profile"] = (
            "conv3d" if self.condition_modes.uses_conv3d else "aligned_actionmap_reference"
        )
        return inputs, provenance


def make_assembler(config, *, metadata=None, sources=None):
    config = normalize_config(config)
    return WindowAssembler(
        config,
        metadata_path=metadata or config["stage2"]["metadata"],
        sources=sources,
        cache_modalities=config["stage2"]["cache_modalities"],
        verify_manifest_hash=False,
    )


def packed_pipe(device):
    return SimpleNamespace(device=torch.device(device), torch_dtype=torch.bfloat16)

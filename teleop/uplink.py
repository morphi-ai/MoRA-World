"""One local, bounded PICO uplink. No device discovery, shell or persistent raw log."""

import json
import socket
import time

import numpy as np

from .head_camera import head_transform
from .motion_filter import valid_hand


class Uplink:
    """Keep only the most recent complete, coherent observation."""

    def __init__(self):
        self._sample = None

    def snapshot(self):
        return self._sample

    def push(self, packet):
        try:
            if not isinstance(packet, dict):
                return False
            t = float(packet["t_mono_ns"]) / 1e9
            if not np.isfinite(t) or t < 0 or (self._sample and t <= self._sample["t"]):
                return False
            inputs, tracked, pose = [], [], []
            for side in ("left", "right"):
                hand = packet[side]
                if not isinstance(hand, dict) or hand.get("valid", True) is not True:
                    return False
                xyz, rot = hand["xyz_m"], hand["rotation_6d"]
                if len(xyz) != 3 or len(rot) != 6:
                    return False
                row = np.array([*xyz, *rot, hand.get("gripper", 1)], np.float32)
                if not valid_hand(row) or not 0 <= row[9] <= 1:
                    return False
                values = hand.get("in", {})
                if not isinstance(values, dict):
                    return False
                controls = {k: float(values.get(k, -1)) for k in ("g", "t")}
                if not all(-1 <= v <= 1 for v in controls.values()):
                    return False
                controls.update({k: values.get(k) is True for k in ("gb", "tb")})
                inputs.append(controls)
                tracked.append(hand.get("tracked", True) is True)
                pose.extend(row)
            frame = packet.get("frame", "world")
            head = packet.get("head")
            if head_transform(head, frame) is None:
                head = None
            buttons = packet.get("buttons", {})
            if not isinstance(buttons, dict):
                return False
            self._sample = {
                "t": t,
                "pose": np.array(pose, np.float32),
                "frame": frame,
                "head": head,
                "inputs": inputs,
                "tracked": tracked,
                "seq": packet.get("seq"),
                "buttons": {k for k in ("a", "b", "y") if buttons.get(k) is True},
            }
            return True
        except (KeyError, TypeError, ValueError, OverflowError):
            return False


def read_message(stream, limit=16384):
    line = stream.readline(limit + 1)
    if not line or len(line) > limit or not line.endswith(b"\n"):
        raise ValueError("Missing, truncated or oversized message")
    try:
        data = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Malformed JSON message") from exc
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    return data


def headset(port):
    """Accept one USB-forwarded TCP connection. A fresh press starts each session."""
    with socket.create_server(("127.0.0.1", port), backlog=1) as server:
        print(f"Listening on 127.0.0.1:{port}. Press A to align and start.", flush=True)
        sock, _ = server.accept()
        with sock, sock.makefile("rb") as stream:
            sock.settimeout(10)
            while True:
                packet = read_message(stream)
                if (
                    packet.get("type") != "eef_action"
                    or packet.get("frame") != "world"
                    or packet.get("schema_version") != "quest_eef_action.v1"
                ):
                    raise ValueError("Unsupported PICO packet")
                yield packet


def transform(x, y, z, angle):
    c, s = np.cos(angle), np.sin(angle)
    return {"xyz_m": [x, y, z], "rotation_6d": [c, 0, -s, 0, 1, 0]}


def hand(sign, reach, lift, grip):
    return {
        **transform(
            sign * (0.24 - 0.135 * reach),
            1.1 + 0.07 * reach + 0.12 * lift,
            0.4 + 0.025 * reach,
            -sign * 0.4 * reach,
        ),
        "valid": True,
        "tracked": True,
        "gripper": 1 - grip,
        "in": {"g": 1, "t": grip},
    }


def synthetic(realtime=False):
    """A deterministic reach, grasp and lift. No captured device data."""
    start = time.monotonic()
    for i in range(72 * 7):
        t = i / 72
        if realtime:
            time.sleep(max(0, start + t - time.monotonic()))
        phase = min(t / 6.25, 1)
        reach = (1 - np.cos(np.pi * min(phase * 3, 1))) / 2
        lift = (1 - np.cos(np.pi * np.clip((phase - 0.53) * 3.3, 0, 1))) / 2
        grip = float(np.clip((phase - 0.34) * 7, 0, 1))

        yield {
            "type": "eef_action",
            "schema_version": "quest_eef_action.v1",
            "frame": "world",
            "t_mono_ns": round(t * 1e9),
            "seq": i,
            "buttons": {"a": i == 0},
            "head": transform(
                0.05 * np.sin(phase * 5), 1.6, 0, 0.07 * np.sin(phase * 5)
            ),
            "left": hand(-1, reach, lift, grip),
            "right": hand(1, reach, lift, grip),
        }

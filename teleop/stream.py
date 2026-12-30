"""Local TCP relay and single-session geometry server. See docs/protocol.md."""

import json
import math
import socket
import struct
import subprocess
import threading
import time
from contextlib import ExitStack, closing
from fractions import Fraction
from itertools import chain

import av

from .clip import board, projection
from .head_camera import valid_transform
from .session import FPS, HOME, commands, initial_pose
from .uplink import Uplink, read_message

META = 1 << 31
LIMIT = 8 * 1024 * 1024


def send_json(sock, message):
    sock.sendall(
        json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    )


def receive(stream, sink):
    """Only H.264 goes to the output. Discard service-specific metadata."""
    count = 0
    while True:
        prefix = stream.read(4)
        if not prefix:
            return count
        if len(prefix) != 4:
            raise ValueError("Incomplete video header")
        tag = struct.unpack("<I", prefix)[0]
        size = tag & (META - 1)
        if not 0 < size <= LIMIT:
            raise ValueError("Unexpected packet length")
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("Incomplete video packet")
        if not tag & META:
            if not payload.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
                raise ValueError("Expected H.264 Annex B")
            sink.write(payload)
            sink.flush()
            count += 1


def connect(packets, port, case, sink, follow=True):
    """Forward mapped EEFs only, over an explicitly requested local endpoint."""
    # Do not start a remote session before the operator explicitly aligns.
    packets = iter(packets)
    uplink = Uplink()
    for first in packets:
        if not uplink.push(first):
            raise ValueError("Invalid observation before start")
        sample = uplink.snapshot()
        if "y" in sample["buttons"]:
            raise ValueError("Cancelled before alignment")
        if "a" in sample["buttons"] and sample["head"] is not None:
            break
    else:
        raise ValueError("No alignment packet")
    packets = chain((first,), packets)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(60)
        with sock.makefile("rb") as stream, ExitStack() as resources:
            send_json(
                sock,
                {
                    "cmd": "start",
                    "case": case,
                    "seed": 42,
                    "fresh": True,
                    "arm_frame": "camera",
                    "camera_mode": "head" if follow else "dataset",
                    "workspace_radius": 0.35,
                    "lookahead": 0.0,
                    "record_conditions": False,
                },
            )
            header = read_message(stream, 65536)
            if "error" in header or header.get("case") != case or "eef0" not in header:
                raise ValueError("Service rejected the scene or returned no anchor")
            if follow and (
                header.get("camera_protocol") != 1
                or header.get("camera_mode") != "head"
            ):
                raise ValueError(
                    "Service lacks head tracking support. Try --fixed-camera."
                )
            if not str(header.get("codec", "")).startswith("avc1"):
                raise ValueError("Expected an H.264 service")
            home = initial_pose(header["eef0"])
            player = None
            if sink is None:
                fps = float(header.get("fps", FPS))
                if not 1 <= fps <= 240:
                    raise ValueError("Invalid service playback rate")
                player = resources.enter_context(
                    subprocess.Popen(
                        [
                            "ffplay",
                            "-autoexit",
                            "-v",
                            "error",
                            "-flags",
                            "low_delay",
                            "-probesize",
                            "8192",
                            "-analyzeduration",
                            "0",
                            "-f",
                            "h264",
                            "-framerate",
                            str(fps),
                            "-i",
                            "pipe:0",
                        ],
                        stdin=subprocess.PIPE,
                    )
                )
                sink = player.stdin
            result = []

            def receive_loop():
                try:
                    result.append(receive(stream, sink))
                except (ValueError, OSError) as exc:
                    result.append(exc)

            reader = threading.Thread(target=receive_loop, daemon=True)
            # A live headset may take time to align. Paused sessions have no media.
            sock.settimeout(None)
            reader.start()
            try:

                def control(cmd):
                    send_json(sock, {"cmd": cmd})

                for seq, frame in enumerate(commands(packets, home, follow, control)):
                    if result:
                        break
                    message = {
                        "seq": seq,
                        "t": time.time(),
                        "source_t": frame.t,
                        "p": frame.pose.tolist(),
                    }
                    if follow:
                        message["camera"] = frame.camera.tolist()
                    send_json(sock, message)
            finally:
                try:
                    sock.shutdown(socket.SHUT_WR)
                    reader.join(3)
                finally:
                    if reader.is_alive():
                        sock.shutdown(socket.SHUT_RDWR)
                        reader.join(2)
            if not result:
                raise TimeoutError("Service did not finish the session")
            if isinstance(result[0], Exception):
                raise result[0]
            if not result[0]:
                raise ValueError("No video frames received")
            if player is not None:
                sink.close()
                if player.wait(timeout=10):
                    raise ValueError("ffplay exited with an error")
            return result[0]


def preview_session(sock):
    """Reference backend. Render controls on CPU, without model weights or recordings."""
    with sock.makefile("rb") as reader:
        start = read_message(reader)
        if start.get("cmd") != "start" or start.get("case") != 1:
            send_json(sock, {"error": "Preview supports case 1"})
            return
        send_json(
            sock,
            {
                "case": 1,
                "w": 832,
                "h": 480,
                "fps": FPS,
                "codec": "avc1.42C01E",
                "eef0": HOME.tolist(),
                "camera_mode": start.get("camera_mode"),
                "camera_protocol": 1,
            },
        )
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 832, 480
        encoder.pix_fmt = "yuv420p"
        encoder.framerate = Fraction(FPS, 1)
        encoder.time_base = Fraction(1, FPS)
        encoder.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "profile": "baseline",
            "x264-params": "force-cfr=1",
            "threads": "1",
        }
        image = board()
        next_time = 0.0
        index = 0
        paused = False

        def publish(packets):
            for packet in packets:
                body = bytes(packet)
                sock.sendall(struct.pack("<I", len(body)) + body)

        while reader.peek(1):
            msg = read_message(reader)
            if "cmd" in msg:
                if msg["cmd"] in ("pause", "resume"):
                    paused = msg["cmd"] == "pause"
                continue
            if "ping" in msg:
                body = json.dumps({"pong": msg["ping"]}).encode()
                sock.sendall(struct.pack("<I", META | len(body)) + body)
                continue
            if paused or "p" not in msg:
                continue
            t = float(msg.get("source_t", msg.get("t", 0)))
            if not math.isfinite(t):
                raise ValueError("Invalid device time")
            if t + 1e-8 < next_time:
                continue
            if "camera" in msg and not valid_transform(msg["camera"]):
                raise ValueError("Invalid camera pose")
            pose = initial_pose(msg["p"])
            frame = av.VideoFrame.from_image(projection(image, pose))
            frame.pts = index
            publish(encoder.encode(frame))
            index += 1
            next_time = max(t, next_time + 1 / FPS)
        publish(encoder.encode(None))


def serve(port):
    with socket.create_server(("127.0.0.1", port), backlog=1) as listener:
        print(
            f"Geometry preview on 127.0.0.1:{port}. Waiting for one client.", flush=True
        )
        with closing(listener.accept()[0]) as sock:
            preview_session(sock)

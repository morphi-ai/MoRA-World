"""Capture PICO input or exercise the teleoperation pipeline with synthetic poses."""

import argparse
import os
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path

from .clip import export, scene
from .session import commands
from .stream import connect, serve
from .uplink import headset, synthetic


def port(text):
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("Expected a port in 1..65535")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, description in (
        ("demo", "Export synthetic poses"),
        ("capture", "Export a headset clip"),
        ("stream", "Send controls and receive H.264"),
        ("preview-server", "Serve a CPU projection"),
    ):
        cmd = sub.add_parser(name, help=description)
        if name in ("demo", "capture"):
            cmd.add_argument(
                "--output", type=Path, required=True, help="New clip directory"
            )
            cmd.add_argument(
                "--scene", type=Path, help="Seed image and calibration directory"
            )
        if name != "preview-server":
            cmd.add_argument(
                "--fixed-camera", action="store_true", help="Disable head-follow"
            )
        if name in ("stream", "capture"):
            cmd.add_argument("--uplink-port", type=port, default=19001)
        if name in ("preview-server", "stream"):
            cmd.add_argument(
                "--port", type=port, default=18903, help="Loopback service port"
            )
        if name == "stream":
            cmd.add_argument("--case", type=int, default=1)
            cmd.add_argument(
                "--synthetic",
                action="store_true",
                help="Use generated controls instead of a headset",
            )
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument(
                "--play", action="store_true", help="Display via ffplay without saving"
            )
            group.add_argument("--video", type=Path, help="New H.264 file")
    args = parser.parse_args(argv)
    try:
        if args.mode == "preview-server":
            serve(args.port)
            return
        if args.mode == "stream":
            if not args.synthetic and args.port == args.uplink_port:
                parser.error("Choose different service and uplink ports")
            source = (
                synthetic(realtime=True)
                if args.synthetic
                else headset(args.uplink_port)
            )
            with (
                closing(source),
                (
                    nullcontext(None)
                    if args.play
                    else open(
                        args.video,
                        "xb",
                        opener=lambda path, flags: os.open(path, flags, 0o600),
                    )
                ) as sink,
            ):
                count = connect(
                    source, args.port, args.case, sink, not args.fixed_camera
                )
            print(f"Received {count} access units.")
            return
        home, k, image, prompt = scene(args.scene)
        with closing(
            synthetic() if args.mode == "demo" else headset(args.uplink_port)
        ) as source:
            export(
                args.output,
                commands(source, home, not args.fixed_camera),
                k,
                image,
                prompt,
            )
        print(
            f"Clip ready. Open {args.output / 'preview.mp4'} to inspect the controls."
        )
    except KeyboardInterrupt:
        parser.exit(130, "Session interrupted.\n")
    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
    ) as exc:
        parser.exit(1, f"teleop: {exc}\n")


if __name__ == "__main__":
    main()

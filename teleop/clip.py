"""Write a single-view Conv3D conditioning clip and a separate diagnostic view."""

from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .action_codec import poses_to_deltas, rot6d_to_matrix
from .session import FPS, FRAMES, HOME, initial_pose, window

SIZE = (832, 480)
K = np.array([[600, 0, 416], [0, 600, 240], [0, 0, 1]], np.float32)


def board():
    image = Image.new("RGB", SIZE, "#101b24")
    draw = ImageDraw.Draw(image)
    for x in range(0, 832, 32):
        draw.line((x, 0, x, 480), fill="#1e303a")
    for y in range(0, 480, 32):
        draw.line((0, y, 832, y), fill="#1e303a")
    draw.rounded_rectangle(
        (350, 231, 482, 309), radius=12, fill="#bc6d37", outline="#ffc890", width=3
    )
    draw.line((416, 232, 416, 308), fill="#ffc890", width=9)
    return image


def scene(folder=None):
    if folder is None:
        return HOME, K, board(), "An orange parcel lies on a dark gridded surface."
    home = initial_pose(np.load(folder / "eef0.npy", allow_pickle=False))
    intrinsics = np.load(folder / "intrinsics.npy", allow_pickle=False).astype(
        np.float32
    )
    if (
        intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or min(intrinsics[0, 0], intrinsics[1, 1]) <= 10
        or not np.allclose(intrinsics[2], [0, 0, 1])
    ):
        raise ValueError("Expected a pixel-space pinhole matrix")
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    with Image.open(folder / "start.png") as source:
        if not prompt or source.size != SIZE:
            raise ValueError("Supply a prompt and a matching 832 x 480 PNG")
        image = source.convert("RGB")
    return home, intrinsics, image, prompt


def projection(image, pose, intrinsics=K):
    """Human-readable overlay only. The model uses the official action-map renderer."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for i, color, label in ((0, "#62ebbe", "L"), (10, "#ff8b85", "R")):
        p = pose[i : i + 3]
        r = rot6d_to_matrix(pose[i + 3 : i + 9])
        pts = np.vstack([p, p + 0.055 * r.T]) @ intrinsics.T
        if np.any(pts[:, 2] < 0.01):
            continue
        uv = pts[:, :2] / pts[:, 2:]
        x, y = uv[0]
        if not (0 <= x < 832 and 0 <= y < 480):
            continue
        radius = 17 + 15 * pose[i + 9]
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), outline=color, width=3
        )
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        for endpoint, c in zip(uv[1:], ("#ff6363", "#6cee8a", "#66acff")):
            draw.line((x, y, *endpoint), fill=c, width=3)
        draw.text(
            (x - 12, y + 40),
            label + " " + str(round(100 * pose[i + 9])) + "%",
            fill=color,
        )
    draw.text((20, 18), "TELEOP   /   PROJECTED CONTROLS", fill="white")
    return canvas


def video(path, images):
    with av.open(str(path), mode="w", format="mp4") as out:
        track = out.add_stream("libx264", rate=FPS)
        track.width, track.height = SIZE
        track.pix_fmt = "yuv420p"
        track.options = {"preset": "fast", "crf": "18", "threads": "2"}
        for i, image in enumerate(images):
            frame = av.VideoFrame.from_image(image)
            frame.pts = i
            out.mux(track.encode(frame))
        out.mux(track.encode())


def export(folder: Path, frames, intrinsics, image, prompt):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Choose a new empty output path")
    poses, cameras = window(frames)
    actions = np.zeros_like(poses)
    actions[:-1] = poses_to_deltas(poses)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    np.save(folder / "eef.npy", poses, allow_pickle=False)
    np.save(folder / "action.npy", actions, allow_pickle=False)
    np.savez(folder / "camera.npz", pose=cameras, intrinsics=intrinsics)
    (folder / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    # A repeated seed supplies indexable frames for image-to-video inference.
    # It must never be treated as a ground-truth video for training.
    video(folder / "video.mp4", (image for _ in range(FRAMES)))
    video(folder / "preview.mp4", (projection(image, p, intrinsics) for p in poses))

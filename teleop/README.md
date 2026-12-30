# PICO teleoperation for MoRA-World

Map two PICO controllers and the headset to gripper poses and a moving head camera. Inspect the controls on a laptop, export a single-view clip for the public Conv3D pipeline, or send live commands to a compatible video service.

**Scope.** The included CPU server draws the controls on a static image. The public model accepts the exported clip for offline inference. Real-time neural video requires a separate streaming backend. This example never issues commands to physical robots.

## Try it without a headset

Run commands from the directory containing `teleop/`. Use Python 3.10+ in a virtual environment with PyAV built for libx264. The demo needs no credentials, GPU, model weights, ADB or network service.

```bash
python -m pip install -r teleop/requirements.txt
python -m teleop demo --output runs/demo
python -B -m unittest discover -s teleop/tests -v
```

Open `runs/demo/preview.mp4`. The left and right markers approach the orange parcel, close and rise. Their labels show gripper openness. The parcel stays fixed. This checks projection and input timing, not learned object motion. Use a new output path on each run.

| File | Interpretation |
| --- | --- |
| `eef.npy` | 153 × 20 absolute left and right gripper poses in the current camera |
| `action.npy` | 152 relative actions and one all-zero padding row |
| `camera.npz` | 153 camera-to-session matrices and one pixel-space intrinsic matrix |
| `video.mp4`, `prompt.txt` | Repeated seed frame and its description for image-to-video conditioning |
| `preview.mp4` | Human-readable overlay, excluded from model inputs |

The repeated seed is a convenient inference input. Do not use it as ground-truth training video. For GPU preparation and optional scene calibration, see [MoRA-World handoff](docs/model.md).

## Capture a PICO session

1. Build the [Unity sender](pico/README.md) once. Connect one headset with USB debugging enabled.
2. Run the commands below. Launch the app on the headset. With both controllers tracked, face forward and press **A** once.
3. Move the hands for at least 6.34 seconds of active input. Capture ends automatically at 153 frames sampled at 24 fps. Review `preview.mp4`. Remove the USB forwarding rule when finished.

```bash
adb reverse --no-rebind tcp:19001 tcp:19001
python -m teleop capture --output runs/take-01
adb reverse --remove tcp:19001
```

| Control | Effect |
| --- | --- |
| Right A | Start, re-align from the current pose, or resume |
| Right B | Pause. Paused time is omitted from the clip |
| Left Y | End. An incomplete clip is discarded |
| Side grip | Hold to move that arm. Release before repositioning your hand |
| Index trigger | Close the corresponding gripper |
| Head movement | Move the camera. Add `--fixed-camera` to disable this |

The workspace radius is 35 cm around each alignment pose. After a tracking jump, release and re-engage that hand. If head tracking fails or timestamps jump by more than 250 ms during active control, restart the capture. The controller mapping assumes a tracked, upright user facing the scene at alignment.

## Check live streaming

In two terminals, start the single-session projection server, then send a seven-second synthetic sequence. `--play` needs FFplay. Use `--video runs/stream.h264` instead to write an Annex B stream into an existing directory without displaying it. Raw H.264 carries no container timestamps. Use the negotiated frame rate when importing a recording (24 fps for the CPU preview).

```bash
# Terminal 1
python -m teleop preview-server

# Terminal 2
python -m teleop stream --synthetic --play
```

Restart the server for each new session. For live input, set up USB forwarding as above and omit `--synthetic`. The preview server uses case 1. To use another backend, establish your own authenticated local tunnel and pass its local endpoint with `--port` and a valid `--case`. See [the wire protocol](docs/protocol.md).

## Data handling

The sender and both receivers use loopback. Use a trusted host and a dedicated USB connection. The protocol has no built-in authentication or encryption. Keep the ports private. The tools do not set up SSH, discover devices, install apps, upload images, or persist raw tracking packets. Capture outputs, video and calibration are user data. Keep them outside the source tree. A connected inference service receives mapped commands and can retain them independently.

For troubleshooting, verify that your Python interpreter can import `av`, `numpy` and `PIL`. If the sender cannot connect, check `adb reverse --list` and confirm the same port in Unity and the CLI. If the controls do not respond, check the active OpenXR profile and controller tracking.

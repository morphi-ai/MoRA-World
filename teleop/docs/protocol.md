# Local streaming protocol

The input socket and inference socket serve different purposes. Each accepts one session at a time. Both use loopback. On an untrusted network use an authenticated, encrypted tunnel to a trusted backend.

## Headset to host

Use USB reverse forwarding to host port 19001. The sender publishes newline-delimited UTF-8 JSON, schema `quest_eef_action.v1`. Each message includes `type="eef_action"`, `frame="world"`, `seq`, monotonic `t_mono_ns` and the headset, left controller, right controller and button observations. Each transform carries `xyz_m` and `rotation_6d` in Unity tracking space. Controller input `in.g` is clutch and `in.t` is trigger. Raw observations remain on the local link.

## Host to inference service

The client connects to local port 18903 by default after A. All requests are JSON objects followed by LF. Here is a typical first request.

```json
{"cmd":"start","case":1,"seed":42,"fresh":true,"camera_mode":"head","arm_frame":"camera","workspace_radius":0.35,"lookahead":0.0,"record_conditions":false}
```

Return one JSON line with the same numeric case and both initial poses. An example for the CPU server follows.

```json
{"case":1,"w":832,"h":480,"fps":24,"codec":"avc1.42C01E","camera_mode":"head","camera_protocol":1,"eef0":[-0.22,0.11,0.65,0,0,1,-1,0,0,1,0.22,0.11,0.65,0,0,1,-1,0,0,1]}
```

A service may reject a request with `{"error":"unknown case"}` and close the connection. With `--fixed-camera` the client requests `dataset` mode and omits the camera control. For head mode, acknowledge `camera_protocol=1`. After the header the client sends the following fields.

| Field | Value |
| --- | --- |
| `p` | 20 camera-frame EEF values in the [clip convention](model.md) |
| `t` | Host send time in Unix seconds |
| `source_t` | Active time in seconds since alignment, excluding pauses |
| `seq` | Zero-based session sequence number |
| `camera` | Optional 4 × 4 camera-to-session transform |

Commands `pause`, `resume` and `recenter` use the same `cmd` field. A client half-close signals end of input. Flush video and close the session. Keep initialization within the client's 60-second header timeout.

## Inference service to host

After the one-line reply, send a four-byte little-endian unsigned length followed by a payload. Bit 31 of the length marks JSON metadata. The low 31 bits count payload bytes. The client accepts up to 8 MiB per payload and discards metadata. A video payload carries one H.264 Annex B access unit. Include SPS and PPS with the initial keyframe.

The CPU server validates incoming camera matrices but only draws the camera-relative grippers. It samples the latest available observations at up to 24 fps. It does not move the background, generate object interactions or access model weights.

# Unity sender for PICO 4 Ultra

Source only. Create a fresh Android 3D project. The reference configuration uses Unity 6000.0.66f2, XR Plug-in Management, Input System and OpenXR 1.16.1. Install the Android build tools with Unity.

1. Enable the Input System and the OpenXR loader for Android. Keep **Initialize XR on Startup** enabled. Use the Android ARM64 target, Internet Access **Require** for the TCP socket, and your own application identifier and signing settings.
2. Import `PicoEefActionSender.cs` into `Assets/`. If the installed provider does not supply grip, trigger and button mappings, also import the four files in `OpenXR/`. In Android OpenXR settings select **PICO 4 Ultra Controller Profile** for the Ultra or **PICO 4 Controller Profile** for PICO 4. Avoid duplicate mappings for the same controller.
3. Add the sender component to one active GameObject in a scene included in the build. Keep its default port 19001 and target rate 72 Hz. Build and install on your own headset.
4. Follow the [USB and capture instructions](../README.md#capture-a-pico-session). The output is displayed on the host. The sender contains no in-headset video player.

The component sends Unity tracking-space positions and rotation columns over a USB-forwarded loopback TCP connection while the app is active. It sends button state and tracking flags, never camera pixels, device identifiers or microphone data. The host waits for A before mapping motion to the scene. Quit the app and remove the USB forward after a session.

**Troubleshooting.** If the app connects but no alignment is possible, confirm that the headset and both controllers are tracked and the correct interaction profile is enabled. If the headset sleeps or the cable disconnects, restart the receiver and align again.

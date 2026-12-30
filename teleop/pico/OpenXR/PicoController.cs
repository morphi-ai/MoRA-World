// PicoController.cs
// OpenXR interaction profiles for PICO controllers (XR_BD_controller_interaction).
// Without them the PICO runtime binds the controllers to KHR simple_controller (select +
// menu only: no grip/trigger values, no A/B/X/Y), and it does not accept Oculus Touch.
// Only paths that exist on the PICO 4 / 4 Ultra controllers are suggested: a single
// unsupported path makes the runtime reject the whole profile.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem.Controls;
using UnityEngine.InputSystem.Layouts;
using UnityEngine.InputSystem.XR;
using UnityEngine.Scripting;
using UnityEngine.XR;
using UnityEngine.XR.OpenXR.Features;
using UnityEngine.XR.OpenXR.Input;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace MoraTeleop.OpenXR
{
    [Preserve, InputControlLayout(displayName = "PICO Controller (OpenXR)", commonUsages = new[] { "LeftHand", "RightHand" })]
    public class PicoController : XRControllerWithRumble
    {
        [Preserve, InputControl(aliases = new[] { "Primary2DAxis", "Joystick" }, usage = "Primary2DAxis")] public Vector2Control thumbstick { get; private set; }
        [Preserve, InputControl(usage = "Grip")] public AxisControl grip { get; private set; }
        [Preserve, InputControl(usage = "GripButton")] public ButtonControl gripPressed { get; private set; }
        [Preserve, InputControl(usage = "MenuButton")] public ButtonControl menu { get; private set; }
        [Preserve, InputControl(aliases = new[] { "A", "X" }, usage = "PrimaryButton")] public ButtonControl primaryButton { get; private set; }
        [Preserve, InputControl(aliases = new[] { "B", "Y" }, usage = "SecondaryButton")] public ButtonControl secondaryButton { get; private set; }
        [Preserve, InputControl(usage = "Trigger")] public AxisControl trigger { get; private set; }
        [Preserve, InputControl(usage = "TriggerButton")] public ButtonControl triggerPressed { get; private set; }
        [Preserve, InputControl(aliases = new[] { "joystickClicked" }, usage = "Primary2DAxisClick")] public ButtonControl thumbstickClicked { get; private set; }
        [Preserve, InputControl(offset = 0, aliases = new[] { "device", "gripPose" }, usage = "Device")] public UnityEngine.XR.OpenXR.Input.PoseControl devicePose { get; private set; }
        [Preserve, InputControl(offset = 0, alias = "aimPose", usage = "Pointer")] public UnityEngine.XR.OpenXR.Input.PoseControl pointer { get; private set; }
        [Preserve, InputControl(offset = 28, usage = "IsTracked")] new public ButtonControl isTracked { get; private set; }
        [Preserve, InputControl(offset = 32, usage = "TrackingState")] new public IntegerControl trackingState { get; private set; }
        [Preserve, InputControl(offset = 36, alias = "gripPosition")] new public Vector3Control devicePosition { get; private set; }
        [Preserve, InputControl(offset = 48, alias = "gripOrientation")] new public QuaternionControl deviceRotation { get; private set; }
        [Preserve, InputControl(offset = 96)] public Vector3Control pointerPosition { get; private set; }
        [Preserve, InputControl(offset = 108, alias = "pointerOrientation")] public QuaternionControl pointerRotation { get; private set; }
        [Preserve, InputControl(usage = "Haptic")] public HapticControl haptic { get; private set; }

        protected override void FinishSetup()
        {
            base.FinishSetup();
            thumbstick = GetChildControl<Vector2Control>("thumbstick");
            grip = GetChildControl<AxisControl>("grip");
            gripPressed = GetChildControl<ButtonControl>("gripPressed");
            menu = GetChildControl<ButtonControl>("menu");
            primaryButton = GetChildControl<ButtonControl>("primaryButton");
            secondaryButton = GetChildControl<ButtonControl>("secondaryButton");
            trigger = GetChildControl<AxisControl>("trigger");
            triggerPressed = GetChildControl<ButtonControl>("triggerPressed");
            thumbstickClicked = GetChildControl<ButtonControl>("thumbstickClicked");
            devicePose = GetChildControl<UnityEngine.XR.OpenXR.Input.PoseControl>("devicePose");
            pointer = GetChildControl<UnityEngine.XR.OpenXR.Input.PoseControl>("pointer");
            isTracked = GetChildControl<ButtonControl>("isTracked");
            trackingState = GetChildControl<IntegerControl>("trackingState");
            devicePosition = GetChildControl<Vector3Control>("devicePosition");
            deviceRotation = GetChildControl<QuaternionControl>("deviceRotation");
            pointerPosition = GetChildControl<Vector3Control>("pointerPosition");
            pointerRotation = GetChildControl<QuaternionControl>("pointerRotation");
            haptic = GetChildControl<HapticControl>("haptic");
        }
    }
}

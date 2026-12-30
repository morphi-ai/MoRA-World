// PicoControllerProfileBase.cs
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
    public abstract class PicoControllerProfileBase : OpenXRInteractionFeature
    {
        protected abstract string Profile { get; }
        protected abstract string MapName { get; }
        // must be unique per action set (XR_ERROR_LOCALIZED_NAME_DUPLICATED otherwise)
        protected abstract string LocalizedName { get; }

        protected override void RegisterDeviceLayout()
        {
            UnityEngine.InputSystem.InputSystem.RegisterLayout(typeof(PicoController),
                matches: new InputDeviceMatcher().WithInterface(XRUtilities.InterfaceMatchAnyVersion).WithProduct("^PICO .*Controller OpenXR$"));
        }

        protected override void UnregisterDeviceLayout()
        {
            UnityEngine.InputSystem.InputSystem.RemoveLayout(nameof(PicoController));
        }

        protected override string GetDeviceLayoutName() => nameof(PicoController);

        ActionConfig Act(string name, ActionType type, string usage, params (string path, string user)[] binds)
        {
            var b = new List<ActionBinding>();
            foreach (var (path, user) in binds)
                b.Add(new ActionBinding
                {
                    interactionPath = path,
                    interactionProfileName = Profile,
                    userPaths = user == null ? null : new List<string> { user }
                });
            return new ActionConfig { name = name, localizedName = name, type = type, usages = new List<string> { usage }, bindings = b };
        }

        protected override void RegisterActionMapsWithRuntime()
        {
            string L = UserPaths.leftHand, R = UserPaths.rightHand;
            var map = new ActionMapConfig
            {
                name = MapName,
                localizedName = LocalizedName,
                desiredInteractionProfile = Profile,
                manufacturer = "PICO",
                serialNumber = "",
                deviceInfos = new List<DeviceConfig>
                {
                    new DeviceConfig { characteristics = InputDeviceCharacteristics.HeldInHand | InputDeviceCharacteristics.TrackedDevice | InputDeviceCharacteristics.Controller | InputDeviceCharacteristics.Left, userPath = L },
                    new DeviceConfig { characteristics = InputDeviceCharacteristics.HeldInHand | InputDeviceCharacteristics.TrackedDevice | InputDeviceCharacteristics.Controller | InputDeviceCharacteristics.Right, userPath = R },
                },
                actions = new List<ActionConfig>
                {
                    Act("thumbstick", ActionType.Axis2D, "Primary2DAxis", ("/input/thumbstick", null)),
                    Act("grip", ActionType.Axis1D, "Grip", ("/input/squeeze/value", null)),
                    Act("gripPressed", ActionType.Binary, "GripButton", ("/input/squeeze/value", null)),
                    Act("menu", ActionType.Binary, "MenuButton", ("/input/menu/click", L)),
                    Act("primaryButton", ActionType.Binary, "PrimaryButton", ("/input/x/click", L), ("/input/a/click", R)),
                    Act("secondaryButton", ActionType.Binary, "SecondaryButton", ("/input/y/click", L), ("/input/b/click", R)),
                    Act("trigger", ActionType.Axis1D, "Trigger", ("/input/trigger/value", null)),
                    Act("triggerPressed", ActionType.Binary, "TriggerButton", ("/input/trigger/value", null)),
                    Act("thumbstickClicked", ActionType.Binary, "Primary2DAxisClick", ("/input/thumbstick/click", null)),
                    Act("devicePose", ActionType.Pose, "Device", ("/input/grip/pose", null)),
                    Act("pointer", ActionType.Pose, "Pointer", ("/input/aim/pose", null)),
                    Act("haptic", ActionType.Vibrate, "Haptic", ("/output/haptic", null)),
                }
            };
            AddActionMap(map);
        }
    }
}

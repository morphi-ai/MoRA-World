// Pico4SControllerProfile.cs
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
#if UNITY_EDITOR
    [UnityEditor.XR.OpenXR.Features.OpenXRFeature(UiName = "PICO 4 Ultra Controller Profile",
        BuildTargetGroups = new[] { BuildTargetGroup.Android }, Company = "MoraTeleop",
        Desc = "PICO 4 Ultra controllers via XR_BD_controller_interaction (v2).",
        OpenxrExtensionStrings = "XR_BD_controller_interaction", Version = "0.0.1",
        Category = UnityEditor.XR.OpenXR.Features.FeatureCategory.Interaction, FeatureId = featureId)]
#endif
    public class Pico4SControllerProfile : PicoControllerProfileBase
    {
        public const string featureId = "org.morateleop.openxr.input.pico4s";
        protected override string Profile => "/interaction_profiles/bytedance/pico4s_controller";
        protected override string LocalizedName => "PICO 4 Ultra Controller OpenXR";
        protected override string MapName => "pico4scontroller";
    }
}

// PicoEefActionSender.cs
// Publishes controller poses as "quest_eef_action.v1" JSON lines over TCP.
// In Unity enable OpenXR at startup, attach this to a GameObject, then run
// adb reverse tcp:19001 tcp:19001 on the host before starting the app.

using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.XR;

public class PicoEefActionSender : MonoBehaviour
{
    [Header("Transport")]
    const string host = "127.0.0.1";
    public int port = 19001;
    [Range(24f, 90f)] public float rateHz = 72f;

    // adb reverse only forwards TCP, so poses go out as newline-delimited JSON on a
    // persistent connection. A background thread owns the socket; Update() only hands
    // over the newest packet, so a stalled or missing link never blocks rendering.
    Thread _io;
    volatile bool _run;
    byte[] _latest;
    readonly AutoResetEvent _wake = new AutoResetEvent(false);
    float _nextSend;
    int _seq;
    readonly System.Diagnostics.Stopwatch _clock = new System.Diagnostics.Stopwatch();
    // Wall time of the last packet this process actually handed to the socket. The IO
    // thread uses it to notice a silently dead connection (adb reverse drops it when the
    // headset sleeps or the USB link hiccups) instead of waiting for a TCP error that a
    // half-open socket never raises.
    long _lastSendTicks;
    const int IdleReconnectMs = 3000;

    void Start()
    {
        _clock.Start();
        _run = true;
        _io = new Thread(IoLoop) { IsBackground = true };
        _io.Start();
    }

    void OnDestroy()
    {
        _run = false;
        _wake.Set();
        // Never leave the Unity thread joined to a socket write that outlives play mode.
        try { _io?.Join(500); } catch (ThreadStateException) { }
    }

    void OnApplicationPause(bool paused)
    {
        // Android suspends background work; say so in the log so a dropped stream is easy to
        // attribute (grep "[EefSender] paused" on the device).
        Debug.Log("[EefSender] app " + (paused ? "paused" : "resumed"));
    }

    void IoLoop()
    {
        while (_run)
        {
            try
            {
                using (var c = new TcpClient())
                {
                    c.NoDelay = true;
                    c.SendTimeout = 1000;
                    c.Connect(host, port);
                    Debug.Log("[EefSender] receiver connected");
                    var s = c.GetStream();
                    Interlocked.Exchange(ref _lastSendTicks, DateTime.UtcNow.Ticks);
                    while (_run)
                    {
                        _wake.WaitOne(500);
                        var b = Interlocked.Exchange(ref _latest, null);
                        if (b != null)
                        {
                            s.Write(b, 0, b.Length);
                            s.Flush();
                            Interlocked.Exchange(ref _lastSendTicks, DateTime.UtcNow.Ticks);
                            continue;
                        }
                        // Nothing new to send: prove the socket is still there. A read that
                        // returns 0 means the peer closed; an IOException means it is gone.
                        if (c.Client.Poll(0, SelectMode.SelectRead) && c.Client.Available == 0)
                            throw new IOException("peer closed the link");
                        var idleMs = (DateTime.UtcNow.Ticks - Interlocked.Read(ref _lastSendTicks)) / TimeSpan.TicksPerMillisecond;
                        if (idleMs > IdleReconnectMs)
                        {
                            Debug.LogWarning("[EefSender] no packet for " + idleMs + " ms, reconnecting");
                            break;
                        }
                    }
                }
            }
            catch (Exception e)
            {
                if (_run) { Debug.LogWarning("[EefSender] link: " + e.Message); Thread.Sleep(500); }
            }
        }
    }

    void Update()
    {
        if (Time.unscaledTime < _nextSend) return;
        _nextSend = Time.unscaledTime + 1f / rateHz;
        var head = InputDevices.GetDeviceAtXRNode(XRNode.Head);
        if (!head.isValid ||
            (head.TryGetFeatureValue(CommonUsages.isTracked, out var tracked) && !tracked) ||
            !head.TryGetFeatureValue(CommonUsages.devicePosition, out var hp) ||
            !head.TryGetFeatureValue(CommonUsages.deviceRotation, out var hr)) return;

        string left = SideJson(XRNode.LeftHand);
        string right = SideJson(XRNode.RightHand);
        if (left == null || right == null) return;
        float[] h6 = RotationTo6D(hr);
        string headJson = "{\"xyz_m\":[" + F(hp.x) + "," + F(hp.y) + "," + F(hp.z) + "],\"rotation_6d\":[" +
                          F(h6[0]) + "," + F(h6[1]) + "," + F(h6[2]) + "," + F(h6[3]) + "," + F(h6[4]) + "," + F(h6[5]) + "]}";

        long ns = (long)(_clock.Elapsed.TotalSeconds * 1e9);
        string json = "{\"type\":\"eef_action\",\"schema_version\":\"quest_eef_action.v1\"," +
                      "\"seq\":" + (++_seq) + ",\"t_mono_ns\":" + ns + "," +
                      "\"frame\":\"world\",\"head\":" + headJson + "," +
                      "\"left\":" + left + ",\"right\":" + right + "," +
                      "\"buttons\":" + ButtonsJson() + "}";
        Interlocked.Exchange(ref _latest, Encoding.UTF8.GetBytes(json + "\n"));
        _wake.Set();
    }

    string SideJson(XRNode node)
    {
        var dev = InputDevices.GetDeviceAtXRNode(node);
        if (!dev.isValid) return null;
        if (!dev.TryGetFeatureValue(CommonUsages.devicePosition, out var p)) return null;
        if (!dev.TryGetFeatureValue(CommonUsages.deviceRotation, out var r)) return null;
        bool tracked = dev.TryGetFeatureValue(CommonUsages.isTracked, out var trk) && trk;
        var rel = Matrix4x4.TRS(p, r, Vector3.one);

        // Grip engages the clutch. Trigger controls finger closing.
        bool hasG = dev.TryGetFeatureValue(CommonUsages.grip, out var g);
        bool hasT = dev.TryGetFeatureValue(CommonUsages.trigger, out var t);
        dev.TryGetFeatureValue(CommonUsages.gripButton, out var gb);
        dev.TryGetFeatureValue(CommonUsages.triggerButton, out var tb);
        float grip = hasT ? t : (tb ? 1f : 0f);
        string inputs = "{\"g\":" + F(hasG ? g : -1f) + ",\"t\":" + F(hasT ? t : -1f) +
                        ",\"gb\":" + (gb ? "true" : "false") + ",\"tb\":" + (tb ? "true" : "false") + "}";

        var q = rel.rotation;
        float[] r6 = RotationTo6D(q);
        return "{\"valid\":true,\"tracked\":" + (tracked ? "true" : "false") + "," +
               "\"xyz_m\":[" + F(rel.GetColumn(3).x) + "," + F(rel.GetColumn(3).y) + "," + F(rel.GetColumn(3).z) + "]," +
               "\"rotation_6d\":[" + F(r6[0]) + "," + F(r6[1]) + "," + F(r6[2]) + "," +
                                  F(r6[3]) + "," + F(r6[4]) + "," + F(r6[5]) + "]," +
               "\"gripper\":" + F(1f - grip) + ",\"in\":" + inputs + "}";
    }

    // A/B on the right controller, X/Y on the left: the receiver uses them to
    // start/recenter and pause the stream, so no keyboard is needed.
    static string ButtonsJson()
    {
        var l = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
        var r = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
        return "{\"a\":" + B(r, CommonUsages.primaryButton) + ",\"b\":" + B(r, CommonUsages.secondaryButton) +
               ",\"x\":" + B(l, CommonUsages.primaryButton) + ",\"y\":" + B(l, CommonUsages.secondaryButton) + "}";
    }

    static string B(InputDevice d, InputFeatureUsage<bool> u) =>
        d.isValid && d.TryGetFeatureValue(u, out var v) && v ? "true" : "false";

    static float[] RotationTo6D(Quaternion q)
    {
        var m = Matrix4x4.Rotate(q);
        return new[]
        {
            m.m00, m.m10, m.m20,   // first column
            m.m01, m.m11, m.m21    // second column
        };
    }

    static string F(float v) => v.ToString("0.######", System.Globalization.CultureInfo.InvariantCulture);
}

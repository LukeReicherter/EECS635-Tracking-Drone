"""Fly the Tello from a laptop: Tello camera -> the same int8 CNN that runs on
the ESP32 -> tracker -> controller -> Tello "rc" commands.

A TEST setup only: the project's goal is running the CNN on the ESP32. This
lets the model, the follow behaviour and the gains be tested before the XIAO
is mounted. The tracker / controller / landing rules below are a Python copy
of firmware/components/tracking (tracker.cc, controller.cc, mission.cc) with
the same parameters; keep them in sync.

  # Setup (Mac or Windows, Python 3.10-3.12):
  pip install -r requirements-laptop.txt
  # macOS: allow incoming connections for Python when asked (video is UDP).

  # 1. Connect the laptop to the Tello's WiFi (TELLO-xxxxxx), then:
  python tello_laptop.py                    # video + commands shown, NOT sent
  python tello_laptop.py --fly              # actually flies (press T to take off)
  python tello_laptop.py --fly --record flight1.mp4   # also saves the annotated video

  # Without a Tello (checks the pipeline on a webcam or a video file):
  python tello_laptop.py --source 0
  python tello_laptop.py --source clip.mp4

Keys (click the video window first):
  T      take off (only with --fly)
  L      land
  ESC    EMERGENCY: motors stop instantly (the Tello drops)
  Q      land and quit

Automatic landing: ball lost for 3 s, 60 s flight time, or this program
crashing (the Tello lands by itself 15 s after commands stop).
"""
from __future__ import annotations

import argparse
import math
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import config

try:  # small TFLite runtime (pip install ai-edge-litert) - preferred on a laptop
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # fall back to full TensorFlow
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

TELLO_ADDR = ("192.168.10.1", 8889)


# ---------------------------------------------------------------------------
# Python copies of firmware/components/tracking (same defaults)
# ---------------------------------------------------------------------------
class Tracker:
    """tracker.cc: lock after 3 confident frames, unlock after 4 misses,
    ignore sudden jumps, smooth position and (log) size."""

    def __init__(self, acquire=0.7, release=0.45, hits_needed=3, misses_allowed=4,
                 alpha=0.5, max_jump=0.35):
        self.acquire, self.release = acquire, release
        self.hits_needed, self.misses_allowed = hits_needed, misses_allowed
        self.alpha, self.max_jump = alpha, max_jump
        self.locked, self.x, self.y, self.size = False, 0.5, 0.5, 0.0
        self.time_since_seen = 1e9
        self.hits = self.misses = 0

    def update(self, x, y, w, h, p, dt):
        self.time_since_seen += dt
        size = math.sqrt(max(w * h, 0.0))
        hit = p >= self.acquire
        miss = p < self.release
        if hit and self.locked and math.hypot(x - self.x, y - self.y) > self.max_jump:
            hit = False
        if hit:
            self.hits += 1
            self.misses = 0
            self.time_since_seen = 0.0
            if not self.locked and self.hits == 1:
                self.x, self.y, self.size = x, y, size
            else:
                a = self.alpha
                self.x += a * (x - self.x)
                self.y += a * (y - self.y)
                ls = math.log(max(self.size, 1e-3))
                self.size = math.exp(ls + a * (math.log(max(size, 1e-3)) - ls))
            if self.hits >= self.hits_needed:
                self.locked = True
        else:
            self.hits = 0
            if miss or not self.locked:
                self.misses += 1
            if self.misses >= self.misses_allowed:
                self.locked = False


class Pid:
    """controller.cc Pid: P + clamped I with anti-windup + D on error."""

    def __init__(self, kp, ki, kd, i_limit=0.2):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.reset()

    def reset(self):
        self.integ, self.prev = 0.0, None

    def update(self, err, dt, limit):
        d = (err - self.prev) / dt if self.prev is not None and dt > 0 else 0.0
        self.prev = err
        pd = self.kp * err + self.kd * d
        cand = max(-self.i_limit, min(self.i_limit, self.integ + self.ki * err * dt))
        unsat = pd + cand
        if not (abs(unsat) > limit and (unsat > 0) == (err > 0)):
            self.integ = cand
        return max(-limit, min(limit, pd + self.integ))


def deadband(e, band):
    return 0.0 if abs(e) <= band else (e - band if e > 0 else e + band)


class Controller:
    """controller.cc: image error -> yaw / climb / forward in [-1, 1]."""

    def __init__(self, target_size, target_y=0.5, aggression=1.0):
        # aggression: Params::WithAggression in controller.cc (1.0 = normal)
        a = max(0.1, min(4.0, aggression))
        self.target_size, self.target_y = target_size, target_y
        self.yaw_pid = Pid(1.6 * a, 0.0, 0.08 * a)
        self.climb_pid = Pid(1.2 * a, 0.1 * a, 0.05 * a)
        self.fwd_pid = Pid(0.8 * a, 0.05 * a, 0.05 * a)
        self.max_yaw, self.max_climb, self.max_pitch = (min(1.0, m * a) for m in (0.5, 0.4, 0.3))
        self.slew_per_s, self.fwd_gate_x = 2.0 * a, 0.3
        self.out = [0.0, 0.0, 0.0]  # yaw, climb, pitch
        self.was_tracking = False

    def update(self, t: Tracker, dt):
        target = [0.0, 0.0, 0.0]
        tracking = t.locked and t.size > 0
        if tracking:
            if not self.was_tracking:
                for pid in (self.yaw_pid, self.climb_pid, self.fwd_pid):
                    pid.reset()
            ex = deadband(t.x - 0.5, 0.03)
            ey = deadband(self.target_y - t.y, 0.04)
            es = deadband(math.log(self.target_size / t.size), 0.08)
            gate = max(0.0, min(1.0, 1.0 - abs(t.x - 0.5) / self.fwd_gate_x))
            target = [self.yaw_pid.update(ex, dt, self.max_yaw),
                      self.climb_pid.update(ey, dt, self.max_climb),
                      self.fwd_pid.update(es, dt, self.max_pitch) * gate]
        self.was_tracking = tracking
        step = self.slew_per_s * dt
        self.out = [o + max(-step, min(step, tg - o)) for o, tg in zip(self.out, target)]
        return tracking


# ---------------------------------------------------------------------------
# Model (identical int8 file and input format as the ESP32)
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, path: Path):
        self.interp = Interpreter(model_path=str(path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def predict(self, frame_bgr):
        """Centre square crop -> 96x96 RGB -> int8 (pixel - 128), like the ESP32."""
        H, W = frame_bgr.shape[:2]
        s = min(H, W)
        crop = frame_bgr[(H - s) // 2:(H - s) // 2 + s, (W - s) // 2:(W - s) // 2 + s]
        small = cv2.resize(crop, (config.IMG_W, config.IMG_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.int16) - 128
        self.interp.set_tensor(self.inp["index"], rgb.astype(np.int8)[None])
        self.interp.invoke()
        q = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        scale, zp = self.out["quantization"]
        return (q - zp) * scale  # x, y, w, h, presence (in the square crop)


# ---------------------------------------------------------------------------
# Tello
# ---------------------------------------------------------------------------
class Tello:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 9000))
        self.lock = threading.Lock()

    def request(self, cmd, timeout=5.0):
        with self.lock:
            self.sock.settimeout(0.01)
            try:
                while True:
                    self.sock.recv(1024)  # drop stale replies
            except OSError:
                pass
            self.sock.sendto(cmd.encode(), TELLO_ADDR)
            self.sock.settimeout(timeout)
            try:
                return self.sock.recv(1024).decode(errors="replace").strip()
            except OSError:
                return ""

    def send(self, cmd):
        self.sock.sendto(cmd.encode(), TELLO_ADDR)


class LatestFrame:
    """Reads video in a thread and keeps only the newest frame (no lag build-up)."""

    def __init__(self, source, is_file=False):
        self.cap = cv2.VideoCapture(source)
        self.is_file = is_file
        fps = self.cap.get(cv2.CAP_PROP_FPS) if is_file else 0
        self.period = 1.0 / fps if fps and fps > 0 else 0.0  # play files in real time
        self.frame, self.ok, self.ended, self.running = None, True, False, True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            t0 = time.time()
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                if self.is_file:
                    self.ended = True
                    return
                time.sleep(0.05)
                continue
            self.ok, self.frame = True, f
            if self.period:
                time.sleep(max(0.0, self.period - (time.time() - t0)))

    def stop(self):
        self.running = False
        self.cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly", action="store_true", help="really send takeoff/rc/land (default: watch only)")
    ap.add_argument("--source", help="webcam index or video file instead of the Tello (never flies)")
    ap.add_argument("--model", type=Path, default=config.ROOT / "models/v3/model_int8.tflite")
    ap.add_argument("--target-size", type=float, default=0.15,
                    help="ball size (fraction of the square view) to hold. The Tello camera is wider "
                         "than the ESP32's, so this is smaller than the firmware's 0.25. Bigger = closer.")
    ap.add_argument("--aggression", type=int, default=100,
                    help="%% (100 = normal; higher = faster, harder moves; same as DRONE_AGGRESSION_PCT)")
    ap.add_argument("--rc-scale", type=int, default=100, help="rc value for a full command (lower = gentler)")
    ap.add_argument("--settle", type=float, default=2.0,
                    help="seconds to hover after takeoff before following (commands ramp up from 0)")
    ap.add_argument("--max-flight", type=float, default=60.0)
    ap.add_argument("--lost-land", type=float, default=3.0)
    ap.add_argument("--record", type=Path, help="save the annotated view to this .mp4 (for reports)")
    args = ap.parse_args()

    model = Model(args.model)
    tracker, ctrl = Tracker(), Controller(args.target_size, aggression=args.aggression / 100)
    tello = None
    if args.source is None:
        tello = Tello()
        reply = tello.request("command")
        if reply.lower() != "ok":
            raise SystemExit(f'Tello didn\'t answer "command" (got "{reply}"). '
                             "Is the laptop on the Tello's WiFi?")
        battery = tello.request("battery?")
        print(f"connected, battery {battery}%")
        sr = tello.request("streamon")
        if sr.lower() != "ok":
            raise SystemExit(f'Tello refused "streamon" (got "{sr}"). "Unknown command" means its '
                             "firmware is too old for video: update it with the official Tello "
                             "app on a phone, then retry. Run tello_check.py for details.")
        source = "udp://@0.0.0.0:11111?overrun_nonfatal=1&fifo_size=50000000"
    else:
        args.fly = False
        source = int(args.source) if args.source.isdigit() else args.source
    is_file = isinstance(source, str) and not source.startswith("udp://")
    video = LatestFrame(source, is_file)
    recorder = None
    flying_allowed = args.fly and tello is not None
    print("FLY MODE: press T to take off" if flying_allowed else "WATCH ONLY: commands are shown, not sent")

    flying, takeoff_t, last_t, last_rc_t = False, 0.0, time.time(), 0.0
    status = ""
    while True:
        if video.ended:
            break  # end of a video file
        frame = video.frame
        if frame is None:
            cv2.waitKey(30)
            continue
        now = time.time()
        dt, last_t = max(now - last_t, 1e-3), now
        x, y, w, h, p = model.predict(frame)
        tracker.update(x, y, w, h, p, dt)
        tracking = ctrl.update(tracker, dt)
        yaw, climb, pitch = ctrl.out
        rc_vals = [0, round(pitch * args.rc_scale), round(climb * args.rc_scale), round(yaw * args.rc_scale)]
        rc = "rc " + " ".join(str(max(-100, min(100, v))) for v in rc_vals)

        if flying and now - takeoff_t < args.settle:
            # Hover still after takeoff. Keep the controller at zero so it ramps up
            # gently afterwards instead of firing whatever it built up on the ground.
            ctrl.out, ctrl.was_tracking = [0.0, 0.0, 0.0], False
            rc = "rc 0 0 0 0"
            status = f"settling {args.settle - (now - takeoff_t):.1f}s"
        elif flying and status.startswith("settling"):
            status = ""
        if flying:
            if now - last_rc_t >= 0.05:  # 20 Hz
                tello.send(rc)
                last_rc_t = now
            lost_for = min(tracker.time_since_seen, now - takeoff_t)
            if not tracker.locked and lost_for >= args.lost_land:
                status = "lost the ball -> landing"
            elif now - takeoff_t >= args.max_flight:
                status = "time limit -> landing"
            if status.endswith("landing"):
                print(status)
                tello.send("rc 0 0 0 0")
                tello.request("land", 10)
                flying = False

        # ---- display ----
        H, W = frame.shape[:2]
        s = min(H, W)
        ox, oy = (W - s) // 2, (H - s) // 2
        view = frame.copy()
        cv2.rectangle(view, (ox, oy), (ox + s, oy + s), (0, 255, 255), 1)
        if p > 0.7:
            cv2.rectangle(view, (int(ox + (x - w / 2) * s), int(oy + (y - h / 2) * s)),
                          (int(ox + (x + w / 2) * s), int(oy + (y + h / 2) * s)), (0, 255, 0), 2)
        if tracker.locked:
            cv2.drawMarker(view, (int(ox + tracker.x * s), int(oy + tracker.y * s)), (0, 0, 255),
                           cv2.MARKER_CROSS, 24, 2)
        mode = "FLYING" if flying else ("ready (T)" if flying_allowed else "watch only")
        lines = [f"{mode}   p={p:.2f} {'LOCK' if tracker.locked else '----'}",
                 f"{rc}   (rc 0 fwd up yaw)", status]
        for i, line in enumerate(lines):
            cv2.putText(view, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(view, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("tello tracker", view)
        if args.record:
            if recorder is None:
                recorder = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                           (view.shape[1], view.shape[0]))
            recorder.write(view)

        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):
            key += 32  # caps lock / shift: treat T like t
        if key == 27 and tello is not None:  # ESC
            tello.send("emergency")
            print("EMERGENCY STOP")
            flying = False
            status = "EMERGENCY STOP"
        elif key in (ord("l"), ord("q")) and flying:
            tello.send("rc 0 0 0 0")
            tello.request("land", 10)
            flying, status = False, "landed (key)"
        elif key == ord("t") and flying_allowed and not flying:
            print("taking off...")
            reply = tello.request("takeoff", 20)
            if reply.lower() == "ok":
                flying, takeoff_t, status = True, time.time(), ""
                last_t = time.time()
            else:
                status = f'takeoff failed: "{reply}"'
        if key == ord("q"):
            break

    if tello is not None:
        if flying:
            tello.request("land", 10)
        tello.request("streamoff", 2)
    video.stop()
    if recorder is not None:
        recorder.release()
        print(f"recording saved to {args.record}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

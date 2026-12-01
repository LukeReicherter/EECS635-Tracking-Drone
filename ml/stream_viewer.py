"""Live view of the ESP32 debug stream, plus ESP32 dataset collection.

Flash the firmware with CONFIG_DRONE_DEBUG_STREAM=y, then:
  python stream_viewer.py --port COM5 --save raw/esp32

Shows the camera frame with the centre crop the model sees (yellow) and the
model's prediction (green if presence > threshold). Keys:
  space   save the current full frame to --save (label later with label_tool.py)
  a       toggle auto-save every Nth frame (--auto-every)
  q/esc   quit
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import serial

MAGIC = b"TDF1"
HDR = struct.Struct("<HH5fII")  # after magic


def read_packets(port: serial.Serial):
    buf = b""
    while True:
        buf += port.read(port.in_waiting or 1)
        i = buf.find(MAGIC)
        if i < 0:
            buf = buf[-3:]
            continue
        buf = buf[i:]
        if len(buf) < 4 + HDR.size:
            continue
        w, h, x, y, bw, bh, p, infer_us, n = HDR.unpack_from(buf, 4)
        if n > 200_000 or w > 2000 or h > 2000:  # resync on garbage
            buf = buf[4:]
            continue
        total = 4 + HDR.size + n
        while len(buf) < total:
            buf += port.read(total - len(buf))
        jpg = buf[4 + HDR.size:total]
        buf = buf[total:]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            yield img, (x, y, bw, bh, p), infer_us, jpg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--save", type=Path, default=Path("raw/esp32"))
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--auto-every", type=int, default=10)
    ap.add_argument("--scale", type=int, default=4)
    args = ap.parse_args()

    args.save.mkdir(parents=True, exist_ok=True)
    port = serial.Serial(args.port, 921600, timeout=1)
    auto, k, t_last, fps = False, 0, time.time(), 0.0
    for img, (x, y, bw, bh, p), infer_us, jpg in read_packets(port):
        H, W = img.shape[:2]
        side = min(H, W)
        ox, oy = (W - side) // 2, (H - side) // 2
        s = args.scale
        view = cv2.resize(img, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(view, (ox * s, oy * s), ((ox + side) * s, (oy + side) * s), (0, 255, 255), 1)
        if p > args.thresh:
            x0 = int((ox + (x - bw / 2) * side) * s)
            y0 = int((oy + (y - bh / 2) * side) * s)
            x1 = int((ox + (x + bw / 2) * side) * s)
            y1 = int((oy + (y + bh / 2) * side) * s)
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.drawMarker(view, ((x0 + x1) // 2, (y0 + y1) // 2), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-3)
        t_last = now
        cv2.putText(view, f"p={p:.2f} infer={infer_us / 1000:.1f}ms {fps:.1f}fps"
                    f"{'  AUTO-SAVE' if auto else ''}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255) if auto else (255, 255, 255), 1)
        cv2.imshow("esp32 stream", view)

        k += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") or (auto and k % args.auto_every == 0):
            name = args.save / f"esp_{int(now * 1000)}.jpg"
            name.write_bytes(jpg)
            print(f"saved {name}")
        elif key == ord("a"):
            auto = not auto
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

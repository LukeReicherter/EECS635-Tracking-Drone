"""Live view of the ESP32 debug stream, plus ESP32 dataset collection.

Flash the firmware with CONFIG_DRONE_DEBUG_STREAM=y, then:
  python stream_viewer.py --port COM5 --save raw/esp32

Shows the camera frame with the square the model sees (yellow; it slides
toward the ball when the firmware's follow-crop is on, cyan while locked) and
the model's prediction (green if presence > threshold). Keys:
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

HDRS = {
    b"TDF1": struct.Struct("<HH5fII"),      # w, h, x, y, bw, bh, p, infer_us, jpeg_len
    b"TDF2": struct.Struct("<HH5fIhBBI"),   # ... infer_us, crop_x, locked, reserved, jpeg_len
}


def read_frames(port: serial.Serial):
    """Yields dicts: img, x, y, w, h, p, infer_us, crop_x (None = centred), locked, jpg."""
    buf = b""
    while True:
        buf += port.read(port.in_waiting or 1)
        hits = [(buf.find(m), m) for m in HDRS if buf.find(m) >= 0]
        if not hits:
            buf = buf[-3:]
            continue
        i, magic = min(hits)
        buf = buf[i:]
        hdr = HDRS[magic]
        if len(buf) < 4 + hdr.size:
            continue
        f = hdr.unpack_from(buf, 4)
        w, h, x, y, bw, bh, p, infer_us = f[:8]
        n = f[-1]
        crop_x, locked = (f[8], bool(f[9])) if magic == b"TDF2" else (None, False)
        if n > 200_000 or w > 2000 or h > 2000:  # resync on garbage
            buf = buf[4:]
            continue
        total = 4 + hdr.size + n
        while len(buf) < total:
            buf += port.read(total - len(buf))
        jpg = buf[4 + hdr.size:total]
        buf = buf[total:]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            yield dict(img=img, x=x, y=y, w=bw, h=bh, p=p, infer_us=infer_us,
                       crop_x=crop_x, locked=locked, jpg=jpg)


def read_packets(port: serial.Serial):
    """Older interface: (img, (x, y, w, h, p), infer_us, jpg)."""
    for f in read_frames(port):
        yield f["img"], (f["x"], f["y"], f["w"], f["h"], f["p"]), f["infer_us"], f["jpg"]


def draw(f, scale: int, thresh: float = 0.5):
    """Camera frame scaled up, with the model's square (yellow, cyan while
    locked) and its prediction (green if p > thresh, red otherwise)."""
    img = f["img"]
    H, W = img.shape[:2]
    side = min(H, W)
    ox, oy = (W - side) // 2, (H - side) // 2   # frame units are on the centred square's scale
    cx = ox if f["crop_x"] is None else f["crop_x"]
    s = scale
    view = cv2.resize(img, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
    # Dim the strips the model doesn't see this frame.
    view[:, : cx * s] //= 2
    view[:, (cx + side) * s:] //= 2
    sq = (255, 255, 0) if f["locked"] else (0, 255, 255)
    cv2.rectangle(view, (cx * s, oy * s), ((cx + side) * s - 1, (oy + side) * s - 1), sq, 2)
    x, y, bw, bh, p = f["x"], f["y"], f["w"], f["h"], f["p"]
    x0 = int((ox + (x - bw / 2) * side) * s)
    y0 = int((oy + (y - bh / 2) * side) * s)
    x1 = int((ox + (x + bw / 2) * side) * s)
    y1 = int((oy + (y + bh / 2) * side) * s)
    found = p > thresh
    cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0) if found else (0, 0, 255), 2)
    if found:
        cv2.drawMarker(view, ((x0 + x1) // 2, (y0 + y1) // 2), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
    return view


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
    for f in read_frames(port):
        p, infer_us, jpg = f["p"], f["infer_us"], f["jpg"]
        view = draw(f, args.scale, args.thresh)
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

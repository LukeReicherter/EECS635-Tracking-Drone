"""Step 1: collect photos from the ESP32 camera.

Flash capture/capture.ino first, then:
    python collect.py COM3

A window shows the camera. A photo is saved every half second while you move
the ball around (near, far, left, right, up, down). Press:
    p      pause / resume saving
    q      quit
Take some photos WITHOUT the ball too (about 1 in 5).
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

SIZE = 96
OUT = Path("photos")


def grab(port):
    """Ask the ESP32 for one frame and return it as a BGR image."""
    port.reset_input_buffer()
    port.write(b"c")
    if port.read_until(b"IMG\n")[-4:] != b"IMG\n":
        return None
    raw = port.read(SIZE * SIZE * 2)
    if len(raw) != SIZE * SIZE * 2:
        return None
    # RGB565, high byte first -> 8-bit RGB
    v = np.frombuffer(raw, dtype=">u2").reshape(SIZE, SIZE).astype(np.uint32)
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    return np.dstack([b, g, r]).astype(np.uint8)


def main():
    port = serial.Serial(sys.argv[1], 115200, timeout=2)
    time.sleep(2)  # board resets when the port opens
    OUT.mkdir(exist_ok=True)
    count = len(list(OUT.glob("*.png")))
    saving = True
    last_save = 0
    while True:
        img = grab(port)
        if img is None:
            print("no frame (is capture.ino flashed?)")
            continue
        if saving and time.time() - last_save > 0.5:
            cv2.imwrite(str(OUT / f"img_{count:05d}.png"), img)
            count += 1
            last_save = time.time()
        view = cv2.resize(img, (384, 384), interpolation=cv2.INTER_NEAREST)
        status = f"saved {count}" + ("" if saving else "  PAUSED")
        cv2.putText(view, status, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("camera", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            saving = not saving
        elif key == ord("q"):
            break


if __name__ == "__main__":
    main()

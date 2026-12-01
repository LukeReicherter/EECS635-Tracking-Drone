"""Step 2: label the photos automatically using the ball's colour.

    python autolabel.py            # writes labels.csv
    python autolabel.py --check    # shows each photo with its box, to spot mistakes

How it works: convert to HSV, keep only pixels in the ball's colour range,
and take the bounding box of the biggest blob. If the blob is tiny, the photo
is labelled "no ball".

If labels look wrong, tune LOWER/UPPER below. Hue in OpenCV runs 0-179:
red ~0-10, orange ~10-25, yellow ~25-35, green ~40-80, blue ~100-130.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

LOWER = np.array([8, 110, 60])    # orange: hue, saturation, brightness minimums
UPPER = np.array([25, 255, 255])  # orange: maximums
MIN_AREA = 6                      # blobs smaller than this (pixels) don't count

PHOTOS = Path("photos")


def find_ball(img):
    """Returns (x, y, w, h, present), all scaled to 0-1."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # remove specks
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, 0, 0, 0
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < MIN_AREA:
        return 0, 0, 0, 0, 0
    bx, by, bw, bh = cv2.boundingRect(biggest)
    H, W = img.shape[:2]
    return (bx + bw / 2) / W, (by + bh / 2) / H, bw / W, bh / H, 1


def main():
    check = "--check" in sys.argv
    files = sorted(PHOTOS.glob("*.png"))
    with open("labels.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["file", "x", "y", "w", "h", "present"])
        for path in files:
            img = cv2.imread(str(path))
            x, y, w, h, present = find_ball(img)
            out.writerow([path.name, f"{x:.4f}", f"{y:.4f}", f"{w:.4f}", f"{h:.4f}", present])
            if check:
                view = cv2.resize(img, (384, 384), interpolation=cv2.INTER_NEAREST)
                if present:
                    p0 = (int((x - w / 2) * 384), int((y - h / 2) * 384))
                    p1 = (int((x + w / 2) * 384), int((y + h / 2) * 384))
                    cv2.rectangle(view, p0, p1, (0, 255, 0), 2)
                cv2.putText(view, path.name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("check labels (any key = next, q = quit)", view)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    check = False
                    cv2.destroyAllWindows()
    print(f"labelled {len(files)} photos -> labels.csv")


if __name__ == "__main__":
    main()

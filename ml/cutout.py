"""Remove backgrounds from object photos and save RGBA PNG cutouts for synth.py.

    python ml/cutout.py [--src ml/assets/objects_raw] [--dst ml/assets/objects]
                        [--model isnet-general-use] [--locate] [--matting]

--locate finds the object by colour (round orange blob by default) and cuts out
only a crop around it. Use it when the object is small in a busy scene;
otherwise rembg keeps furniture/people as "foreground". Always inspect the
results: drop or hand-fix any that are wrong.

Requires: pip install "rembg[cpu]" pillow opencv-python
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def locate(rgb: np.ndarray, hsv_lo, hsv_hi, min_circ=0.7):
    """Return (x, y, r) of the largest roughly-round blob in the hue range, or None."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, hsv_lo, hsv_hi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    best = None
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if area < 300:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if area / (np.pi * r * r) >= min_circ and (best is None or area > best[0]):
            best = (area, int(x), int(y), int(r))
    return best[1:] if best else None


def keep_largest(rgba: np.ndarray) -> np.ndarray:
    """Zero alpha outside the largest connected opaque region (removes stray bits)."""
    a = rgba[..., 3]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((a > 40).astype(np.uint8))
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        keep = cv2.dilate((lab == big).astype(np.uint8), np.ones((5, 5), np.uint8))
        rgba[..., 3] = a * keep
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("ml/assets/objects_raw"))
    ap.add_argument("--dst", type=Path, default=Path("ml/assets/objects"))
    ap.add_argument("--model", default="isnet-general-use",
                    help="rembg model, e.g. isnet-general-use, u2net, birefnet-general")
    ap.add_argument("--locate", action="store_true", help="crop around the object by colour first")
    ap.add_argument("--hsv-lo", type=int, nargs=3, default=(3, 100, 60))
    ap.add_argument("--hsv-hi", type=int, nargs=3, default=(22, 255, 255))
    ap.add_argument("--matting", action="store_true", help="alpha matting for finer edges")
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    session = new_session(args.model)
    for p in sorted(q for q in args.src.iterdir() if q.suffix.lower() in EXTS):
        # Apply EXIF rotation (phone photos) before cutting out.
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        if args.locate:
            found = locate(np.array(img), tuple(args.hsv_lo), tuple(args.hsv_hi))
            if found is None:
                print(f"{p.name}: object not found by colour, using whole image")
            else:
                x, y, r = found
                R = int(r * 2.2)
                img = img.crop((max(0, x - R), max(0, y - R),
                                min(img.width, x + R), min(img.height, y + R)))
        out = remove(img, session=session, alpha_matting=args.matting)
        out = Image.fromarray(keep_largest(np.array(out)))
        bbox = out.getbbox()
        if bbox is None:
            print(f"{p.name}: nothing detected, skipped")
            continue
        out = out.crop(bbox)
        dst = args.dst / f"{p.stem}.png"
        out.save(dst)
        print(f"{p.name} -> {dst} {out.size}")


if __name__ == "__main__":
    main()

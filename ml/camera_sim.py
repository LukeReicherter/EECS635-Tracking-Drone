"""Photometric filters: make images look like the ESP32's OV2640 camera, and
simulate harsh lighting (bright rooms, windows, glare).

Used three ways:
  * synth.py calls augment() on every synthetic image.
  * As a script, it makes filtered copies of a labelled dataset (labels are
    unchanged because nothing moves, only colours/brightness change):

      python camera_sim.py --src data/phone --dst data/phone_esp32 --copies 3
      python camera_sim.py --src data/phone_val --dst data/phone_val_bright \
          --copies 2 --bright-only        # a bright-light test set

These are approximations. Real ESP32 photos (stream_viewer.py) should replace
or calibrate them when available: esp32_look() is a generic OV2640 guess, not
measured from this specific camera.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

import config


def _luma(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299  # BGR


# --------------------------------------------------------------------------
# Harsh lighting
# --------------------------------------------------------------------------
def overexpose(rng, img):
    """Auto-exposure set for a darker scene, or simply a very bright room:
    midtones pushed up, highlights clipped to white."""
    gain = rng.uniform(1.2, 1.7)
    gamma = rng.uniform(0.7, 0.95)  # < 1 brightens midtones
    x = np.clip(img / 255.0, 0, 1) ** gamma * gain
    return np.clip(x, 0, 1) * 255.0


def glare(rng, img):
    """A bright light source or reflection: a soft white blob plus a general
    loss of contrast (veiling glare)."""
    H, W = img.shape[:2]
    cx, cy = rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.2, 1.0) * H
    r = rng.uniform(0.2, 0.7) * W
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    tint = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.0), 1.0], np.float32)  # warm-ish white
    img = img + blob[..., None] * rng.uniform(60, 160) * tint
    veil = rng.uniform(0.03, 0.18)
    return img * (1 - veil) + 255.0 * veil


def backlight(rng, img):
    """Bright window on one side: that side blows out while auto-exposure
    darkens everything else (the ball often ends up dark and dull)."""
    H, W = img.shape[:2]
    img = img * rng.uniform(0.55, 0.9)
    side = rng.integers(4)
    t = np.linspace(1, 0, W if side < 2 else H, dtype=np.float32) ** rng.uniform(1.5, 4)
    ramp = t[None, :] if side == 0 else t[None, ::-1] if side == 1 else \
        t[:, None] if side == 2 else t[::-1, None]
    return img + ramp[..., None] * rng.uniform(120, 250)


def color_cast(rng, img):
    """Strong white-balance error: warm sunlight, cool daylight or green-ish
    fluorescent tubes."""
    kind = rng.integers(3)
    if kind == 0:   # warm
        g = [rng.uniform(0.7, 0.9), rng.uniform(0.95, 1.05), rng.uniform(1.1, 1.3)]
    elif kind == 1:  # cool
        g = [rng.uniform(1.1, 1.35), rng.uniform(0.95, 1.05), rng.uniform(0.75, 0.9)]
    else:           # fluorescent green
        g = [rng.uniform(0.85, 0.95), rng.uniform(1.1, 1.25), rng.uniform(0.85, 0.95)]
    return img * np.array(g, np.float32) * rng.uniform(1.0, 1.4)


def wash_highlights(img):
    """Bright areas lose colour on cheap sensors (orange -> pale yellow/white)."""
    y = _luma(img)[..., None]
    w = np.clip((y - 170) / 85.0, 0, 1)  # 0 below ~170, 1 at 255
    return img * (1 - w * 0.7) + y * (w * 0.7)


def bright_light(rng, img):
    """One or two harsh-lighting effects, then highlight desaturation."""
    effects = [overexpose, glare, backlight, color_cast]
    for i in rng.choice(len(effects), size=1 if rng.random() < 0.7 else 2, replace=False):
        img = effects[i](rng, img)
    return wash_highlights(np.clip(img, 0, 400))


# --------------------------------------------------------------------------
# ESP32 / OV2640 look
# --------------------------------------------------------------------------
def esp32_look(rng, img):
    """Generic OV2640 characteristics: soft lens, slight green cast, lifted
    blacks and low contrast, muted colours, sensor noise, RGB565 colour depth."""
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.9))
    img = img * np.array([rng.uniform(0.88, 1.02), rng.uniform(1.0, 1.12), rng.uniform(0.88, 1.0)], np.float32)
    y = _luma(img)[..., None]
    img = y + (img - y) * rng.uniform(0.7, 0.95)        # muted colours
    c = rng.uniform(0.8, 0.95)
    img = img * c + rng.uniform(5, 20)                  # low contrast, grey blacks
    img = img + rng.normal(0, rng.uniform(2, 7), img.shape[:2])[..., None]   # luma noise
    img = img + rng.normal(0, rng.uniform(1, 4), img.shape)                  # chroma noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    # RGB565: 5 bits blue/red, 6 bits green (BGR order here)
    img[..., 0] &= 0xF8
    img[..., 1] &= 0xFC
    img[..., 2] &= 0xF8
    return img.astype(np.float32)


# --------------------------------------------------------------------------
# General camera variation (exposure, white balance, motion blur, noise, JPEG)
# --------------------------------------------------------------------------
def motion_blur(rng, img):
    k = int(rng.integers(3, 9))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def augment(rng, img, p_bright=0.35, p_esp32=0.6):
    """Full photometric augmentation for one image (uint8 or float BGR).
    Returns uint8 BGR."""
    img = img.astype(np.float32)
    img = img * rng.uniform(0.6, 1.3) + rng.uniform(-25, 25)   # everyday exposure
    img = img * rng.uniform(0.88, 1.12, 3)                      # everyday white balance
    if rng.random() < p_bright:
        img = bright_light(rng, img)
    if rng.random() < 0.3:
        img = motion_blur(rng, img)
    if rng.random() < p_esp32:
        img = esp32_look(rng, np.clip(img, 0, 255))
    else:
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
        img = img + rng.normal(0, rng.uniform(0, 10), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def _ball_frac(img, box):
    """Fraction of ball-coloured (warm, somewhat saturated) pixels in box."""
    x0, y0, x1, y1 = box
    crop = img[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(np.mean(((h <= 35) | (h >= 165)) & (s >= 35) & (v >= 30) & (v <= 252)))


def keep_visible(rng, img, box, filt, tries=4, min_ratio=0.35):
    """Apply filt(rng, img) but redraw it if the ball (box = pixel x0,y0,x1,y1)
    mostly vanishes, so a label never says "ball" over an invisible ball.
    Falls back to the mild everyday filter."""
    if box is None:
        return filt(rng, img)
    before = _ball_frac(img.astype(np.uint8), box)
    for _ in range(tries):
        out = filt(rng, img)
        if before < 0.05 or _ball_frac(out, box) >= min_ratio * before:
            return out
    return augment(rng, img, p_bright=0.0, p_esp32=0.0)


def box_px(row, size=config.IMG_W):
    """Pixel box from a labels.csv row, or None if no object."""
    if float(row["presence"]) < 0.5:
        return None
    x, y, w, h = (float(row[k]) * size for k in ("x", "y", "w", "h"))
    return int(x - w / 2), int(y - h / 2), int(np.ceil(x + w / 2)), int(np.ceil(y + h / 2))


def bright_test(rng, img):
    """Deterministic-strength version for a test set: always harsh light and
    always the ESP32 look."""
    img = bright_light(rng, img.astype(np.float32))
    return np.clip(esp32_look(rng, np.clip(img, 0, 255)), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="dataset dir (images/ + labels.csv)")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=3, help="filtered copies per image")
    ap.add_argument("--bright-only", action="store_true",
                    help="every copy gets harsh light + ESP32 look (for test sets)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.dst.exists():
        shutil.rmtree(args.dst)
    (args.dst / "images").mkdir(parents=True)
    with open(args.src / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(args.dst / "labels.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        for r in rows:
            img = cv2.imread(str(args.src / "images" / r["filename"]))
            box = box_px(r)
            filt = bright_test if args.bright_only else (lambda g, im: augment(g, im, p_bright=0.5, p_esp32=0.9))
            for c in range(args.copies):
                out = keep_visible(rng, img, box, filt)
                name = f"{Path(r['filename']).stem}_f{c}.jpg"
                cv2.imwrite(str(args.dst / "images" / name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                wr.writerow({**r, "filename": name})
    print(f"wrote {len(rows) * args.copies} filtered images to {args.dst}")


if __name__ == "__main__":
    main()

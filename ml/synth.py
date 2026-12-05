"""Synthetic dataset generator.

Pastes the target object onto varied backgrounds and writes the bounding box
label automatically.

Object source (pick one):
  * --objects DIR  : RGBA PNG cutouts of the real object (transparent
                     background). Several photos from different angles and
                     lighting work best. This is the preferred mode once the
                     object is chosen.
  * (default)      : a procedurally rendered shaded ball of --color, so the
                     whole pipeline can be exercised before the object exists.

Background source:
  * --backgrounds DIR : any photos (indoor rooms, hallways, outdoor scenes).
                        Random crops are taken from each, so a few hundred
                        photos go a long way.
  * (default)         : procedural backgrounds (gradients, noise, clutter).
  Both can be mixed with --procedural-frac.

Output: OUT_DIR/images/*.jpg and OUT_DIR/labels.csv with columns
  filename,x,y,w,h,presence   (all normalised to [0, 1])

Example:
  python synth.py --out data/synth --count 20000 --color orange
  python synth.py --out data/synth --count 20000 \
      --objects assets/objects --backgrounds assets/backgrounds
"""
from __future__ import annotations

import argparse
import csv
import colorsys
from pathlib import Path

import cv2
import numpy as np

import camera_sim
import config

# Render at 2x and downsample with INTER_AREA so edges look like a real
# low-res camera frame rather than aliased synthetic shapes.
SUPERSAMPLE = 2

NAMED_COLORS_HSV = {
    # hue in [0, 1), OpenCV-independent
    "red": 0.0, "orange": 0.07, "yellow": 0.15, "green": 0.33,
    "cyan": 0.5, "blue": 0.62, "purple": 0.78, "pink": 0.9,
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(d: Path | None) -> list[Path]:
    if d is None:
        return []
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS)


def hsv_to_bgr(h: float, s: float, v: float) -> np.ndarray:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, np.clip(s, 0, 1), np.clip(v, 0, 1))
    return np.array([b, g, r], dtype=np.float32) * 255.0


# --------------------------------------------------------------------------
# Backgrounds
# --------------------------------------------------------------------------
def procedural_background(rng: np.random.Generator, size: int,
                          avoid_hue: float) -> np.ndarray:
    """Random clutter: gradient + blobs + lines + noise, blurred a bit.

    Colours avoid the target hue most of the time so the network learns that
    the object's colour is the important cue, but some near-hue clutter is
    allowed so it cannot rely on colour alone.
    """
    def rand_color():
        h = rng.random()
        if abs(((h - avoid_hue + 0.5) % 1.0) - 0.5) < 0.08 and rng.random() < 0.85:
            h = (h + 0.5) % 1.0
        return hsv_to_bgr(h, rng.uniform(0, 0.7), rng.uniform(0.1, 1.0))

    c0, c1 = rand_color(), rand_color()
    t = np.linspace(0, 1, size, dtype=np.float32)
    if rng.random() < 0.5:
        t = t[:, None, None]
    else:
        t = t[None, :, None]
    img = (c0 * (1 - t) + c1 * t) * np.ones((size, size, 3), np.float32)

    for _ in range(rng.integers(3, 15)):
        col = rand_color().tolist()
        kind = rng.integers(0, 3)
        p = rng.integers(0, size, 2)
        if kind == 0:
            q = rng.integers(0, size, 2)
            cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in q), col, -1)
        elif kind == 1:
            axes = rng.integers(size // 20, size // 3, 2)
            cv2.ellipse(img, tuple(int(v) for v in p), tuple(int(v) for v in axes),
                        float(rng.uniform(0, 180)), 0, 360, col, -1)
        else:
            q = rng.integers(0, size, 2)
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), col,
                     int(rng.integers(1, size // 15)))

    img += rng.normal(0, rng.uniform(2, 15), img.shape).astype(np.float32)
    k = int(rng.choice([1, 3, 5, 7]))
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    return np.clip(img, 0, 255)


def load_backgrounds(paths: list[Path], max_side: int = 1024) -> list[np.ndarray]:
    """Load every background once, shrunk to max_side (phone photos are huge,
    and re-reading them for each of thousands of samples is very slow)."""
    imgs = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"skipping unreadable background {p}")
            continue
        s = max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        imgs.append(img)
    return imgs


def photo_background(rng: np.random.Generator, img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    side = int(min(h, w) * rng.uniform(0.3, 1.0))
    y0 = rng.integers(0, h - side + 1)
    x0 = rng.integers(0, w - side + 1)
    crop = img[y0:y0 + side, x0:x0 + side]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


# --------------------------------------------------------------------------
# Objects (returned as float BGR + alpha in [0,1], tightly cropped)
# --------------------------------------------------------------------------
def procedural_ball(rng: np.random.Generator, diameter: int, hue: float):
    d = max(diameter, 4)
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    c = (d - 1) / 2.0
    r = d / 2.0
    dist = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
    alpha = np.clip((1.0 - dist) * r, 0, 1)  # 1px anti-aliased edge

    # Lambertian-ish shading from a random light direction + specular spot.
    lx, ly = rng.uniform(-0.7, 0.7, 2)
    nz = np.sqrt(np.clip(1 - dist ** 2, 0, 1))
    nx, ny = (xx - c) / r, (yy - c) / r
    lz = np.sqrt(max(1e-3, 1 - lx * lx - ly * ly))
    diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0, 1)
    ambient = rng.uniform(0.25, 0.5)
    shade = ambient + (1 - ambient) * diffuse

    h = hue + rng.normal(0, 0.015)
    s = rng.uniform(0.65, 1.0)
    v = rng.uniform(0.6, 1.0)
    base = hsv_to_bgr(h, s, v)
    rgb = base[None, None, :] * shade[..., None]
    spec = np.clip(diffuse, 0, 1) ** rng.uniform(15, 40) * rng.uniform(0, 0.6)
    rgb = rgb + (255.0 - rgb) * spec[..., None]
    return np.clip(rgb, 0, 255), alpha


def load_cutouts(paths: list[Path], max_side: int = 512):
    cutouts = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            print(f"skipping {p}: needs to be an RGBA PNG with transparency")
            continue
        a = img[..., 3]
        ys, xs = np.nonzero(a > 10)
        if len(xs) == 0:
            continue
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = max_side / max(img.shape[:2])  # objects are pasted at <= 2*96 px anyway
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cutouts.append((img[..., :3].astype(np.float32), img[..., 3].astype(np.float32) / 255.0))
    return cutouts


def transform_cutout(rng, cutout, target_size: int):
    rgb, alpha = cutout
    h, w = alpha.shape
    scale = target_size / max(h, w)
    nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
    angle = rng.uniform(-30, 30)
    if abs(angle) > 1:
        diag = int(np.ceil(np.hypot(nw, nh)))
        M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
        M[0, 2] += (diag - nw) / 2
        M[1, 2] += (diag - nh) / 2
        rgb = cv2.warpAffine(rgb, M, (diag, diag), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpAffine(alpha, M, (diag, diag), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        rgb, alpha = rgb[:, ::-1], alpha[:, ::-1]
    # Per-instance colour/brightness jitter (lighting differences).
    rgb = rgb * rng.uniform(0.6, 1.3) + rng.normal(0, 8, 3)
    return np.clip(rgb, 0, 255), alpha


def distractor(rng, size: int, avoid_hue: float):
    """A ball/blob of a clearly different colour, so the network does not
    simply fire on 'any round thing'."""
    h = (avoid_hue + rng.uniform(0.2, 0.8)) % 1.0
    rgb, alpha = procedural_ball(rng, size, h)
    if rng.random() < 0.5:  # squash into an ellipse
        alpha = cv2.resize(alpha, (size, max(3, int(size * rng.uniform(0.4, 0.9)))))
        rgb = cv2.resize(rgb, (alpha.shape[1], alpha.shape[0]))
    return rgb, alpha


# --------------------------------------------------------------------------
# Compositing
# --------------------------------------------------------------------------
def paste(canvas: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, x0: int, y0: int):
    """Alpha-blend rgb/alpha onto canvas at top-left (x0, y0), clipping at
    canvas edges. Returns the visible mask bounding box or None."""
    H, W = canvas.shape[:2]
    h, w = alpha.shape
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + w), min(H, y0 + h)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    a = alpha[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0][..., None]
    o = rgb[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    region = canvas[cy0:cy1, cx0:cx1]
    canvas[cy0:cy1, cx0:cx1] = region * (1 - a) + o * a
    ys, xs = np.nonzero(a[..., 0] > 0.5)
    if len(xs) == 0:
        return None
    return (cx0 + xs.min(), cy0 + ys.min(), cx0 + xs.max() + 1, cy0 + ys.max() + 1)


def make_sample(rng, size_out: int, bg_imgs, cutouts, hue, args):
    S = size_out * SUPERSAMPLE
    canvas = None
    if bg_imgs and rng.random() >= args.procedural_frac:
        canvas = photo_background(rng, bg_imgs[rng.integers(len(bg_imgs))], S)
    if canvas is None:
        canvas = procedural_background(rng, S, hue)

    for _ in range(rng.poisson(args.distractors)):
        d = int(S * rng.uniform(0.05, 0.4))
        rgb, a = distractor(rng, d, hue)
        paste(canvas, rgb, a, int(rng.integers(-d // 2, S - d // 2)),
              int(rng.integers(-d // 2, S - d // 2)))

    box = None
    if rng.random() >= args.negative_frac:
        # Log-uniform size so far-away (small) objects are well represented.
        frac = float(np.exp(rng.uniform(np.log(args.min_size), np.log(args.max_size))))
        d = max(4, int(S * frac))
        if cutouts:
            rgb, a = transform_cutout(rng, cutouts[rng.integers(len(cutouts))], d)
        else:
            rgb, a = procedural_ball(rng, d, hue)
        h, w = a.shape
        # Allow the object to be partly out of frame (up to ~40%).
        x0 = int(rng.integers(-int(w * 0.4), S - int(w * 0.6) + 1))
        y0 = int(rng.integers(-int(h * 0.4), S - int(h * 0.6) + 1))
        if rng.random() < 0.15:
            # A soft shadow under/around the object helps realism.
            sh = cv2.GaussianBlur(a, (0, 0), max(1.0, w * 0.08)) * rng.uniform(0.2, 0.5)
            paste(canvas, np.zeros_like(rgb), sh, x0 + int(w * 0.08), y0 + int(h * 0.1))
        box = paste(canvas, rgb, a, x0, y0)
        if rng.random() < 0.15 and box is not None:
            # Partial occlusion by a random clutter bar in front of the object.
            bx0, by0, bx1, by1 = box
            occ_w = int((bx1 - bx0) * rng.uniform(0.1, 0.4))
            ox = int(rng.integers(bx0, max(bx0 + 1, bx1 - occ_w)))
            col = hsv_to_bgr(rng.random(), rng.uniform(0, 0.5), rng.uniform(0.1, 0.9)).tolist()
            cv2.rectangle(canvas, (ox, 0), (ox + occ_w, S), col, -1)
            # Label still describes the full visible object extent; a thin
            # bar does not change it much and the net should be robust to it.

    img = cv2.resize(canvas, (size_out, size_out), interpolation=cv2.INTER_AREA)
    # Camera + lighting simulation (ESP32 look, bright rooms, glare, ...);
    # redrawn if it would make the object invisible under its label.
    box_out = None if box is None else tuple(int(round(v / SUPERSAMPLE)) for v in box)
    img = camera_sim.keep_visible(rng, img, box_out, lambda g, im: camera_sim.augment(
        g, im, p_bright=args.bright_frac, p_esp32=args.esp32_frac))

    if box is None:
        return img, (0.0, 0.0, 0.0, 0.0, 0.0)
    x0, y0, x1, y1 = (v / S for v in box)
    w, h = x1 - x0, y1 - y0
    if w * size_out < 2 or h * size_out < 2:  # effectively invisible
        return img, (0.0, 0.0, 0.0, 0.0, 0.0)
    return img, (x0 + w / 2, y0 + h / 2, w, h, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--objects", type=Path, help="dir of RGBA PNG cutouts of the target")
    ap.add_argument("--backgrounds", type=Path, nargs="*", default=[],
                    help="dir(s) of background photos, e.g. raw/esp32_room assets/backgrounds")
    ap.add_argument("--color", default="orange",
                    help="target colour name or hue in [0,1] (procedural ball + clutter avoidance)")
    ap.add_argument("--procedural-frac", type=float, default=0.3,
                    help="fraction of procedural backgrounds when --backgrounds is given")
    ap.add_argument("--negative-frac", type=float, default=0.25,
                    help="fraction of images without the object")
    ap.add_argument("--distractors", type=float, default=1.0,
                    help="mean number of different-coloured distractor blobs per image")
    ap.add_argument("--min-size", type=float, default=0.06, help="min object size (fraction of frame)")
    ap.add_argument("--max-size", type=float, default=0.8, help="max object size (fraction of frame)")
    ap.add_argument("--bright-frac", type=float, default=0.35,
                    help="fraction of images with harsh lighting (overexposure, glare, windows)")
    ap.add_argument("--esp32-frac", type=float, default=0.6,
                    help="fraction of images given the simulated ESP32 camera look")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    hue = NAMED_COLORS_HSV.get(args.color)
    if hue is None:
        hue = float(args.color)

    rng = np.random.default_rng(args.seed)
    bg_imgs = load_backgrounds([p for d in args.backgrounds for p in list_images(d)])
    cutouts = load_cutouts(list_images(args.objects)) if args.objects else []
    if args.objects and not cutouts:
        raise SystemExit(f"no usable RGBA cutouts found in {args.objects}")
    print(f"backgrounds: {len(bg_imgs) or 'procedural only'}; "
          f"objects: {len(cutouts) or 'procedural ball (' + args.color + ')'}")

    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out / "labels.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x", "y", "w", "h", "presence"])
        for i in range(args.count):
            img, lab = make_sample(rng, config.IMG_W, bg_imgs, cutouts, hue, args)
            name = f"s{i:06d}.jpg"
            cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            wr.writerow([name] + [f"{v:.5f}" for v in lab])
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{args.count}")
    print(f"wrote {args.count} samples to {args.out}")


if __name__ == "__main__":
    main()

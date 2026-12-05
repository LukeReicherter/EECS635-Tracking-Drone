"""Label real photos (phone or ESP32 captures) and export training crops.

Step 1 - label (interactive OpenCV window):
  python label_tool.py label raw/phone
    drag      draw box around the object
    space/s   save box and go to next image
    n         mark "object not in image" and go to next
    r         clear current box
    b         back one image
    q / esc   quit (progress is saved; rerun to resume)
  Writes raw/phone/annotations.csv (box normalised to the full image).

Photos known to have NO object (e.g. ESP32 shots of the empty room) need no
labelling:
  python label_tool.py negatives raw/esp32_room --out data/esp32_neg --crops 3

Step 2 - export to the 96x96 training format:
  python label_tool.py export raw/phone --out data/phone --crops 6
  Each photo produces one centre square crop (what the ESP32 sees after it
  centre-crops its 160x120 frame) plus N-1 random square crops at different
  zooms/offsets, so one photo yields several object positions and sizes.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
WIN = "label (drag box | space=save  n=no object  r=reset  b=back  q=quit)"
MAX_DISPLAY = 900


def load_annotations(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r[0]: r for r in csv.reader(f) if r and r[0] != "filename"}


def save_annotations(path: Path, ann: dict[str, list[str]]):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x0", "y0", "x1", "y1", "presence"])
        for k in sorted(ann):
            wr.writerow(ann[k])


def cmd_label(src: Path):
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    ann_path = src / "annotations.csv"
    ann = load_annotations(ann_path)
    i = next((k for k, p in enumerate(files) if p.name not in ann), len(files))
    state = {"p0": None, "p1": None, "drag": False}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state.update(p0=(x, y), p1=(x, y), drag=True)
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["p1"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            state.update(p1=(x, y), drag=False)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    while 0 <= i < len(files):
        img = cv2.imread(str(files[i]))
        h, w = img.shape[:2]
        s = min(1.0, MAX_DISPLAY / max(h, w))
        disp0 = cv2.resize(img, (int(w * s), int(h * s)))
        dh, dw = disp0.shape[:2]
        prev = ann.get(files[i].name)
        if prev and prev[5] == "1":
            state.update(p0=(int(float(prev[1]) * dw), int(float(prev[2]) * dh)),
                         p1=(int(float(prev[3]) * dw), int(float(prev[4]) * dh)))
        else:
            state.update(p0=None, p1=None)
        while True:
            disp = disp0.copy()
            if state["p0"]:
                cv2.rectangle(disp, state["p0"], state["p1"], (0, 255, 0), 2)
            status = "NO OBJECT" if prev and prev[5] == "0" else ""
            cv2.putText(disp, f"{i + 1}/{len(files)} {files[i].name} {status}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(WIN, disp)
            k = cv2.waitKey(20) & 0xFF
            if k in (ord(" "), ord("s")) and state["p0"]:
                (xa, ya), (xb, yb) = state["p0"], state["p1"]
                x0, x1 = sorted((np.clip(xa / dw, 0, 1), np.clip(xb / dw, 0, 1)))
                y0, y1 = sorted((np.clip(ya / dh, 0, 1), np.clip(yb / dh, 0, 1)))
                if x1 - x0 > 0.005 and y1 - y0 > 0.005:
                    ann[files[i].name] = [files[i].name] + [f"{v:.5f}" for v in (x0, y0, x1, y1)] + ["1"]
                    i += 1
                    break
            elif k == ord("n"):
                ann[files[i].name] = [files[i].name, "0", "0", "0", "0", "0"]
                i += 1
                break
            elif k == ord("r"):
                state.update(p0=None, p1=None)
            elif k == ord("b"):
                i = max(0, i - 1)
                break
            elif k in (ord("q"), 27):
                save_annotations(ann_path, ann)
                cv2.destroyAllWindows()
                print(f"saved {len(ann)} annotations to {ann_path}")
                return
        save_annotations(ann_path, ann)
    cv2.destroyAllWindows()
    print(f"done: {len(ann)} annotations in {ann_path}")


def crop_label(box, cx0, cy0, side, W, H):
    """Map a full-image box (normalised) into a square crop. Returns the new
    label, or None if the object is too cut off to label unambiguously."""
    if box is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    ix0, iy0 = max(x0, cx0), max(y0, cy0)
    ix1, iy1 = min(x1, cx0 + side), min(y1, cy0 + side)
    full = (x1 - x0) * (y1 - y0)
    vis = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if vis <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    if vis / full < 0.6:
        return None
    nx0, ny0, nx1, ny1 = (ix0 - cx0) / side, (iy0 - cy0) / side, (ix1 - cx0) / side, (iy1 - cy0) / side
    w, h = nx1 - nx0, ny1 - ny0
    if w * config.IMG_W < 2 or h * config.IMG_H < 2:
        return None
    return (nx0 + w / 2, ny0 + h / 2, w, h, 1.0)


def cmd_export(src: Path, out: Path, crops: int, seed: int, ann=None):
    ann = ann if ann is not None else load_annotations(src / "annotations.csv")
    if not ann:
        raise SystemExit(f"no annotations in {src}; run `label` first")
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "labels.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "x", "y", "w", "h", "presence"])
        for name, row in sorted(ann.items()):
            img = cv2.imread(str(src / name))
            if img is None:
                continue
            H, W = img.shape[:2]
            box = tuple(float(v) for v in row[1:5]) if row[5] == "1" else None
            m = min(H, W)
            for c in range(crops):
                if c == 0:
                    side, cx0, cy0 = m, (W - m) // 2, (H - m) // 2
                else:
                    side = int(m * rng.uniform(0.45, 1.0))
                    cx0 = int(rng.integers(0, W - side + 1))
                    cy0 = int(rng.integers(0, H - side + 1))
                lab = crop_label(box, cx0, cy0, side, W, H)
                if lab is None:
                    continue
                crop = cv2.resize(img[cy0:cy0 + side, cx0:cx0 + side],
                                  (config.IMG_W, config.IMG_H), interpolation=cv2.INTER_AREA)
                fname = f"{Path(name).stem}_{c}.jpg"
                cv2.imwrite(str(out / "images" / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                wr.writerow([fname] + [f"{v:.5f}" for v in lab])
                n += 1
    print(f"exported {n} crops from {len(ann)} images to {out}")


def cmd_negatives(src: Path, out: Path, crops: int, seed: int):
    """Every image in src is known to contain NO object (e.g. ESP32 photos of
    the room taken without the ball): export them all as "no object"."""
    files = sorted(p.name for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    cmd_export(src, out, crops, seed, ann={f: [f, "0", "0", "0", "0", "0"] for f in files})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("label")
    a.add_argument("src", type=Path)
    e = sub.add_parser("export")
    e.add_argument("src", type=Path)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--crops", type=int, default=6)
    e.add_argument("--seed", type=int, default=config.SEED)
    n = sub.add_parser("negatives", help="export a folder of photos that contain no object")
    n.add_argument("src", type=Path)
    n.add_argument("--out", type=Path, required=True)
    n.add_argument("--crops", type=int, default=3)
    n.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    if args.cmd == "label":
        cmd_label(args.src)
    elif args.cmd == "negatives":
        cmd_negatives(args.src, args.out, args.crops, args.seed)
    else:
        cmd_export(args.src, args.out, args.crops, args.seed)


if __name__ == "__main__":
    main()

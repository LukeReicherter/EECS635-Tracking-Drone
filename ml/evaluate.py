"""Evaluate a float (.keras) or int8 (.tflite) model on labelled data.

  python evaluate.py --model out/model.keras       --data data/esp32
  python evaluate.py --model out/model_int8.tflite --data data/esp32

Reports the numbers that matter for flight control:
  * presence precision/recall  -> false locks / dropped tracks
  * centre error (px)          -> yaw / altitude command noise
  * size error (%)             -> forward/back command noise (distance)
  * IoU                        -> overall box quality
and writes a preview grid (green = label, red = prediction).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

import config
import dataset


def predict_keras(path: Path, images: np.ndarray) -> np.ndarray:
    m = tf.keras.models.load_model(path, compile=False)
    return m.predict(images, batch_size=256, verbose=0)


def predict_tflite(path: Path, images: np.ndarray) -> np.ndarray:
    """Run exactly what the firmware runs: int8 in = pixel - 128."""
    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    o_scale, o_zp = out["quantization"]
    preds = []
    for img in images:
        px = np.round(img * 255.0).astype(np.int32)
        interp.set_tensor(inp["index"], (px - 128).astype(np.int8)[None])
        interp.invoke()
        q = interp.get_tensor(out["index"])[0].astype(np.float32)
        preds.append((q - o_zp) * o_scale)
    return np.asarray(preds)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax0, ay0, ax1, ay1 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx0, by0, bx1, by1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    return inter / np.maximum(a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter, 1e-9)


def metrics(y: np.ndarray, p: np.ndarray, thresh: float) -> dict:
    gt, pr = y[:, 4] > 0.5, p[:, 4] > thresh
    tp, fp, fn = int(np.sum(gt & pr)), int(np.sum(~gt & pr)), int(np.sum(gt & ~pr))
    pos = gt
    cerr = np.hypot((y[pos, 0] - p[pos, 0]) * config.IMG_W, (y[pos, 1] - p[pos, 1]) * config.IMG_H)
    size_t = np.sqrt(y[pos, 2] * y[pos, 3])
    size_p = np.sqrt(np.clip(p[pos, 2] * p[pos, 3], 1e-9, None))
    serr = np.abs(size_p / size_t - 1.0) * 100
    ious = iou(y[pos, :4], p[pos, :4])
    r = lambda v: float(np.round(v, 3))  # noqa: E731
    return {
        "samples": int(len(y)), "positives": int(pos.sum()),
        "presence_accuracy": r(np.mean(gt == pr)),
        "presence_precision": r(tp / max(tp + fp, 1)),
        "presence_recall": r(tp / max(tp + fn, 1)),
        "center_err_px_mean": r(cerr.mean()) if len(cerr) else None,
        "center_err_px_median": r(np.median(cerr)) if len(cerr) else None,
        "center_err_px_p90": r(np.percentile(cerr, 90)) if len(cerr) else None,
        "size_err_pct_median": r(np.median(serr)) if len(serr) else None,
        "iou_mean": r(ious.mean()) if len(ious) else None,
        "iou_at_0.5": r(np.mean(ious > 0.5)) if len(ious) else None,
    }


def preview(images, y, p, path: Path, n=48, thresh=0.5):
    scale, cols = 2, 8
    tiles = []
    for img, t, q in zip(images[:n], y[:n], p[:n]):
        im = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        S = im.shape[0]
        for box, col, on in ((t, (0, 255, 0), t[4] > 0.5), (q, (0, 0, 255), q[4] > thresh)):
            if on:
                x0, y0 = int((box[0] - box[2] / 2) * S), int((box[1] - box[3] / 2) * S)
                x1, y1 = int((box[0] + box[2] / 2) * S), int((box[1] + box[3] / 2) * S)
                cv2.rectangle(im, (x0, y0), (x1, y1), col, 1)
        cv2.putText(im, f"{q[4]:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(path), grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N samples")
    ap.add_argument("--out", type=Path, default=config.OUT_DIR)
    args = ap.parse_args()

    files, labels = dataset.load_dirs(args.data)
    if args.limit:
        files, labels = files[:args.limit], labels[:args.limit]
    images = np.concatenate([b for b, _ in dataset.make_dataset(files, labels, training=False)])

    if args.model.suffix == ".tflite":
        preds = predict_tflite(args.model, images)
    else:
        preds = predict_keras(args.model, images)

    m = metrics(labels, preds, args.thresh)
    print(json.dumps(m, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.model.stem + "_" + "_".join(Path(d).name for d in args.data)
    (args.out / f"eval_{tag}.json").write_text(json.dumps(m, indent=2))
    preview(images, labels, preds, args.out / f"eval_{tag}.png", thresh=args.thresh)
    print(f"preview: {args.out / f'eval_{tag}.png'}")


if __name__ == "__main__":
    main()

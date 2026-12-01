"""Train the tracking CNN.

Typical use (synthetic + real data, validate on real ESP32 images):
  python train.py --train data/synth data/phone --val data/esp32

If there is no separate validation set yet, a fraction of --train is held out:
  python train.py --train data/synth --val-frac 0.1

Outputs (in --out, default out/):
  model.keras        best checkpoint by val loss
  history.csv        per-epoch metrics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

import config
import dataset
import model as model_lib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--val", type=Path, nargs="*", default=[])
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--width", type=float, default=1.0, help="filter width multiplier")
    ap.add_argument("--out", type=Path, default=config.OUT_DIR)
    ap.add_argument("--resume", type=Path, help="start from an existing .keras model (fine-tuning)")
    args = ap.parse_args()

    tf.random.set_seed(config.SEED)
    args.out.mkdir(parents=True, exist_ok=True)

    print("train sets:")
    files, labels = dataset.load_dirs(args.train)
    if args.val:
        print("val sets:")
        val_files, val_labels = dataset.load_dirs(args.val)
        train_files, train_labels = files, labels
    else:
        (train_files, train_labels), (val_files, val_labels) = dataset.split(files, labels, args.val_frac)
    print(f"train {len(train_files)}  val {len(val_files)}")

    train_ds = dataset.make_dataset(train_files, train_labels, training=True, batch_size=args.batch)
    val_ds = dataset.make_dataset(val_files, val_labels, training=False, batch_size=args.batch)

    if args.resume:
        m = keras.models.load_model(args.resume, compile=False)
    else:
        m = model_lib.build_model(width=args.width)
    m.summary()
    cost = model_lib.estimate_cost(m)
    print(cost)

    steps = max(1, len(train_files) // args.batch) * args.epochs
    schedule = keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.02)
    m.compile(optimizer=keras.optimizers.Adam(schedule),
              loss=model_lib.tracking_loss,
              metrics=[model_lib.center_error_px, model_lib.presence_acc])

    m.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[
        keras.callbacks.ModelCheckpoint(str(args.out / "model.keras"), monitor="val_loss",
                                        save_best_only=True, verbose=1),
        keras.callbacks.CSVLogger(str(args.out / "history.csv")),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    ])

    with open(args.out / "train_config.json", "w") as f:
        json.dump({"train": [str(p) for p in args.train], "val": [str(p) for p in args.val],
                   "width": args.width, "epochs": args.epochs, "cost": cost}, f, indent=2)
    print(f"saved best model to {args.out / 'model.keras'}")


if __name__ == "__main__":
    main()

"""Loading labelled datasets (synthetic, phone, ESP32) into tf.data pipelines.

Every dataset directory has the same layout:
  <dir>/images/<file>.jpg
  <dir>/labels.csv   columns: filename,x,y,w,h,presence  (normalised, 96x96 images)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

import config


def read_labels(d: Path) -> tuple[list[str], np.ndarray]:
    files, labels = [], []
    with open(d / "labels.csv", newline="") as f:
        for row in csv.DictReader(f):
            files.append(str(d / "images" / row["filename"]))
            labels.append([float(row[k]) for k in config.OUTPUT_NAMES])
    return files, np.asarray(labels, np.float32).reshape(-1, config.NUM_OUTPUTS)


def load_dirs(dirs: list[Path]) -> tuple[list[str], np.ndarray]:
    files, labels = [], []
    for d in dirs:
        f, l = read_labels(Path(d))
        print(f"  {d}: {len(f)} samples ({int(l[:, 4].sum())} with object)")
        files += f
        labels.append(l)
    return files, np.concatenate(labels) if labels else np.zeros((0, config.NUM_OUTPUTS), np.float32)


def _decode(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (config.IMG_H, config.IMG_W))  # no-op for 96x96 data
    # Images on disk are RGB-decoded by TF; firmware also feeds RGB.
    return tf.cast(img, tf.float32) / 255.0, label


def _augment(img, label):
    # Horizontal flip: mirror x.
    flip = tf.random.uniform(()) < 0.5
    img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
    x = tf.where(flip & (label[4] > 0), 1.0 - label[0], label[0])
    label = tf.concat([[x], label[1:]], axis=0)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.75, 1.25)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    return tf.clip_by_value(img, 0.0, 1.0), label


def make_dataset(files: list[str], labels: np.ndarray, training: bool,
                 batch_size: int = config.BATCH_SIZE) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if training:
        ds = ds.shuffle(len(files), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def split(files, labels, val_frac: float, seed: int = config.SEED):
    idx = np.random.default_rng(seed).permutation(len(files))
    n_val = int(len(files) * val_frac)
    v, t = idx[:n_val], idx[n_val:]
    return ([files[i] for i in t], labels[t]), ([files[i] for i in v], labels[v])

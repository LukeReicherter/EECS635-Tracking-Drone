"""Step 3: train the CNN, shrink it to int8, and write it out for the ESP32.

    python train.py

Reads photos/ and labels.csv, writes tracker_drone/model.h.
"""
import csv

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---- load data -------------------------------------------------------------
images, labels = [], []
with open("labels.csv") as f:
    for row in csv.DictReader(f):
        img = cv2.imread("photos/" + row["file"])
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # ESP32 gives RGB
        labels.append([float(row[k]) for k in ("x", "y", "w", "h", "present")])
images = np.array(images, dtype=np.float32) / 255.0
labels = np.array(labels, dtype=np.float32)

# Hold out 15% of the photos to check the model on images it never trained on.
order = np.random.default_rng(0).permutation(len(images))
n_val = len(images) * 15 // 100
val_images, val_labels = images[order[:n_val]], labels[order[:n_val]]
images, labels = images[order[n_val:]], labels[order[n_val:]]

# Flipping a photo left-right is a free extra training example (mirror x too).
flipped = images[:, :, ::-1, :]
flipped_labels = labels.copy()
flipped_labels[:, 0] = np.where(labels[:, 4] > 0, 1 - labels[:, 0], 0)
images = np.concatenate([images, flipped])
labels = np.concatenate([labels, flipped_labels])
print(f"{len(images)} training images ({int(labels[:, 4].sum())} with the ball), "
      f"{len(val_images)} held out for checking")

# ---- the CNN ---------------------------------------------------------------
model = keras.Sequential([
    keras.Input((96, 96, 3)),
    layers.Conv2D(8, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(5, activation="sigmoid"),  # x, y, w, h, present (all 0-1)
])
model.compile(optimizer="adam", loss="mse")
model.fit(images, labels, epochs=40, batch_size=32, shuffle=True,
          validation_data=(val_images, val_labels))

# How good is it on the held-out photos?
pred = model.predict(val_images, verbose=0)
has_ball = val_labels[:, 4] > 0.5
found = (pred[:, 4] > 0.5) == has_ball
err_px = np.hypot(pred[has_ball, 0] - val_labels[has_ball, 0],
                  pred[has_ball, 1] - val_labels[has_ball, 1]) * 96
print(f"held-out: ball/no-ball correct {found.mean():.0%}, "
      f"average centre error {err_px.mean():.1f} px (of 96)")

# ---- convert to int8 TensorFlow Lite ----------------------------------------
def sample_images():
    for img in images[:300]:
        yield [img[None]]

# Fixed batch size of 1 keeps the model to the 5 ops the ESP32 sketch loads.
inp =keras.Input((96, 96, 3), batch_size=1)
fixed = keras.Model(inp, model(inp))

converter = tf.lite.TFLiteConverter.from_keras_model(fixed)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = sample_images
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite = converter.convert()

# ---- write it as a C array (same as `xxd -i`) --------------------------------
hex_bytes = ", ".join(f"0x{b:02x}" for b in tflite)
with open("tracker_drone/model.h", "w") as f:
    f.write("// Made by train.py\n#pragma once\n")
    f.write(f"alignas(16) const unsigned char model_tflite[] = {{{hex_bytes}}};\n")
    f.write(f"const unsigned int model_tflite_len = {len(tflite)};\n")
print(f"wrote tracker_drone/model.h ({len(tflite) / 1024:.0f} KB)")

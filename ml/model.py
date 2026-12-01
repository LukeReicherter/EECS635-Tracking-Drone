"""Small CNN that regresses (x, y, w, h, presence) for a single object.

Design constraints (ESP32-S3 + TFLite Micro, int8):
  * Only ops with optimised esp-nn kernels: CONV_2D, MAX_POOL_2D,
    FULLY_CONNECTED, RESHAPE, LOGISTIC. BatchNorm and ReLU fold into the conv
    at conversion time.
  * Flatten (not global pooling) before the dense head, so spatial position
    survives to the regressor.
  * Peak activation memory is the first conv output (96*96*C0 bytes in int8),
    which drives the tensor arena size.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config

BASE_FILTERS = (8, 16, 32, 32)


def build_model(width: float = 1.0, dense_units: int = 64, dropout: float = 0.2) -> keras.Model:
    filters = [max(4, int(round(f * width / 4)) * 4) for f in BASE_FILTERS]
    inp = keras.Input((config.IMG_H, config.IMG_W, config.IMG_C), name="image")
    x = inp
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    # 96 -> 48 -> 24 -> 12 -> 6
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(dense_units, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout, name="drop")(x)
    out = layers.Dense(config.NUM_OUTPUTS, activation="sigmoid", name="out")(x)
    return keras.Model(inp, out, name="tracker_cnn")


def tracking_loss(y_true, y_pred):
    """BCE on presence + L1 on the box, box term only where an object exists.

    The box term is normalised by the number of positives in the batch so the
    balance between the two terms does not depend on the negative fraction.
    """
    presence_t = y_true[:, 4]
    bce = keras.losses.binary_crossentropy(presence_t[:, None], y_pred[:, 4:5])
    box_err = tf.reduce_sum(tf.abs(y_true[:, :4] - y_pred[:, :4]), axis=1)
    n_pos = tf.maximum(tf.reduce_sum(presence_t), 1.0)
    box = tf.reduce_sum(box_err * presence_t) / n_pos
    return tf.reduce_mean(bce) + config.BOX_LOSS_WEIGHT * box


def center_error_px(y_true, y_pred):
    """Mean centre error in pixels over positive samples (training metric)."""
    p = y_true[:, 4]
    d = tf.sqrt(tf.square((y_true[:, 0] - y_pred[:, 0]) * config.IMG_W) +
                tf.square((y_true[:, 1] - y_pred[:, 1]) * config.IMG_H))
    return tf.reduce_sum(d * p) / tf.maximum(tf.reduce_sum(p), 1.0)


def presence_acc(y_true, y_pred):
    return tf.reduce_mean(tf.cast(tf.equal(y_true[:, 4] > 0.5, y_pred[:, 4] > 0.5), tf.float32))


def estimate_cost(model: keras.Model) -> dict:
    """Rough MACs and int8 sizes, to sanity-check against the ESP32-S3 budget."""
    macs = 0
    peak_act = 0
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        out_shape = layer.output.shape
        if isinstance(layer, layers.Conv2D):
            kh, kw = layer.kernel_size
            cin = layer.input.shape[-1]
            macs += out_shape[1] * out_shape[2] * out_shape[3] * kh * kw * cin
        elif isinstance(layer, layers.Dense):
            macs += layer.input.shape[-1] * layer.units
        # BN/ReLU fold into the conv in TFLite, so only conv/pool buffers count.
        if isinstance(layer, (layers.Conv2D, layers.MaxPooling2D)):
            in_shape = layer.input.shape
            in_bytes = int(in_shape[1] * in_shape[2] * in_shape[3])
            out_bytes = int(out_shape[1] * out_shape[2] * out_shape[3])
            peak_act = max(peak_act, in_bytes + out_bytes)
    return {"params": model.count_params(), "macs": int(macs),
            "approx_weights_kb_int8": model.count_params() / 1024,
            "approx_peak_activations_kb_int8": peak_act / 1024}


if __name__ == "__main__":
    m = build_model()
    m.summary()
    print(estimate_cost(m))

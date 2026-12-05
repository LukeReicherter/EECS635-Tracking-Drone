"""Shared configuration for the tracking-drone ML pipeline.

Anything here that the firmware also depends on (input size, output layout)
is written into firmware/components/tracking/model_data.h by export_tflm.py, so the two sides
cannot silently drift apart.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"          # object cutouts (RGBA PNG) + backgrounds
OUT_DIR = ROOT / "out"                # trained models, tflite, metrics
FIRMWARE_MAIN = ROOT.parent / "firmware" / "components" / "tracking"

# ---- Model input -----------------------------------------------------------
# 96x96 RGB keeps colour (the main cue for a brightly coloured object) while
# staying small: 27 KB per int8 frame. The camera captures 160x120 (QQVGA)
# and the firmware centre-crops/resizes to this.
IMG_H = 96
IMG_W = 96
IMG_C = 3

# ---- Model output ----------------------------------------------------------
# One vector of 5 sigmoid outputs, all in [0, 1]:
#   [x_center, y_center, width, height, presence]
# x/y/w/h are normalised to the image size. `presence` is the probability the
# object is in frame at all; without it the drone would chase whatever the
# regressor outputs on an empty frame.
OUTPUT_NAMES = ["x", "y", "w", "h", "presence"]
NUM_OUTPUTS = len(OUTPUT_NAMES)

# ---- Training --------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 60
LEARNING_RATE = 2e-3
BOX_LOSS_WEIGHT = 5.0      # box loss is only applied to positive samples
SEED = 1234

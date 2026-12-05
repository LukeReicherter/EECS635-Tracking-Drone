# Training log

What was trained, on what data, how it was checked, and why each decision was
made. Newest version last. All commands run from `ml/` with the project venv.

**Currently deployed: model v3** (in `firmware/components/tracking/model_data.cc` and
`simple/tracker_drone/model.h`), with presence threshold **0.7**.

Saved models: `ml/models/v1`, `v2`, `v3` (`model.keras` = full precision,
`model_int8.tflite` = what runs on the ESP32, `history.csv` = per-epoch loss).

---

## Model and metrics (same for every version)

- CNN: 4 × (3×3 conv → batch norm → ReLU → 2×2 max pool), 8/16/32/32
  filters, then dense 64 → dense 5. About 90k parameters, 97 KB as int8.
- Input: 96×96 RGB. Output: ball centre x, y, box width, height, and
  **presence** (probability the ball is in the image), all 0–1.
- Loss: binary cross-entropy on presence + 5 × L1 error on the box (box
  error only counted on images that contain the ball).
- Training: Adam, learning rate 0.002 with cosine decay, batch 64, flips and
  brightness/contrast/saturation jitter, early stopping after 15 epochs
  without improvement (the best epoch is kept).

How results are reported (`evaluate.py`):

| Metric | Meaning | Why it matters for flight |
|---|---|---|
| accuracy | ball / no ball called correctly | |
| precision | of the "ball" calls, how many were right | low → chases things that aren't the ball |
| recall | of the real balls, how many were found | low → loses the ball, lands early |
| centre error (median, px of 96) | how far the predicted centre is off | noise in turning / climbing |
| size error (median %) | box size error | noise in forward / back (distance) |
| IoU | box overlap with the label (1 = perfect) | overall box quality |

---

## v1: synthetic only (Nov 30)

**Data:** 20,000 generated images of a *computer-drawn* orange ball on
generated clutter backgrounds (`synth.py` default mode), plus 2,000 for
validation. No real photos yet; the object hadn't been chosen.

```sh
python synth.py --out data/synth --count 20000 --color orange
python synth.py --out data/synth_val --count 2000 --seed 99
python train.py --train data/synth --val data/synth_val --epochs 40
```

**Results:** looked great on synthetic validation images (centre error
3.3 px, 97% presence accuracy) and worked on the bench with a real orange
ball, while ignoring a red ball. But on real photos of the actual basketball
(measured later on the v2 test set) it was poor: 14.6 px centre error, IoU
0.09, and 22% of its "ball" calls were wrong. It also failed in bright rooms.

---

## Group data check (Dec 4)

Collin's commit `64f3195` added `ml/zipped_data.zip` (Git LFS, 509 MB) and
`ml/cutout.py` (removes photo backgrounds to make cutouts). Contents:

| Folder | Count | Checked | Result |
|---|---|---|---|
| `assets/objects` | 16 transparent PNG cutouts of the basketball | transparency, leftover background, roundness | all clean |
| `assets/backgrounds` | 35 classroom photos | scanned for orange round blobs | no ball in any (hits were a sticker, doors, skin) |
| `raw/phone` + `annotations.csv` | 71 labelled photos (59 with ball, 12 without) | every box checked against ball colour; flagged ones inspected by eye | all labels correct (low-colour boxes were fingers covering the ball) |
| `data/phone` | 395 exported 96×96 crops | viewed with boxes drawn | correct |
| ESP32 camera photos | none | | still needed |

Unzipped into `ml/assets/`, `ml/raw/phone/`, `ml/data/phone/` (all gitignored).

**Train/test split:** 10 of the 71 phone photos were held out as the test
set (`data/phone_val`, 53 crops, 34 with ball). The split is **by photo**,
not by crop: the 6 crops of one photo look nearly identical, so splitting by
crop would let the test peek at training data. Held-out photos: IMG_5591,
5596, 5601, 5604, 5614, 5616, 5622, 5627, 5630, 5636.

---

## v2: real cutouts and backgrounds + phone photos (Dec 4)

**Change:** `synth.py` now pastes the real basketball cutouts onto the real
classroom backgrounds (mixed with 30% generated backgrounds). The 342 real
phone training crops were listed 5 times so they make up ~8% of training
instead of under 2%.

`synth.py` was also changed to load and shrink the 4032×3024 backgrounds
once instead of re-reading them for every image (much faster).

```sh
python synth.py --out data/synth_real --count 20000 --objects assets/objects \
    --backgrounds assets/backgrounds --color orange
python train.py --train data/synth_real data/phone data/phone data/phone \
    data/phone data/phone --val data/phone_val --epochs 60 --out out/v2
```

Ran 35 epochs, best at epoch 20.

---

## v3: bright-light and ESP32-camera filters (Dec 4)

**Why:** v1 did badly in brightly lit rooms, and there are no ESP32 photos
yet. New module `camera_sim.py` adds two kinds of filter:

- **Harsh lighting:** overexposure with clipped highlights, glare spots,
  bright windows (backlight), strong colour casts, washed-out highlights.
- **ESP32 look:** soft lens, slight green cast, low contrast, muted
  colours, sensor noise, RGB565 colour depth. This is a generic OV2640
  profile, not yet measured from our camera.

The first version of the filters was too strong: in some images the ball
disappeared completely while the label still said "ball here", which would
teach the model to imagine balls. Fixed by toning the effects down and adding
a **visibility check**: if fewer than 35% of the ball-coloured pixels survive
inside the box, the filter is redrawn (falling back to a mild one).

**Data:**
- `synth_bright`: 20,000 synthetic images as in v2, now with harsh lighting on
  35% and the ESP32 look on 60%.
- `phone_esp32`: 3 filtered copies of each real phone training crop (1,026).
- `phone_val_bright`: a **bright-light test set**, 2 harsh-light + ESP32
  copies of each held-out test crop (106).

```sh
python synth.py --out data/synth_bright --count 20000 --objects assets/objects \
    --backgrounds assets/backgrounds --color orange
python camera_sim.py --src data/phone --dst data/phone_esp32 --copies 3
python camera_sim.py --src data/phone_val --dst data/phone_val_bright \
    --copies 2 --bright-only --seed 7
python train.py --train data/synth_bright data/phone data/phone data/phone \
    data/phone_esp32 data/phone_esp32 --val data/phone_val --epochs 60 --out out/v3
python export_tflm.py --model out/v3/model.keras --rep data/synth_bright data/phone --out out/v3
```

Ran 31 epochs, best at epoch 16.

---

## Results on held-out real photos

Threshold 0.5 unless noted.

| Model | Normal light: acc / prec / recall | centre | Bright light: acc / prec / recall | centre |
|---|---|---|---|---|
| v1 | 0.79 / 0.78 / 0.94 | 14.6 px | 0.79 / 0.93 / 0.73 | 12.9 px |
| v2 | **0.91 / 0.97 / 0.88** | **5.3 px** | 0.84 / 0.98 / 0.77 | 8.8 px |
| v3 | 0.85 / 0.88 / 0.88 | 6.0 px | 0.84 / 0.91 / 0.84 | 7.3 px |
| v3, threshold 0.7 | 0.87 / 0.94 / 0.85 | 6.0 px | **0.87 / 0.97 / 0.82** | **7.3 px** |
| v3 int8 (on ESP32), threshold 0.7 | 0.87 / 0.94 / 0.85 | 5.9 px | 0.87 / 0.97 / 0.82 | 6.9 px |

Box size error stayed around 24–26% and IoU around 0.2 for v2 and v3, so
distance (forward/back) estimates are the weakest part.

**Decision: deploy v3 with threshold 0.7.** v3 at 0.5 caught more balls in
bright light but raised more false alarms in normal light; raising the
threshold to 0.7 fixed most of that. Overall it roughly ties v2 and is
better in bright light, which was the reported problem. Int8 quantization
costs essentially nothing.

Threshold changes that came with it:
- `firmware/components/tracking/tracker.h`: lock on at presence ≥ 0.7 (was 0.6), count a
  miss below 0.45 (was 0.4).
- `simple/tracker_drone/tracker_drone.ino`: `PRESENT_THRESHOLD = 0.7`.

### Caveats

- **The test set is small** (53 crops from 10 photos), so one crop moves a
  number by about 2%. Differences of a few percent are within noise.
- **The bright-light test set is made with the same kind of filter v3
  trained on**, which favours v3. Its bright-light gain is promising but not
  proven until it's tested in a real bright room.
- **No ESP32 photos yet.** All test images are phone photos, which are
  sharper and better coloured than the ESP32 camera.
- Validation-based early stopping uses the same 53 crops that results are
  reported on, which makes the numbers slightly optimistic.

---

## Next steps

1. Take ESP32 photos of the flying room (no ball needed) and add them as
   backgrounds and "no ball" examples. See "Adding ESP32 photos later" in
   the main README.
2. Take some ESP32 photos **with** the ball, label them, and use them only as
   the test set. That's the most convincing result for the report.
3. Test v3 in a genuinely bright room with the stream viewer.
4. Improve size (distance) accuracy, the weakest output.

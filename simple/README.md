# Simple version

The same project in about 450 lines, comments included: 3 Python scripts and 2 Arduino
sketches. It's easy to read and explain, at the cost of the extras in the
full version (`ml/` and `firmware/`): no synthetic data, no smoothing or
lock-on logic, and no live debug view.

```
ESP32 camera 96x96 ──► CNN ──► x, y, size, ball? ──► "rc" command over WiFi ──► Tello
```

The Tello holds itself steady in the air. The ESP32 only decides which way to
turn, climb and move.

## Setup (once)

1. Install the [Arduino IDE](https://www.arduino.cc/en/software).
2. File > Preferences > Additional boards manager URLs, add
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
   Then Tools > Board > Boards Manager, install **esp32 by Espressif**.
3. Tools > Manage Libraries, install the TensorFlow Lite library named at the
   top of `tracker_drone/tracker_drone.ino`.
4. Board settings: Tools > Board > **XIAO_ESP32S3**, Tools > PSRAM >
   **OPI PSRAM**.
5. Python: `pip install tensorflow opencv-python pyserial numpy`.

## Step 1: collect photos

1. Upload `capture/capture.ino` to the XIAO.
2. Close the Arduino Serial Monitor (only one program can use the port).
3. Run `python collect.py COM3` (your port may differ; it's shown in the
   Arduino IDE under Tools > Port).
4. A photo is saved every half second into `photos/`. Move the ball around:
   near and far, left and right, high and low, in the room you'll fly in.
   Take about 1 in 5 photos with no ball. **Aim for 500–1000 photos.**
   Press `p` to pause and `q` to quit.

## Step 2: label automatically

```
python autolabel.py           # writes labels.csv
python autolabel.py --check   # look through the boxes, press q to stop
```

The script finds the orange pixels and boxes the biggest blob. If boxes are
missing or wrong (for example, an orange wall), adjust `LOWER`/`UPPER` at the
top of `autolabel.py`, or delete the bad photos and rerun.

## Step 3: train

```
python train.py
```

This trains the CNN, prints how well it does on photos it didn't train on,
and writes `tracker_drone/model.h`. A starter model is already included, so
the sketch works before you train your own.

## Step 4: fly

1. Open `tracker_drone/tracker_drone.ino` and set `TELLO_SSID` to your
   Tello's WiFi name (printed under its battery; looks like `TELLO-ABC123`).
2. **Leave `DRY_RUN` as `true` the first time.** Upload, open the Serial
   Monitor (115200 baud), and turn the Tello on. The XIAO connects, prints
   the battery, and prints the `rc` commands it *would* send as you move the
   ball. Check the signs: ball right → yaw positive, ball high → up positive,
   ball far → forward positive.
3. Set `DRY_RUN` to `false`, upload again. Fly in a large, bright room with a
   patterned floor. Hold the ball about 1.5 m in front of the Tello.
   It takes off after a 5 second countdown and follows the ball.
4. **It lands by itself** if it doesn't see the ball for 3 seconds, after
   60 seconds of flight, or if the battery is low. To end a flight early, hide
   the ball. In an emergency, catch the Tello from below and flip it upside
   down; its motors cut out.

## Tuning

At the top of `tracker_drone.ino`:

| Problem | Fix |
|---|---|
| Swings past the ball and back (oscillates) | lower `YAW_GAIN` / `UP_GAIN` / `FWD_GAIN` |
| Responds too slowly | raise them |
| Stops too close / too far | raise / lower `TARGET_SIZE` |
| Loses the ball when it's still visible | lower `PRESENT_THRESHOLD` |

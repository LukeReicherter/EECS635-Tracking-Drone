# EECS 635 Tracking Drone

A drone that finds a distinctive object with a CNN running on an ESP32-S3
(TensorFlow Lite Micro, int8) and flies to hold a fixed position relative to
it.

**Platform: DJI/Ryze Tello (main focus).** The parts for the custom drone
didn't arrive in time, so the project now flies a Tello. A XIAO ESP32S3 Sense
rides on top in a 3D-printed mount (`hardware/tello_mount/`), with its own
camera and LiPo. It runs the whole vision pipeline on board and flies the
Tello over WiFi with Tello SDK commands. The Tello's own camera and flight
computer are not used for tracking: the Tello only provides a body that
holds itself level and hovers. **Status (2026-12-09): working and tuned**:
the ESP32 connects, takes off, follows the ball for 60 s (left/right, up/down,
nearer/farther) and lands. In a room without orange/brown clutter it held
the ball 100% of a flight. See [Flight settings](#flight-settings-as-tuned).

**Custom drone: still possible.** The vision pipeline
(`firmware/components/tracking/`) is shared and doesn't know which drone it
flies. The custom ESP-Drone build (`drone/`) and the MSP link to a
Betaflight/INAV flight controller are still in the repo, so switching back is
a link setting, not a rewrite. See [Custom drone](#custom-drone-optional).

```
OV3660 160x120 RGB565 ──► square crop (follows the ball) + resize 96x96 ──► CNN (int8) ──► (x, y, w, h, presence)
                                                                              │
 Tello: rc over WiFi @ 20 Hz ◄─┬─ PID controller ◄── tracker (hysteresis + filter)
 custom drone: MSP RC @ 50 Hz ◄┘   (+ mission: takeoff, follow, land, failsafes)
```

| Image error                     | Command                    |
|---------------------------------|----------------------------|
| object left/right of centre     | yaw toward it              |
| object above/below centre       | climb / descend            |
| box smaller/larger than target  | pitch forward / back       |

> **Simple version:** [`simple/`](simple/README.md) is the same project in
> about 450 lines (3 Python scripts + 2 Arduino sketches, Tello over WiFi),
> easier to read and explain. The rest of this README describes the full version.

## Repository layout

```
ml/                      model pipeline (Python / TensorFlow)
  config.py              input size, output layout, training hyperparameters
  synth.py               synthetic dataset: object pasted on backgrounds, auto-labelled
  label_tool.py          label phone / ESP32 photos, export 96x96 training crops
  stream_viewer.py       live view of ESP32 predictions + ESP32 image collection
  model.py               the CNN (conv/pool x4 -> dense -> 5 sigmoid outputs) and loss
  train.py               training
  evaluate.py            metrics for float or int8 model + preview images
  export_tflm.py         int8 quantisation -> firmware/components/tracking/model_data.{h,cc}
  camera_sim.py          ESP32-camera and bright-light filters
  TRAINING_LOG.md        what was trained, on what data, results, decisions
  models/                saved models (v1, v2, v3)
firmware/                ESP-IDF project for the ESP32-S3
  main/main.cc           vision loop (core 1), Tello/MSP companion app
  main/status_led.cc     orange LED status (searching / connected / locked / error)
  main/rc_output.cc      command -> RC channels, MSP framing
  main/flight_link.cc    50 Hz sender task with stale-command failsafe
  main/debug_stream.cc   frames + predictions over USB (bench mode)
  main/tello_link.cc     Tello WiFi + SDK client (join, command/reply, 20 Hz rc sender)
  main/link_test.cc      Tello WiFi link test (no camera): reply time, loss, signal
  components/tracking/   shared vision pipeline (also used by drone/):
    camera.cc            camera setup, OV2640/OV3660 (board pin maps)
    image_proc.cc        RGB565 -> int8 model input (follow-crop + bilinear resize)
    detector.cc          TFLite Micro wrapper
    tracker.cc           lock/unlock hysteresis, outlier rejection, smoothing
    controller.cc        PID visual servo, anti-windup, slew limits
    model_data.cc        the trained model (written by ml/export_tflm.py)
  test/                  host-side unit tests + closed-loop simulation
hardware/tello_mount/    3D-printed saddle that holds the XIAO + LiPo on the Tello
drone/                   ESP-Drone flight firmware for the custom drone (unmodified, GPL-3.0)
```

## Model

* Input 96x96x3 (int8 = pixel − 128). Output `[x, y, w, h, presence]`, all
  in [0, 1]. The **presence** output is an addition to the original plan:
  without it the network has to output *some* box on every frame, and the
  drone would chase noise whenever the object leaves view.
* 4 × (Conv3x3 → BN → ReLU → MaxPool) with 8/16/32/32 filters, then
  Flatten → Dense 64 → Dense 5. ~90k parameters (~90 KB int8),
  ~8.7 M MACs per frame. `--width 1.5` or `2` trades speed for accuracy.
* Loss: BCE on presence + L1 on the box (box term only on positive samples).

## Getting started (ML)

```sh
python -m venv .venv
.venv/Scripts/activate            # Windows; source .venv/bin/activate elsewhere
pip install -r ml/requirements.txt
cd ml

# 1. Synthetic data. Until the object is chosen this renders a shaded ball;
#    afterwards pass --objects (RGBA PNG cutouts) and --backgrounds (photos).
python synth.py --out data/synth --count 20000 --color orange
python synth.py --out data/synth_val --count 2000 --seed 99

# 2. Real photos (phone and ESP32): label, then export 96x96 crops
python label_tool.py label raw/phone
python label_tool.py export raw/phone --out data/phone --crops 6

# 3. Train, evaluate, export
python train.py --train data/synth data/phone --val data/esp32
python evaluate.py --model out/model.keras --data data/esp32
python export_tflm.py --model out/model.keras --rep data/synth data/esp32
python evaluate.py --model out/model_int8.tflite --data data/esp32
```

Validate on **real ESP32 images** once you have them; synthetic validation
numbers are optimistic.

## Collecting photos of the object

The current model was trained on a procedurally drawn orange ball as a
placeholder. Once the real object is chosen, the synthetic generator needs
real cutouts of it.

**Object cutouts → `ml/assets/objects/`** (20–50 images)
1. Photograph the object from many angles, at different distances, and in
   different lighting (window light, overhead light, dim room, outdoors).
   Include some photos with harsh shadows and some slightly blurry ones.
2. Remove the background so it is transparent and save as **PNG with
   alpha**. Any tool works: remove.bg, Photoshop, GIMP, or the iOS/Android
   "lift subject" feature followed by saving as PNG. JPEGs don't have
   transparency and will be skipped.
3. Crop loosely around the object. `synth.py` trims transparent borders.

**Backgrounds → `ml/assets/backgrounds/`** (100+ images, JPEG is fine)
- Photos of the places you will fly: the room or hallway, the floor, walls,
  ceiling, and windows, from roughly drone height and angle.
- Add some unrelated scenes for variety. Anything without the object works.
- **Make sure the object is not in any background photo**, or it will be
  learned as "not the object".

**Real labelled photos → `ml/raw/phone/`** (100+ images)
- Phone photos that *include* the object in realistic flying scenes, near
  and far, including near the edges of the frame. Also take ~20% of photos
  with no object in them. Label them with `label_tool.py`.

**ESP32 camera photos → `ml/raw/esp32/`**
- Collected with `stream_viewer.py` (debug stream mode). These matter most
  because they show the real camera's colour, blur and noise. Hold out some
  for validation (`--val data/esp32`).

Then regenerate and retrain:

```sh
python synth.py --out data/synth --count 20000 \
    --objects assets/objects --backgrounds assets/backgrounds --color <hue>
python train.py --train data/synth data/phone --val data/esp32
```

`--color` should still be set to roughly the object's colour (a name such as
`orange` or a hue in [0, 1]) so the distractor clutter avoids that colour.

### Camera and lighting filters (`ml/camera_sim.py`)

Until there are enough real ESP32 photos, filters approximate them:

- **ESP32 look:** soft lens, slight green cast, low contrast, muted colours,
  sensor noise and RGB565 colour depth (a generic OV2640 profile, not yet
  measured from our camera).
- **Harsh lighting:** overexposure with blown highlights, glare, bright
  windows (backlight) and strong colour casts. Added because the first model
  failed in brightly lit rooms.

`synth.py` applies them automatically (`--bright-frac`, `--esp32-frac`).
Filtered copies of real labelled photos, and a bright-light test set:

```sh
python camera_sim.py --src data/phone --dst data/phone_esp32 --copies 3
python camera_sim.py --src data/phone_val --dst data/phone_val_bright --copies 2 --bright-only
```

A filter is redrawn if it would wash the ball out completely, so a label
never claims a ball the image doesn't show.

### Adding ESP32 photos later

ESP32 photos **don't need the ball** to be useful:

```sh
# 1. In the flying room, with the debug-stream firmware: press "a", walk around
python stream_viewer.py --port COM3 --save raw/esp32_room
# 2. Use them as "no ball" training data...
python label_tool.py negatives raw/esp32_room --out data/esp32_neg --crops 3
# 3. ...and as backgrounds for the synthetic ball images
python synth.py --out data/synth_bright --count 20000 --objects assets/objects     --backgrounds raw/esp32_room assets/backgrounds --color orange
```

ESP32 photos **with** the ball (`raw/esp32`, labelled with `label_tool.py`)
are the best test set; keep them out of training.

## Getting started (firmware)

Requires ESP-IDF ≥ 5.3. Dependencies (`esp-tflite-micro`, `esp32-camera`)
are fetched automatically by the component manager.

```sh
cd firmware
idf.py set-target esp32s3
idf.py menuconfig        # "Tracking drone": board, link mode, tuning
idf.py build flash monitor
```

Run the platform-independent tests (tracker, controller, preprocessing, MSP,
closed-loop sim) on a PC with `firmware/test/run_tests.sh`.
`SIM_TRACE=1 firmware/test/test_host` prints the simulated flight for gain tuning.

### Quickest test: model on a laptop, Tello's own camera

`ml/tello_laptop.py` runs the **same int8 model file** as the ESP32 on a
laptop (Mac or Windows), using the Tello's camera, and flies the Tello with
the same tracker/controller logic (a Python copy, checked to match the C++
exactly). No XIAO needed. It's a stepping stone: the project's result still
has to come from the CNN running on the ESP32.

```sh
# once, with Python 3.10-3.12
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r ml/requirements-laptop.txt
cd ml
# join the laptop to the Tello's WiFi (TELLO-xxxxxx), then
python tello_laptop.py                         # watch only: video, box, commands
python tello_laptop.py --fly                   # flies: press T to take off
python tello_laptop.py --fly --record f1.mp4   # also records the annotated video
```

Keys (click the video window first): **T** take off, **L** land,
**ESC emergency motor stop** (the drone drops), **Q** land and quit. It lands
by itself when the ball is lost for 3 s or after 60 s. On macOS, click
**Allow** when asked whether Python may accept incoming network connections
(the video arrives over UDP). The Tello's camera is wider than the ESP32's,
so the follow distance uses `--target-size 0.15` (bigger = closer).

### Flying the Tello (main platform)

The Tello flies itself, so the ESP32 only has to send high-level commands;
the vision, tracker, controller and mission logic are the same code
(`firmware/components/tracking/`) that would run on the custom drone.

The XIAO rides on the Tello, joins its WiFi (any `TELLO-xxxx` network, found
automatically) and sends Tello SDK commands: `takeoff`, then
`rc <left/right> <fwd/back> <up/down> <yaw>` 20 times a second, then `land`.

**Before the first flight:** charge the Tello, fly it once with the Tello app
(this also updates its firmware), and use a bright room with a patterned
floor: the Tello holds position with a downward camera.

**Mounting:** the printed saddle in `hardware/tello_mount/` (see its README)
snaps onto the Tello's sides and holds the XIAO upright in the prop-free
middle of the top, with the camera looking forward. The Tello's USB port does
not power the XIAO: it needs its own 1S LiPo (we use an LP502535, 400 mAh).
A lead is soldered to the XIAO's battery pads (BAT+/BAT− underneath, red to
+) and ends in a plug the battery connects to. **Check the plug before each
flight:** after many plug/unplug cycles a pin slid back out of the battery's
plug, the contact dropped out under vibration, and the XIAO restarted
mid-flight (`brownout` in the flight record). Push the pins back in until
they click, or replace the plug. Don't cover the sensors on the Tello's
underside.

The camera is mounted upside down on the Tello, so the Tello builds flip the
image (`CONFIG_DRONE_CAMERA_VFLIP=y` in `sdkconfig.tello`/`sdkconfig.debug`;
no horizontal mirror, the sensor already mirrors). If the camera is ever
mounted the other way up, set it to `n`, or the drone climbs when it should
descend.

**0. WiFi link test (no camera, nothing moves):** the first thing to run. The
XIAO can stay plugged into the laptop next to the Tello; it doesn't need to
be on the drone.

```sh
cd firmware
idf.py -B build_linktest -D SDKCONFIG=build_linktest/sdkconfig -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.tello;sdkconfig.tello_linktest" -p PORT flash monitor
```

(`PORT` = `COM3` on Windows, `/dev/cu.usbmodem101` on a Mac; `ls /dev/cu.usbmodem*`.)
Disconnect your phone/laptop from the Tello's WiFi (it takes one controller at
a time), then turn the Tello on. Expected log:

```
tello: found TELLO-B624D7 (signal -42 dBm)
tello: connected, SDK mode on
linktest: wifi?     -> 90 (47 ms)
linktest: battery?  -> 74 (52 ms)
linktest: reply 17/23/54 ms (min/avg/max) | lost 0/10 | xiao rssi -20 dBm | tello wifi 90 | battery 74%
```

A summary line comes every 10 s. Good: replies under ~100 ms, `lost 0`, xiao
rssi above about −70 dBm. `unknown command` for `sdk?`/`sn?` is normal on a
plain Tello. (Our result on 2026-12-08: ~20 ms average, 0 lost in 50, −20 to
−58 dBm.)

*Flight check (optional):* set `CONFIG_DRONE_TELLO_LINK_TEST_FLY=y` in
`firmware/sdkconfig.tello_linktest`, delete `build_linktest/sdkconfig`, build
and flash **with the Tello OFF**. Then turn the Tello on: 5 s after connecting
it takes off, hovers 5 s (`rc 0 0 0 0` at 20 Hz) and lands. Set it back to `=n`
afterwards and reflash: while that firmware is on the XIAO, every reset near a
powered Tello is a takeoff. (Worked on 2026-12-08, XIAO on USB at the laptop.)

The Tello heats up sitting on the ground with WiFi on (`temp?` 85–90 °C);
turn it off between tests. The XIAO also runs hot (50–60 °C) with WiFi on;
that's normal.

**1. Dry run (default):** connects and logs, never takes off.

```sh
cd firmware
idf.py -B build_tello -D SDKCONFIG=build_tello/sdkconfig     -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.tello" -p COM3 flash monitor
```

Turn the Tello on (yellow blinking light), with the XIAO plugged into USB.
The log shows it finding the Tello, the battery level, a 10 s countdown,
`(dry run) would take off`, then the `rc` commands it would send. Check the
signs with the ball:

| Move the ball | Expected `rc 0 F U Y` |
|---|---|
| to the right | Y (yaw) positive |
| up | U positive |
| farther away | F (forward) positive |
| hide it for 3 s | `would land now: lost the target`, then it starts over |

**2. Real flight (60 s):** the `sdkconfig.tello_fly` overlay turns dry run
off and limits the flight to 60 s. Flash **with the Tello OFF** (the XIAO
takes off as soon as it finds a powered Tello):

```sh
cd firmware
idf.py -B build_tello_fly -D SDKCONFIG=build_tello_fly/sdkconfig -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.tello;sdkconfig.tello_fly" -p PORT flash
```

**It will not take off while the XIAO is plugged into a computer** (it
detects the USB host, logs `USB connected to a computer: NOT taking off`,
fast-blinks the LED and holds the countdown). Unplug USB and run the XIAO on
its LiPo to fly.

**It will not take off again after a restart mid-flight.** If the XIAO
restarts during a flight (loose LiPo plug, brownout, crash), or restarts by
itself, it sends `land` instead of starting a new countdown, fast-blinks the
LED, and saves `XIAO RESTARTED ...` as the flight record. It also never sends
`takeoff` to a Tello that reports a height above 0. Unplug and replug the
LiPo to fly again.

Put the Tello on the floor with
2 m clear, stand 1–1.5 m in front of it with the ball, and turn the Tello on.
About 10 s after connecting it takes off, follows the ball, and lands after
60 s. Turn the Tello off afterwards. (Worked on 2026-12-08; 60 s flights on
2026-12-09.)

**Fly in a plain room.** The model mostly uses colour: tan walls, wood,
brown furniture or other orange things in view make it lose the ball or lock
onto the wrong thing. The same firmware held the ball 87% of a flight in a
cluttered room and 100% in a plain one.

It lands by itself when the ball is lost for 3 s, after the flight time, if
the XIAO stops sending commands for 2 s, or (Tello's own feature) on low
battery. To end a flight early, hide the ball. **Emergency:** catch the Tello
from below and tilt it upside down; its motors stop.

**Status LED** (orange, on the XIAO), for running without a USB log:

| LED | Meaning |
|---|---|
| short blink every second | searching for the Tello's WiFi |
| slow even blink | connected, ball not seen |
| solid | ball locked (tracking) |
| fast blink | error: camera not found (reseat the camera ribbon / Sense board), Tello link failed, the Tello **did not take off** (e.g. battery under 20%), the XIAO is on USB (no takeoff), or it **restarted mid-flight** (no takeoff until the LiPo is unplugged and replugged). Plug in USB to see why. |
| off after a flight | flew and landed normally |

Each real flight's outcome is saved on the XIAO and kept until the next
flight. Turn the Tello off, plug the XIAO into USB (it won't take off) and
open the monitor; the first lines say one of:

```
PREVIOUS RUN (...): flew 67 s, landed: time limit | ball locked 100% of 1300 frames | rc avg/max fwd 15/45 up 7/28 yaw 10/46 | 1200 rc sent
PREVIOUS RUN (...): did NOT take off: takeoff failed (battery 14%, takeoff reply "error")
PREVIOUS RUN (...): XIAO RESTARTED DURING A FLIGHT 41 s into the flight (reason: brownout (battery voltage dropped)) -> did NOT take off again, sent land
```

How to read the summary: `ball locked` low = it doesn't see the ball well
(room, lighting, distance); locked but small `rc` values = it tracks but
moves gently (raise aggression); `rc sent` near 0 = commands aren't reaching
the Tello. A `brownout` restart = the XIAO's power dropped out: check the
battery plug (see Mounting) and the charge. `flew` includes the ~7 s takeoff.

No LED at all on battery power means the XIAO isn't running (the red charge
LED is off on battery; that's normal). If the log says `Detected camera not
supported` / `camera init failed`, the camera ribbon or the Sense board has
come loose: reseat both and tape the ribbon down.

#### Flight settings (as tuned)

All in `firmware/sdkconfig.tello_fly`. After changing one, delete
`build_tello_fly/sdkconfig`, then build and flash.

| Setting | Value | Why |
|---|---|---|
| `CONFIG_DRONE_MAX_FLIGHT_S` | 60 | flight length (s) |
| `CONFIG_DRONE_AGGRESSION_PCT` | 150 | 100 reacted too slowly; 150 is clearly better and doesn't overshoot |
| `CONFIG_DRONE_FAST_TRACKING` | y | keeps the lock through short blurry gaps (8 missed frames), relocks after 2 hits, less smoothing, more yaw lead. Ball locked went from 55% to 87% of a flight |
| `CONFIG_DRONE_FOLLOW_CROP` | y (default) | the camera is 4:3 but the model sees a square; the square now slides toward the ball, so it sees 33% further left/right before losing it |
| `CONFIG_DRONE_TARGET_SIZE_PCT` | 12 | follow distance: the ball fills ~12% of the frame at about 1–1.2 m (the 25% default meant ~40 cm) |
| `CONFIG_DRONE_TELLO_WIFI_TX_DBM` | 10 (default) | lower WiFi transmit power = smaller current spikes on the XIAO's LiPo; the Tello is a few cm away |

Safety behaviour that is always on in flight builds: no takeoff while on USB,
no second takeoff after a restart mid-flight, no takeoff if the Tello reports
a height above 0, landing when the ball is lost for 3 s, and landing if
vision stops sending commands for 2 s.

**Aggression** (how fast and hard it chases the ball):
`CONFIG_DRONE_AGGRESSION_PCT`, 100 = the controller's base gains; the Tello
flights use 150. It scales the controller gains, the top speeds
(yaw/climb/forward, capped at full stick) and how fast commands may change.
To change it, go in steps of 25 (175, 200, ...), delete
`build_tello_fly/sdkconfig`, rebuild and flash, and test each step: too high
overshoots and wobbles side to side. The laptop script has the same option:
`python tello_laptop.py --fly --aggression 150`.

Other settings (`idf.py menuconfig` → Tracking drone): countdown, flight
time, lost-ball time, minimum battery, `rc` scale (lower = gentler), follow
distance (`DRONE_TARGET_SIZE_PCT`).

## Custom drone (optional)

Still supported, not the current focus. The plan was a custom quad running the
ESP-Drone flight firmware (`drone/`, Crazyflie-based) with the XIAO as a
companion computer. To go back to it:

- Select the MSP link (`idf.py menuconfig` → Tracking drone → Flight
  controller link → MSP) instead of the Tello link. The tracker, controller
  and model are unchanged.
- Height: ESP-Drone has no barometer enabled here and an IMU alone can't hold
  height, so either add a height sensor (VL53L1X time-of-flight, already
  supported by ESP-Drone) or keep throttle on the pilot and let the ESP32
  control only yaw and pitch (`msp_override_channels_mask = 11`).
- Follow the bring-up order below, props off until step 4.

### Bring-up order (props off until step 4)

1. **Debug stream.** Enable `DRONE_DEBUG_STREAM`, flash, run
   `python ml/stream_viewer.py --port COMx`. Check colours look right (else
   toggle `DRONE_RGB565_BIG_ENDIAN`), check orientation, and check the box
   follows the object. Collect ESP32 images with space / `a`.
2. **Dry run.** Disable the debug stream, keep link = dry run. Move the
   object around and watch the logged yaw/pitch/climb commands for the right
   signs.
3. **MSP, props off.** Switch link to MSP, wire ESP32 TX → FC RX (and RX ←
   TX, common GND). In Betaflight Configurator's receiver tab, check the
   sticks move when the object moves.
4. **Tethered/low flight** with the pilot holding the override switch.

### Flight controller assumption (to confirm)

The firmware assumes the ESP32 is a companion to a Betaflight (or INAV)
flight controller and sends `MSP_SET_RAW_RC`. The safest setup is
Betaflight's **MSP Override** mode: the pilot's radio stays the receiver,
arming stays on the radio, and a switch hands roll/pitch/yaw(/throttle) to the
ESP32 (`set msp_override_channels_mask = 15` for AETR, or `11` to keep
throttle on the pilot). Flipping the switch back gives full manual control.
Throttle control without an altitude-hold mode is crude
(`DRONE_HOVER_THROTTLE_US` ± climb), so keeping throttle on the pilot for
first flights is recommended.

If the vision loop stalls for more than `DRONE_CMD_TIMEOUT_MS`, the link sends
neutral sticks. If the target is lost, commands ramp to neutral.

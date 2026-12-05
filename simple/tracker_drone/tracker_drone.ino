// Step 4: the ESP32 finds the ball with the CNN and steers a Tello over WiFi.
//
// Arduino IDE: board "XIAO_ESP32S3", Tools > PSRAM > "OPI PSRAM".
// Library: "tflm_esp32" (Tools > Manage Libraries), TensorFlow Lite for ESP32.
#include <tflm_esp32.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_camera.h"
#include "model.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ---------------- settings ----------------
const char* TELLO_SSID = "TELLO-XXXXXX";  // your Tello's WiFi name
const bool DRY_RUN = true;   // true = never take off, just print what it would do

const float PRESENT_THRESHOLD = 0.7;  // how sure the CNN must be that it sees the ball
const float TARGET_SIZE = 0.25;       // ball size (fraction of image) to hold; bigger = closer
const float YAW_GAIN = 120;           // turn speed per unit of left/right error
const float UP_GAIN = 100;            // climb speed per unit of up/down error
const float FWD_GAIN = 200;           // forward speed per unit of size error
const int MAX_SPEED = 40;             // Tello rc values go -100..100; keep it gentle

const uint32_t LOST_LAND_MS = 3000;    // land if the ball is missing this long
const uint32_t MAX_FLIGHT_MS = 60000;  // land after this long no matter what
const int MIN_BATTERY = 20;            // percent; won't take off below this
// ------------------------------------------

WiFiUDP udp;
const IPAddress TELLO_IP(192, 168, 10, 1);
const int TELLO_PORT = 8889;

tflite::MicroInterpreter* interpreter;
bool flying = false;
uint32_t takeoffTime = 0;
uint32_t lastSeen = 0;

// ---------------- camera (XIAO ESP32S3 Sense pins) ----------------
bool startCamera() {
  camera_config_t c = {};
  c.pin_pwdn = -1;   c.pin_reset = -1;  c.pin_xclk = 10;
  c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14;
  c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_96X96;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  return esp_camera_init(&c) == ESP_OK;
}

// ---------------- CNN ----------------
bool startModel() {
  const tflite::Model* model = tflite::GetModel(model_tflite);
  static tflite::MicroMutableOpResolver<5> ops;  // the 5 layer types our CNN uses
  ops.AddConv2D();
  ops.AddMaxPool2D();
  ops.AddReshape();
  ops.AddFullyConnected();
  ops.AddLogistic();

  const int ARENA_SIZE = 150 * 1024;  // working memory for the CNN
  uint8_t* arena = (uint8_t*)heap_caps_malloc(ARENA_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!arena) arena = (uint8_t*)heap_caps_malloc(ARENA_SIZE, MALLOC_CAP_SPIRAM);
  static tflite::MicroInterpreter interp(model, ops, arena, ARENA_SIZE);
  if (interp.AllocateTensors() != kTfLiteOk) return false;
  interpreter = &interp;
  Serial.printf("model ready, memory used %d bytes\n", (int)interp.arena_used_bytes());
  return true;
}

// Takes a photo, runs the CNN. Outputs are 0-1: centre x, y, box w, h, present.
bool findBall(float& x, float& y, float& w, float& h, float& present) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return false;
  int8_t* input = interpreter->input(0)->data.int8;
  for (int i = 0; i < 96 * 96; i++) {
    uint16_t p = (fb->buf[2 * i] << 8) | fb->buf[2 * i + 1];  // RGB565, high byte first
    input[3 * i + 0] = ((p >> 11) & 0x1F) * 255 / 31 - 128;   // red
    input[3 * i + 1] = ((p >> 5) & 0x3F) * 255 / 63 - 128;    // green
    input[3 * i + 2] = (p & 0x1F) * 255 / 31 - 128;           // blue
  }
  esp_camera_fb_return(fb);

  if (interpreter->Invoke() != kTfLiteOk) return false;
  TfLiteTensor* out = interpreter->output(0);
  auto value = [&](int i) { return (out->data.int8[i] - out->params.zero_point) * out->params.scale; };
  x = value(0); y = value(1); w = value(2); h = value(3); present = value(4);
  return true;
}

// ---------------- Tello ----------------
// Sends a text command. If waitMs > 0, waits for the Tello's reply ("ok", a number, ...).
String tello(const String& cmd, uint32_t waitMs) {
  while (udp.parsePacket() > 0) {  // throw away old replies
    while (udp.available()) udp.read();
  }
  udp.beginPacket(TELLO_IP, TELLO_PORT);
  udp.print(cmd);
  udp.endPacket();
  uint32_t start = millis();
  while (millis() - start < waitMs) {
    if (udp.parsePacket() > 0) {
      char buf[64];
      int n = udp.read(buf, sizeof(buf) - 1);
      buf[max(n, 0)] = 0;
      return String(buf);
    }
    delay(10);
  }
  return "";
}

void land(const char* reason) {
  if (DRY_RUN) {  // just report it, then keep testing
    Serial.printf("(dry run) would land now: %s\n", reason);
    takeoffTime = lastSeen = millis();
    return;
  }
  Serial.printf("LANDING: %s\n", reason);
  tello("rc 0 0 0 0", 0);
  tello("land", 8000);
  flying = false;
}

int limit(float v) { return constrain((int)v, -MAX_SPEED, MAX_SPEED); }

// ---------------- main ----------------
void setup() {
  Serial.begin(115200);
  delay(2000);
  if (!startCamera()) { Serial.println("camera failed"); while (true) delay(1000); }
  if (!startModel()) { Serial.println("model failed"); while (true) delay(1000); }

  Serial.printf("connecting to %s ...\n", TELLO_SSID);
  WiFi.begin(TELLO_SSID);  // the Tello's WiFi has no password
  while (WiFi.status() != WL_CONNECTED) delay(200);
  udp.begin(9000);

  if (tello("command", 2000) != "ok") {  // puts the Tello in SDK mode
    Serial.println("Tello didn't answer. Is it on and is the SSID right?");
    while (true) delay(1000);
  }
  int battery = tello("battery?", 2000).toInt();
  Serial.printf("Tello battery: %d%%\n", battery);
  if (battery < MIN_BATTERY) { Serial.println("battery too low, not flying"); while (true) delay(1000); }

  if (DRY_RUN) {
    Serial.println("DRY RUN: not taking off. Move the ball and watch the commands.");
  } else {
    for (int i = 5; i > 0; i--) { Serial.printf("taking off in %d\n", i); delay(1000); }
    if (tello("takeoff", 10000) != "ok") { Serial.println("takeoff failed"); while (true) delay(1000); }
  }
  flying = true;
  takeoffTime = lastSeen = millis();
}

void loop() {
  if (!flying) { delay(100); return; }  // landed: do nothing

  float x, y, w, h, present;
  if (!findBall(x, y, w, h, present)) return;
  uint32_t now = millis();

  int yaw = 0, up = 0, fwd = 0;  // hover unless we see the ball
  if (present > PRESENT_THRESHOLD) {
    lastSeen = now;
    float size = sqrt(w * h);
    yaw = limit(YAW_GAIN * (x - 0.5));             // ball right of centre -> turn right
    up = limit(UP_GAIN * (0.5 - y));               // ball above centre -> climb
    fwd = limit(FWD_GAIN * (TARGET_SIZE - size));  // ball too small (far) -> go forward
  }

  // rc <left/right> <forward/back> <up/down> <yaw>
  String cmd = "rc 0 " + String(fwd) + " " + String(up) + " " + String(yaw);
  if (!DRY_RUN) tello(cmd, 0);
  Serial.printf("ball %.2f  x=%.2f y=%.2f size=%.2f  ->  %s\n", present, x, y, sqrt(w * h), cmd.c_str());

  if (now - lastSeen > LOST_LAND_MS) land("lost the ball");
  else if (now - takeoffTime > MAX_FLIGHT_MS) land("time limit");
}

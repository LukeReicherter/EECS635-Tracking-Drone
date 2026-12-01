// Step 1 (ESP32 side): sends a 96x96 camera photo over USB whenever the PC
// sends the letter 'c'. Use with collect.py.
//
// Arduino IDE: board "XIAO_ESP32S3", Tools > PSRAM > "OPI PSRAM".
#include "esp_camera.h"

// XIAO ESP32S3 Sense camera pins
camera_config_t cameraConfig() {
  camera_config_t c = {};
  c.pin_pwdn = -1;   c.pin_reset = -1;  c.pin_xclk = 10;
  c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14;
  c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_RGB565;  // 2 bytes per pixel, colour
  c.frame_size = FRAMESIZE_96X96;     // exactly the size the CNN uses
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;   // always the newest photo
  return c;
}

void setup() {
  Serial.begin(115200);
  camera_config_t config = cameraConfig();
  if (esp_camera_init(&config) != ESP_OK) {
    while (true) {
      Serial.println("camera init failed");
      delay(1000);
    }
  }
}

void loop() {
  if (Serial.available() && Serial.read() == 'c') {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) return;
    Serial.write("IMG\n");
    Serial.write(fb->buf, fb->len);  // 96 * 96 * 2 bytes
    esp_camera_fb_return(fb);
  }
}

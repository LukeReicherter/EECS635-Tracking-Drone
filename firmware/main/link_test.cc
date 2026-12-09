#include "link_test.h"

#include "sdkconfig.h"

#if CONFIG_DRONE_LINK_TELLO && CONFIG_DRONE_TELLO_LINK_TEST

#include <algorithm>
#include <cstdlib>

#include "controller.h"
#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "status_led.h"
#include "tello_link.h"

static const char* TAG = "linktest";

#if CONFIG_DRONE_TELLO_LINK_TEST_FLY
static constexpr bool kFly = true;
#else
static constexpr bool kFly = false;
#endif

// ---- Runtime log for battery tests -----------------------------------------
// Saves uptime to flash every 30 s. On the next boot (plugged into USB) the
// log shows how long the previous run lasted, i.e. how long the battery did.
static void ReportPreviousRun() {
  nvs_flash_init();  // also called by the WiFi start-up; a second call is fine
  nvs_handle_t h;
  if (nvs_open("linktest", NVS_READWRITE, &h) != ESP_OK) return;
  uint32_t up = 0;
  if (nvs_get_u32(h, "up_s", &up) == ESP_OK && up > 0) {
    ESP_LOGW(TAG, "PREVIOUS RUN lasted about %lu min %lu s (saved every 30 s, so up to 30 s more)",
             (unsigned long)(up / 60), (unsigned long)(up % 60));
  } else {
    ESP_LOGI(TAG, "no previous run recorded");
  }
  nvs_set_u32(h, "up_s", 0);
  nvs_commit(h);
  nvs_close(h);
}

static void RuntimeTask(void*) {
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(30000));
    nvs_handle_t h;
    if (nvs_open("linktest", NVS_READWRITE, &h) == ESP_OK) {
      nvs_set_u32(h, "up_s", static_cast<uint32_t>(esp_timer_get_time() / 1000000));
      nvs_commit(h);
      nvs_close(h);
    }
  }
}

// One request, timed. Returns round-trip ms, or -1 if no reply.
static int Timed(const char* cmd, char* reply, size_t n, int timeout_ms = 1000) {
  const int64_t t0 = esp_timer_get_time();
  const int len = tello::Query(cmd, reply, n, timeout_ms);
  return len > 0 ? static_cast<int>((esp_timer_get_time() - t0) / 1000) : -1;
}

static void HoverTest() {
  // SAFETY: never take off while plugged into a computer.
  if (usb_serial_jtag_is_connected()) {
    ESP_LOGW(TAG, "USB connected to a computer: skipping the fly test. Unplug USB (run on the LiPo) to fly.");
    return;
  }
  ESP_LOGW(TAG, ">>> FLY TEST: taking off in 5 s. Stand clear.");
  for (int i = 5; i > 0; --i) {
    ESP_LOGW(TAG, "%d...", i);
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
  if (!tello::Takeoff()) {
    ESP_LOGE(TAG, "takeoff refused (battery low? not on a flat surface?). Skipping fly test.");
    return;
  }
  // Hover: keep publishing neutral sticks so the rc sender (20 Hz) stays fresh.
  ESP_LOGW(TAG, "hovering 5 s (rc 0 0 0 0 at %d Hz)", CONFIG_DRONE_LINK_RATE_HZ);
  const int64_t end = esp_timer_get_time() + 5000000;
  while (esp_timer_get_time() < end) {
    tello::Publish(Command{}, true);
    vTaskDelay(pdMS_TO_TICKS(50));
  }
  ESP_LOGW(TAG, "landing: %s", tello::Land() ? "ok" : "NO REPLY (catch it / it will auto-land)");
}

void RunTelloLinkTest() {
  ESP_LOGI(TAG, "Tello link test (%s)", kFly ? "WILL take off once" : "ground only, nothing moves");
  ReportPreviousRun();
  status_led::Start();
  status_led::Set(status_led::Mode::kSearching);
  xTaskCreate(RuntimeTask, "runtime", 4096, nullptr, 3, nullptr);
  if (!tello::Start(!kFly)) {
    ESP_LOGE(TAG, "could not connect. Tello on? Phone/laptop disconnected from its WiFi?");
    return;
  }

  char r[64];
  // Info (some answers only exist on newer firmware / SDK 2.0; "unknown" is fine)
  const char* info[] = {"sdk?", "sn?", "wifi?", "battery?", "temp?"};
  for (const char* q : info) {
    const int ms = Timed(q, r, sizeof r, 2000);
    ESP_LOGI(TAG, "%-9s -> %s (%d ms)", q, ms >= 0 ? r : "(no reply)", ms);
  }

  if (kFly) HoverTest();

  // Endless 1 Hz ping, summary every 10 pings.
  int sent = 0, lost = 0, rtt_min = 1 << 30, rtt_max = 0, rtt_sum = 0, got = 0;
  int snr = -1, battery = -1, fails_in_a_row = 0;
  for (int i = 1;; ++i) {
    const int ms = Timed("battery?", r, sizeof r);
    ++sent;
    fails_in_a_row = ms < 0 ? fails_in_a_row + 1 : 0;
    status_led::Set(fails_in_a_row >= 3 ? status_led::Mode::kError : status_led::Mode::kSolid);
    if (ms < 0) {
      ++lost;
      ESP_LOGW(TAG, "ping %d: NO REPLY (xiao rssi %d dBm)", i, tello::Rssi());
    } else {
      battery = std::atoi(r);
      rtt_min = std::min(rtt_min, ms);
      rtt_max = std::max(rtt_max, ms);
      rtt_sum += ms;
      ++got;
    }
    if (i % 10 == 0) {
      if (Timed("wifi?", r, sizeof r) >= 0) snr = std::atoi(r);
      ESP_LOGI(TAG,
               "up %lld s | reply %d/%d/%d ms (min/avg/max) | lost %d/%d | xiao rssi %d dBm | tello wifi %d"
               " | tello battery %d%%",
               esp_timer_get_time() / 1000000,
               got ? rtt_min : -1, got ? rtt_sum / got : -1, got ? rtt_max : -1, lost, sent,
               tello::Rssi(), snr, battery);
      sent = lost = got = rtt_sum = rtt_max = 0;
      rtt_min = 1 << 30;
    }
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}

#else
void RunTelloLinkTest() {}
#endif

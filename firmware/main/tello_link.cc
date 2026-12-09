#include "tello_link.h"

#include <cstdlib>
#include <cstring>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"
#include "rc_output.h"
#include "sdkconfig.h"

#if CONFIG_DRONE_LINK_TELLO  // Tello-only settings below exist only in Tello builds

static const char* TAG = "tello";

namespace tello {
namespace {

constexpr const char* kTelloIp = "192.168.10.1";
constexpr int kTelloPort = 8889;
constexpr int kLocalPort = 9000;
constexpr int64_t kStaleLandUs = 2000000;  // no vision commands this long -> land

constexpr EventBits_t kGotIp = BIT0;
EventGroupHandle_t g_events;
SemaphoreHandle_t g_request_mutex;
int g_sock = -1;
sockaddr_in g_dest = {};
bool g_dry_run = true;

portMUX_TYPE g_lock = portMUX_INITIALIZER_UNLOCKED;
Command g_cmd;
bool g_active = false;
int64_t g_cmd_us = 0;
volatile bool g_failsafe_landed = false;
volatile int g_rc_sent = 0;

void OnEvent(void*, esp_event_base_t base, int32_t id, void*) {
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
    xEventGroupClearBits(g_events, kGotIp);
    ESP_LOGW(TAG, "WiFi disconnected, reconnecting");
    esp_wifi_connect();
  } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
    xEventGroupSetBits(g_events, kGotIp);
  }
}

// Scans for the Tello's access point. Returns true and fills ssid if found.
bool FindTello(char* ssid, size_t ssid_size) {
  wifi_scan_config_t scan = {};
  if (esp_wifi_scan_start(&scan, true) != ESP_OK) return false;
  uint16_t n = 20;
  static wifi_ap_record_t recs[20];  // static: ~1.6 KB, too big for the main task stack
  esp_wifi_scan_get_ap_records(&n, recs);
  const char* want = CONFIG_DRONE_TELLO_SSID;
  int best = -1;
  for (int i = 0; i < n; ++i) {
    const char* s = reinterpret_cast<const char*>(recs[i].ssid);
    const bool match = want[0] ? std::strcmp(s, want) == 0
                               : (std::strncmp(s, "TELLO-", 6) == 0 || std::strncmp(s, "RMTT-", 5) == 0);
    if (match && (best < 0 || recs[i].rssi > recs[best].rssi)) best = i;
  }
  if (best < 0) return false;
  std::strncpy(ssid, reinterpret_cast<const char*>(recs[best].ssid), ssid_size - 1);
  ssid[ssid_size - 1] = 0;
  ESP_LOGI(TAG, "found %s (signal %d dBm)", ssid, recs[best].rssi);
  return true;
}

bool ConnectWifi() {
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    err = nvs_flash_init();
  }
  ESP_ERROR_CHECK(err);
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));
  ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, OnEvent, nullptr));
  ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, OnEvent, nullptr));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_start());
  // Lower TX power = smaller current spikes = no brownouts on the small LiPo.
  esp_wifi_set_max_tx_power(CONFIG_DRONE_TELLO_WIFI_TX_DBM * 4);  // 0.25 dBm units

  char ssid[33];
  for (int attempt = 1; !FindTello(ssid, sizeof ssid); ++attempt) {
    ESP_LOGW(TAG, "no Tello WiFi found (attempt %d). Is the Tello on (yellow blinking light)?", attempt);
    vTaskDelay(pdMS_TO_TICKS(2000));
  }
  wifi_config_t wc = {};
  std::memcpy(wc.sta.ssid, ssid, std::strlen(ssid));
  wc.sta.threshold.authmode = WIFI_AUTH_OPEN;  // the Tello's WiFi has no password
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wc));
  ESP_ERROR_CHECK(esp_wifi_connect());
  const EventBits_t bits = xEventGroupWaitBits(g_events, kGotIp, pdFALSE, pdTRUE, pdMS_TO_TICKS(15000));
  return bits & kGotIp;
}

void SetTimeout(int ms) {
  timeval tv = {ms / 1000, (ms % 1000) * 1000};
  setsockopt(g_sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
}

void Send(const char* cmd) {
  sendto(g_sock, cmd, std::strlen(cmd), 0, reinterpret_cast<sockaddr*>(&g_dest), sizeof g_dest);
}

// Sends a command and waits for the Tello's text reply ("ok", "error", "87", ...).
int Request(const char* cmd, int timeout_ms, char* reply, size_t reply_size) {
  xSemaphoreTake(g_request_mutex, portMAX_DELAY);
  char junk[64];
  SetTimeout(1);
  while (recv(g_sock, junk, sizeof junk, 0) > 0) {
  }  // drop stale replies
  Send(cmd);
  SetTimeout(timeout_ms);
  int n = recv(g_sock, reply, reply_size - 1, 0);
  xSemaphoreGive(g_request_mutex);
  if (n <= 0) {
    reply[0] = 0;
    return 0;
  }
  while (n > 0 && (reply[n - 1] == '\r' || reply[n - 1] == '\n' || reply[n - 1] == ' ')) --n;
  reply[n] = 0;
  return n;
}

void SenderTask(void*) {
  const TickType_t period = pdMS_TO_TICKS(1000 / CONFIG_DRONE_LINK_RATE_HZ);
  TickType_t wake = xTaskGetTickCount();
  int log_div = 0;
  for (;;) {
    vTaskDelayUntil(&wake, period);
    Command c;
    bool active;
    int64_t t;
    taskENTER_CRITICAL(&g_lock);
    c = g_cmd;
    active = g_active;
    t = g_cmd_us;
    taskEXIT_CRITICAL(&g_lock);
    if (!active) continue;

    const int64_t age = esp_timer_get_time() - t;
    if (age > kStaleLandUs) {
      ESP_LOGE(TAG, "vision stopped sending commands for 2 s -> landing");
      g_failsafe_landed = true;
      Land();
      continue;
    }
    if (age > CONFIG_DRONE_CMD_TIMEOUT_MS * 1000LL) c = Command{};  // hover

    char rc[48];
    FormatTelloRc(c, CONFIG_DRONE_TELLO_RC_SCALE, rc, sizeof rc);
    if (!g_dry_run) {
      Send(rc);
      ++g_rc_sent;
    }
    if (++log_div >= CONFIG_DRONE_LINK_RATE_HZ / 2) {  // 2 Hz
      log_div = 0;
      ESP_LOGI(TAG, "%s%s", g_dry_run ? "(dry run) " : "", rc);
    }
  }
}

}  // namespace

bool Start(bool dry_run) {
  g_dry_run = dry_run;
  g_events = xEventGroupCreate();
  g_request_mutex = xSemaphoreCreateMutex();
  if (!ConnectWifi()) {
    ESP_LOGE(TAG, "could not join the Tello's WiFi");
    return false;
  }
  g_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  sockaddr_in local = {};
  local.sin_family = AF_INET;
  local.sin_port = htons(kLocalPort);
  local.sin_addr.s_addr = htonl(INADDR_ANY);
  bind(g_sock, reinterpret_cast<sockaddr*>(&local), sizeof local);
  g_dest.sin_family = AF_INET;
  g_dest.sin_port = htons(kTelloPort);
  inet_pton(AF_INET, kTelloIp, &g_dest.sin_addr);

  char reply[64];
  bool ok = false;
  for (int i = 0; i < 5 && !ok; ++i) {
    Request("command", 2000, reply, sizeof reply);  // enter SDK mode
    ok = std::strcmp(reply, "ok") == 0;
  }
  if (!ok) {
    ESP_LOGE(TAG, "Tello did not answer \"command\" (last reply: \"%s\")", reply);
    return false;
  }
  ESP_LOGI(TAG, "connected, SDK mode on%s", dry_run ? " -- DRY RUN: will not take off" : "");
  xTaskCreatePinnedToCore(SenderTask, "tello_rc", 4096, nullptr, 6, nullptr, 0);
  return true;
}

char g_takeoff_reply[64] = "";

int Battery() {
  char reply[64];
  if (Request("battery?", 2000, reply, sizeof reply) == 0) return -1;
  char* end = nullptr;
  const long v = std::strtol(reply, &end, 10);
  return (end != reply && v >= 0 && v <= 100) ? static_cast<int>(v) : -1;
}

bool Takeoff() {
  if (g_dry_run) {
    ESP_LOGW(TAG, "(dry run) would take off now");
    return true;
  }
  char reply[64];
  Request("takeoff", 20000, reply, sizeof reply);
  ESP_LOGI(TAG, "takeoff -> \"%s\"", reply);
  std::strncpy(g_takeoff_reply, reply[0] ? reply : "(no reply)", sizeof g_takeoff_reply - 1);
  return std::strcmp(reply, "ok") == 0;
}

bool Land() {
  taskENTER_CRITICAL(&g_lock);
  g_active = false;
  taskEXIT_CRITICAL(&g_lock);
  if (g_dry_run) {
    ESP_LOGW(TAG, "(dry run) would land now");
    return true;
  }
  char reply[64];
  for (int i = 0; i < 3; ++i) {  // landing matters: retry
    Request("land", 15000, reply, sizeof reply);
    ESP_LOGI(TAG, "land -> \"%s\"", reply);
    if (std::strcmp(reply, "ok") == 0) return true;
  }
  return false;
}

void Publish(const Command& c, bool active) {
  taskENTER_CRITICAL(&g_lock);
  g_cmd = c;
  g_active = active && !g_failsafe_landed;  // never re-activate after a failsafe landing
  g_cmd_us = esp_timer_get_time();
  taskEXIT_CRITICAL(&g_lock);
}

bool FailsafeLanded() { return g_failsafe_landed; }

const char* LastTakeoffReply() { return g_takeoff_reply; }

int RcSent() { return g_rc_sent; }

int Query(const char* cmd, char* reply, size_t reply_size, int timeout_ms) {
  return Request(cmd, timeout_ms, reply, reply_size);
}

int Rssi() {
  wifi_ap_record_t ap;
  return esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : 0;
}

}  // namespace tello

#endif  // CONFIG_DRONE_LINK_TELLO

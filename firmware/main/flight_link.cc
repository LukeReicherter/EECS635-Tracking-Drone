#include "flight_link.h"

#include "driver/uart.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "rc_output.h"
#include "sdkconfig.h"

static const char* TAG = "link";

namespace flight_link {
namespace {

#if CONFIG_DRONE_LINK_MSP
constexpr const char* kMode = "msp";
#else
constexpr const char* kMode = "dry-run";
#endif

portMUX_TYPE g_lock = portMUX_INITIALIZER_UNLOCKED;
Command g_cmd;
int64_t g_cmd_time_us = 0;

RcConfig MakeRcConfig() {
  RcConfig c;
  c.hover_throttle_us = CONFIG_DRONE_HOVER_THROTTLE_US;
  c.climb_span_us = CONFIG_DRONE_CLIMB_SPAN_US;
  return c;
}

void SenderTask(void*) {
  const RcConfig rc = MakeRcConfig();
  const TickType_t period = pdMS_TO_TICKS(1000 / CONFIG_DRONE_LINK_RATE_HZ);
  TickType_t wake = xTaskGetTickCount();
  int log_div = 0;
  bool was_stale = false;
  for (;;) {
    vTaskDelayUntil(&wake, period);
    Command c;
    int64_t t;
    taskENTER_CRITICAL(&g_lock);
    c = g_cmd;
    t = g_cmd_time_us;
    taskEXIT_CRITICAL(&g_lock);

    // Vision loop stalled or crashed: fall back to hold (neutral sticks).
    const bool stale = (esp_timer_get_time() - t) > CONFIG_DRONE_CMD_TIMEOUT_MS * 1000LL;
    if (stale) c = Command{};
    if (stale != was_stale) {
      ESP_LOGW(TAG, "%s", stale ? "vision commands stale -> neutral" : "vision commands resumed");
      was_stale = stale;
    }

    uint16_t ch[18];
    CommandToRc(c, rc, ch);

#if CONFIG_DRONE_LINK_MSP
    uint8_t frame[6 + 2 * 18];
    const size_t n = MspEncodeSetRawRc(ch, rc.num_channels, frame);
    uart_write_bytes(static_cast<uart_port_t>(CONFIG_DRONE_MSP_UART), frame, n);
    // Drain any FC replies (MSP acks); we don't use them.
    uint8_t sink[64];
    while (uart_read_bytes(static_cast<uart_port_t>(CONFIG_DRONE_MSP_UART), sink, sizeof sink, 0) > 0) {
    }
#endif
    if (++log_div >= CONFIG_DRONE_LINK_RATE_HZ / 2) {  // 2 Hz log
      log_div = 0;
      ESP_LOGI(TAG, "%s trk=%d R%d P%d T%d Y%d", kMode, c.tracking, ch[rc.ch_roll], ch[rc.ch_pitch],
               ch[rc.ch_throttle], ch[rc.ch_yaw]);
    }
  }
}

}  // namespace

void Start() {
#if CONFIG_DRONE_LINK_MSP
  const uart_port_t port = static_cast<uart_port_t>(CONFIG_DRONE_MSP_UART);
  uart_config_t cfg = {};
  cfg.baud_rate = CONFIG_DRONE_MSP_BAUD;
  cfg.data_bits = UART_DATA_8_BITS;
  cfg.parity = UART_PARITY_DISABLE;
  cfg.stop_bits = UART_STOP_BITS_1;
  cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
  cfg.source_clk = UART_SCLK_DEFAULT;
  ESP_ERROR_CHECK(uart_driver_install(port, 512, 512, 0, nullptr, 0));
  ESP_ERROR_CHECK(uart_param_config(port, &cfg));
  ESP_ERROR_CHECK(uart_set_pin(port, CONFIG_DRONE_MSP_TX_PIN, CONFIG_DRONE_MSP_RX_PIN,
                               UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
  ESP_LOGI(TAG, "MSP on UART%d @ %d baud (TX %d, RX %d)", static_cast<int>(port), CONFIG_DRONE_MSP_BAUD,
           CONFIG_DRONE_MSP_TX_PIN, CONFIG_DRONE_MSP_RX_PIN);
#else
  ESP_LOGW(TAG, "DRY RUN: commands are logged, nothing is sent to a flight controller");
#endif
  // Higher priority than the vision loop so RC frames go out on time.
  xTaskCreatePinnedToCore(SenderTask, "flight_link", 4096, nullptr, 10, nullptr, 0);
}

void Publish(const Command& c) {
  taskENTER_CRITICAL(&g_lock);
  g_cmd = c;
  g_cmd_time_us = esp_timer_get_time();
  taskEXIT_CRITICAL(&g_lock);
}

}  // namespace flight_link

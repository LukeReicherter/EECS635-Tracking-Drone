#include "status_led.h"

#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace status_led {
namespace {

constexpr gpio_num_t kPin = GPIO_NUM_21;
volatile Mode g_mode = Mode::kOff;
bool g_started = false;

void Blink(int on_ms, int off_ms) {
  gpio_set_level(kPin, 0);
  vTaskDelay(pdMS_TO_TICKS(on_ms));
  gpio_set_level(kPin, 1);
  vTaskDelay(pdMS_TO_TICKS(off_ms));
}

void Task(void*) {
  gpio_reset_pin(kPin);
  gpio_set_direction(kPin, GPIO_MODE_OUTPUT);
  for (;;) {
    switch (g_mode) {
      case Mode::kOff:
        gpio_set_level(kPin, 1);
        vTaskDelay(pdMS_TO_TICKS(100));
        break;
      case Mode::kSearching: Blink(100, 900); break;
      case Mode::kConnected: Blink(500, 500); break;
      case Mode::kSolid:
        gpio_set_level(kPin, 0);
        vTaskDelay(pdMS_TO_TICKS(100));
        break;
      case Mode::kError: Blink(100, 100); break;
    }
  }
}

}  // namespace

void Start() {
  if (g_started) return;
  g_started = true;
  xTaskCreate(Task, "led", 4096, nullptr, 3, nullptr);
}

void Set(Mode m) { g_mode = m; }

}  // namespace status_led

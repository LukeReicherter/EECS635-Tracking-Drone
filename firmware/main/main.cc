// Tracking drone: camera -> CNN -> tracker -> controller -> flight controller.
#include <cmath>

#include "camera.h"
#include "controller.h"
#include "debug_stream.h"
#include "detector.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "flight_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "image_proc.h"
#include "model_data.h"
#include "sdkconfig.h"
#include "tracker.h"

static const char* TAG = "main";

#if CONFIG_DRONE_RGB565_BIG_ENDIAN
static constexpr bool kBigEndian = true;
#else
static constexpr bool kBigEndian = false;
#endif

static Controller::Params ControllerParams() {
  Controller::Params p;
  p.target_size = CONFIG_DRONE_TARGET_SIZE_PCT / 100.0f;
  p.target_y = CONFIG_DRONE_TARGET_Y_PCT / 100.0f;
#if CONFIG_DRONE_SEARCH
  p.search_enabled = true;
#endif
  return p;
}

static void VisionTask(void*) {
  static Detector detector;
  if (!detector.Init()) {
    ESP_LOGE(TAG, "detector init failed; halting vision (link will send neutral)");
    vTaskDelete(nullptr);
  }
  Tracker tracker;
  Controller controller(ControllerParams());

  int64_t last = esp_timer_get_time();
  int64_t stats_t0 = last;
  int frames = 0;
  int64_t infer_sum = 0;

  for (;;) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      ESP_LOGW(TAG, "frame grab failed");
      continue;
    }
    Rgb565CropResizeToInt8(fb->buf, fb->width, fb->height, kBigEndian, detector.input(),
                           kModelInputW, kModelInputH);
#if !CONFIG_DRONE_DEBUG_STREAM
    esp_camera_fb_return(fb);  // release ASAP so the next frame can be captured
#endif

    Detection det;
    if (!detector.Run(&det)) {
      ESP_LOGE(TAG, "inference failed");
#if CONFIG_DRONE_DEBUG_STREAM
      esp_camera_fb_return(fb);
#endif
      continue;
    }
#if CONFIG_DRONE_DEBUG_STREAM
    debug_stream::Send(fb, det, static_cast<uint32_t>(detector.last_inference_us()));
    esp_camera_fb_return(fb);
#endif

    const int64_t now = esp_timer_get_time();
    const float dt = (now - last) * 1e-6f;
    last = now;
    const TrackState& ts = tracker.Update(det, dt);
    const Command cmd = controller.Update(ts, dt);
#if !CONFIG_DRONE_DEBUG_STREAM
    flight_link::Publish(cmd);
#endif

    ++frames;
    infer_sum += detector.last_inference_us();
    if (now - stats_t0 > 1000000) {
      ESP_LOGI(TAG,
               "%.1f fps, infer %.1f ms | det p=%.2f x=%.2f y=%.2f s=%.2f | %s x=%.2f y=%.2f s=%.2f"
               " | yaw %+.2f pitch %+.2f climb %+.2f",
               frames * 1e6f / (now - stats_t0), infer_sum / 1000.0f / frames, det.presence, det.x,
               det.y, sqrtf(det.w * det.h), ts.locked ? "LOCK" : "----", ts.x, ts.y, ts.size,
               cmd.yaw, cmd.pitch, cmd.climb);
      stats_t0 = now;
      frames = 0;
      infer_sum = 0;
    }
  }
}

extern "C" void app_main() {
  ESP_LOGI(TAG, "tracking drone starting");
  if (CameraInit() != ESP_OK) {
    ESP_LOGE(TAG, "camera init failed; check board selection in menuconfig");
    return;
  }
#if CONFIG_DRONE_DEBUG_STREAM
  debug_stream::Init();
#else
  flight_link::Start();
#endif
  // Core 1 for vision; core 0 runs the flight link and system tasks.
  xTaskCreatePinnedToCore(VisionTask, "vision", 16 * 1024, nullptr, 5, nullptr, 1);
}

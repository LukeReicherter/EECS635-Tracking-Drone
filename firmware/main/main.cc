// Tracking drone: camera -> CNN -> tracker -> controller -> flight controller.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "camera.h"
#include "controller.h"
#include "debug_stream.h"
#include "detector.h"
#include "driver/usb_serial_jtag.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "flight_link.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "image_proc.h"
#include "link_test.h"
#include "mission.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "status_led.h"
#include "model_data.h"
#include "sdkconfig.h"
#include "tello_link.h"
#include "tracker.h"

static const char* TAG = "main";

#if CONFIG_DRONE_RGB565_BIG_ENDIAN
static constexpr bool kBigEndian = true;
#else
static constexpr bool kBigEndian = false;
#endif

static Tracker::Params TrackerParams() {
  Tracker::Params p;
#if CONFIG_DRONE_FAST_TRACKING
  p.lose_misses = 8;       // ride through short blurry gaps instead of dropping the lock
  p.acquire_hits = 2;      // re-lock sooner
  p.acquire_thresh = 0.6f;
  p.alpha = 0.7f;          // less smoothing lag
#endif
  return p;
}

static Controller::Params ControllerParams() {
  Controller::Params p;
  p.target_size = CONFIG_DRONE_TARGET_SIZE_PCT / 100.0f;
  p.target_y = CONFIG_DRONE_TARGET_Y_PCT / 100.0f;
#if CONFIG_DRONE_SEARCH
  p.search_enabled = true;
#endif
#if CONFIG_DRONE_FAST_TRACKING
  p.yaw.kd = 0.20f;  // yaw lead: react to the target's sideways speed (scaled by aggression below)
#endif
  return p.WithAggression(CONFIG_DRONE_AGGRESSION_PCT / 100.0f);
}

#if !CONFIG_DRONE_DEBUG_STREAM && CONFIG_DRONE_LINK_TELLO
#if CONFIG_DRONE_TELLO_DRY_RUN
static constexpr bool kDryRun = true;
#else
static constexpr bool kDryRun = false;
#endif

static Mission::Params MissionParams() {
  Mission::Params p;
  p.countdown_s = CONFIG_DRONE_TAKEOFF_COUNTDOWN_S;
  p.max_flight_s = CONFIG_DRONE_MAX_FLIGHT_S;
  p.lost_land_s = CONFIG_DRONE_LOST_LAND_MS / 1000.0f;
  p.min_battery = CONFIG_DRONE_MIN_BATTERY_PCT;
  return p;
}

static const char* PhaseName(Mission::Phase p) {
  switch (p) {
    case Mission::Phase::kCountdown: return "countdown";
    case Mission::Phase::kTakingOff: return "taking off";
    case Mission::Phase::kFlying: return "FLYING";
    case Mission::Phase::kLanding: return "landing";
    case Mission::Phase::kDone: return "done";
  }
  return "?";
}

// The outcome of each flight is saved to flash, so after running on the LiPo
// (no USB log) the next boot on USB says what happened.
static void SaveLastRun(const char* text) {
  nvs_handle_t h;
  if (nvs_open("mission", NVS_READWRITE, &h) != ESP_OK) return;
  nvs_set_str(h, "last", text);
  nvs_commit(h);
  nvs_close(h);
}

// SAFETY: a mid-flight XIAO restart (loose LiPo plug, brownout, crash) must
// never lead to a second takeoff. An "in flight" flag is saved to flash just
// before takeoff and cleared after landing; if it's still set at boot, or the
// XIAO restarted itself (brownout/crash/watchdog), this boot never takes off
// and sends "land" instead.
static bool g_no_takeoff = false;

// Survives a brownout/crash restart (not a power-on): how far into the flight
// it got, for the saved record.
struct FlightClock {
  uint32_t magic;
  uint32_t flight_s;
};
static RTC_NOINIT_ATTR FlightClock g_clock;
static constexpr uint32_t kClockMagic = 0x7e110f17;

static void SetInFlight(bool on) {
  nvs_handle_t h;
  if (nvs_open("mission", NVS_READWRITE, &h) != ESP_OK) return;
  nvs_set_u8(h, "inflight", on ? 1 : 0);
  nvs_commit(h);
  nvs_close(h);
}

static const char* ResetName(esp_reset_reason_t r) {
  switch (r) {
    case ESP_RST_POWERON: return "power on";
    case ESP_RST_BROWNOUT: return "brownout (battery voltage dropped)";
    case ESP_RST_PANIC: return "crash";
    case ESP_RST_INT_WDT: case ESP_RST_TASK_WDT: case ESP_RST_WDT: return "watchdog (froze)";
    case ESP_RST_SW: return "software restart";
    case ESP_RST_USB: return "USB reset";
    case ESP_RST_EXT: return "reset pin";
    default: return "other";
  }
}

static void SaveLastRun(const char* text);

static void CheckUnexpectedRestart() {
  const esp_reset_reason_t r = esp_reset_reason();
  uint8_t inflight = 0;
  nvs_handle_t h;
  if (nvs_open("mission", NVS_READONLY, &h) == ESP_OK) {
    nvs_get_u8(h, "inflight", &inflight);
    nvs_close(h);
  }
  const bool self_reset = r == ESP_RST_BROWNOUT || r == ESP_RST_PANIC || r == ESP_RST_INT_WDT ||
                          r == ESP_RST_TASK_WDT || r == ESP_RST_WDT;
  ESP_LOGI(TAG, "start-up reason: %s", ResetName(r));
  const bool clock_ok = r != ESP_RST_POWERON && g_clock.magic == kClockMagic;
  const uint32_t at_s = g_clock.flight_s;
  g_clock.magic = 0;
  if (!inflight && !self_reset) return;
  g_no_takeoff = true;
  char when[32] = "";
  if (clock_ok) snprintf(when, sizeof when, " %u s into the flight", static_cast<unsigned>(at_s));
  char text[240];
  snprintf(text, sizeof text,
           "XIAO RESTARTED %s%s (reason: %s) -> did NOT take off again, sent land. "
           "Unplug and replug the LiPo to fly again",
           inflight ? "DURING A FLIGHT" : "BY ITSELF", when, ResetName(r));
  ESP_LOGE(TAG, "%s", text);
  SaveLastRun(text);
  SetInFlight(false);  // a deliberate power cycle after this may fly again
}

static void ReportLastRun() {
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    nvs_flash_init();
  }
  nvs_handle_t h;
  if (nvs_open("mission", NVS_READWRITE, &h) != ESP_OK) return;
  char text[240];
  size_t len = sizeof text;
  // Kept (not erased) until the next flight overwrites it: the XIAO often
  // restarts after a flight (LiPo unplugged) with nobody watching the log.
  if (nvs_get_str(h, "last", text, &len) == ESP_OK) {
    ESP_LOGW(TAG, "PREVIOUS RUN (last flight saved on this XIAO): %s", text);
  } else {
    ESP_LOGI(TAG, "no previous run recorded");
  }
  nvs_close(h);
}

// One Tello mission step per vision frame. Returns true if it blocked
// (takeoff / landing take seconds) so the caller can reset its frame clock.
static bool TelloStep(Mission& m, int64_t now_us, const TrackState& ts, const Command& cmd) {
  static int battery = -1;
  static int64_t last_battery_us = 0;
  static Mission::Phase last_phase = Mission::Phase::kDone;
  static int last_countdown = -1;
  static float flew_s = -1;  // takeoff time, or -1 if it never took off
  // In-flight stats for the saved flight summary (rc units, 0..100).
  static int fl_frames = 0, fl_locked = 0, fl_rc0 = 0;
  static float fl_sum[3] = {0, 0, 0}, fl_max[3] = {0, 0, 0};  // fwd, up, yaw
  const float now_s = now_us * 1e-6f;

  // Battery only on the ground: a request waits for a reply, which would stall
  // tracking in flight. In the air the Tello lands itself on low battery.
  if (m.phase() == Mission::Phase::kCountdown && now_us - last_battery_us > 5000000) {
    battery = tello::Battery();
    last_battery_us = now_us;
  }
  if (tello::FailsafeLanded() && m.phase() == Mission::Phase::kFlying) {
    m.RequestLand("vision stalled (failsafe landed)");
    m.OnLandDone();
  }

  // SAFETY: never take off while plugged into a computer. USB means someone is
  // holding the drone / the XIAO is on the bench; flights run on the LiPo.
  // Keeps the countdown at the start until USB is unplugged.
  // Same hold after an unexpected restart (see CheckUnexpectedRestart).
  if (!kDryRun && m.phase() == Mission::Phase::kCountdown && (g_no_takeoff || usb_serial_jtag_is_connected())) {
    static int64_t last_warn_us = 0;
    if (now_us - last_warn_us > 3000000) {
      if (g_no_takeoff) {
        ESP_LOGE(TAG, "XIAO restarted unexpectedly: NOT taking off. Unplug and replug the LiPo to fly again.");
      } else {
        ESP_LOGW(TAG, "USB connected to a computer: NOT taking off. Unplug USB (run on the LiPo) to fly.");
      }
      last_warn_us = now_us;
    }
    m = Mission(MissionParams());  // countdown restarts after unplugging
    last_countdown = -1;
    tello::Publish(cmd, false);
    status_led::Set(status_led::Mode::kError);
    return false;
  }

  bool blocked = false;
  switch (m.Update(now_s, ts, battery)) {
    case Mission::Action::kTakeoff: {
      // Never send takeoff to a Tello that is already in the air.
      char h[32] = "";
      // Only a real height reply ("0dm", "12dm") counts; anything else = unknown.
      const int dm = tello::Query("height?", h, sizeof h, 1000) > 0 && std::strstr(h, "dm") ? std::atoi(h) : 0;
      if (dm > 0) {
        ESP_LOGE(TAG, "Tello is already in the air (height \"%s\"): NOT taking off, landing", h);
        tello::Land();
        m.OnTakeoffDone(false, esp_timer_get_time() * 1e-6f);
      } else {
        ESP_LOGW(TAG, ">>> TAKING OFF (battery %d%%)", battery);
        if (!kDryRun) SetInFlight(true);  // before takeoff: a restart from here on can't take off again
        m.OnTakeoffDone(tello::Takeoff(), esp_timer_get_time() * 1e-6f);
      }
      blocked = true;
      break;
    }
    case Mission::Action::kLand:
      ESP_LOGW(TAG, ">>> LANDING: %s", m.reason());
      tello::Land();
      m.OnLandDone();
      blocked = true;
      break;
    case Mission::Action::kNone:
      break;
  }
  tello::Publish(cmd, m.flying());
  if (m.flying() && flew_s >= 0) {
    g_clock.magic = kClockMagic;
    g_clock.flight_s = static_cast<uint32_t>(now_s - flew_s);
  }
  if (m.flying()) {
    const float s = CONFIG_DRONE_TELLO_RC_SCALE;
    const float v[3] = {std::fabs(cmd.pitch) * s, std::fabs(cmd.climb) * s, std::fabs(cmd.yaw) * s};
    ++fl_frames;
    fl_locked += ts.locked;
    for (int i = 0; i < 3; ++i) {
      fl_sum[i] += v[i];
      if (v[i] > fl_max[i]) fl_max[i] = v[i];
    }
  }

  if (m.phase() != last_phase) {
    ESP_LOGW(TAG, "mission: %s%s%s", PhaseName(m.phase()), m.reason()[0] ? " - " : "", m.reason());
    if (m.phase() == Mission::Phase::kFlying) {
      flew_s = now_s;
      fl_rc0 = tello::RcSent();
    }
    if (m.phase() == Mission::Phase::kDone && !kDryRun) {
      SetInFlight(false);
      g_clock.magic = 0;
      char text[240];
      if (flew_s >= 0) {
        const float n = fl_frames ? fl_frames : 1;
        snprintf(text, sizeof text,
                 "flew %.0f s, landed: %s | ball locked %.0f%% of %d frames | rc avg/max fwd %.0f/%.0f "
                 "up %.0f/%.0f yaw %.0f/%.0f | %d rc sent",
                 now_s - flew_s, m.reason(), 100.0f * fl_locked / n, fl_frames, fl_sum[0] / n, fl_max[0],
                 fl_sum[1] / n, fl_max[1], fl_sum[2] / n, fl_max[2], tello::RcSent() - fl_rc0);
      } else {
        snprintf(text, sizeof text, "did NOT take off: %s (battery %d%%, takeoff reply \"%s\")",
                 m.reason()[0] ? m.reason() : "?", battery, tello::LastTakeoffReply());
      }
      ESP_LOGW(TAG, "%s", text);
      SaveLastRun(text);
    }
    last_phase = m.phase();
  }
  // LED: solid = ball locked, slow blink = connected; after the mission:
  // fast blink = it never took off (plug in USB to see why), off = flew and landed.
  if (m.phase() == Mission::Phase::kDone && !kDryRun) {
    status_led::Set(flew_s >= 0 ? status_led::Mode::kOff : status_led::Mode::kError);
  } else {
    status_led::Set(ts.locked ? status_led::Mode::kSolid : status_led::Mode::kConnected);
  }
  if (m.phase() == Mission::Phase::kCountdown) {
    const int left = static_cast<int>(m.CountdownLeft(now_s) + 0.999f);
    if (left != last_countdown && left > 0) {
      ESP_LOGW(TAG, "%s in %d...", kDryRun ? "(dry run) take off" : "TAKE OFF", left);
      last_countdown = left;
    }
  }
  if (m.phase() == Mission::Phase::kDone && kDryRun) {
    ESP_LOGW(TAG, "dry run finished (%s); starting over in 5 s", m.reason());
    vTaskDelay(pdMS_TO_TICKS(5000));
    m = Mission(MissionParams());
    last_countdown = -1;
    blocked = true;
  }
  return blocked;
}
#endif

static void VisionTask(void*) {
  static Detector detector;
  if (!detector.Init()) {
    ESP_LOGE(TAG, "detector init failed; halting vision (link will send neutral)");
    vTaskDelete(nullptr);
  }
  Tracker tracker(TrackerParams());
  Controller controller(ControllerParams());
#if !CONFIG_DRONE_DEBUG_STREAM && CONFIG_DRONE_LINK_TELLO
  Mission mission(MissionParams());
#endif

  bool follow = false;     // follow-crop state (see DRONE_FOLLOW_CROP)
  float follow_x = 0.5f;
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
#if CONFIG_DRONE_FOLLOW_CROP
    const int crop_x = follow ? FollowCropX(fb->width, fb->height, follow_x) : -1;
#else
    const int crop_x = -1;
#endif
    const int frame_w = fb->width, frame_h = fb->height;
    Rgb565CropResizeToInt8(fb->buf, fb->width, fb->height, kBigEndian, detector.input(),
                           kModelInputW, kModelInputH, crop_x);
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
    det.x = CropToFrameX(det.x, crop_x, frame_w, frame_h);  // follow-crop -> frame units

    const int64_t now = esp_timer_get_time();
    const float dt = (now - last) * 1e-6f;
    last = now;
    const TrackState& ts = tracker.Update(det, dt);
    // Next frame's crop follows the target while it's tracked or just lost.
    follow = ts.locked || ts.time_since_seen < 1.0f;
    follow_x = ts.x;
#if CONFIG_DRONE_DEBUG_STREAM
    // After the tracker so the viewer sees the lock; crop_x = the square used this frame.
    debug_stream::Send(fb, det, static_cast<uint32_t>(detector.last_inference_us()),
                       crop_x >= 0 ? crop_x : (frame_w - std::min(frame_w, frame_h)) / 2, ts.locked);
    esp_camera_fb_return(fb);
#endif
    const Command cmd = controller.Update(ts, dt);
#if CONFIG_DRONE_DEBUG_STREAM
    // bench mode: no flight output
#elif CONFIG_DRONE_LINK_TELLO
    if (TelloStep(mission, now, ts, cmd)) last = esp_timer_get_time();
#else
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
  status_led::Start();  // also used by the link test; Start() is idempotent
#if CONFIG_DRONE_LINK_TELLO && CONFIG_DRONE_TELLO_LINK_TEST
  RunTelloLinkTest();  // WiFi link only: no camera, no vision
  return;
#endif
  if (CameraInit() != ESP_OK) {
    ESP_LOGE(TAG, "camera init failed: reseat the camera ribbon / Sense board, or check menuconfig");
    status_led::Set(status_led::Mode::kError);  // fast blink: visible without USB
    return;
  }
#if CONFIG_DRONE_DEBUG_STREAM
  debug_stream::Init();
#elif CONFIG_DRONE_LINK_TELLO
  ReportLastRun();
  if (!kDryRun) CheckUnexpectedRestart();
  vTaskDelay(pdMS_TO_TICKS(200));  // give USB a moment to enumerate before checking
  ESP_LOGW(TAG, "USB to a computer: %s", usb_serial_jtag_is_connected()
                                              ? "YES -> will NOT take off while plugged in"
                                              : "no (running on battery)");
  status_led::Set(status_led::Mode::kSearching);
  if (!tello::Start(kDryRun)) {
    ESP_LOGE(TAG, "Tello link failed; not starting vision");
    status_led::Set(status_led::Mode::kError);
    return;
  }
  status_led::Set(status_led::Mode::kConnected);
  ESP_LOGI(TAG, "Tello battery: %d%%", tello::Battery());
  if (g_no_takeoff) {
    ESP_LOGE(TAG, "restarted unexpectedly: sending land in case the Tello is in the air");
    tello::Land();
  }
#else
  flight_link::Start();
#endif
  // Core 1 for vision; core 0 runs the flight link and system tasks.
  xTaskCreatePinnedToCore(VisionTask, "vision", 16 * 1024, nullptr, 5, nullptr, 1);
}

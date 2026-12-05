#include "detector.h"

#include <cinttypes>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "model_data.h"
#include "sdkconfig.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char* TAG = "detector";

namespace {

constexpr size_t kArenaSize = CONFIG_DRONE_TENSOR_ARENA_KB * 1024;

tflite::MicroInterpreter* g_interp = nullptr;
TfLiteTensor* g_in = nullptr;
TfLiteTensor* g_out = nullptr;

}  // namespace

bool Detector::Init() {
  const tflite::Model* model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "model schema %" PRIu32 " != supported %d", static_cast<uint32_t>(model->version()), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Op list is generated from the model by ml/export_tflm.py.
  static tflite::MicroMutableOpResolver<kModelNumOps> resolver;
#define ADD_OP(fn) resolver.fn();
  MODEL_OPS(ADD_OP)
#undef ADD_OP

  // Internal SRAM is several times faster than PSRAM for activations.
  uint8_t* arena = static_cast<uint8_t*>(
      heap_caps_aligned_alloc(16, kArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (!arena) {
    ESP_LOGW(TAG, "no %u B of internal RAM for arena, falling back to PSRAM", static_cast<unsigned>(kArenaSize));
    arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kArenaSize, MALLOC_CAP_SPIRAM));
  }
  if (!arena) {
    ESP_LOGE(TAG, "arena allocation failed");
    return false;
  }

  static tflite::MicroInterpreter interp(model, resolver, arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed; increase DRONE_TENSOR_ARENA_KB");
    return false;
  }
  g_interp = &interp;
  g_in = interp.input(0);
  g_out = interp.output(0);

  if (g_in->type != kTfLiteInt8 || g_in->bytes != kModelInputH * kModelInputW * kModelInputC ||
      g_out->type != kTfLiteInt8 || g_out->bytes != kModelNumOutputs) {
    ESP_LOGE(TAG, "model I/O does not match model_data.h; re-run export_tflm.py");
    return false;
  }
  ESP_LOGI(TAG, "model %u B, arena used %u / %u B", g_model_data_len,
           static_cast<unsigned>(interp.arena_used_bytes()), static_cast<unsigned>(kArenaSize));
  return true;
}

int8_t* Detector::input() { return g_in->data.int8; }

bool Detector::Run(Detection* out) {
  const int64_t t0 = esp_timer_get_time();
  if (g_interp->Invoke() != kTfLiteOk) return false;
  last_us_ = esp_timer_get_time() - t0;

  const float scale = g_out->params.scale;
  const int zp = g_out->params.zero_point;
  const int8_t* q = g_out->data.int8;
  auto dq = [&](int i) { return (q[i] - zp) * scale; };
  out->x = dq(kOutX);
  out->y = dq(kOutY);
  out->w = dq(kOutW);
  out->h = dq(kOutH);
  out->presence = dq(kOutPresence);
  return true;
}

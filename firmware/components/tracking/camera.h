#pragma once

#include "esp_camera.h"
#include "esp_err.h"

// Initialises the OV2640 for QQVGA (160x120) RGB565, double-buffered in PSRAM,
// always returning the newest frame (stale frames add control latency).
esp_err_t CameraInit();

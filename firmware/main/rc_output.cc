#include "rc_output.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
uint16_t ToUs(float v, int center, int span) {
  const int us = center + static_cast<int>(std::lround(std::max(-1.0f, std::min(1.0f, v)) * span));
  return static_cast<uint16_t>(std::max(1000, std::min(2000, us)));
}
}  // namespace

void CommandToRc(const Command& c, const RcConfig& cfg, uint16_t* ch) {
  for (int i = 0; i < cfg.num_channels; ++i) ch[i] = static_cast<uint16_t>(cfg.aux_us);
  // Betaflight: roll right = high, pitch forward (nose down) = high, yaw right = high.
  ch[cfg.ch_roll] = ToUs(c.roll, cfg.center_us, cfg.stick_span_us);
  ch[cfg.ch_pitch] = ToUs(c.pitch, cfg.center_us, cfg.stick_span_us);
  ch[cfg.ch_yaw] = ToUs(c.yaw, cfg.center_us, cfg.stick_span_us);
  ch[cfg.ch_throttle] = ToUs(c.climb, cfg.hover_throttle_us, cfg.climb_span_us);
}

size_t MspEncode(uint8_t cmd, const uint8_t* payload, uint8_t len, uint8_t* out) {
  out[0] = '$';
  out[1] = 'M';
  out[2] = '<';
  out[3] = len;
  out[4] = cmd;
  uint8_t crc = len ^ cmd;
  for (uint8_t i = 0; i < len; ++i) {
    out[5 + i] = payload[i];
    crc ^= payload[i];
  }
  out[5 + len] = crc;
  return 6u + len;
}

size_t MspEncodeSetRawRc(const uint16_t* ch, int n, uint8_t* out) {
  uint8_t payload[2 * 18];
  n = std::min(n, 18);
  for (int i = 0; i < n; ++i) {
    payload[2 * i] = ch[i] & 0xff;
    payload[2 * i + 1] = ch[i] >> 8;
  }
  return MspEncode(kMspSetRawRc, payload, static_cast<uint8_t>(2 * n), out);
}

int FormatTelloRc(const Command& c, int scale_pct, char* out, size_t out_size) {
  auto v = [&](float x) {
    const long r = std::lround(x * scale_pct);
    return static_cast<int>(std::max(-100L, std::min(100L, r)));
  };
  return std::snprintf(out, out_size, "rc %d %d %d %d", v(c.roll), v(c.pitch), v(c.climb), v(c.yaw));
}

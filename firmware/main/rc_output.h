// Command -> RC channel values and MSP framing. Plain C++ (host-testable).
#pragma once

#include <cstddef>
#include <cstdint>

#include "controller.h"

struct RcConfig {
  // Channel order as in Betaflight's `map` setting (default AETR1234):
  // index of roll, pitch, throttle, yaw in the channel array.
  int ch_roll = 0, ch_pitch = 1, ch_throttle = 2, ch_yaw = 3;
  int num_channels = 8;
  int center_us = 1500;
  int stick_span_us = 500;   // full deflection of a normalised command of 1.0
  // Throttle is only used if the FC lets MSP override it. hover_us must be
  // calibrated on the real drone (throttle value that holds altitude).
  int hover_throttle_us = 1450;
  int climb_span_us = 150;   // throttle change for climb = +-1
  int aux_us = 1000;         // unused AUX channels
};

// Fills ch[0..num_channels) with 1000..2000 us values.
void CommandToRc(const Command& c, const RcConfig& cfg, uint16_t* ch);

constexpr uint8_t kMspSetRawRc = 200;

// MSP v1 request frame: "$M<" len cmd payload xor-checksum. Returns bytes written.
size_t MspEncode(uint8_t cmd, const uint8_t* payload, uint8_t len, uint8_t* out);

// MSP_SET_RAW_RC with n little-endian uint16 channels. out must hold 6 + 2n bytes.
size_t MspEncodeSetRawRc(const uint16_t* ch, int n, uint8_t* out);

// Tello SDK "rc <left/right> <forward/back> <up/down> <yaw>" with each value in
// -100..100 (positive = right / forward / up / clockwise, same as Command).
// scale_pct maps a full command of 1.0 to that rc value. Returns length.
int FormatTelloRc(const Command& c, int scale_pct, char* out, size_t out_size);

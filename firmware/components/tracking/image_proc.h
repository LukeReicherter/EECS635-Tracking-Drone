// Camera frame -> model input conversion. Plain C++ (host-testable).
#pragma once

#include <cstdint>

// Centre-crops the largest square from an RGB565 frame and bilinearly resizes
// it to dst_w x dst_h, writing int8 RGB in HWC order with value = pixel - 128
// (matches the model's input quantisation: scale 1/255, zero point -128).
//
// The square centre crop is the same one ml/label_tool.py uses for its first
// crop of every image, so training and flight see the same field of view.
//
// big_endian: esp32-camera delivers RGB565 high byte first. If colours look
// wrong in the debug stream (e.g. orange shows as blue), flip this.
void Rgb565CropResizeToInt8(const uint8_t* src, int src_w, int src_h, bool big_endian,
                            int8_t* dst, int dst_w, int dst_h);

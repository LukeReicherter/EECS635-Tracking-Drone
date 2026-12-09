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
//
// crop_x: left edge of the square in source pixels; -1 = centred. Clamped to
// the frame. Used by the follow-crop (see FollowCropX).
void Rgb565CropResizeToInt8(const uint8_t* src, int src_w, int src_h, bool big_endian,
                            int8_t* dst, int dst_w, int dst_h, int crop_x = -1);

// Follow-crop: on a 4:3 frame the square crop drops a strip on each side, so
// a target moving sideways leaves the model's view early. Sliding the square
// toward the tracked target uses the whole frame width (+33% on 160x120)
// without shrinking the image.
//
// Positions are kept in "frame" units: the same scale as the centred crop
// (1.0 = crop width, 0.5 = frame centre), extended beyond [0,1] at the sides,
// so the tracker and controller are unchanged.
//
// Left edge of a square crop centred on frame-unit position track_x (clamped).
int FollowCropX(int src_w, int src_h, float track_x);
// Converts an x measured inside the crop at crop_x into frame units.
float CropToFrameX(float x_in_crop, int crop_x, int src_w, int src_h);

// Debug/data-collection mode: streams every camera frame (JPEG) plus the
// model's prediction over USB to ml/stream_viewer.py. The flight link is NOT
// started in this mode.
//
// Packet (little endian):
//   "TDF2" | u16 width | u16 height | f32 x,y,w,h,presence | u32 inference_us
//   | i16 crop_x | u8 locked | u8 reserved | u32 jpeg_len | jpeg bytes
// crop_x: left edge (pixels) of the square the model saw (follow-crop);
// locked: the tracker's lock after this frame. x is in frame units (see
// CropToFrameX). ml/stream_viewer.py also still reads the old "TDF1".
#pragma once

#include "esp_camera.h"
#include "tracker.h"

namespace debug_stream {

void Init();  // takes over the USB serial port; disables logging
void Send(camera_fb_t* fb, const Detection& d, uint32_t inference_us, int crop_x, bool locked);

}  // namespace debug_stream

// Debug/data-collection mode: streams every camera frame (JPEG) plus the
// model's prediction over USB to ml/stream_viewer.py. The flight link is NOT
// started in this mode.
//
// Packet (little endian):
//   "TDF1" | u16 width | u16 height | f32 x,y,w,h,presence | u32 inference_us
//   | u32 jpeg_len | jpeg bytes
#pragma once

#include "esp_camera.h"
#include "tracker.h"

namespace debug_stream {

void Init();  // takes over the USB serial port; disables logging
void Send(camera_fb_t* fb, const Detection& d, uint32_t inference_us);

}  // namespace debug_stream

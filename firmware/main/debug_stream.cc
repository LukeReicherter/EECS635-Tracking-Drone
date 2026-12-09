#include "debug_stream.h"

#include <cstdlib>
#include <cstring>

#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "img_converters.h"

namespace debug_stream {
namespace {

void WriteAll(const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (len > 0) {
    const int n = usb_serial_jtag_write_bytes(p, len, pdMS_TO_TICKS(100));
    if (n <= 0) return;  // host not reading; drop the rest of this frame
    p += n;
    len -= n;
  }
}

}  // namespace

void Init() {
  esp_log_level_set("*", ESP_LOG_NONE);  // keep the binary stream clean
  usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  cfg.tx_buffer_size = 8192;
  usb_serial_jtag_driver_install(&cfg);
}

void Send(camera_fb_t* fb, const Detection& d, uint32_t inference_us, int crop_x, bool locked) {
  uint8_t* jpg = nullptr;
  size_t jpg_len = 0;
  if (!frame2jpg(fb, 90, &jpg, &jpg_len)) return;

  uint8_t hdr[4 + 2 + 2 + 5 * 4 + 4 + 2 + 1 + 1 + 4];
  uint8_t* p = hdr;
  std::memcpy(p, "TDF2", 4); p += 4;
  const uint16_t w = fb->width, h = fb->height;
  std::memcpy(p, &w, 2); p += 2;
  std::memcpy(p, &h, 2); p += 2;
  const float v[5] = {d.x, d.y, d.w, d.h, d.presence};
  std::memcpy(p, v, sizeof v); p += sizeof v;
  std::memcpy(p, &inference_us, 4); p += 4;
  const int16_t cx = crop_x;
  std::memcpy(p, &cx, 2); p += 2;
  *p++ = locked ? 1 : 0;
  *p++ = 0;
  const uint32_t len32 = jpg_len;
  std::memcpy(p, &len32, 4);
  WriteAll(hdr, sizeof hdr);
  WriteAll(jpg, jpg_len);
  std::free(jpg);
}

}  // namespace debug_stream

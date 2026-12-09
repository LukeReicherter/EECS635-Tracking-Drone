#include "image_proc.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr int kMaxDst = 256;
constexpr int kFracBits = 8;
constexpr int kOne = 1 << kFracBits;

inline void Unpack(const uint8_t* p, bool big_endian, int& r, int& g, int& b) {
  const uint16_t v = big_endian ? static_cast<uint16_t>((p[0] << 8) | p[1])
                                : static_cast<uint16_t>((p[1] << 8) | p[0]);
  const int r5 = (v >> 11) & 0x1f, g6 = (v >> 5) & 0x3f, b5 = v & 0x1f;
  r = (r5 << 3) | (r5 >> 2);
  g = (g6 << 2) | (g6 >> 4);
  b = (b5 << 3) | (b5 >> 2);
}

// Pixel-centre-aligned bilinear source coordinate (same convention as
// OpenCV/TF resize with half_pixel_centers).
inline void SourceCoord(int d, float scale, int limit, int& i0, int& i1, int& frac) {
  float s = (d + 0.5f) * scale - 0.5f;
  s = std::max(0.0f, std::min(s, static_cast<float>(limit - 1)));
  i0 = static_cast<int>(s);
  i1 = std::min(i0 + 1, limit - 1);
  frac = static_cast<int>((s - i0) * kOne + 0.5f);
}

}  // namespace

int FollowCropX(int src_w, int src_h, float track_x) {
  const int side = std::min(src_w, src_h);
  const float centre = (src_w - side) / 2.0f;
  const float left = centre + (track_x - 0.5f) * side;
  return std::max(0, std::min(src_w - side, static_cast<int>(std::lround(left))));
}

float CropToFrameX(float x_in_crop, int crop_x, int src_w, int src_h) {
  const int side = std::min(src_w, src_h);
  if (crop_x < 0) return x_in_crop;
  return x_in_crop + (crop_x - (src_w - side) / 2.0f) / side;
}

void Rgb565CropResizeToInt8(const uint8_t* src, int src_w, int src_h, bool big_endian,
                            int8_t* dst, int dst_w, int dst_h, int crop_x) {
  const int side = std::min(src_w, src_h);
  const int x_off = crop_x < 0 ? (src_w - side) / 2 : std::min(crop_x, src_w - side);
  const int y_off = (src_h - side) / 2;
  const float sx = static_cast<float>(side) / dst_w;
  const float sy = static_cast<float>(side) / dst_h;

  int x0s[kMaxDst], x1s[kMaxDst], fxs[kMaxDst];
  const int w = std::min(dst_w, kMaxDst);
  for (int dx = 0; dx < w; ++dx) SourceCoord(dx, sx, side, x0s[dx], x1s[dx], fxs[dx]);

  for (int dy = 0; dy < dst_h; ++dy) {
    int y0, y1, fy;
    SourceCoord(dy, sy, side, y0, y1, fy);
    const uint8_t* row0 = src + 2 * ((y0 + y_off) * src_w + x_off);
    const uint8_t* row1 = src + 2 * ((y1 + y_off) * src_w + x_off);
    for (int dx = 0; dx < w; ++dx) {
      int r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
      Unpack(row0 + 2 * x0s[dx], big_endian, r00, g00, b00);
      Unpack(row0 + 2 * x1s[dx], big_endian, r01, g01, b01);
      Unpack(row1 + 2 * x0s[dx], big_endian, r10, g10, b10);
      Unpack(row1 + 2 * x1s[dx], big_endian, r11, g11, b11);
      const int fx = fxs[dx];
      auto lerp2 = [&](int a, int b, int c, int d) {
        const int top = a * (kOne - fx) + b * fx;
        const int bot = c * (kOne - fx) + d * fx;
        const int v = (top * (kOne - fy) + bot * fy + (1 << (2 * kFracBits - 1))) >> (2 * kFracBits);
        return static_cast<int8_t>(v - 128);
      };
      int8_t* o = dst + 3 * (dy * dst_w + dx);
      o[0] = lerp2(r00, r01, r10, r11);
      o[1] = lerp2(g00, g01, g10, g11);
      o[2] = lerp2(b00, b01, b10, b11);
    }
  }
}

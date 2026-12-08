// The XIAO ESP32S3's orange user LED (GPIO21, on = low) as a status light, so
// the board can be read without a USB log (e.g. running on its LiPo).
#pragma once

namespace status_led {

enum class Mode {
  kOff,
  kSearching,  // short blink every second
  kConnected,  // slow even blink (on 0.5 s / off 0.5 s)
  kSolid,      // solid on
  kError,      // fast blink
};

void Start();  // starts the LED task (safe to call more than once)
void Set(Mode m);

}  // namespace status_led

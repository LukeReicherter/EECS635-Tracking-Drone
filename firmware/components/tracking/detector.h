#pragma once

#include <cstdint>

#include "tracker.h"

// Wraps the TFLite Micro interpreter for the tracking CNN.
class Detector {
 public:
  bool Init();
  // Buffer to write the preprocessed frame into (kModelInputH*W*C int8).
  int8_t* input();
  // Runs the model on input() and decodes the output.
  bool Run(Detection* out);
  int64_t last_inference_us() const { return last_us_; }

 private:
  int64_t last_us_ = 0;
};

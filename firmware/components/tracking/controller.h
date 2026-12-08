// Visual-servo controller: track -> normalised stick commands. Plain C++.
//
// Image errors map to commands as in the project plan:
//   object left/right of centre  -> yaw toward it
//   object above/below centre    -> climb/descend
//   box smaller/larger than goal -> pitch forward/back
#pragma once

#include "tracker.h"

// All axes normalised to [-1, 1]. Positive = right / nose-down-forward / yaw
// right (clockwise from above) / up. The flight link maps these to RC values.
struct Command {
  float roll = 0;
  float pitch = 0;
  float yaw = 0;
  float climb = 0;
  bool tracking = false;  // false => hold position (all zeros)
};

class Pid {
 public:
  struct Gains { float kp = 0, ki = 0, kd = 0, i_limit = 0.2f; };
  Pid() = default;
  explicit Pid(const Gains& g) : g_(g) {}
  // Derivative on the error; the first sample after Reset has no D kick.
  // Output is clamped to +-out_limit with anti-windup.
  float Update(float err, float dt, float out_limit);
  void Reset() { integ_ = 0; have_prev_ = false; }

 private:
  Gains g_;
  float integ_ = 0;
  float prev_ = 0;
  bool have_prev_ = false;
};

class Controller {
 public:
  struct Params {
    // Setpoints.
    float target_x = 0.5f;     // where the object should sit horizontally
    float target_y = 0.5f;     // raise/lower to compensate camera tilt
    float target_size = 0.25f; // desired sqrt(w*h); sets the follow distance

    Pid::Gains yaw{1.6f, 0.0f, 0.08f, 0.2f};
    Pid::Gains climb{1.2f, 0.1f, 0.05f, 0.2f};
    Pid::Gains fwd{0.8f, 0.05f, 0.05f, 0.2f};  // on log(target_size/size)

    // Errors smaller than these are treated as zero (reduces hunting).
    float deadband_x = 0.03f;
    float deadband_y = 0.04f;
    float deadband_size = 0.08f;  // in log units, ~8%

    // Output limits (fraction of full stick).
    float max_yaw = 0.5f;
    float max_climb = 0.4f;
    float max_pitch = 0.3f;

    // Max change per second of each output; smooths steps from re-acquisition.
    float slew_per_s = 2.0f;

    // Don't drive forward/back while the target is far off-centre: turn first
    // (the size estimate is also unreliable near the frame edge).
    float fwd_gate_x = 0.3f;

    // Optional slow yaw toward where the target was last seen after losing it.
    bool search_enabled = false;
    float search_after_s = 1.5f;
    float search_yaw = 0.15f;

    // One knob for how hard the drone moves: 1.0 = the values above.
    // Scales the PID gains (reacts harder to the same error), the output
    // limits (higher top speed, capped at full stick) and the slew rate.
    // Search yaw and deadbands are not scaled.
    Params WithAggression(float a) const;
  };

  Controller() : Controller(Params{}) {}
  explicit Controller(const Params& p)
      : p_(p), yaw_(p.yaw), climb_(p.climb), fwd_(p.fwd) {}

  Command Update(const TrackState& t, float dt);
  const Params& params() const { return p_; }

 private:
  Params p_;
  Pid yaw_, climb_, fwd_;
  Command out_;
  bool was_tracking_ = false;
};

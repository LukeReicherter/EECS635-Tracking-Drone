#include "controller.h"

#include <algorithm>
#include <cmath>

namespace {

float Clamp(float v, float lo, float hi) { return std::min(hi, std::max(lo, v)); }

float Deadband(float e, float band) {
  if (std::fabs(e) <= band) return 0.0f;
  return e > 0 ? e - band : e + band;  // continuous at the band edge
}

float Slew(float current, float target, float max_step) {
  return current + Clamp(target - current, -max_step, max_step);
}

}  // namespace

float Pid::Update(float err, float dt, float out_limit) {
  float d = 0;
  if (have_prev_ && dt > 0) d = (err - prev_) / dt;
  prev_ = err;
  have_prev_ = true;
  const float pd = g_.kp * err + g_.kd * d;
  // Clamping anti-windup: don't grow the integrator while the output is
  // already saturated in the direction the error is pushing (e.g. during a
  // long approach), otherwise it overshoots and takes ages to unwind.
  const float cand = Clamp(integ_ + g_.ki * err * dt, -g_.i_limit, g_.i_limit);
  const float unsat = pd + cand;
  const bool saturating = std::fabs(unsat) > out_limit && (unsat > 0) == (err > 0);
  if (!saturating) integ_ = cand;
  return Clamp(pd + integ_, -out_limit, out_limit);
}

Controller::Params Controller::Params::WithAggression(float a) const {
  Params p = *this;
  a = Clamp(a, 0.1f, 4.0f);
  for (Pid::Gains* g : {&p.yaw, &p.climb, &p.fwd}) {
    g->kp *= a;
    g->ki *= a;
    g->kd *= a;
  }
  p.max_yaw = std::min(1.0f, max_yaw * a);
  p.max_climb = std::min(1.0f, max_climb * a);
  p.max_pitch = std::min(1.0f, max_pitch * a);
  p.slew_per_s = slew_per_s * a;
  return p;
}

Command Controller::Update(const TrackState& t, float dt) {
  Command target;
  if (t.locked && t.size > 0) {
    if (!was_tracking_) {
      yaw_.Reset(); climb_.Reset(); fwd_.Reset();
    }
    const float ex = Deadband(t.x - p_.target_x, p_.deadband_x);  // + => target right
    const float ey = Deadband(p_.target_y - t.y, p_.deadband_y);  // + => target above
    const float es = Deadband(std::log(p_.target_size / t.size), p_.deadband_size);  // + => too far

    target.yaw = yaw_.Update(ex, dt, p_.max_yaw);
    target.climb = climb_.Update(ey, dt, p_.max_climb);
    const float gate = Clamp(1.0f - std::fabs(t.x - p_.target_x) / p_.fwd_gate_x, 0.0f, 1.0f);
    target.pitch = fwd_.Update(es, dt, p_.max_pitch) * gate;
    target.tracking = true;
  } else if (p_.search_enabled && t.time_since_seen > p_.search_after_s &&
             t.time_since_seen < 1e8f) {
    target.yaw = t.last_x >= 0.5f ? p_.search_yaw : -p_.search_yaw;
  }
  was_tracking_ = target.tracking;

  const float step = p_.slew_per_s * dt;
  out_.yaw = Slew(out_.yaw, target.yaw, step);
  out_.climb = Slew(out_.climb, target.climb, step);
  out_.pitch = Slew(out_.pitch, target.pitch, step);
  out_.roll = 0;
  out_.tracking = target.tracking;
  return out_;
}

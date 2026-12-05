// Flight mission state machine: countdown -> takeoff -> follow -> land.
// Plain C++ (host-testable). Shared by the Tello test setup and the custom
// drone: it only decides *when* to take off or land; the caller does it.
#pragma once

#include "tracker.h"

class Mission {
 public:
  enum class Phase { kCountdown, kTakingOff, kFlying, kLanding, kDone };
  enum class Action { kNone, kTakeoff, kLand };

  struct Params {
    float countdown_s = 5.0f;     // wait after start before taking off
    float max_flight_s = 60.0f;   // land after this long in the air, no matter what
    float lost_land_s = 3.0f;     // land if the target hasn't been seen this long
    int min_battery = 20;         // percent; refuse to take off below this
  };

  Mission() : Mission(Params{}) {}
  explicit Mission(const Params& p) : p_(p) {}

  // Call every vision frame. battery: percent, or -1 if unknown.
  // Returns an action the caller must carry out, then report back with
  // OnTakeoffDone / OnLandDone.
  Action Update(float now_s, const TrackState& track, int battery);

  void OnTakeoffDone(bool ok, float now_s);
  void OnLandDone();
  // Request a landing from outside (e.g. vision stalled, user pressed LAND).
  void RequestLand(const char* reason);

  Phase phase() const { return phase_; }
  bool flying() const { return phase_ == Phase::kFlying; }
  const char* reason() const { return reason_; }  // why we're landing / done
  float CountdownLeft(float now_s) const {
    const float left = p_.countdown_s - (started_ ? now_s - start_s_ : 0.0f);
    return left > 0 ? left : 0;
  }

 private:
  Params p_;
  Phase phase_ = Phase::kCountdown;
  bool started_ = false;
  float start_s_ = 0;
  float flying_since_s_ = 0;
  const char* reason_ = "";
  bool land_requested_ = false;
};

#include "mission.h"

Mission::Action Mission::Update(float now_s, const TrackState& track, int battery) {
  if (!started_) {
    started_ = true;
    start_s_ = now_s;
  }
  switch (phase_) {
    case Phase::kCountdown:
      if (land_requested_) {
        phase_ = Phase::kDone;
        return Action::kNone;
      }
      if (battery >= 0 && battery < p_.min_battery) {
        reason_ = "battery too low to take off";
        phase_ = Phase::kDone;
        return Action::kNone;
      }
      if (now_s - start_s_ >= p_.countdown_s) {
        phase_ = Phase::kTakingOff;
        return Action::kTakeoff;
      }
      return Action::kNone;

    case Phase::kFlying: {
      // The lost-target clock starts at takeoff, so it doesn't land instantly
      // if the ball isn't in view the moment it leaves the ground.
      const float since_takeoff = now_s - flying_since_s_;
      const float lost_for = track.time_since_seen < since_takeoff ? track.time_since_seen : since_takeoff;
      if (land_requested_) {
        // reason_ already set by RequestLand
      } else if (since_takeoff >= p_.max_flight_s) {
        reason_ = "time limit";
      } else if (!track.locked && lost_for >= p_.lost_land_s) {
        reason_ = "lost the target";
      } else if (battery >= 0 && battery < p_.min_battery / 2) {
        reason_ = "battery low";
      } else {
        return Action::kNone;
      }
      phase_ = Phase::kLanding;
      return Action::kLand;
    }

    case Phase::kTakingOff:
    case Phase::kLanding:
    case Phase::kDone:
      return Action::kNone;
  }
  return Action::kNone;
}

void Mission::OnTakeoffDone(bool ok, float now_s) {
  if (phase_ != Phase::kTakingOff) return;
  if (ok) {
    phase_ = Phase::kFlying;
    flying_since_s_ = now_s;
  } else {
    reason_ = "takeoff failed";
    phase_ = Phase::kDone;
  }
}

void Mission::OnLandDone() { phase_ = Phase::kDone; }

void Mission::RequestLand(const char* reason) {
  if (phase_ == Phase::kDone || phase_ == Phase::kLanding) return;
  reason_ = reason;
  land_requested_ = true;
}

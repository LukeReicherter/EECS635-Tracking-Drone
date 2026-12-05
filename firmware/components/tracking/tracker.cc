#include "tracker.h"

#include <cmath>

const TrackState& Tracker::Update(const Detection& d, float dt) {
  s_.time_since_seen += dt;
  const float size = std::sqrt(std::fmax(d.w * d.h, 0.0f));

  bool hit = d.presence >= p_.acquire_thresh;
  const bool miss = d.presence < p_.release_thresh;

  // While locked, a sudden large jump is more likely a false detection (e.g. a
  // similarly coloured object) than the target teleporting; ignore it.
  if (hit && s_.locked &&
      std::hypot(d.x - s_.x, d.y - s_.y) > p_.max_jump) {
    hit = false;
  }

  if (hit) {
    ++hits_;
    misses_ = 0;
    s_.time_since_seen = 0;
    if (!s_.locked && hits_ == 1) {
      // First sighting: start the filter at the measurement, no lag.
      s_.x = d.x; s_.y = d.y; s_.size = size;
    } else {
      const float a = p_.alpha;
      s_.x += a * (d.x - s_.x);
      s_.y += a * (d.y - s_.y);
      // Filter size in log space: equal weight to relative changes at any range.
      s_.size = std::exp(std::log(std::fmax(s_.size, 1e-3f)) +
                         a * (std::log(std::fmax(size, 1e-3f)) - std::log(std::fmax(s_.size, 1e-3f))));
    }
    s_.last_x = s_.x;
    if (hits_ >= p_.acquire_hits) s_.locked = true;
  } else {
    // Between thresholds (or rejected jump) counts as a miss for acquiring but
    // only true misses count toward losing a lock (hysteresis).
    hits_ = 0;
    if (miss || !s_.locked) ++misses_;
    if (misses_ >= p_.lose_misses) s_.locked = false;
  }
  return s_;
}

// Turns noisy per-frame CNN detections into a stable track. Plain C++.
#pragma once

struct Detection {
  float x = 0, y = 0;  // box centre, normalised [0,1], x right, y down
  float w = 0, h = 0;  // box size, normalised
  float presence = 0;  // probability object is in frame
};

struct TrackState {
  bool locked = false;       // true while we trust the track enough to fly on it
  float x = 0.5f, y = 0.5f;  // filtered centre
  float size = 0;            // filtered sqrt(w*h): proxy for inverse distance
  float time_since_seen = 1e9f;  // seconds since last confident detection
  float last_x = 0.5f;       // where it was last seen (for search direction)
};

class Tracker {
 public:
  struct Params {
    float acquire_thresh = 0.7f;  // presence needed to count a hit (tuned for model v3)
    float release_thresh = 0.45f; // presence below this counts a miss
    int acquire_hits = 3;         // consecutive hits before locking
    int lose_misses = 4;          // consecutive misses before unlocking
    float alpha = 0.5f;           // EMA weight of new measurement (1 = no filtering)
    float max_jump = 0.35f;       // centre jump (normalised) treated as an outlier while locked
  };

  Tracker() : Tracker(Params{}) {}
  explicit Tracker(const Params& p) : p_(p) {}

  const TrackState& Update(const Detection& d, float dt);
  const TrackState& state() const { return s_; }
  void Reset() { s_ = TrackState{}; hits_ = misses_ = 0; }

 private:
  Params p_;
  TrackState s_;
  int hits_ = 0;
  int misses_ = 0;
};

// Host-side tests for the platform-independent firmware code.
// Build & run:  firmware/test/run_tests.sh   (needs g++)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

#include "controller.h"
#include "image_proc.h"
#include "mission.h"
#include "rc_output.h"
#include "tracker.h"

static int g_failures = 0;
#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::printf("FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);     \
      std::printf(__VA_ARGS__);                                       \
      std::printf("\n");                                              \
      ++g_failures;                                                   \
    }                                                                 \
  } while (0)

static TrackState Locked(float x, float y, float size) {
  TrackState t;
  t.locked = true; t.x = x; t.y = y; t.size = size; t.time_since_seen = 0;
  return t;
}

// Run the controller long enough for slew limiting to settle.
static Command Settle(const TrackState& t) {
  Controller c;
  Command cmd;
  for (int i = 0; i < 40; ++i) cmd = c.Update(t, 0.05f);
  return cmd;
}

static void TestSigns() {
  const float s = Controller::Params{}.target_size;
  Command c = Settle(Locked(0.8f, 0.5f, s));
  CHECK(c.yaw > 0.1f, "target right -> yaw right, got %f", c.yaw);
  c = Settle(Locked(0.2f, 0.5f, s));
  CHECK(c.yaw < -0.1f, "target left -> yaw left, got %f", c.yaw);
  c = Settle(Locked(0.5f, 0.2f, s));
  CHECK(c.climb > 0.1f, "target above -> climb, got %f", c.climb);
  c = Settle(Locked(0.5f, 0.8f, s));
  CHECK(c.climb < -0.1f, "target below -> descend, got %f", c.climb);
  c = Settle(Locked(0.5f, 0.5f, s * 0.5f));
  CHECK(c.pitch > 0.1f, "target small/far -> forward, got %f", c.pitch);
  c = Settle(Locked(0.5f, 0.5f, s * 2.0f));
  CHECK(c.pitch < -0.1f, "target big/close -> back, got %f", c.pitch);
  c = Settle(Locked(0.5f, 0.5f, s));
  CHECK(std::fabs(c.yaw) < 1e-3f && std::fabs(c.climb) < 1e-3f && std::fabs(c.pitch) < 1e-3f,
        "centred at target size -> hold, got %f %f %f", c.yaw, c.climb, c.pitch);
  c = Settle(Locked(0.95f, 0.5f, s * 0.3f));
  CHECK(std::fabs(c.pitch) < 0.05f, "far off-centre -> no forward motion yet, got %f", c.pitch);
  CHECK(c.yaw <= Controller::Params{}.max_yaw + 1e-6f, "yaw limited, got %f", c.yaw);
}

static void TestLostTargetHolds() {
  Controller c;
  for (int i = 0; i < 40; ++i) c.Update(Locked(0.9f, 0.1f, 0.1f), 0.05f);
  TrackState lost;  // unlocked
  Command cmd;
  for (int i = 0; i < 40; ++i) cmd = c.Update(lost, 0.05f);
  CHECK(!cmd.tracking, "not tracking");
  CHECK(cmd.yaw == 0 && cmd.climb == 0 && cmd.pitch == 0,
        "lost -> zero commands, got %f %f %f", cmd.yaw, cmd.climb, cmd.pitch);
}

static void TestTrackerHysteresis() {
  Tracker t;
  Detection hit{0.5f, 0.5f, 0.2f, 0.2f, 0.9f};
  Detection miss{0.f, 0.f, 0.f, 0.f, 0.05f};
  Detection unsure{0.5f, 0.5f, 0.2f, 0.2f, 0.5f};
  t.Update(hit, 0.05f);
  t.Update(hit, 0.05f);
  CHECK(!t.state().locked, "needs 3 hits to lock");
  t.Update(hit, 0.05f);
  CHECK(t.state().locked, "locked after 3 hits");
  for (int i = 0; i < 10; ++i) t.Update(unsure, 0.05f);
  CHECK(t.state().locked, "in-between presence keeps lock");
  for (int i = 0; i < 3; ++i) t.Update(miss, 0.05f);
  CHECK(t.state().locked, "3 misses keep lock");
  t.Update(miss, 0.05f);
  CHECK(!t.state().locked, "4 misses lose lock");

  Tracker j;
  for (int i = 0; i < 5; ++i) j.Update(hit, 0.05f);
  Detection jump{0.95f, 0.95f, 0.2f, 0.2f, 0.9f};
  j.Update(jump, 0.05f);
  CHECK(std::fabs(j.state().x - 0.5f) < 1e-6f, "outlier jump ignored, x=%f", j.state().x);
}

static void TestImageProc() {
  // 160x120 frame: left half red, right half blue. After centre crop to
  // 120x120 (x 20..139) the split is still at the middle.
  const int W = 160, H = 120;
  std::vector<uint8_t> frame(W * H * 2);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      uint16_t v = x < 80 ? 0xF800 : 0x001F;  // pure red / pure blue
      frame[2 * (y * W + x)] = v >> 8;        // big endian
      frame[2 * (y * W + x) + 1] = v & 0xff;
    }
  std::vector<int8_t> out(96 * 96 * 3);
  Rgb565CropResizeToInt8(frame.data(), W, H, true, out.data(), 96, 96);
  const int8_t* l = &out[3 * (48 * 96 + 10)];
  const int8_t* r = &out[3 * (48 * 96 + 85)];
  CHECK(l[0] == 127 && l[1] == -128 && l[2] == -128, "left red, got %d %d %d", l[0], l[1], l[2]);
  CHECK(r[0] == -128 && r[1] == -128 && r[2] == 127, "right blue, got %d %d %d", r[0], r[1], r[2]);
  const int8_t* m0 = &out[3 * (48 * 96 + 47)];
  const int8_t* m1 = &out[3 * (48 * 96 + 48)];
  CHECK(m0[0] > m0[2] && m1[2] > m1[0], "split at centre column");

  // Follow-crop: square at the far left (x 0..119) -> red/blue split at x=80,
  // i.e. 80/120 of the way across the output.
  CHECK(FollowCropX(W, H, 0.5f) == 20, "centred crop at 20, got %d", FollowCropX(W, H, 0.5f));
  CHECK(FollowCropX(W, H, -0.5f) == 0 && FollowCropX(W, H, 2.0f) == 40, "follow-crop clamps");
  Rgb565CropResizeToInt8(frame.data(), W, H, true, out.data(), 96, 96, 0);
  const int8_t* a = &out[3 * (48 * 96 + 62)];
  const int8_t* b = &out[3 * (48 * 96 + 66)];
  CHECK(a[0] > a[2] && b[2] > b[0], "left crop: split moves to 2/3 across");
  // Frame units: the centre of a crop at x=0 is 20 px (1/6 crop width) left of centre.
  CHECK(std::fabs(CropToFrameX(0.5f, 0, W, H) - (0.5f - 20.0f / 120)) < 1e-5f, "crop->frame x");
  CHECK(std::fabs(CropToFrameX(0.3f, -1, W, H) - 0.3f) < 1e-6f, "centred crop unchanged");
  // Round trip: a target at frame x puts the crop centred on it (when not clamped).
  const int cx = FollowCropX(W, H, 0.6f);
  CHECK(std::fabs(CropToFrameX(0.5f, cx, W, H) - 0.6f) < 0.01f, "crop centred on target");
}

static void TestRcAndMsp() {
  RcConfig cfg;
  uint16_t ch[8];
  Command c;
  CommandToRc(c, cfg, ch);
  CHECK(ch[0] == 1500 && ch[1] == 1500 && ch[3] == 1500, "neutral sticks");
  CHECK(ch[2] == cfg.hover_throttle_us, "hover throttle when idle, %d", ch[2]);
  CHECK(ch[4] == cfg.aux_us && ch[7] == cfg.aux_us, "aux untouched");
  c.yaw = 0.5f; c.pitch = 1.0f; c.roll = -2.0f; c.climb = 1.0f;
  CommandToRc(c, cfg, ch);
  CHECK(ch[3] == 1750, "yaw right 0.5 -> 1750, got %d", ch[3]);
  CHECK(ch[1] == 2000, "pitch fwd full -> 2000, got %d", ch[1]);
  CHECK(ch[0] == 1000, "roll clamped -> 1000, got %d", ch[0]);
  CHECK(ch[2] == cfg.hover_throttle_us + cfg.climb_span_us, "climb, got %d", ch[2]);

  // Reference frame: MSP_SET_RAW_RC with channels {1500, 1000}.
  const uint16_t two[2] = {1500, 1000};
  uint8_t buf[16];
  const size_t n = MspEncodeSetRawRc(two, 2, buf);
  const uint8_t expect[] = {'$', 'M', '<', 4, 200, 0xDC, 0x05, 0xE8, 0x03,
                            static_cast<uint8_t>(4 ^ 200 ^ 0xDC ^ 0x05 ^ 0xE8 ^ 0x03)};
  CHECK(n == sizeof expect, "frame length %zu", n);
  bool same = true;
  for (size_t i = 0; i < sizeof expect; ++i) same &= buf[i] == expect[i];
  CHECK(same, "MSP frame bytes");
}

static void TestTelloRc() {
  char buf[48];
  Command c;
  FormatTelloRc(c, 100, buf, sizeof buf);
  CHECK(std::string(buf) == "rc 0 0 0 0", "neutral, got %s", buf);
  c.pitch = 0.3f; c.climb = -0.4f; c.yaw = 0.5f;
  FormatTelloRc(c, 100, buf, sizeof buf);
  CHECK(std::string(buf) == "rc 0 30 -40 50", "fwd/down/right, got %s", buf);
  c.yaw = 2.0f;
  FormatTelloRc(c, 100, buf, sizeof buf);
  CHECK(std::string(buf) == "rc 0 30 -40 100", "clamped to 100, got %s", buf);
  c.yaw = 0.5f;
  FormatTelloRc(c, 50, buf, sizeof buf);
  CHECK(std::string(buf) == "rc 0 15 -20 25", "scaled, got %s", buf);
}

static void TestMission() {
  Mission::Params p;  // countdown 5 s, max flight 60 s, lost 3 s, min battery 20
  TrackState seen = Locked(0.5f, 0.5f, 0.25f);
  TrackState lost;    // unlocked
  lost.time_since_seen = 1e9f;

  // Countdown, then takeoff.
  Mission m(p);
  CHECK(m.Update(0.0f, lost, 80) == Mission::Action::kNone, "no takeoff during countdown");
  CHECK(m.Update(4.9f, lost, 80) == Mission::Action::kNone, "still counting down");
  CHECK(m.Update(5.0f, lost, 80) == Mission::Action::kTakeoff, "takeoff after countdown");
  m.OnTakeoffDone(true, 10.0f);
  CHECK(m.flying(), "flying after takeoff");
  // Ball not seen yet right after takeoff: grace period from takeoff time.
  CHECK(m.Update(11.0f, lost, -1) == Mission::Action::kNone, "no instant landing after takeoff");
  CHECK(m.Update(12.0f, seen, -1) == Mission::Action::kNone, "tracking keeps flying");
  TrackState gone = lost;
  gone.time_since_seen = 2.9f;
  CHECK(m.Update(14.9f, gone, -1) == Mission::Action::kNone, "2.9 s lost: keep flying");
  gone.time_since_seen = 3.0f;
  CHECK(m.Update(15.0f, gone, -1) == Mission::Action::kLand, "3 s lost: land");
  CHECK(std::string(m.reason()) == "lost the target", "reason %s", m.reason());
  m.OnLandDone();
  CHECK(m.phase() == Mission::Phase::kDone, "done after landing");
  CHECK(m.Update(16.0f, seen, -1) == Mission::Action::kNone, "never takes off again");

  // Never seeing the ball after takeoff also lands, 3 s after takeoff.
  Mission n(p);
  n.Update(0.0f, lost, 80);
  n.Update(5.0f, lost, 80);
  n.OnTakeoffDone(true, 6.0f);
  CHECK(n.Update(8.9f, lost, -1) == Mission::Action::kNone, "grace period");
  CHECK(n.Update(9.0f, lost, -1) == Mission::Action::kLand, "lands 3 s after takeoff without ball");

  // Time limit even while tracking.
  Mission t(p);
  t.Update(0.0f, seen, 80);
  t.Update(5.0f, seen, 80);
  t.OnTakeoffDone(true, 5.0f);
  CHECK(t.Update(64.9f, seen, -1) == Mission::Action::kNone, "under time limit");
  CHECK(t.Update(65.0f, seen, -1) == Mission::Action::kLand, "time limit");

  // Low battery: refuse takeoff.
  Mission b(p);
  b.Update(0.0f, seen, 15);
  CHECK(b.phase() == Mission::Phase::kDone, "no takeoff on low battery");
  CHECK(b.Update(10.0f, seen, 15) == Mission::Action::kNone, "still no takeoff");

  // Failed takeoff ends the mission.
  Mission f(p);
  f.Update(0.0f, seen, 80);
  f.Update(5.0f, seen, 80);
  f.OnTakeoffDone(false, 6.0f);
  CHECK(f.phase() == Mission::Phase::kDone, "failed takeoff -> done");

  // External land request.
  Mission r(p);
  r.Update(0.0f, seen, 80);
  r.Update(5.0f, seen, 80);
  r.OnTakeoffDone(true, 5.0f);
  r.RequestLand("user");
  CHECK(r.Update(6.0f, seen, -1) == Mission::Action::kLand, "requested land");
  CHECK(std::string(r.reason()) == "user", "reason %s", r.reason());
}

// ---------------------------------------------------------------------------
// Closed-loop simulation: pinhole camera on a drone with simple dynamics,
// noisy detections with latency, target moving around. Verifies that the
// sign conventions and gains converge rather than diverge.
// ---------------------------------------------------------------------------
struct Rng {
  unsigned long long s = 88172645463325252ull;
  float Uniform() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (s >> 11) * (1.0 / 9007199254740992.0); }
  float Normal() { float u = Uniform() + 1e-12f, v = Uniform(); return std::sqrt(-2 * std::log(u)) * std::cos(6.2831853f * v); }
};

struct SimResult { float final_dist, final_ex, final_ey; float locked_frac; float max_abs_cmd; };

static SimResult Simulate(float tx0, float ty0, float tz0, float target_speed, float seconds) {
  const float kFov = 41.0f * 3.14159265f / 180.0f;  // square-cropped OV2640 view
  const float kTan = std::tan(kFov / 2);
  const float kBall = 0.2f;        // object diameter, m
  const float kMaxYawRate = 1.5f;  // rad/s at full stick
  const float kMaxSpeed = 2.0f;    // m/s at full stick
  const float kMaxClimb = 1.0f;    // m/s at full stick
  const float kTau = 0.3f;         // velocity response time constant
  const float dt = 1.0f / 15.0f;   // 15 FPS vision loop
  const int kLatencyFrames = 2;

  float px = 0, py = 0, pz = 1.0f, psi = 0;  // psi: CCW from +x
  float vf = 0, vz = 0;
  float tx = tx0, ty = ty0, tz = tz0;

  Tracker tracker;
  Controller ctrl;
  Rng rng;
  std::deque<Detection> pipeline;
  int locked = 0, steps = static_cast<int>(seconds / dt);
  float max_cmd = 0;
  for (int i = 0; i < steps; ++i) {
    const float time = i * dt;
    // Target wanders on a circle.
    tx = tx0 + std::sin(time * target_speed / 1.5f) * 1.5f * (target_speed > 0);
    ty = ty0 + (1 - std::cos(time * target_speed / 1.5f)) * 1.5f * (target_speed > 0);

    // Camera projection.
    const float dx = tx - px, dy = ty - py, dz = tz - pz;
    const float fwd = dx * std::cos(psi) + dy * std::sin(psi);
    const float left = -dx * std::sin(psi) + dy * std::cos(psi);
    Detection d;
    if (fwd > 0.1f) {
      d.x = 0.5f - (left / fwd) / (2 * kTan) + 0.01f * rng.Normal();
      d.y = 0.5f - (dz / fwd) / (2 * kTan) + 0.01f * rng.Normal();
      const float s = kBall / (fwd * 2 * kTan) * (1 + 0.05f * rng.Normal());
      d.w = d.h = s;
      const bool in_frame = d.x > 0 && d.x < 1 && d.y > 0 && d.y < 1 && s > 0.03f;
      d.presence = in_frame ? 0.95f : 0.02f;
    }
    pipeline.push_back(d);
    Detection seen = pipeline.front();
    if (static_cast<int>(pipeline.size()) > kLatencyFrames) pipeline.pop_front();

    const TrackState& ts = tracker.Update(seen, dt);
    const Command c = ctrl.Update(ts, dt);
    locked += ts.locked;
    max_cmd = std::fmax(max_cmd, std::fmax(std::fabs(c.yaw), std::fmax(std::fabs(c.pitch), std::fabs(c.climb))));

    // Dynamics: + yaw command = turn right = psi decreases.
    psi -= c.yaw * kMaxYawRate * dt;
    vf += (c.pitch * kMaxSpeed - vf) * dt / kTau;
    vz += (c.climb * kMaxClimb - vz) * dt / kTau;
    px += vf * std::cos(psi) * dt;
    py += vf * std::sin(psi) * dt;
    pz += vz * dt;
    if (std::getenv("SIM_TRACE") && i % 8 == 0)  // SIM_TRACE=1 ./test_host for tuning
      std::printf("  t=%5.2f fwd=%.2f size=%.3f filt=%.3f lock=%d yaw=%+.2f pitch=%+.2f climb=%+.2f\n",
                  time, fwd, d.w, ts.size, ts.locked, c.yaw, c.pitch, c.climb);
  }
  const float dx = tx - px, dy = ty - py;
  const float fwd = dx * std::cos(psi) + dy * std::sin(psi);
  const float left = -dx * std::sin(psi) + dy * std::cos(psi);
  return {std::hypot(dx, dy), (left / fwd) / (2 * kTan), (tz - pz) / fwd / (2 * kTan),
          static_cast<float>(locked) / steps, max_cmd};
}

static void TestClosedLoop() {
  const float kTan = std::tan(41.0f * 3.14159265f / 180.0f / 2);
  const float goal = 0.2f / (Controller::Params{}.target_size * 2 * kTan);

  // Static target off to the left, above, and too far.
  SimResult r = Simulate(4.0f, 1.0f, 1.5f, 0.0f, 20.0f);
  std::printf("static: final dist %.2f m (goal %.2f), ex %.3f, ey %.3f, locked %.0f%%\n",
              r.final_dist, goal, r.final_ex, r.final_ey, 100 * r.locked_frac);
  CHECK(std::fabs(r.final_dist - goal) < 0.15f * goal, "converges to follow distance, %.2f vs %.2f", r.final_dist, goal);
  CHECK(std::fabs(r.final_ex) < 0.06f && std::fabs(r.final_ey) < 0.06f, "target centred");
  CHECK(r.locked_frac > 0.9f, "kept lock, %.2f", r.locked_frac);

  // Too close: must back away.
  r = Simulate(0.5f, 0.0f, 1.0f, 0.0f, 15.0f);
  std::printf("close:  final dist %.2f m (goal %.2f)\n", r.final_dist, goal);
  CHECK(std::fabs(r.final_dist - goal) < 0.15f * goal, "backs off to follow distance, %.2f", r.final_dist);

  // Moving target (walking pace / 3).
  r = Simulate(2.0f, 0.0f, 1.2f, 0.5f, 30.0f);
  std::printf("moving: final dist %.2f m (goal %.2f), ex %.3f, locked %.0f%%\n",
              r.final_dist, goal, r.final_ex, 100 * r.locked_frac);
  CHECK(r.locked_frac > 0.9f, "keeps a moving target in view, %.2f", r.locked_frac);
  CHECK(std::fabs(r.final_dist - goal) < 0.35f * goal, "follows moving target, %.2f", r.final_dist);
}

static void TestAggression() {
  const Controller::Params base;
  const Controller::Params same = base.WithAggression(1.0f);
  CHECK(same.max_yaw == base.max_yaw && same.yaw.kp == base.yaw.kp, "100%% changes nothing");
  const Controller::Params fast = base.WithAggression(2.0f);
  CHECK(std::fabs(fast.yaw.kp - 2 * base.yaw.kp) < 1e-6f, "gains scale");
  CHECK(std::fabs(fast.max_pitch - 2 * base.max_pitch) < 1e-6f, "limits scale");
  CHECK(base.WithAggression(4.0f).max_yaw <= 1.0f, "limits capped at full stick");
  // Same error: aggressive controller commands more yaw, same sign.
  const TrackState t = Locked(0.8f, 0.5f, base.target_size);
  Controller a(base), b(fast);
  Command ca, cb;
  for (int i = 0; i < 40; ++i) { ca = a.Update(t, 0.05f); cb = b.Update(t, 0.05f); }
  CHECK(cb.yaw > ca.yaw && ca.yaw > 0, "more yaw when aggressive: %f vs %f", cb.yaw, ca.yaw);
}

int main() {
  TestSigns();
  TestLostTargetHolds();
  TestTrackerHysteresis();
  TestImageProc();
  TestRcAndMsp();
  TestTelloRc();
  TestMission();
  TestClosedLoop();
  TestAggression();
  if (g_failures) {
    std::printf("%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("all tests passed\n");
  return 0;
}

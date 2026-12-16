#include <gtest/gtest.h>

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "golem_safety/config.hpp"
#include "golem_safety/lowcmd.hpp"
#include "golem_safety/robot_profile.hpp"
#include "golem_safety/safety_core.hpp"
#include "unitree_hg/msg/low_cmd.hpp"
#include "unitree_hg/msg/low_state.hpp"

using golem_safety::Event;
using golem_safety::Input;
using golem_safety::RobotProfile;
using golem_safety::SafetyConfig;
using golem_safety::SafetyCore;
using unitree_hg::msg::LowCmd;
using unitree_hg::msg::LowState;

// The total-torque bound: kp (q_cmd - q) + kd (dq_cmd - dq) + tau of each relayed command
// against limits.tau_total, predicted from the newest /lowstate.
namespace {

// A ROS domain other than 0, so the transport-lag check is off.
constexpr int kDomain = 91;
constexpr double kDt = 0.002;  // s, one 500 Hz cycle
// The H1-2's left elbow (effort 18 N*m), left wrist pitch (19 N*m) and torso.
constexpr int kElbow = 16;
constexpr int kWristPitch = 18;
// The G1's left ankle pitch (effort 35 N*m), a lower-body slot.
constexpr int kG1Ankle = 4;
// N*m: float32 command positions round the predicted torque by up to kp times their ulp.
constexpr double kTorqueTolerance = 1e-3;

// Return the installed H1-2 profile.
const RobotProfile & h12()
{
  static const RobotProfile profile = golem_safety::load_robot_profile("h12");
  return profile;
}

// Return the installed G1 profile.
const RobotProfile & g1()
{
  static const RobotProfile profile = golem_safety::load_robot_profile("g1");
  return profile;
}

// Return the installed config `name` with total_torque_ratio `ratio` on every joint, or, with
// no ratio, as installed.
SafetyConfig config(
  const RobotProfile & profile, const std::string & name, std::optional<double> ratio)
{
  SafetyConfig cfg = golem_safety::load_safety_config(name, profile);
  cfg.limits.tau_total.clear();
  if (ratio) {
    for (const auto & joint : profile.joints) {
      cfg.limits.tau_total.push_back(joint.tau_max * *ratio);
    }
  }
  return cfg;
}

// Return a /lowstate of `profile`'s robot with every joint at rest at 0, except `slot` at q
// moving at dq.
LowState state_of(const RobotProfile & profile, int slot = 0, float q = 0.0F, float dq = 0.0F)
{
  LowState state;
  state.mode_pr = profile.mode_pr;
  state.mode_machine = profile.mode_machine;
  for (auto & motor : state.motor_state) {
    motor.mode = 1;
  }
  state.motor_state[slot].q = q;
  state.motor_state[slot].dq = dq;
  return state;
}

// Return a controller's command: every body slot enabled at 0 with kp 60 and kd 2, and `slot`
// at q with kp, kd, dq and tau.
LowCmd command(
  const RobotProfile & profile, int slot, float q, float kp, float kd, float dq = 0.0F,
  float tau = 0.0F)
{
  LowCmd cmd = golem_safety::zero_command(profile);
  for (size_t i = 0; i < profile.joints.size(); ++i) {
    cmd.motor_cmd[i].mode = 1;
    cmd.motor_cmd[i].kp = 60.0F;
    cmd.motor_cmd[i].kd = 2.0F;
  }
  auto & motor = cmd.motor_cmd[slot];
  motor.q = q;
  motor.kp = kp;
  motor.kd = kd;
  motor.dq = dq;
  motor.tau = tau;
  return cmd;
}

// Return the torque `motor` asks of a joint at q moving at dq, N*m.
double total(const unitree_hg::msg::MotorCmd & motor, double q, double dq)
{
  return motor.kp * (motor.q - q) + motor.kd * (motor.dq - dq) + motor.tau;
}

// Return each JSON event whose "event" is `name`, parsed.
std::vector<YAML::Node> named(const std::vector<Event> & events, const std::string & name)
{
  std::vector<YAML::Node> out;
  for (const auto & event : events) {
    if (event.text.empty() || event.text[0] != '{') {
      continue;
    }
    const YAML::Node node = YAML::Load(event.text);
    if (node["event"] && node["event"].as<std::string>() == name) {
      out.push_back(node);
    }
  }
  return out;
}

// Return a JSON object's keys, in the order written.
std::vector<std::string> keys_of(const YAML::Node & node)
{
  std::vector<std::string> keys;
  for (const auto & entry : node) {
    keys.push_back(entry.first.as<std::string>());
  }
  return keys;
}

// An H1-2 split core whose upper input sends `upper` (every other upper slot at rest at 0)
// and whose lower input holds the legs at 0, both engaged at t = 0 on `state`.
struct H12
{
  SafetyCore core;

  H12(std::optional<double> ratio, const LowState & state, const LowCmd & upper)
  : core(h12(), config(h12(), "relax_safety_split", ratio), false, kDomain)
  {
    core.on_state(state, 0.0);
    core.on_command(Input::Lower, command(h12(), 0, 0.0F, 60.0F, 2.0F), "lower", 0.0);
    core.on_command(Input::Upper, upper, "upper", 0.0);
  }

  // Return step(t)'s command; fail when it writes none.
  LowCmd step(double t)
  {
    const auto out = core.step(t);
    EXPECT_TRUE(out.has_value());
    return out.value_or(LowCmd{});
  }
};

}  // namespace

// Without total_torque_ratio the bound is off: a command pressing far past any limit is
// relayed as it came, and no bound event is raised, with a fresh or a stale state.
TEST(TorqueBound, OffWithoutTheKey)
{
  const LowCmd cmd = command(h12(), kElbow, 0.8F, 150.0F, 2.0F, 0.0F, 5.0F);
  H12 run(std::nullopt, state_of(h12(), kElbow, 0.3F), cmd);
  for (const double t : {kDt, 1.0}) {
    const LowCmd out = run.step(t);
    EXPECT_EQ(out.motor_cmd[kElbow], cmd.motor_cmd[kElbow]);
  }
  const auto events = run.core.drain_events();
  EXPECT_TRUE(named(events, "torque_bounded").empty());
  EXPECT_TRUE(named(events, "torque_bound_paused").empty());
}

// SAFETY: a position term past the limit is cut to it, by moving q_cmd toward the measured q
// and never past it; kp and kd are kept, both ways.
TEST(TorqueBound, PositionTermIsCutToTheLimit)
{
  for (const float sign : {1.0F, -1.0F}) {
    SCOPED_TRACE(sign);
    const float q = 0.3F;
    const LowCmd cmd = command(h12(), kElbow, q + sign * 0.5F, 150.0F, 2.0F);
    H12 run(1.0, state_of(h12(), kElbow, q), cmd);
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_NEAR(total(motor, q, 0.0), sign * 18.0, kTorqueTolerance);
    EXPECT_NEAR(motor.q, q + sign * 18.0 / 150.0, 1e-6);
    EXPECT_EQ(motor.kp, 150.0F);
    EXPECT_EQ(motor.kd, 2.0F);
    EXPECT_EQ(motor.dq, 0.0F);
    EXPECT_EQ(motor.tau, 0.0F);
  }
}

// SAFETY: the damping is never taken away. Where kd |dq| alone exceeds the limit, a drive
// pushing the same way is cut to 0 (q_cmd at the measured q) and the total is the damping; a
// drive opposing the damping is cut only to the limit on its own side.
TEST(TorqueBound, DampingIsKept)
{
  const float q = 0.3F;
  const float dq = -12.0F;  // damping -2 * -12 = +24 N*m, above the elbow's 18
  {
    H12 run(1.0, state_of(h12(), kElbow, q, dq), command(h12(), kElbow, q + 0.1F, 150.0F, 2.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_EQ(motor.q, q);
    EXPECT_NEAR(total(motor, q, dq), 24.0, kTorqueTolerance);
  }
  {
    const LowCmd cmd = command(h12(), kElbow, q - 0.1F, 150.0F, 2.0F);
    H12 run(1.0, state_of(h12(), kElbow, q, dq), cmd);
    EXPECT_EQ(run.step(kDt).motor_cmd[kElbow], cmd.motor_cmd[kElbow]);  // total +9: inside
  }
  {
    H12 run(1.0, state_of(h12(), kElbow, q, dq), command(h12(), kElbow, q - 0.5F, 150.0F, 2.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_NEAR(total(motor, q, dq), -18.0, kTorqueTolerance);
    EXPECT_LT(motor.q, q);
    EXPECT_GT(motor.q, q - 0.5F);
  }
}

// SAFETY: the velocity term is cut toward dq_cmd 0, never toward the measured dq, and only
// after the position term; kd is kept.
TEST(TorqueBound, VelocityTermIsCutAfterThePositionTerm)
{
  const float q = 0.3F;
  {
    // drive 2 * 15 = 30, damping +6: cut 18 off the velocity term, dq_cmd 15 -> 6
    H12 run(1.0, state_of(h12(), kElbow, q, -3.0F),
      command(h12(), kElbow, q, 150.0F, 2.0F, 15.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_EQ(motor.q, q);
    EXPECT_NEAR(motor.dq, 6.0, 1e-5);
    EXPECT_NEAR(total(motor, q, -3.0), 18.0, kTorqueTolerance);
  }
  {
    // position 15 + velocity 10 = 25: the 7 over comes off the position term alone
    H12 run(1.0, state_of(h12(), kElbow, q),
      command(h12(), kElbow, q + 0.1F, 150.0F, 2.0F, 5.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_EQ(motor.dq, 5.0F);
    EXPECT_NEAR(motor.q, q + 8.0 / 150.0, 1e-6);
    EXPECT_NEAR(total(motor, q, 0.0), 18.0, kTorqueTolerance);
  }
}

// SAFETY: the feed-forward is cut last: only when it alone exceeds the limit, and then to it.
TEST(TorqueBound, FeedForwardIsCutLast)
{
  const float q = 0.3F;
  {
    // the elbow's feed-forward clip is 20 N*m: 2 over the bound
    H12 run(1.0, state_of(h12(), kElbow, q),
      command(h12(), kElbow, q, 150.0F, 2.0F, 0.0F, 20.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_EQ(motor.q, q);
    EXPECT_NEAR(motor.tau, 18.0, 1e-5);
  }
  {
    // position 15 + feed-forward 15 = 30: the 12 over comes off the position term
    H12 run(1.0, state_of(h12(), kElbow, q),
      command(h12(), kElbow, q + 0.1F, 150.0F, 2.0F, 0.0F, 15.0F));
    const auto motor = run.step(kDt).motor_cmd[kElbow];
    EXPECT_EQ(motor.tau, 15.0F);
    EXPECT_NEAR(motor.q, q + 3.0 / 150.0, 1e-6);
  }
}

// A slot with kp 0 has no position term: its q_cmd is relayed as it came.
TEST(TorqueBound, KpZeroKeepsItsPosition)
{
  const LowCmd cmd = command(h12(), kElbow, 3.0F, 0.0F, 2.0F);
  H12 run(1.0, state_of(h12(), kElbow, 0.3F), cmd);
  EXPECT_EQ(run.step(kDt).motor_cmd[kElbow], cmd.motor_cmd[kElbow]);
}

// SAFETY: a state older than total_torque_state_seconds pauses the bound: the command is
// relayed as it came (torque_bound_paused once per gap), and a fresh state resumes it.
TEST(TorqueBound, StaleStateRelaysUnbounded)
{
  const float q = 0.3F;
  const LowCmd cmd = command(h12(), kElbow, 0.8F, 150.0F, 2.0F);
  H12 run(1.0, state_of(h12(), kElbow, q), cmd);
  EXPECT_NEAR(run.step(0.01).motor_cmd[kElbow].q, q + 0.12, 1e-6);
  run.core.drain_events();
  EXPECT_EQ(run.step(0.03).motor_cmd[kElbow], cmd.motor_cmd[kElbow]);
  EXPECT_EQ(run.step(0.04).motor_cmd[kElbow], cmd.motor_cmd[kElbow]);
  auto events = run.core.drain_events();
  const auto paused = named(events, "torque_bound_paused");
  ASSERT_EQ(paused.size(), 1u);
  EXPECT_EQ(keys_of(paused[0]), (std::vector<std::string>{"age", "event", "seconds"}));
  EXPECT_NEAR(paused[0]["age"].as<double>(), 0.03, 1e-9);
  EXPECT_DOUBLE_EQ(paused[0]["seconds"].as<double>(), 0.02);

  run.core.on_state(state_of(h12(), kElbow, q), 0.05);
  EXPECT_NEAR(run.step(0.05).motor_cmd[kElbow].q, q + 0.12, 1e-6);
  events = run.core.drain_events();
  const auto resumed = named(events, "torque_bound_resumed");
  ASSERT_EQ(resumed.size(), 1u);
  EXPECT_NEAR(resumed[0]["paused"].as<double>(), 0.02, 1e-9);
}

// SAFETY: the bound never changes an input's kept command: a quiet input is bounded anew each
// step from the newest state, and once the state allows it the original command is relayed.
TEST(TorqueBound, AHeldCommandIsBoundedAnewEachStep)
{
  const LowCmd cmd = command(h12(), kElbow, 0.8F, 150.0F, 2.0F);
  H12 run(1.0, state_of(h12(), kElbow, 0.3F), cmd);
  EXPECT_NEAR(run.step(kDt).motor_cmd[kElbow].q, 0.42, 1e-6);
  run.core.on_state(state_of(h12(), kElbow, 0.6F), 2 * kDt);
  EXPECT_NEAR(run.step(2 * kDt).motor_cmd[kElbow].q, 0.72, 1e-6);
  run.core.on_state(state_of(h12(), kElbow, 0.75F), 3 * kDt);  // 7.5 N*m: inside
  EXPECT_EQ(run.step(3 * kDt).motor_cmd[kElbow], cmd.motor_cmd[kElbow]);
}

// SAFETY: with the measured q past the clip range, q_cmd moves toward it out of the range, never
// past it: clipping again would raise the torque past the bound.
TEST(TorqueBound, AStatePastTheClipRangeIsFollowedOutOfIt)
{
  // a bound of 0.2 x 19 N*m = 3.8 N*m, under the 300 x 0.015 = 4.5 N*m the clip alone gives
  const SafetyConfig cfg = config(h12(), "relax_safety_split", 0.2);
  const double clip_high = cfg.limits.q_clip_high[kWristPitch];
  // inside the estop range, 1 deg (0.017453 rad) past the clip range
  const float q = static_cast<float>(clip_high + 0.015);
  H12 run(0.2, state_of(h12(), kWristPitch, q), command(h12(), kWristPitch, 0.9F, 300.0F, 2.0F));
  const auto motor = run.step(kDt).motor_cmd[kWristPitch];
  EXPECT_GT(motor.q, clip_high);
  EXPECT_LT(motor.q, q);
  EXPECT_NEAR(total(motor, q, 0.0), -3.8, kTorqueTolerance);
}

// SAFETY: once latched the estop command is written as it is, never bounded, whether a command
// or the measured state latched it.
TEST(TorqueBound, TheEstopCommandIsNotBounded)
{
  const SafetyConfig cfg = config(h12(), "relax_safety_split", 0.1);
  const LowCmd estop = golem_safety::estop_command(h12(), cfg);
  {
    H12 run(0.1, state_of(h12(), kElbow, 0.3F), command(h12(), kElbow, 0.8F, 150.0F, 2.0F));
    run.step(kDt);
    LowCmd bad = command(h12(), kElbow, 0.8F, 150.0F, 2.0F);
    bad.motor_cmd[kElbow].tau = std::numeric_limits<float>::quiet_NaN();
    run.core.on_command(Input::Upper, bad, "upper", 2 * kDt);
    ASSERT_TRUE(run.core.estopped());
    const LowCmd out = run.step(3 * kDt);
    for (size_t slot = 0; slot < h12().joints.size(); ++slot) {
      EXPECT_EQ(out.motor_cmd[slot], estop.motor_cmd[slot]) << slot;
    }
  }
  {
    H12 run(0.1, state_of(h12(), kElbow, 0.3F), command(h12(), kElbow, 0.8F, 150.0F, 2.0F));
    run.step(kDt);
    LowState past = state_of(h12(), kElbow, 0.3F);
    past.motor_state[kElbow].q = static_cast<float>(cfg.limits.q_estop_high[kElbow] + 0.2);
    run.core.on_state(past, 2 * kDt);
    ASSERT_TRUE(run.core.estopped());
    const LowCmd out = run.step(3 * kDt);
    for (size_t slot = 0; slot < h12().joints.size(); ++slot) {
      EXPECT_EQ(out.motor_cmd[slot], estop.motor_cmd[slot]) << slot;
    }
  }
}

// torque_bounded names the joint and its input, once at the first bound cycle and then at
// most every 5 s of robot time while the joint keeps binding, with the cycles since the last
// and in all; the first exit_step() sums every joint's cycles in torque_bound_summary.
TEST(TorqueBound, EventsAreRateLimitedAndSummedAtExit)
{
  H12 run(1.0, state_of(h12(), kElbow, 0.3F), command(h12(), kElbow, 0.8F, 150.0F, 2.0F));
  std::vector<YAML::Node> bounded;
  int cycles = 0;
  for (double t = kDt; t < 6.0; t += kDt) {
    run.core.on_state(state_of(h12(), kElbow, 0.3F), t);
    run.step(t);
    ++cycles;
    for (const auto & node : named(run.core.drain_events(), "torque_bounded")) {
      bounded.push_back(node);
    }
  }
  ASSERT_EQ(bounded.size(), 2u);
  EXPECT_EQ(
    keys_of(bounded[0]),
    (std::vector<std::string>{"cycles", "cycles_total", "damping", "event", "joint", "limit",
      "q_shift", "source", "total"}));
  EXPECT_EQ(bounded[0]["joint"].as<std::string>(), "left_elbow_joint");
  EXPECT_EQ(bounded[0]["source"].as<std::string>(), "split_mode_upper");
  EXPECT_EQ(bounded[0]["cycles"].as<int>(), 1);
  EXPECT_DOUBLE_EQ(bounded[0]["limit"].as<double>(), 18.0);
  EXPECT_DOUBLE_EQ(bounded[0]["total"].as<double>(), 75.0);
  EXPECT_DOUBLE_EQ(bounded[0]["damping"].as<double>(), 0.0);
  EXPECT_NEAR(bounded[0]["q_shift"].as<double>(), -0.38, 1e-6);
  const int second = bounded[1]["cycles_total"].as<int>();
  EXPECT_EQ(bounded[1]["cycles"].as<int>(), second - 1);
  EXPECT_NEAR(second, 5.0 / kDt + 1, 2);

  run.core.exit_step(6.0);
  const auto summary = named(run.core.drain_events(), "torque_bound_summary");
  ASSERT_EQ(summary.size(), 1u);
  ASSERT_EQ(summary[0]["joints"].size(), 1u);
  EXPECT_EQ(summary[0]["joints"][0]["joint"].as<std::string>(), "left_elbow_joint");
  EXPECT_EQ(summary[0]["joints"][0]["cycles"].as<int>(), cycles);
}

// The bound covers the lower input's slots too, on the G1, and names that input.
TEST(TorqueBound, TheLowerInputIsBoundedOnTheG1)
{
  SafetyCore core(g1(), config(g1(), "sim_split", 0.5), false, kDomain);
  const float q = -0.3F;  // the command 0.5 rad on stays inside the clip range (0.514 rad)
  core.on_state(state_of(g1(), kG1Ankle, q), 0.0);
  core.on_command(Input::Lower, command(g1(), kG1Ankle, q + 0.5F, 40.0F, 2.0F), "lower", 0.0);
  core.on_command(Input::Upper, command(g1(), 12, 0.0F, 60.0F, 2.0F), "upper", 0.0);
  const auto out = core.step(kDt);
  ASSERT_TRUE(out.has_value());
  EXPECT_NEAR(total(out->motor_cmd[kG1Ankle], q, 0.0), 17.5, kTorqueTolerance);
  const auto bounded = named(core.drain_events(), "torque_bounded");
  ASSERT_EQ(bounded.size(), 1u);
  EXPECT_EQ(bounded[0]["joint"].as<std::string>(), "left_ankle_pitch_joint");
  EXPECT_EQ(bounded[0]["source"].as<std::string>(), "split_mode_lower");
}

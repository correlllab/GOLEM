#include "golem_safety/safety_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include "golem_safety/json.hpp"
#include "golem_safety/lowcmd.hpp"

namespace golem_safety
{

namespace
{

using unitree_hg::msg::LowCmd;
using unitree_hg::msg::LowState;
using unitree_hg::msg::MotorCmd;

// The profile parser keeps every slot below kMotorSlots, so it must be these arrays' length.
static_assert(std::tuple_size<decltype(LowCmd::motor_cmd)>::value == kMotorSlots);
static_assert(std::tuple_size<decltype(LowState::motor_state)>::value == kMotorSlots);

// Built at load time, so that a latch whose reason cannot be built never allocates.
const std::string kReasonLost = "the estop latched, and its reason could not be recorded";

// s between engage_refused reports, so that a controller streaming before the robot is
// ready does not flood the log.
constexpr double kRefusalReportSeconds = 1.0;
// s of robot time between the relay_held reports of one hold.
constexpr double kHeldReportSeconds = 5.0;
// s of robot time between the torque_bounded reports of a joint that keeps binding.
constexpr double kBoundReportSeconds = 5.0;

// ms per s the lag baseline may rise, to follow drift between the robot's tick and the host
// clock: 500 ppm is well above crystal drift, so a delay that builds faster is lag.
constexpr double kStateLagDriftMsPerS = 0.5;

// LowState.tick is a uint32 ms counter, so it wraps at 2^32.
constexpr long long kTickWrap = 1LL << 32;

// The ROS domain of the real robots' command bus. The lag check runs only there: the sims
// count tick in sim steps, not wall-clock ms.
constexpr int kRealRobotDomain = 0;

// Return the index of `input` in SafetyCore::inputs_.
size_t index_of(Input input) {return static_cast<size_t>(input);}

// Return the name of `input` in event texts.
const char * input_name(Input input)
{
  switch (input) {
    case Input::Full:
      return "full";
    case Input::Upper:
      return "upper";
    case Input::Lower:
      return "lower";
  }
  return "unknown";
}

// Format a value %g-style, as short as it allows: 2, 1.87, nan, -inf.
std::string number(double value)
{
  char text[32];
  std::snprintf(text, sizeof(text), "%.6g", value);
  return text;
}

// Format a value with `decimals` digits after the point.
std::string fixed(double value, int decimals)
{
  char text[48];
  std::snprintf(text, sizeof(text), "%.*f", decimals, value);
  return text;
}

// Format |value| as a multiple of a limit's magnitude, as "1.20x"; "inf x" for a zero limit.
std::string multiple(double value, double limit)
{
  if (limit == 0.0) {
    return "inf x";
  }
  return fixed(std::abs(value) / std::abs(limit), 2) + "x";
}

// Format a double as Python's json module writes a float (its repr): the fewest digits that
// read back as the same double, in fixed notation for decimal exponents -4..15 (with ".0"
// when the value is integral) and in scientific notation with an exponent of at least two
// digits otherwise; NaN, Infinity and -Infinity for the rest.
std::string python_float(double value)
{
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0.0 ? "Infinity" : "-Infinity";
  }
  char text[40];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(text, sizeof(text), "%.*e", digits - 1, value);
    if (std::strtod(text, nullptr) == value) {
      break;
    }
  }
  std::string scientific = text;  // [-]d[.ddd]e[+-]xx
  const bool negative = scientific[0] == '-';
  if (negative) {
    scientific.erase(0, 1);
  }
  const size_t e = scientific.find('e');
  const int exponent = std::atoi(scientific.c_str() + e + 1);
  std::string digits = scientific.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  while (digits.size() > 1 && digits.back() == '0') {
    digits.pop_back();
  }
  std::string out = negative ? "-" : "";
  if (exponent >= -4 && exponent < 16) {
    const size_t integral = static_cast<size_t>(exponent + 1);
    if (exponent < 0) {
      out += "0." + std::string(static_cast<size_t>(-exponent - 1), '0') + digits;
    } else if (digits.size() <= integral) {
      out += digits + std::string(integral - digits.size(), '0') + ".0";
    } else {
      out += digits.substr(0, integral) + "." + digits.substr(integral);
    }
  } else {
    out += digits.substr(0, 1);
    if (digits.size() > 1) {
      out += "." + digits.substr(1);
    }
    char exponent_text[16];
    std::snprintf(
      exponent_text, sizeof(exponent_text), "e%c%02d", exponent < 0 ? '-' : '+',
      std::abs(exponent));
    out += exponent_text;
  }
  return out;
}

// Round as Python's round(value, 4) does: the events carry times to 4 decimals.
double round4(double value) {return std::round(value * 1e4) / 1e4;}

// Format a time for an event: rounded to 4 decimals, as Python's json writes it.
std::string json_number(double value) {return python_float(round4(value));}

// Format a position for an event: rounded to 6 decimals (1 urad), as Python's json writes it.
std::string json_position(double value) {return python_float(std::round(value * 1e6) / 1e6);}

// Convert s to whole ms on the same clock.
long long ms(double seconds) {return std::llround(seconds * 1000.0);}

// Clip as numpy.clip does: low first, then high, so a crossed pair yields `high`.
float clip(float value, double low, double high)
{
  return static_cast<float>(std::min(std::max(static_cast<double>(value), low), high));
}

// Return `config`; throw when it was read for another robot than `profile`'s.
SafetyConfig for_robot(SafetyConfig config, const RobotProfile & profile)
{
  if (config.robot != profile.robot) {
    throw std::invalid_argument(
            "safety config " + config.source + " is for robot " + config.robot +
            ", not the " + profile.robot);
  }
  return config;
}

// Return the wall clock, s since the epoch.
double wall_seconds()
{
  return std::chrono::duration<double>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

SafetyCore::SafetyCore(RobotProfile profile, SafetyConfig config, bool use_estop, int domain_id)
: profile_(std::move(profile)), config_(for_robot(std::move(config), profile_)),
  use_estop_(use_estop), zero_cmd_(zero_command(profile_)),
  estop_cmd_(estop_command(profile_, config_)),
  lag_checked_(domain_id == kRealRobotDomain && config_.control.state_lag_ms > 0.0),
  last_written_(zero_cmd_)
{
  const int last_body_slot = static_cast<int>(profile_.joints.size()) - 1;
  auto use = [this](
    Input input, SlotRange slots, const std::string & topic, const std::string & source) {
      InputState & in = input_state(input);
      in.used = true;
      in.slots = slots;
      in.topic = topic;
      in.source = source;
      in.stale_seconds =
        input == Input::Upper ? config_.stale.upper_seconds : config_.stale.lower_seconds;
      mode_inputs_.push_back(input);
    };
  switch (config_.mode) {
    case Mode::FullBody:
      use(Input::Full, SlotRange{0, last_body_slot}, config_.topics.low_cmd_in, "full_body_mode");
      break;
    case Mode::Split:
      use(
        Input::Lower, profile_.lower_slots, config_.topics.low_cmd_lower_in, "split_mode_lower");
      use(
        Input::Upper, profile_.upper_slots, config_.topics.low_cmd_upper_in, "split_mode_upper");
      break;
  }
  for (int slot = 0; slot <= last_body_slot; ++slot) {
    for (const Input input : mode_inputs_) {
      if (input_state(input).slots.contains(slot)) {
        checked_slots_.push_back(slot);
        break;
      }
    }
  }
  kp_clip_reported_.assign(profile_.joints.size(), false);
  kd_clip_reported_.assign(profile_.joints.size(), false);
  bound_reports_.assign(profile_.joints.size(), BoundReport{});
}

const std::string & SafetyCore::estop_reason() const
{
  return reason_lost_ ? kReasonLost : estop_reason_;
}

SafetyCore::InputState & SafetyCore::input_state(Input input)
{
  return inputs_[index_of(input)];
}

std::string SafetyCore::joint(int slot) const
{
  return "motor " + std::to_string(slot) + " (" + profile_.joints[slot].name + ")";
}

void SafetyCore::on_state(const LowState & state, double now)
{
  check_state(state, now);
  if (!estopped()) {
    update_relay_ready();
  }
}

// The same conditions as refusal(), none of which depends on an input.
void SafetyCore::update_relay_ready()
{
  const bool ready = !fading() && state_ && state_->mode_machine == profile_.mode_machine &&
    state_->mode_pr == profile_.mode_pr && (!use_estop_ || estop_sample_time_.has_value());
  relay_ready_.store(ready, std::memory_order_release);
}

void SafetyCore::check_state(const LowState & state, double now)
{
  const std::optional<double> previous = state_time_;
  state_time_ = now;
  if (estopped()) {
    // SAFETY: an estop that latched before our robot's first /lowstate writes its estop
    // command from that /lowstate on; another robot's never stamps it.
    if (!header_mode_machine_ && state.mode_machine == profile_.mode_machine) {
      header_mode_machine_ = state.mode_machine;
    }
    return;
  }
  state_ = state;
  state_wall_time_ = wall_seconds();
  state_unlogged_ = config_.logging.enabled;

  // SAFETY: every command carries the mode_machine of the newest /lowstate that reported
  // the profile's, read from every sample; before any has, nothing is written (step()).
  // Before any input engages, another robot's /lowstate holds the output and blocks
  // engaging (refusal() reads it from state_); once an input has engaged it latches, and
  // the estop commands keep our robot's last value, never the other's.
  state_foreign_ = state.mode_machine != profile_.mode_machine;
  if (!state_foreign_) {
    header_mode_machine_ = state.mode_machine;
  }
  if (state_foreign_) {
    if (engaged_) {
      latch(
        now, std::nullopt, [&] {
          return config_.topics.low_state + " mode_machine " +
          std::to_string(state.mode_machine) + " is not the " + profile_.robot + "'s " +
          std::to_string(profile_.mode_machine) + ": another robot or sim is on this domain";
        });
    }
    return;
  }
  // SAFETY: a /lowstate in another ankle mode carries motor-pair values, not the joints
  // the limits and the controllers are written for: it blocks engaging, latches once
  // engaged, and is not limit-checked. The commands keep the profile's mode_pr.
  if (state.mode_pr != profile_.mode_pr) {
    if (engaged_) {
      latch(
        now, std::nullopt, [&] {
          return config_.topics.low_state + " mode_pr " + std::to_string(state.mode_pr) +
          " is not the " + profile_.robot + "'s " + std::to_string(profile_.mode_pr) +
          ": the robot is in another ankle mode";
        });
    }
    return;
  }
  if (state_quiet_ && previous) {
    state_quiet_ = false;
    raise(
      Event::Info, [&] {
        return "{\"event\": \"state_resumed\", \"gap\": " + json_number(now - *previous) +
        ", \"topic\": " + json_string(config_.topics.low_state) + "}";
      });
  }
  if (lag_checked_) {
    const double lag = state_lag_ms(state.tick, now);
    if (lag > config_.control.state_lag_ms) {
      latch(
        now, std::nullopt, [&] {
          return config_.topics.low_state + " arriving " + fixed(lag, 0) + " ms late (> " +
          fixed(config_.control.state_lag_ms, 0) + " ms) against the robot tick";
        });
      return;
    }
  }
  const auto violation = limit_violation(state);
  if (!violation) {
    // The total-torque bound predicts only from a sample of our robot, in its ankle mode,
    // that latched nothing.
    if (!config_.limits.tau_total.empty()) {
      BoundState bound;
      bound.time = now;
      for (size_t slot = 0; slot < profile_.joints.size(); ++slot) {
        bound.q.push_back(state.motor_state[slot].q);
        bound.dq.push_back(state.motor_state[slot].dq);
      }
      bound_state_ = std::move(bound);
    }
    return;
  }
  const Violation & v = *violation;
  latch(
    now, std::nullopt, [&] {
      if (!v.limit) {
        return joint(v.slot) + " " + v.field + " is " + number(v.value) + " in " +
        config_.topics.low_state;
      }
      return joint(v.slot) + " " + v.field + " out of estop range: " + number(v.value) +
      " (limit " + fixed(*v.limit, 3) + ", " + multiple(v.value, *v.limit) + ")";
    });
  raise(
    Event::Error, [&] {
      // The last command written beside the measured state that latched, for diagnosis.
      std::string diagnostic = "estop diagnostic, body slots in order:";
      auto add = [&](const char * name, auto value_of) {
          diagnostic += std::string("\n") + name + ": [";
          for (size_t slot = 0; slot < profile_.joints.size(); ++slot) {
            diagnostic += (slot ? ", " : "") + number(value_of(slot));
          }
          diagnostic += "]";
        };
      add("q_cmd", [&](size_t i) {return last_written_.motor_cmd[i].q;});
      add("dq_cmd", [&](size_t i) {return last_written_.motor_cmd[i].dq;});
      add("tau_cmd", [&](size_t i) {return last_written_.motor_cmd[i].tau;});
      add("q", [&](size_t i) {return state.motor_state[i].q;});
      add("dq", [&](size_t i) {return state.motor_state[i].dq;});
      add("ddq", [&](size_t i) {return state.motor_state[i].ddq;});
      return diagnostic;
    });
}

// Every non-finite value is looked for first, so that a NaN reports as one rather than
// as a limit; then the first q, then dq, then tau past its estop limit.
std::optional<SafetyCore::Violation> SafetyCore::limit_violation(const LowState & state) const
{
  const DerivedLimits & limits = config_.limits;
  for (const int slot : checked_slots_) {
    const auto & motor = state.motor_state[slot];
    const std::pair<const char *, float> fields[] = {
      {"q", motor.q}, {"dq", motor.dq}, {"tau", motor.tau_est}};
    for (const auto & [name, value] : fields) {
      if (!std::isfinite(value)) {
        return Violation{slot, name, value, std::nullopt};
      }
    }
  }
  for (const int slot : checked_slots_) {
    const double q = state.motor_state[slot].q;
    const double low = limits.q_estop_low[slot];
    const double high = limits.q_estop_high[slot];
    if (q < low || q > high) {
      return Violation{slot, "q", q, q < low ? low : high};
    }
  }
  for (const int slot : checked_slots_) {
    const double dq = state.motor_state[slot].dq;
    if (std::abs(dq) > limits.dq_estop[slot]) {
      return Violation{slot, "dq", dq, limits.dq_estop[slot]};
    }
  }
  for (const int slot : checked_slots_) {
    const double tau = state.motor_state[slot].tau_est;
    if (std::abs(tau) > limits.tau_estop[slot]) {
      return Violation{slot, "tau", tau, limits.tau_estop[slot]};
    }
  }
  return std::nullopt;
}

// The lag is the arrival's offset from the robot's ms clock, less the baseline: the smallest
// offset seen, which may rise by kStateLagDriftMsPerS to follow clock drift.
double SafetyCore::state_lag_ms(uint32_t tick, double now)
{
  const long long t = tick;
  if (lag_.last_tick && t < static_cast<long long>(*lag_.last_tick) - kTickWrap / 2) {
    ++lag_.wraps;
  }
  lag_.last_tick = tick;
  const double offset_ms = now * 1000.0 - static_cast<double>(t + lag_.wraps * kTickWrap);
  if (!lag_.base_ms) {
    lag_.base_ms = offset_ms;
  } else {
    const double drift_ms = kStateLagDriftMsPerS * (now - lag_.base_time);
    lag_.base_ms = std::min(offset_ms, *lag_.base_ms + drift_ms);
  }
  lag_.base_time = now;
  return offset_ms - *lag_.base_ms;
}

void SafetyCore::on_command(Input input, const LowCmd & cmd, const WriterId & writer, double now)
{
  // SAFETY: no command is taken once latched or once the exit has begun.
  if (estopped() || exiting_) {
    return;
  }
  InputState & in = input_state(input);
  if (!in.used) {
    if (!in.misuse_reported) {
      in.misuse_reported = true;
      raise(
        Event::Error, [&] {
          return std::string("ignoring commands on the ") + input_name(input) +
          " input, which " + mode_name(config_.mode) + " does not read";
        });
    }
    return;
  }

  if (!in.writer) {
    in.writer = writer;
  } else if (*in.writer != writer) {
    const double quiet = now - in.writer_last;
    const double handover = config_.single_writer.handover_seconds;
    if (!(quiet > handover)) {
      latch(
        now, std::nullopt, [&] {
          return "second writer on " + in.topic + ": a new writer sent a command " +
          fixed(quiet, 3) + " s after the current writer's last, and a handover needs a gap " +
          "over " + number(handover) + " s";
        });
      return;
    }
    in.writer = writer;
    raise(
      Event::Info, [&] {
        return "new writer on " + in.topic + " accepted: the previous writer's last command " +
        "was " + fixed(quiet, 3) + " s old (handover after " + number(handover) + " s)";
      });
  }
  in.writer_last = now;
  accept_command(in, cmd, now);
}

void SafetyCore::accept_command(InputState & in, const LowCmd & cmd, double now)
{
  if (const auto bad = non_finite_value(cmd)) {
    latch(
      now, std::nullopt, [&] {
        return "Command validation failed on " + in.topic + ": " + joint(bad->slot) + " " +
        bad->field + " is " + number(bad->value);
      });
    return;
  }

  in.newest = clipped(in, cmd);
  if (in.quiet) {
    in.quiet = false;
    const double gap = now - in.newest_time;
    raise(
      Event::Info, [&] {
        return "{\"event\": \"input_resumed\", \"gap\": " + json_number(gap) +
        ", \"source\": " + json_string(in.source) + ", \"topic\": " + json_string(in.topic) +
        "}";
      });
  }
  in.newest_time = now;
  if (!in.engaged) {
    try_engage(in, now);
  }
}

void SafetyCore::try_engage(InputState & in, double now)
{
  if (const auto refused = refusal()) {
    report_refusal(*refused, now);
    return;
  }
  in.engaged = true;
  raise(
    Event::Info, [&] {
      return "{\"event\": \"input_engaged\", \"source\": " + json_string(in.source) +
      ", \"topic\": " + json_string(in.topic) + "}";
    });
  engaged_ = true;
}

// The reasons are checked in this order: no /lowstate, a newest /lowstate from another
// robot, one in another ankle mode, and with use_estop no hardware estop sample.
std::optional<SafetyCore::Refusal> SafetyCore::refusal() const
{
  if (!state_ || !state_time_) {
    return Refusal{Refusal::NoState};
  }
  if (state_->mode_machine != profile_.mode_machine) {
    return Refusal{Refusal::ModeMachine, state_->mode_machine};
  }
  if (state_->mode_pr != profile_.mode_pr) {
    return Refusal{Refusal::ModePr, state_->mode_pr};
  }
  if (use_estop_ && !estop_sample_time_) {
    return Refusal{Refusal::NoEstopSample};
  }
  return std::nullopt;
}

std::string SafetyCore::refusal_text(const Refusal & r) const
{
  const std::string & state_topic = config_.topics.low_state;
  switch (r.kind) {
    case Refusal::NoState:
      return "no " + state_topic + " received yet";
    case Refusal::ModeMachine:
      return state_topic + " mode_machine is " + std::to_string(r.value) +
             ", expected " + std::to_string(profile_.mode_machine);
    case Refusal::ModePr:
      return state_topic + " mode_pr is " + std::to_string(r.value) +
             ", expected " + std::to_string(profile_.mode_pr);
    case Refusal::NoEstopSample:
      return "no hardware estop sample received yet on " + config_.estop.triggered_topic +
             " or " + config_.estop.plugged_in_topic;
  }
  return "unknown";
}

void SafetyCore::report_refusal(const Refusal & refused, double now)
{
  if (refusal_reported_ && now - *refusal_reported_ < kRefusalReportSeconds) {
    return;
  }
  refusal_reported_ = now;
  raise(
    Event::Warn, [&] {
      return "{\"event\": \"engage_refused\", \"mode\": " +
      json_string(mode_name(config_.mode)) + ", \"reason\": " +
      json_string(refusal_text(refused)) + "}";
    });
}

// Each is raised once per gap; the sample that ends the gap raises the resumed event.
void SafetyCore::report_quiet(double now)
{
  for (const Input input : mode_inputs_) {
    InputState & in = input_state(input);
    if (!in.engaged || in.quiet || in.stale_seconds <= 0.0) {
      continue;
    }
    const double age = now - in.newest_time;
    if (age > in.stale_seconds) {
      in.quiet = true;
      raise(
        Event::Warn, [&] {
          return "{\"age\": " + json_number(age) + ", \"event\": \"input_quiet\", " +
          "\"seconds\": " + python_float(in.stale_seconds) + ", \"source\": " +
          json_string(in.source) + ", \"topic\": " + json_string(in.topic) + "}";
        });
    }
  }
  const double state_seconds = config_.stale.state_seconds;
  if (!engaged_ || state_quiet_ || state_seconds <= 0.0 || !state_time_) {
    return;
  }
  const double age = now - *state_time_;
  if (age > state_seconds) {
    state_quiet_ = true;
    raise(
      Event::Warn, [&] {
        return "{\"age\": " + json_number(age) + ", \"event\": \"state_quiet\", " +
        "\"seconds\": " + python_float(state_seconds) + ", \"topic\": " +
        json_string(config_.topics.low_state) + "}";
      });
  }
}

// Fields are checked in the order q, dq, tau, kp, kd, each over every body slot.
std::optional<SafetyCore::BadValue> SafetyCore::non_finite_value(const LowCmd & cmd) const
{
  const std::pair<const char *, float MotorCmd::*> fields[] = {
    {"q", &MotorCmd::q}, {"dq", &MotorCmd::dq}, {"tau", &MotorCmd::tau}, {"kp", &MotorCmd::kp},
    {"kd", &MotorCmd::kd}};
  for (const auto & [name, member] : fields) {
    for (size_t slot = 0; slot < profile_.joints.size(); ++slot) {
      const float value = cmd.motor_cmd[slot].*member;
      if (!std::isfinite(value)) {
        return BadValue{static_cast<int>(slot), name, value};
      }
    }
  }
  return std::nullopt;
}

LowCmd SafetyCore::clipped(InputState & in, const LowCmd & cmd)
{
  const DerivedLimits & limits = config_.limits;
  LowCmd out = cmd;
  for (int slot = in.slots.first; slot <= in.slots.last; ++slot) {
    auto & motor = out.motor_cmd[slot];
    auto report_gain = [&](std::vector<bool> & reported, const char * gain, float value,
      double max) {
        if (!(value > max) || reported[slot]) {
          return;
        }
        reported[slot] = true;
        raise(
          Event::Warn, [&] {
            return "{\"commanded\": " + python_float(value) +
            ", \"event\": \"gain_clipped\", \"gain\": " + json_string(gain) +
            ", \"joint\": " + json_string(profile_.joints[slot].name) + ", \"max\": " +
            python_float(max) + ", \"source\": " + json_string(in.source) + "}";
          });
      };
    report_gain(kp_clip_reported_, "kp", motor.kp, limits.kp_max);
    report_gain(kd_clip_reported_, "kd", motor.kd, limits.kd_max);
    motor.q = clip(motor.q, limits.q_clip_low[slot], limits.q_clip_high[slot]);
    motor.dq = clip(motor.dq, -limits.dq_clip[slot], limits.dq_clip[slot]);
    motor.tau = clip(motor.tau, -limits.tau_clip[slot], limits.tau_clip[slot]);
    motor.kp = clip(motor.kp, 0.0, limits.kp_max);
    motor.kd = clip(motor.kd, 0.0, limits.kd_max);
  }
  return out;
}

void SafetyCore::on_estop(bool triggered, bool plugged_in, double now)
{
  if (!use_estop_ || estopped()) {
    return;
  }
  estop_sample_time_ = now;
  if (triggered) {
    latch(now, now, [] {return std::string("External estop triggered");});
  } else if (!plugged_in) {
    latch(now, now, [] {return std::string("External estop unplugged");});
  } else {
    update_relay_ready();
  }
}

// SAFETY: from the first hardware estop sample on, latch when the newest is older than
// estop.timeout_seconds, so that a dead estop node cannot leave its last sample in force.
void SafetyCore::check_estop_input(double now)
{
  if (!use_estop_ || !estop_sample_time_ || estopped()) {
    return;
  }
  const double age = now - *estop_sample_time_;
  const double timeout = config_.estop.timeout_seconds;
  if (age > timeout) {
    latch(
      now, std::nullopt, [&] {
        return "External estop silent: no sample on " + config_.estop.triggered_topic +
        " or " + config_.estop.plugged_in_topic + " for " + fixed(age, 3) + " s (timeout " +
        number(timeout) + " s)";
      });
  }
}

bool SafetyCore::set_latched(double now, std::optional<double> trigger) noexcept
{
  if (estopped()) {
    return false;
  }
  estopped_.store(true, std::memory_order_release);
  PendingReport report;
  report.decision = now;
  report.trigger = trigger;
  pending_report_ = report;
  return true;
}

// Keys are written sorted, as the other JSON events are.
std::string SafetyCore::estop_report(const PendingReport & report) const
{
  const long long decision_ms = ms(report.decision);
  const std::string trigger_ms =
    report.trigger ? std::to_string(ms(*report.trigger)) : std::string("null");
  const std::string reason = json_string(estop_reason());
  const long long action_ms = ms(report.action);
  std::string text = "{\"action_ms\": " + std::to_string(action_ms) + ", \"decision_ms\": " +
    std::to_string(decision_ms) + ", \"decision_to_action_ms\": " +
    std::to_string(action_ms - decision_ms) + ", \"event\": \"estop_command_written\", " +
    "\"reason\": " + reason + ", \"trigger_stamp_ms\": " + trigger_ms;
  if (report.trigger) {
    text += ", \"trigger_to_action_ms\": " + std::to_string(action_ms - ms(*report.trigger));
  }
  return text + "}";
}

std::string SafetyCore::source_of(int slot) const
{
  for (const Input input : mode_inputs_) {
    const InputState & in = inputs_[index_of(input)];
    if (in.slots.contains(slot)) {
      return in.source;
    }
  }
  return "none";
}

void SafetyCore::report_bound(
  int slot, double total, double damping, double q_shift, double now)
{
  BoundReport & report = bound_reports_[slot];
  ++report.cycles;
  ++report.total;
  if (report.last && now - *report.last < kBoundReportSeconds) {
    return;
  }
  report.last = now;
  raise(
    Event::Warn, [&] {
      return "{\"cycles\": " + std::to_string(report.cycles) + ", \"cycles_total\": " +
      std::to_string(report.total) + ", \"damping\": " + json_number(damping) +
      ", \"event\": \"torque_bounded\", \"joint\": " +
      json_string(profile_.joints[slot].name) + ", \"limit\": " +
      json_number(config_.limits.tau_total[slot]) + ", \"q_shift\": " +
      json_position(q_shift) + ", \"source\": " + json_string(source_of(slot)) +
      ", \"total\": " + json_number(total) + "}";
    });
  report.cycles = 0;
}

LowCmd SafetyCore::bounded(LowCmd cmd, double now)
{
  const DerivedLimits & limits = config_.limits;
  if (limits.tau_total.empty()) {
    return cmd;
  }
  // SAFETY: a stale state would move q_cmd toward where the robot was, so the bound pauses
  // and the command is relayed as it came.
  const bool fresh = bound_state_ && now - bound_state_->time <= limits.total_state_seconds;
  if (!fresh) {
    if (engaged_ && !bound_paused_) {
      bound_paused_ = true;
      bound_paused_time_ = now;
      raise(
        Event::Warn, [&] {
          const std::string age =
          bound_state_ ? json_number(now - bound_state_->time) : std::string("null");
          return "{\"age\": " + age + ", \"event\": \"torque_bound_paused\", \"seconds\": " +
          python_float(limits.total_state_seconds) + "}";
        });
    }
    // SAFETY: never replace a previously bounded target with the raw command in a gap.
    // During a fade the command is already derived from that last output.
    return config_.stale.fade_seconds > 0.0 && !fading() ? last_written_ : cmd;
  }
  if (bound_paused_) {
    bound_paused_ = false;
    raise(
      Event::Info, [&] {
        return "{\"event\": \"torque_bound_resumed\", \"paused\": " +
        json_number(now - bound_paused_time_) + "}";
      });
  }
  for (size_t i = 0; i < profile_.joints.size(); ++i) {
    const double q = bound_state_->q[i];
    const double dq = bound_state_->dq[i];
    if (!std::isfinite(q) || !std::isfinite(dq)) {
      continue;
    }
    auto & motor = cmd.motor_cmd[i];
    const double kp = motor.kp;
    const double kd = motor.kd;
    double position = kp * (static_cast<double>(motor.q) - q);
    double velocity = kd * static_cast<double>(motor.dq);
    double feed_forward = motor.tau;
    const double damping = -kd * dq;
    const double drive = position + velocity + feed_forward;
    const double limit = limits.tau_total[i];
    // [low, high] always holds 0, so the bound never turns the drive around.
    const double low = std::min(-limit - damping, 0.0);
    const double high = std::max(limit - damping, 0.0);
    double cut = drive - std::min(std::max(drive, low), high);
    if (cut == 0.0) {
      continue;
    }
    // The cut has the drive's sign, and the drive's parts of that sign sum to at least it.
    auto take = [&cut](double & part) {
        if (part * cut <= 0.0) {
          return;
        }
        const double taken = cut > 0.0 ? std::min(part, cut) : std::max(part, cut);
        part -= taken;
        cut -= taken;
      };
    const double position_before = position;
    const double velocity_before = velocity;
    const double feed_forward_before = feed_forward;
    take(position);
    take(velocity);
    take(feed_forward);
    const float q_before = motor.q;
    if (position != position_before) {
      motor.q = static_cast<float>(q + position / kp);
    }
    if (velocity != velocity_before) {
      motor.dq = static_cast<float>(velocity / kd);
    }
    if (feed_forward != feed_forward_before) {
      motor.tau = static_cast<float>(feed_forward);
    }
    report_bound(
      static_cast<int>(i), drive + damping, damping,
      static_cast<double>(motor.q) - static_cast<double>(q_before), now);
  }
  return cmd;
}

LowCmd SafetyCore::merged() const
{
  LowCmd out = zero_cmd_;
  for (const Input input : mode_inputs_) {
    const InputState & in = inputs_[index_of(input)];
    if (!in.engaged) {
      continue;
    }
    for (int slot = in.slots.first; slot <= in.slots.last; ++slot) {
      out.motor_cmd[slot] = in.newest->motor_cmd[slot];
    }
  }
  return out;
}

std::optional<LowCmd> SafetyCore::estop_output(double now)
{
  const size_t first_event = events_.size();
  std::optional<LowCmd> out;
  if (config_.estop_response.after == EstopAfter::BurstThenSilence) {
    if (burst_written_ < config_.estop_response.burst_count) {
      out = estop_cmd_;
      ++burst_written_;
    }
  } else {
    out = estop_cmd_;
  }
  if (out) {
    estop_written_ = true;
  }
  // The report is built by drain_events(), after this step's command is out.
  if (pending_report_ && !pending_report_->acted) {
    pending_report_->acted = true;
    pending_report_->action = now;
    pending_report_->event_index = first_event;
  }
  return out;
}

std::optional<LowCmd> SafetyCore::finish(std::optional<LowCmd> out)
{
  if (!out || !header_mode_machine_) {
    return std::nullopt;
  }
  stamp_header_and_crc(*out, profile_.mode_pr, *header_mode_machine_);
  last_written_ = *out;
  return out;
}

std::optional<LowCmd> SafetyCore::unwritten_estop()
{
  if (!estop_wait_reported_) {
    estop_wait_reported_ = true;
    raise(
      Event::Error, [&] {
        return "{\"event\": \"estop_waiting\", \"reason\": " + json_string(estop_reason()) +
        ", \"why\": " + json_string(
          "no " + config_.topics.low_state + " with the " + profile_.robot +
          "'s mode_machine yet: the estop command is written from the first one") + "}";
      });
  }
  return std::nullopt;
}

void SafetyCore::report_held(double now)
{
  if (held_reported_ && now - *held_reported_ < kHeldReportSeconds) {
    return;
  }
  held_reported_ = now;
  raise(
    Event::Warn, [&] {
      const std::string why = !state_ ?
      "no " + config_.topics.low_state + " received yet" :
      config_.topics.low_state + " mode_machine is " + std::to_string(state_->mode_machine) +
      ", expected " + std::to_string(profile_.mode_machine);
      return "{\"event\": \"relay_held\", \"reason\": " + json_string(why) + "}";
    });
}

LowCmd SafetyCore::fade_drive(double now)
{
  if (!fading()) {
    fade_started_ = now;
    fading_.store(true, std::memory_order_release);
    relay_ready_.store(false, std::memory_order_release);
    raise(
      Event::Error, [&] {
        return "{\"event\": \"stale_drive_fade\", \"seconds\": " +
        json_number(config_.stale.fade_seconds) + "}";
      });
  }
  // A clock rewind or recovered publisher must never restore drive.
  const double previous = drive_scale_;
  drive_scale_ = std::min(
    drive_scale_, std::max(0.0, 1.0 - (now - fade_started_) / config_.stale.fade_seconds));
  // Scale the last *sent* command so a second state gap cannot undo a torque cut.
  const double ratio = previous > 0.0 ? drive_scale_ / previous : 0.0;
  LowCmd out = last_written_;
  for (auto & motor : out.motor_cmd) {
    motor.kp *= ratio;
    motor.dq *= ratio;
    motor.tau *= ratio;
    // SAFETY: unchanged kd preserves -kd * measured velocity even at zero drive.
  }
  return out;
}

std::optional<LowCmd> SafetyCore::step(double now)
{
  if (exiting_) {
    return exit_step(now);
  }
  // First, so that a silent hardware estop latches in the step that notices it.
  check_estop_input(now);
  if (estopped()) {
    // SAFETY: an estop before any /lowstate with our mode_machine writes nothing until one
    // arrives, as nothing was written before it; its burst then starts.
    return header_mode_machine_ ? finish(estop_output(now)) : unwritten_estop();
  }
  report_quiet(now);
  // SAFETY: nothing is written before a /lowstate with the profile's mode_machine, nor, before
  // an input has engaged, while the newest /lowstate is another robot's.
  if (!header_mode_machine_ || (state_foreign_ && !engaged_)) {
    report_held(now);
    return std::nullopt;
  }
  held_reported_.reset();
  if (config_.stale.fade_seconds > 0.0 &&
    (fading() || state_quiet_ || std::any_of(
      mode_inputs_.begin(), mode_inputs_.end(),
      [this](Input input) {return input_state(input).quiet;})))
  {
    return finish(bounded(fade_drive(now), now));
  }
  return finish(bounded(merged(), now));
}

std::optional<LowCmd> SafetyCore::exit_step(double now)
{
  if (!exiting_ && std::any_of(
      bound_reports_.begin(), bound_reports_.end(),
      [](const BoundReport & report) {return report.total > 0;}))
  {
    raise(
      Event::Info, [&] {
        std::string joints;
        for (size_t slot = 0; slot < bound_reports_.size(); ++slot) {
          if (bound_reports_[slot].total > 0) {
            joints += std::string(joints.empty() ? "" : ", ") + "{\"cycles\": " +
            std::to_string(bound_reports_[slot].total) + ", \"joint\": " +
            json_string(profile_.joints[slot].name) + "}";
          }
        }
        return "{\"event\": \"torque_bound_summary\", \"joints\": [" + joints + "]}";
      });
  }
  exiting_ = true;
  if (exit_done_) {
    return std::nullopt;
  }
  std::optional<LowCmd> out;
  if (estopped() && !header_mode_machine_) {
    unwritten_estop();
  } else if (estopped()) {
    const bool burst = config_.estop_response.after == EstopAfter::BurstThenSilence;
    if (burst || !estop_written_) {
      out = estop_output(now);
    }
    exit_done_ = !burst;
  }
  if (!out) {
    exit_done_ = true;
  }
  return finish(out);
}

std::vector<Event> SafetyCore::drain_events()
{
  std::vector<Event> out;
  out.swap(events_);
  if (pending_report_ && pending_report_->acted) {
    const PendingReport report = *pending_report_;
    pending_report_.reset();
    try {
      const size_t index = std::min(report.event_index, out.size());
      out.insert(
        out.begin() + static_cast<std::ptrdiff_t>(index),
        Event{Event::Error, estop_report(report)});
    } catch (...) {
    }
  }
  return out;
}

std::optional<LogSample> SafetyCore::take_log_sample()
{
  if (!state_unlogged_ || !state_) {
    return std::nullopt;
  }
  state_unlogged_ = false;
  const LowState & state = *state_;
  const size_t joints = profile_.joints.size();
  LogSample sample(joints);
  sample.time_stamp = state_wall_time_;
  for (size_t slot = 0; slot < joints; ++slot) {
    const auto & motor = state.motor_state[slot];
    sample.mode[slot] = motor.mode;
    sample.q[slot] = motor.q;
    sample.dq[slot] = motor.dq;
    sample.ddq[slot] = motor.ddq;
    sample.tau_est[slot] = motor.tau_est;
    sample.temperature[slot] = {motor.temperature[0], motor.temperature[1]};
    sample.vol[slot] = motor.vol;
    sample.sensor[slot] = {motor.sensor[0], motor.sensor[1]};
    sample.motorstate[slot] = motor.motorstate;
    sample.reserve[slot] = {motor.reserve[0], motor.reserve[1], motor.reserve[2],
      motor.reserve[3]};
    const auto & cmd = last_written_.motor_cmd[slot];
    sample.q_cmd[slot] = cmd.q;
    sample.dq_cmd[slot] = cmd.dq;
    sample.tau_cmd[slot] = cmd.tau;
    sample.kp_cmd[slot] = cmd.kp;
    sample.kd_cmd[slot] = cmd.kd;
  }
  const auto & imu = state.imu_state;
  std::copy(imu.quaternion.begin(), imu.quaternion.end(), sample.imu_quaternion.begin());
  std::copy(imu.gyroscope.begin(), imu.gyroscope.end(), sample.imu_gyroscope.begin());
  std::copy(imu.accelerometer.begin(), imu.accelerometer.end(), sample.imu_accelerometer.begin());
  std::copy(imu.rpy.begin(), imu.rpy.end(), sample.imu_rpy.begin());
  sample.imu_temperature = imu.temperature;
  return sample;
}

}  // namespace golem_safety

#pragma once

#include <string>

#include "golem_safety/config.hpp"
#include "golem_safety/lowcmd.hpp"
#include "golem_safety/robot_profile.hpp"
#include "unitree_hg/msg/low_cmd.hpp"
#include "unitree_hg/msg/low_state.hpp"

namespace safety_test
{

using golem_safety::RobotProfile;
using golem_safety::SafetyConfig;
using unitree_hg::msg::LowCmd;
using unitree_hg::msg::LowState;

// Return the installed H1-2 profile.
inline const RobotProfile & h12()
{
  static const RobotProfile profile = golem_safety::load_robot_profile("h12");
  return profile;
}

// Return the installed G1 profile.
inline const RobotProfile & g1()
{
  static const RobotProfile profile = golem_safety::load_robot_profile("g1");
  return profile;
}

// Load the installed config `name` for `profile`.
inline SafetyConfig config(const RobotProfile & profile, const std::string & name)
{
  return golem_safety::load_safety_config(name, profile);
}

// Load the installed config `name` with the total-torque bound off, for a test whose commands
// press past it on purpose and that checks something else (test_safety_core_torque tests the
// bound).
inline SafetyConfig unbounded_config(const RobotProfile & profile, const std::string & name)
{
  SafetyConfig cfg = config(profile, name);
  cfg.limits.tau_total.clear();
  return cfg;
}

// Return a /lowstate of `profile`'s robot with every joint at rest at q.
inline LowState state_of(const RobotProfile & profile, float q = 0.0F)
{
  LowState state;
  state.mode_pr = profile.mode_pr;
  state.mode_machine = profile.mode_machine;
  for (auto & motor : state.motor_state) {
    motor.mode = 1;
    motor.q = q;
    motor.dq = 0.0F;
    motor.tau_est = 0.0F;
  }
  return state;
}

// Return a controller's command: every body slot enabled at q with kp and kd, the rest as
// zero_command has them.
inline LowCmd command(const RobotProfile & profile, float q = 0.0F, float kp = 60.0F, float kd = 2.0F)
{
  LowCmd cmd = golem_safety::zero_command(profile);
  for (size_t slot = 0; slot < profile.joints.size(); ++slot) {
    cmd.motor_cmd[slot].mode = 1;
    cmd.motor_cmd[slot].q = q;
    cmd.motor_cmd[slot].kp = kp;
    cmd.motor_cmd[slot].kd = kd;
  }
  return cmd;
}

}  // namespace safety_test

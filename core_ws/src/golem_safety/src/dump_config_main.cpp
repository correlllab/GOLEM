// Print what a safety config derives, as JSON: the derived limits and every parsed value
// under the schema's keys, loaded with safety_node's own loader. Used to check a config's
// estop limits against the robot's pose before a real-robot session.
//
// Usage: ros2 run golem_safety golem_safety_dump_config <robot> <config name or path>
// Exit codes: 0 printed, 1 the profile or config does not load, 2 wrong arguments.
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "golem_safety/config.hpp"
#include "golem_safety/json.hpp"
#include "golem_safety/robot_profile.hpp"

namespace
{

using golem_safety::EstopAfter;
using golem_safety::EstopMode;
using golem_safety::json_string;

// Format a double so that it reads back as the same double.
std::string number(double value)
{
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

// Return `values` as a JSON array.
std::string array(const std::vector<double> & values)
{
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    out += (i ? ", " : "") + number(values[i]);
  }
  return out + "]";
}

// Return `value` as a JSON boolean.
std::string boolean(bool value) {return value ? "true" : "false";}

// Print `c` and the profile's mode_machine to stdout as one JSON object.
void print(const golem_safety::SafetyConfig & c, const golem_safety::RobotProfile & profile)
{
  const auto & l = c.limits;
  std::cout << "{\n"
            << " \"robot\": " << json_string(c.robot) << ",\n"
            << " \"source\": " << json_string(c.source) << ",\n"
            << " \"mode_machine\": " << static_cast<int>(profile.mode_machine) << ",\n"
            << " \"mode\": " << json_string(golem_safety::mode_name(c.mode)) << ",\n"
            << " \"topics\": {\"low_cmd_in\": " << json_string(c.topics.low_cmd_in)
            << ", \"low_cmd_lower_in\": " << json_string(c.topics.low_cmd_lower_in)
            << ", \"low_cmd_upper_in\": " << json_string(c.topics.low_cmd_upper_in)
            << ", \"low_cmd_out\": " << json_string(c.topics.low_cmd_out)
            << ", \"low_state\": " << json_string(c.topics.low_state) << "},\n"
            << " \"control\": {\"publish_hz\": " << number(c.control.publish_hz)
            << ", \"state_lag_ms\": " << number(c.control.state_lag_ms) << "},\n"
            << " \"stale\": {\"upper_seconds\": " << number(c.stale.upper_seconds)
            << ", \"lower_seconds\": " << number(c.stale.lower_seconds)
            << ", \"state_seconds\": " << number(c.stale.state_seconds)
            << ", \"fade_seconds\": " << number(c.stale.fade_seconds) << "},\n"
            << " \"single_writer\": {\"handover_seconds\": "
            << number(c.single_writer.handover_seconds) << "},\n"
            << " \"estop\": {\"triggered_topic\": " << json_string(c.estop.triggered_topic)
            << ", \"plugged_in_topic\": " << json_string(c.estop.plugged_in_topic)
            << ", \"timeout_seconds\": " << number(c.estop.timeout_seconds) << "},\n"
            << " \"estop_response\": {\"mode\": "
            << json_string(c.estop_response.mode == EstopMode::Zero ? "zero" : "damp")
            << ", \"kd\": " << array(c.estop_response.kd) << ", \"after\": "
            << json_string(c.estop_response.after == EstopAfter::BurstThenSilence ?
      "burst_then_silence" : "keep_writing")
            << ", \"burst_count\": " << c.estop_response.burst_count << "},\n"
            << " \"limits\": {\n"
            << "  \"q_clip_low\": " << array(l.q_clip_low) << ",\n"
            << "  \"q_clip_high\": " << array(l.q_clip_high) << ",\n"
            << "  \"dq_clip\": " << array(l.dq_clip) << ",\n"
            << "  \"tau_clip\": " << array(l.tau_clip) << ",\n"
            << "  \"q_estop_low\": " << array(l.q_estop_low) << ",\n"
            << "  \"q_estop_high\": " << array(l.q_estop_high) << ",\n"
            << "  \"dq_estop\": " << array(l.dq_estop) << ",\n"
            << "  \"tau_estop\": " << array(l.tau_estop) << ",\n"
            << "  \"kp_max\": " << number(l.kp_max) << ",\n"
            << "  \"kd_max\": " << number(l.kd_max) << ",\n"
            << "  \"tau_total\": " << (l.tau_total.empty() ? "null" : array(l.tau_total)) << ",\n"
            << "  \"total_state_seconds\": " << number(l.total_state_seconds) << "\n"
            << " },\n"
            << " \"logging\": {\"enabled\": " << boolean(c.logging.enabled)
            << ", \"base_dir\": " << json_string(c.logging.base_dir)
            << ", \"chunk_prefix\": " << json_string(c.logging.chunk_prefix) << "}\n"
            << "}\n";
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <robot> <config name or path>\n", argv[0]);
    return 2;
  }
  try {
    const golem_safety::RobotProfile profile = golem_safety::load_robot_profile(argv[1]);
    print(golem_safety::load_safety_config(argv[2], profile), profile);
  } catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}

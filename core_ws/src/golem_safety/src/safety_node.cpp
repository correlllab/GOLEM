// Run safety_node, the only writer of the robots' body command topic (/lowcmd). SafetyCore
// makes every decision; this node takes the samples from ROS, keeps robot time
// (robot_clock.hpp: the boot clock, or a simulator's /clock under use_sim_time), publishes
// what the core returns, and logs the core's events.
//
// Parameters: robot (a profile under share/golem_safety/robots/), config (a name under
// share/golem_safety/config/<robot>/, or a path), sim (refused on ROS domain 0), use_estop
// (read the hardware estop topics) and use_sim_time (refused without sim). Exits 0 after a
// clean exit on SIGINT, SIGTERM or SIGHUP, and 1 otherwise: a refusal to start, a failed
// thread, or an exit that overran its budget.
//
// Threads:
//   - the relay thread polls /lowstate, the hardware estop and the mode's inputs with
//     take() and calls step() at control.publish_hz of robot time, sleeping to absolute
//     deadlines of it (under use_sim_time, from the first /clock on); on exit it calls
//     exit_step() at the same rate on the boot clock until the core is done.
//     It is the only thread that touches SafetyCore, except for estopped() and
//     relay_ready();
//   - an executor thread (a Spinner) runs the 10 Hz /safety/heartbeat wall timer, which
//     reads only estopped() and relay_ready(); the polled subscriptions are in a callback
//     group no executor spins;
//   - an EventLog thread writes every log line, so that stderr can never block the relay;
//   - main() waits for SIGINT, SIGTERM or SIGHUP, which every thread blocks, or for the
//     executor thread to fail, then has the relay run the exit sequence before rclcpp shuts
//     down.

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "golem_safety/boot_clock.hpp"
#include "golem_safety/chunk_logger.hpp"
#include "golem_safety/config.hpp"
#include "golem_safety/json.hpp"
#include "golem_safety/robot_clock.hpp"
#include "golem_safety/robot_profile.hpp"
#include "golem_safety/safety_core.hpp"
#include "golem_safety/spinner.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "unitree_hg/msg/low_cmd.hpp"
#include "unitree_hg/msg/low_state.hpp"

namespace golem_safety
{
namespace
{

using std_msgs::msg::Bool;
using unitree_hg::msg::LowCmd;
using unitree_hg::msg::LowState;

const char * const kHeartbeatTopic = "/safety/heartbeat";
// 10 Hz; every reader's heartbeat timeout must stay longer than this period.
constexpr std::chrono::milliseconds kHeartbeatPeriod{100};
// Log lines waiting for stderr; beyond this, new lines are dropped and counted.
constexpr size_t kMaxQueuedLines = 10000;
// s the exit waits for stderr to take the last lines.
constexpr double kLogDrainSeconds = 1.0;
// s an exit sequence may overrun the rest of its estop burst before it counts as failed.
constexpr double kExitMarginSeconds = 1.0;
// s of steady time between the lines saying the relay still waits for its first /clock.
constexpr double kClockWaitLogSeconds = 5.0;

// Return the name of an exit signal.
const char * signal_name(int signum)
{
  switch (signum) {
    case SIGINT:
      return "SIGINT";
    case SIGTERM:
      return "SIGTERM";
    case SIGHUP:
      return "SIGHUP";
  }
  return "an exit signal";
}

// Write log lines from a thread of their own.
// SAFETY: post() never blocks on stderr or throws, so a closed, hung-up or stalled stderr (a
// dead ros2 launch, a closed terminal, a reader that stopped reading) cannot stop the relay
// or the exit. rclcpp writes console output under a global mutex, so once the relay runs
// nothing else in the node logs through rclcpp.
class EventLog
{
public:
  // Start the writer thread, which logs through `logger`.
  explicit EventLog(rclcpp::Logger logger)
  : logger_(std::move(logger)), thread_([this] {run();}) {}

  // Stop, on a path that skipped stop(); waits for stderr to take the queued lines.
  ~EventLog()
  {
    if (thread_.joinable()) {
      stop();
    }
  }

  EventLog(const EventLog &) = delete;
  EventLog & operator=(const EventLog &) = delete;

  // Queue one line, or count it as dropped when the queue is full.
  void post(Event::Kind kind, std::string text) noexcept
  {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      if (pending_ >= kMaxQueuedLines) {
        ++dropped_;
        return;
      }
      lines_.push_back(Event{kind, std::move(text)});
      ++pending_;
    } catch (...) {
      return;
    }
    wake_.notify_all();
  }

  // Wait up to `seconds` for every posted line to be written; false if stderr is stalled.
  bool drain(double seconds)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    return written_.wait_for(
      lock, std::chrono::duration<double>(seconds), [this] {return pending_ == 0;});
  }

  // Join the writer thread; only after drain() returned true, or it may wait for ever.
  void stop()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    thread_.join();
  }

private:
  // Write queued lines, reporting dropped ones first, until stop() and the queue is empty.
  void run()
  {
    for (;;) {
      Event line{Event::Info, ""};
      size_t dropped = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [this] {return !lines_.empty() || stopping_;});
        if (lines_.empty()) {
          return;
        }
        line = std::move(lines_.front());
        lines_.pop_front();
        dropped = dropped_;
        dropped_ = 0;
      }
      if (dropped > 0) {
        write(
          Event{Event::Warn, "{\"count\": " + std::to_string(dropped) +
            ", \"event\": \"log_lines_dropped\"}"});
      }
      write(line);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --pending_;
      }
      written_.notify_all();
    }
  }

  // Log `line` through rclcpp at its level.
  void write(const Event & line) const
  {
    switch (line.kind) {
      case Event::Info:
        RCLCPP_INFO(logger_, "%s", line.text.c_str());
        break;
      case Event::Warn:
        RCLCPP_WARN(logger_, "%s", line.text.c_str());
        break;
      case Event::Error:
        RCLCPP_ERROR(logger_, "%s", line.text.c_str());
        break;
    }
  }

  const rclcpp::Logger logger_;
  std::mutex mutex_;
  std::condition_variable wake_, written_;
  std::deque<Event> lines_;  // mutex_
  size_t pending_ = 0;  // mutex_: posted and not yet written, the one being written included
  size_t dropped_ = 0;  // mutex_
  bool stopping_ = false;  // mutex_
  std::thread thread_;
};

// Return the longest the exit sequence takes, s: a whole estop burst.
double exit_seconds(const SafetyConfig & config)
{
  return config.estop_response.burst_count / config.control.publish_hz;
}

// Return how long the exit sequence may take before it counts as failed, s.
double exit_budget_seconds(const SafetyConfig & config)
{
  return exit_seconds(config) + kExitMarginSeconds;
}

// Run the relay loop and the exit sequence on one thread of its own.
class Relay
{
public:
  // Pair an input of the core with its polled subscription.
  struct CommandInput
  {
    Input input;
    rclcpp::Subscription<LowCmd>::SharedPtr subscription;
  };

  // Hold everything the loop uses; the thread starts with start(). `chunks` may be null.
  // `clock` is robot time, which the relay's rate and the core's `now` count.
  Relay(
    SafetyCore & core, const SafetyConfig & config, RobotClock & clock, EventLog & log,
    ChunkLogger * chunks, rclcpp::Publisher<LowCmd>::SharedPtr out,
    rclcpp::Subscription<LowState>::SharedPtr state, std::vector<CommandInput> inputs,
    rclcpp::Subscription<Bool>::SharedPtr estop_triggered,
    rclcpp::Subscription<Bool>::SharedPtr estop_plugged_in)
  : core_(core), clock_(clock), period_(1.0 / config.control.publish_hz),
    exit_budget_(exit_budget_seconds(config)), log_(log), chunks_(chunks),
    out_(std::move(out)), state_(std::move(state)), inputs_(std::move(inputs)),
    estop_triggered_(std::move(estop_triggered)), estop_plugged_in_(std::move(estop_plugged_in))
  {}

  // Run the exit sequence, on a path that skipped join(), within the budget main() gives it.
  // A thread still running after that uses the core, which is destroyed next, so the
  // process leaves at once, as main() does.
  ~Relay()
  {
    if (thread_.joinable()) {
      request_exit();
      if (!join(exit_budget_)) {
        try {
          log_.post(
            Event::Error, "{\"event\": \"exit_hand_back_timeout\", \"seconds\": " +
            std::to_string(exit_budget_) + "}");
          log_.drain(kLogDrainSeconds);
        } catch (...) {
        }
        _exit(1);
      }
    }
  }

  Relay(const Relay &) = delete;
  Relay & operator=(const Relay &) = delete;

  // Start the relay thread.
  void start() {thread_ = std::thread([this] {run();});}

  // Ask the loop to switch to the exit sequence.
  void request_exit() {exit_requested_.store(true, std::memory_order_release);}

  // Return whether the thread has returned: after the exit sequence, or on a failure.
  bool finished() const {return finished_.load(std::memory_order_acquire);}
  // Return whether the loop ended with an exception.
  bool failed() const {return failed_.load(std::memory_order_acquire);}

  // Wait up to `seconds` for the thread to return, then join it; false if it has not.
  bool join(double seconds)
  {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!done_.wait_for(
          lock, std::chrono::duration<double>(seconds), [this] {return finished();}))
      {
        return false;
      }
    }
    thread_.join();
    return true;
  }

private:
  // Run loop(), logging an escaping exception, then mark the thread finished.
  void run() noexcept
  {
    try {
      loop();
    } catch (const std::exception & e) {
      failed_.store(true, std::memory_order_release);
      log_.post(Event::Error, std::string("the relay loop failed: ") + e.what());
    } catch (...) {
      failed_.store(true, std::memory_order_release);
      log_.post(Event::Error, "the relay loop failed");
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_.store(true, std::memory_order_release);
    }
    done_.notify_all();
  }

  // Take the samples and publish the core's command once per period of robot time, until the
  // exit sequence is done.
  void loop()
  {
    wait_for_clock();
    double next = clock_.now();
    bool exiting = false;
    for (;;) {
      exiting = exiting || exit_requested_.load(std::memory_order_acquire);
      const double now = clock_.now();
      take_state(now);
      take_estop(now);
      if (!exiting) {
        take_commands(now);
      }
      const std::optional<LowCmd> out = exiting ? core_.exit_step(now) : core_.step(now);
      if (out) {
        out_->publish(*out);
      }
      // After the command is out: the estop report is built here.
      for (Event & event : core_.drain_events()) {
        log_.post(event.kind, std::move(event.text));
      }
      report_dropped_samples();
      if (exiting && !out) {
        return;
      }
      if (exiting && clock_.sim_time()) {
        // SAFETY: the exit sequence keeps the boot clock: a /clock that has stopped must
        // not hold up the rest of an estop burst, or the exit.
        sleep_until_boot_time(boot_time() + period_);
        continue;
      }
      next += period_;
      // A cycle that ran more than a period late restarts the schedule, so a slow cycle
      // lowers the rate instead of bursting to catch up.
      const double after = clock_.now();
      if (next < after - period_) {
        next = after;
      }
      clock_.sleep_until(next, [this] {return exit_requested_.load(std::memory_order_acquire);});
    }
  }

  // Under use_sim_time, wait for the first /clock, which robot time starts with, logging that
  // the relay waits; an exit request ends the wait. At once on the boot clock.
  void wait_for_clock()
  {
    bool first = true;
    double next_log = boot_time();
    while (!clock_.started() && !exit_requested_.load(std::memory_order_acquire)) {
      if (boot_time() >= next_log) {
        log_.post(
          first ? Event::Info : Event::Warn,
          "waiting for the first /clock (use_sim_time): the relay runs on sim time and "
          "writes nothing before it");
        first = false;
        next_log += kClockWaitLogSeconds;
      }
      clock_.wait_slice();
    }
  }

  // Feed the newest /lowstate, if any, to the core, and log its sample.
  void take_state(double now)
  {
    if (!state_->take(state_msg_, info_)) {
      return;
    }
    core_.on_state(state_msg_, now);
    if (chunks_ != nullptr) {
      if (std::optional<LogSample> sample = core_.take_log_sample()) {
        chunks_->log(std::move(*sample));
      }
    }
  }

  // Feed the hardware estop to the core. A sample is a value on each topic: on_estop runs
  // once both have one, and then with the newest pair on every new value of either.
  void take_estop(double now)
  {
    if (!estop_triggered_) {
      return;
    }
    bool fresh = false;
    if (estop_triggered_->take(bool_msg_, info_)) {
      triggered_ = bool_msg_.data;
      fresh = true;
    }
    if (estop_plugged_in_->take(bool_msg_, info_)) {
      plugged_in_ = bool_msg_.data;
      fresh = true;
    }
    if (fresh && triggered_ && plugged_in_) {
      core_.on_estop(*triggered_, *plugged_in_, now);
    }
  }

  // Feed each input's newest command to the core, with its writer's GID.
  void take_commands(double now)
  {
    for (const CommandInput & in : inputs_) {
      if (!in.subscription->take(cmd_msg_, info_)) {
        continue;
      }
      const rmw_gid_t & gid = info_.get_rmw_message_info().publisher_gid;
      core_.on_command(
        in.input, cmd_msg_,
        WriterId(reinterpret_cast<const char *>(gid.data), sizeof(gid.data)), now);
    }
  }

  // Warn, once, that the chunk logger has refused samples (another motor count, or a full
  // queue).
  void report_dropped_samples()
  {
    if (chunks_ == nullptr || dropped_reported_ || chunks_->samples_dropped() == 0) {
      return;
    }
    dropped_reported_ = true;
    log_.post(
      Event::Warn, "the chunk logger is dropping samples: " +
      std::to_string(chunks_->samples_dropped()) + " so far (the total is logged at exit)");
  }

  SafetyCore & core_;
  RobotClock & clock_;
  const double period_;  // s of robot time
  const double exit_budget_;  // s
  EventLog & log_;
  ChunkLogger * const chunks_;
  const rclcpp::Publisher<LowCmd>::SharedPtr out_;
  const rclcpp::Subscription<LowState>::SharedPtr state_;
  const std::vector<CommandInput> inputs_;
  const rclcpp::Subscription<Bool>::SharedPtr estop_triggered_, estop_plugged_in_;

  // The relay thread's only.
  LowState state_msg_;
  LowCmd cmd_msg_;
  Bool bool_msg_;
  rclcpp::MessageInfo info_;
  std::optional<bool> triggered_, plugged_in_;
  bool dropped_reported_ = false;

  std::atomic<bool> exit_requested_{false};
  std::atomic<bool> finished_{false};
  std::atomic<bool> failed_{false};
  std::mutex mutex_;
  std::condition_variable done_;
  std::thread thread_;
};

// Hold the node's parameters, read once at start.
struct Parameters
{
  std::string robot;
  std::string config;
  bool sim = false;
  bool use_estop = false;
  bool use_sim_time = false;  // declared by rclcpp
};

// Return the robots with a profile in share/golem_safety/robots/, as "a or b".
std::string profiled_robots()
{
  std::vector<std::string> names;
  try {
    const std::filesystem::path robots =
      ament_index_cpp::get_package_share_directory("golem_safety") + "/robots";
    for (const auto & entry : std::filesystem::directory_iterator(robots)) {
      if (entry.path().extension() == ".yaml") {
        names.push_back(entry.path().stem().string());
      }
    }
  } catch (const std::exception &) {
    return "a robot with a profile in share/golem_safety/robots/";
  }
  std::sort(names.begin(), names.end());
  std::string text;
  for (const std::string & name : names) {
    text += (text.empty() ? "" : " or ") + name;
  }
  return text;
}

// Declare and read the parameters; throw when robot or config is missing.
Parameters read_parameters(rclcpp::Node & node)
{
  Parameters p;
  p.robot = node.declare_parameter<std::string>("robot", "");
  p.config = node.declare_parameter<std::string>("config", "");
  p.sim = node.declare_parameter<bool>("sim", false);
  p.use_estop = node.declare_parameter<bool>("use_estop", false);
  p.use_sim_time = node.get_parameter("use_sim_time").as_bool();
  if (p.robot.empty()) {
    throw std::runtime_error("parameter 'robot' is required: " + profiled_robots());
  }
  if (p.config.empty()) {
    throw std::runtime_error(
            "parameter 'config' is required: a config name under "
            "share/golem_safety/config/<robot>/, or a path");
  }
  return p;
}

// Log why the node refuses to start, on one line and at once (nothing is running yet), and
// return the exit code.
int refuse(const rclcpp::Logger & logger, std::string reason)
{
  for (char & c : reason) {
    if (c == '\n') {
      c = ' ';
    }
  }
  RCLCPP_FATAL(logger, "safety_node refuses to start: %s", reason.c_str());
  return 1;
}

// Subscribe to the inputs the config's mode reads.
std::vector<Relay::CommandInput> command_inputs(
  rclcpp::Node & node, const SafetyConfig & config, const rclcpp::QoS & qos,
  const rclcpp::SubscriptionOptions & options)
{
  auto subscribe = [&](Input input, const std::string & topic) {
      return Relay::CommandInput{
        input, node.create_subscription<LowCmd>(
          topic, qos, [](LowCmd::ConstSharedPtr) {}, options)};
    };
  switch (config.mode) {
    case Mode::FullBody:
      return {subscribe(Input::Full, config.topics.low_cmd_in)};
    case Mode::Split:
      return {subscribe(Input::Lower, config.topics.low_cmd_lower_in),
        subscribe(Input::Upper, config.topics.low_cmd_upper_in)};
  }
  return {};
}

// Start the node, relay until an exit signal or a failure, run the exit sequence, and
// return the exit code.
int run(int argc, char ** argv, const sigset_t & exit_signals)
{
  try {
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  } catch (const std::exception & e) {
    std::fprintf(stderr, "safety_node refuses to start: %s\n", e.what());
    return 1;
  }
  auto node = std::make_shared<rclcpp::Node>("safety_node");
  const rclcpp::Logger logger = node->get_logger();

  Parameters params;
  std::unique_ptr<RobotProfile> profile;
  std::unique_ptr<SafetyConfig> config;
  std::unique_ptr<SafetyCore> core;
  std::unique_ptr<ChunkLogger> chunks;
  size_t domain = 0;
  try {
    params = read_parameters(*node);
    domain = node->get_node_base_interface()->get_context()->get_domain_id();
    // SAFETY: a node started for a simulator never runs on the real robots' command bus; it
    // is refused before it creates its own publishers and subscriptions.
    if (params.sim && domain == 0) {
      const int code = refuse(
        logger, "sim:=true on ROS domain 0, the real robots' command bus: set ROS_DOMAIN_ID "
        "to the simulator's domain");
      rclcpp::shutdown();
      return code;
    }
    // SAFETY: robot time is a simulator's /clock only for a node started for one, so the
    // real robots' relay, stale and estop timings always run on the boot clock.
    if (params.use_sim_time && !params.sim) {
      const int code = refuse(
        logger, "use_sim_time:=true needs sim:=true: robot time on /clock is a simulator's, "
        "and the real robots keep the boot clock");
      rclcpp::shutdown();
      return code;
    }
    profile = std::make_unique<RobotProfile>(load_robot_profile(params.robot));
    config = std::make_unique<SafetyConfig>(load_safety_config(params.config, *profile));
    core = std::make_unique<SafetyCore>(
      *profile, *config, params.use_estop, static_cast<int>(domain));
    if (config->logging.enabled) {
      chunks = std::make_unique<ChunkLogger>(
        run_log_directory(config->logging.base_dir), config->logging.chunk_prefix,
        ChunkLogger::kDefaultSamplesPerChunk);
    }
  } catch (const std::exception & e) {
    const std::string robot = params.robot.empty() ? std::string("?") : params.robot;
    const std::string name = params.config.empty() ? std::string("?") : params.config;
    const int code = refuse(logger, "robot " + robot + ", config " + name + ": " + e.what());
    rclcpp::shutdown();
    return code;
  }

  // Newest only: each input and /lowstate keeps one sample, taken by the relay thread.
  // Best effort matches the Unitree SDK's writers as well as ROS ones.
  const rclcpp::QoS newest = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
  // The polled subscriptions' group is never added to an executor, so their callbacks
  // never run.
  rclcpp::SubscriptionOptions polled;
  polled.callback_group =
    node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
  // Reliable keep-last 1, the Unitree SDK's writer: it matches best-effort and reliable
  // readers, the robots' and the sims' included.
  auto out = node->create_publisher<LowCmd>(
    config->topics.low_cmd_out, rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
  auto state = node->create_subscription<LowState>(
    config->topics.low_state, newest, [](LowState::ConstSharedPtr) {}, polled);
  std::vector<Relay::CommandInput> inputs = command_inputs(*node, *config, newest, polled);
  rclcpp::Subscription<Bool>::SharedPtr estop_triggered, estop_plugged_in;
  if (params.use_estop) {
    estop_triggered = node->create_subscription<Bool>(
      config->estop.triggered_topic, newest, [](Bool::ConstSharedPtr) {}, polled);
    estop_plugged_in = node->create_subscription<Bool>(
      config->estop.plugged_in_topic, newest, [](Bool::ConstSharedPtr) {}, polled);
  }

  // SAFETY: a beat means relaying can begin, since its readers start driving on the first
  // one: nothing until SafetyCore::relay_ready(), then true, and false once the estop has
  // latched, even when it latched before the relay was ready. It runs on the steady clock,
  // whatever use_sim_time says, so a paused sim cannot stop it.
  auto heartbeat = node->create_publisher<Bool>(kHeartbeatTopic, rclcpp::QoS(10));
  SafetyCore & safety = *core;
  auto heartbeat_timer = node->create_wall_timer(
    kHeartbeatPeriod, [&safety, &heartbeat] {
      Bool msg;
      if (safety.estopped()) {
        msg.data = false;
      } else if (safety.relay_ready()) {
        msg.data = true;
      } else {
        return;
      }
      heartbeat->publish(msg);
    });

  // Robot time: the boot clock, or under use_sim_time the node's ROS clock, which /clock
  // drives. Declared before the relay, which uses it until it is destroyed.
  std::unique_ptr<RobotClock> clock = params.use_sim_time ?
    std::make_unique<RobotClock>(node->get_clock()) : std::make_unique<RobotClock>();
  EventLog log(logger);
  Relay relay(
    *core, *config, *clock, log, chunks.get(), out, state, std::move(inputs),
    estop_triggered, estop_plugged_in);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  Spinner spinner(executor);
  relay.start();
  {
    std::string started = "{\"config\": " + json_string(config->source) +
      ", \"event\": \"relay_started\"";
    if (chunks) {
      started += ", \"log_dir\": " + json_string(chunks->directory());
    }
    started += ", \"mode\": " + json_string(mode_name(config->mode)) + ", \"robot\": " +
      json_string(profile->robot) + ", \"sim\": " + (params.sim ? "true" : "false") +
      ", \"total_torque_limits\": ";
    // N*m per body joint, or null with the total-torque bound off.
    const std::vector<double> & limits = config->limits.tau_total;
    if (limits.empty()) {
      started += "null";
    } else {
      started += "[";
      for (size_t i = 0; i < limits.size(); ++i) {
        char value[32];
        std::snprintf(value, sizeof(value), "%.4g", limits[i]);
        started += (i ? ", " : "") + std::string(value);
      }
      started += "]";
    }
    started += ", \"use_estop\": " + std::string(params.use_estop ? "true" : "false") + "}";
    log.post(Event::Info, started);
  }

  // Wait for an exit signal, the executor thread failing (the heartbeat stops with it), or
  // the relay ending by itself; the last two are failures.
  int signum = 0;
  bool spinner_failed = false;
  while (!relay.finished()) {
    if (spinner.failed()) {
      spinner_failed = true;
      break;
    }
    const timespec poll{0, 100000000};  // 0.1 s
    siginfo_t info;
    const int taken = sigtimedwait(&exit_signals, &info, &poll);
    if (taken > 0) {
      signum = taken;
      break;
    }
  }
  int code = 0;
  bool joined = true;
  if (signum != 0 || spinner_failed) {
    if (spinner_failed) {
      log.post(
        Event::Error, "the executor thread failed, so the heartbeat has stopped; running "
        "the exit sequence: " + spinner.error());
      code = 1;
    } else {
      log.post(
        Event::Info, "{\"event\": \"exit_requested\", \"reason\": " +
        json_string(std::string("Exit requested (") + signal_name(signum) + ")") + "}");
    }
    relay.request_exit();
    const double budget = exit_budget_seconds(*config);
    joined = relay.join(budget);
    if (!joined) {
      log.post(
        Event::Error, "{\"event\": \"exit_hand_back_timeout\", \"seconds\": " +
        std::to_string(budget) + "}");
      code = 1;
    }
  } else {
    joined = relay.join(0.0);
    code = 1;
  }
  if (relay.failed()) {
    code = 1;
  }

  spinner.stop();
  // The chunk logger stops last, after the final commands are out.
  if (chunks) {
    chunks->stop();
    if (chunks->samples_dropped() > 0 || chunks->write_failures() > 0) {
      log.post(
        Event::Warn, "the chunk logger dropped " + std::to_string(chunks->samples_dropped()) +
        " samples and failed to write " + std::to_string(chunks->write_failures()) +
        " chunks");
    }
  }
  log.post(Event::Info, "{\"event\": \"relay_stopped\"}");
  // A stalled stderr would hold rclcpp's console mutex for ever, and a relay thread that did
  // not return cannot be joined: leave at once, the commands and the log chunks being out.
  // _exit flushes no stdio stream, so it cannot block on one either.
  if (!log.drain(kLogDrainSeconds) || !joined) {
    _exit(code);
  }
  log.stop();
  heartbeat_timer.reset();
  node.reset();
  rclcpp::shutdown();
  return code;
}

}  // namespace
}  // namespace golem_safety

// Block the exit signals in every thread, then run the node.
int main(int argc, char ** argv)
{
  // Every thread inherits this mask, so only main() takes the exit signals (sigtimedwait in
  // run()): Ctrl-C, ros2 launch shutting down (SIGINT, then SIGTERM), docker stop and a
  // closed terminal or SSH session (SIGHUP, whose default would end the process at once).
  sigset_t exit_signals;
  sigemptyset(&exit_signals);
  sigaddset(&exit_signals, SIGINT);
  sigaddset(&exit_signals, SIGTERM);
  sigaddset(&exit_signals, SIGHUP);
  pthread_sigmask(SIG_BLOCK, &exit_signals, nullptr);
  // A write to a closed stderr fails instead of ending the process mid-relay or mid-exit.
  signal(SIGPIPE, SIG_IGN);
  try {
    return golem_safety::run(argc, argv, exit_signals);
  } catch (const std::exception & e) {
    std::fprintf(stderr, "safety_node failed: %s\n", e.what());
    return 1;
  }
}

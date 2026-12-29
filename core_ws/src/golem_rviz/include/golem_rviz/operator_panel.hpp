// The operator's RViz panel.
#ifndef GOLEM_RVIZ__OPERATOR_PANEL_HPP_
#define GOLEM_RVIZ__OPERATOR_PANEL_HPP_

#include <QLabel>
#include <QLineEdit>
#include <QMap>
#include <QPushButton>
#include <QTextEdit>
#include <QTimer>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <action_msgs/srv/cancel_goal.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <rcl_interfaces/msg/log.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "golem_rviz/status.hpp"

namespace golem_rviz
{

// Show the robot's state, engage it, confirm its workspace, stop a motion, talk to its agent.
//
// RViz spins the panel's node from its own event loop, so every callback runs on the GUI
// thread and none may wait.
class OperatorPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  // Build the widgets; the ROS side starts in onInitialize().
  explicit OperatorPanel(QWidget * parent = nullptr);

  // Take RViz's node and connect.
  void onInitialize() override;

  // Create the subscriptions and clients on `node`, which the GUI thread must spin.
  void connect_to(rclcpp::Node::SharedPtr node);

private:
  using Trigger = std_srvs::srv::Trigger;
  using CancelGoal = action_msgs::srv::CancelGoal;
  using Clock = std::chrono::steady_clock;

  // Show the newest status and lock or unlock the engage button.
  void refresh();
  // Call a Trigger service and show its answer; `what` names it to the operator.
  void call(const rclcpp::Client<Trigger>::SharedPtr & client, const QString & what);
  // Ask every motion action to cancel all its goals, whoever sent them.
  void cancel_goals();
  // End the agent's turn, cancel every motion and hold the walking velocity at zero for a moment.
  void stop_motion();
  // Send the line the operator typed to the agent.
  void send_prompt();
  // Show the outcome of the last button.
  void tell(const QString & text, bool good);

  rclcpp::Node::SharedPtr node_;
  Status status_;
  Clock::time_point triggered_at_{}, plugged_at_{};

  rclcpp::Client<Trigger>::SharedPtr engage_, workspace_, agent_stop_;
  std::vector<rclcpp::Client<CancelGoal>::SharedPtr> cancels_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr prompts_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;

  QLabel * state_label_, * pose_label_, * check_label_, * answer_label_;
  QPushButton * engage_button_, * workspace_button_, * stop_button_, * send_button_;
  QTextEdit * log_;
  QLineEdit * input_;
  QTimer * refresh_timer_, * zero_timer_;
  int zeros_left_ = 0;
  QString workspace_text_ = "not heard", agent_text_ = "not running";
  // the agent's model and effort; empty while it said nothing
  QString agent_model_;
  // start_checks' item -> its standing warning
  QMap<QString, QString> checks_;
};

}  // namespace golem_rviz

#endif  // GOLEM_RVIZ__OPERATOR_PANEL_HPP_

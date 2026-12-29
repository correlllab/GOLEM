// The operator's RViz panel.
#ifndef GOLEM_RVIZ__OPERATOR_PANEL_HPP_
#define GOLEM_RVIZ__OPERATOR_PANEL_HPP_

#include <QHash>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QMap>
#include <QPushButton>
#include <QTextBlock>
#include <QTextCursor>
#include <QTextEdit>
#include <QThreadPool>
#include <QTimer>

#include <chrono>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <action_msgs/srv/cancel_goal.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <rcl_interfaces/msg/log.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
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

  // Fit the chat's pictures to a new width of the chat.
  bool eventFilter(QObject * watched, QEvent * event) override;

private:
  using Trigger = std_srvs::srv::Trigger;
  using CancelGoal = action_msgs::srv::CancelGoal;
  using Clock = std::chrono::steady_clock;
  using Picture = sensor_msgs::msg::CompressedImage;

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
  // Add an entry of /agent/log to the chat, and its pictures as soon as they are there.
  void add_entry(const QString & entry);
  // Decode a picture that an entry named, on the worker thread; one no entry named yet waits.
  void take_picture(Picture::ConstSharedPtr picture);
  // Put a decoded picture under its entry's text, and the oldest away when there are too many.
  void show_picture(const QString & id, const QImage & image);
  // Take the oldest picture out of the chat; its text line stays.
  void remove_oldest_picture();
  // Return the chat's line with this mark, or an invalid block once the chat has dropped it.
  QTextBlock line_of(int mark) const;
  // Return a cursor that selects a picture, or one without a selection when the chat dropped it.
  QTextCursor select_picture(const QString & id, int mark) const;
  // Return the size at which a picture is shown in the chat as wide as it is now.
  QSize shown_size(const QSize & size) const;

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

  // A picture in the chat: its id, its line's mark and its own size.
  struct Shown
  {
    QString id;
    int mark;
    QSize size;
  };
  // pictures that entries wait for: id -> the mark of the entry's line
  QHash<QString, int> wanted_;
  // the ids in wanted_, oldest first
  std::deque<QString> wanted_order_;
  // pictures that came before their entry, oldest first
  std::deque<Picture::ConstSharedPtr> early_;
  // the pictures the chat shows, oldest first
  std::deque<Shown> shown_;
  // the mark of the last line with pictures
  int last_mark_ = 0;
  // one thread, so that pictures come in order. The last member: it waits for its work as the
  // panel goes, before anything else does
  QThreadPool decoder_;
};

}  // namespace golem_rviz

#endif  // GOLEM_RVIZ__OPERATOR_PANEL_HPP_

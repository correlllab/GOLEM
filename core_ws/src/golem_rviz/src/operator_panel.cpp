// The operator's RViz panel.
#include "golem_rviz/operator_panel.hpp"

#include <QBuffer>
#include <QEvent>
#include <QHBoxLayout>
#include <QImageReader>
#include <QJsonDocument>
#include <QJsonObject>
#include <QScrollBar>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>

namespace golem_rviz
{
namespace
{

using std::chrono_literals::operator""s;

// every action that moves the robot, as golem_agent's interfaces.py lists them
const char * const MOTIONS[] = {
  "/skill/navigate", "/skill/grasp", "/skill/place", "/skill/frontier_explore", "/skill/step",
  "/skill/locate", "/grasp_frame_target", "/navigate_to_pose", "/navigate_through_poses",
  "/left/gripper/deligrasp", "/right/gripper/deligrasp"};
// how long an estop sample holds; estop_node publishes at 100 Hz
constexpr auto ESTOP_MAX_AGE = 1s;
constexpr int REFRESH_MS = 200;
// zero velocities after a stop: 1 s at 20 Hz
constexpr int ZERO_MS = 50;
constexpr int ZEROS = 20;
// lines the chat keeps
constexpr int LOG_LINES = 1000;
// pictures the chat keeps, and that may wait for their entry or their picture
constexpr size_t PICTURES = 24;
// px: a picture is kept at most this wide, and one larger than PIXELS_MAX is not decoded
constexpr int PICTURE_WIDTH = 960;
constexpr qint64 PIXELS_MAX = 40'000'000;

// Return the name of a picture in the chat's document.
QUrl picture_url(const QString & id)
{
  return QUrl("picture:" + id);
}

// Return the picture in `bytes` at most PICTURE_WIDTH wide, or a null image if it is broken.
QImage decode(const std::vector<uint8_t> & bytes)
{
  QByteArray data = QByteArray::fromRawData(
    reinterpret_cast<const char *>(bytes.data()), static_cast<int>(bytes.size()));
  QBuffer buffer(&data);
  buffer.open(QIODevice::ReadOnly);
  QImageReader reader(&buffer);
  reader.setDecideFormatFromContent(true);
  const QSize size = reader.size();
  if (size.isEmpty() || qint64(size.width()) * size.height() > PIXELS_MAX) {
    return QImage();
  }
  if (size.width() > PICTURE_WIDTH) {
    reader.setScaledSize(size.scaled(PICTURE_WIDTH, size.height(), Qt::KeepAspectRatio));
  }
  return reader.read();
}

}  // namespace

// Build the widgets.
OperatorPanel::OperatorPanel(QWidget * parent)
: rviz_common::Panel(parent),
  state_label_(new QLabel), pose_label_(new QLabel), check_label_(new QLabel), answer_label_(new QLabel),
  engage_button_(new QPushButton("Confirm engage")),
  workspace_button_(new QPushButton("Confirm workspace")),
  stop_button_(new QPushButton("Stop motion (not an emergency stop)")),
  send_button_(new QPushButton("Send")),
  log_(new QTextEdit), input_(new QLineEdit),
  refresh_timer_(new QTimer(this)), zero_timer_(new QTimer(this))
{
  // names for the tests
  engage_button_->setObjectName("engage");
  workspace_button_->setObjectName("workspace");
  stop_button_->setObjectName("stop");
  input_->setObjectName("input");
  log_->setObjectName("log");
  answer_label_->setObjectName("answer");
  state_label_->setObjectName("state");

  stop_button_->setStyleSheet("background-color: #c62828; color: white; font-weight: bold;");
  for (QLabel * label : {state_label_, pose_label_, check_label_, answer_label_}) {
    label->setWordWrap(true);
    label->setTextFormat(Qt::PlainText);
  }
  pose_label_->setObjectName("pose");
  pose_label_->setStyleSheet("color: #c62828; font-weight: bold;");
  check_label_->setStyleSheet("color: #e65100;");
  check_label_->setObjectName("checks");
  log_->setReadOnly(true);
  log_->document()->setMaximumBlockCount(LOG_LINES);
  log_->installEventFilter(this);
  decoder_.setMaxThreadCount(1);
  input_->setPlaceholderText("Tell the agent what to do. It may move the robot without asking.");

  auto * buttons = new QHBoxLayout;
  buttons->addWidget(engage_button_);
  buttons->addWidget(workspace_button_);
  buttons->addWidget(stop_button_);
  buttons->addWidget(answer_label_, 1);
  auto * line = new QHBoxLayout;
  line->addWidget(input_, 1);
  line->addWidget(send_button_);
  auto * all = new QVBoxLayout;
  all->addWidget(state_label_);
  all->addWidget(pose_label_);
  all->addWidget(check_label_);
  all->addLayout(buttons);
  all->addWidget(log_, 1);
  all->addLayout(line);
  setLayout(all);

  connect(engage_button_, &QPushButton::clicked, this, [this] {
      // SAFETY: looked at again, as the button is only as fresh as the last refresh
      refresh();
      const QString block = engage_block(status_);
      if (block.isEmpty()) {
        call(engage_, "Confirm engage");
      } else {
        tell("Not engaged: " + block, false);
      }
    });
  connect(workspace_button_, &QPushButton::clicked, this,
    [this] {call(workspace_, "Confirm workspace");});
  connect(stop_button_, &QPushButton::clicked, this, [this] {stop_motion();});
  connect(send_button_, &QPushButton::clicked, this, [this] {send_prompt();});
  connect(input_, &QLineEdit::returnPressed, this, [this] {send_prompt();});
  connect(refresh_timer_, &QTimer::timeout, this, [this] {refresh();});
  connect(zero_timer_, &QTimer::timeout, this, [this] {
      velocity_->publish(geometry_msgs::msg::Twist());
      if (--zeros_left_ <= 0) {
        zero_timer_->stop();
      }
    });
  setEnabled(false);
}

// Take RViz's node and connect.
void OperatorPanel::onInitialize()
{
  connect_to(getDisplayContext()->getRosNodeAbstraction().lock()->get_raw_node());
}

// Create the subscriptions and clients.
void OperatorPanel::connect_to(rclcpp::Node::SharedPtr node)
{
  using std_msgs::msg::Bool;
  using std_msgs::msg::String;
  node_ = node;
  engage_ = node->create_client<Trigger>("/control/confirm_engage");
  workspace_ = node->create_client<Trigger>("/workspace/confirm");
  agent_stop_ = node->create_client<Trigger>("/agent/stop");
  for (const char * motion : MOTIONS) {
    cancels_.push_back(
      node->create_client<CancelGoal>(std::string(motion) + "/_action/cancel_goal"));
  }
  prompts_ = node->create_publisher<String>("/agent/prompt", 10);
  velocity_ = node->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

  const auto latched = rclcpp::QoS(1).transient_local();
  subscriptions_ = {
    node->create_subscription<String>("/control/state", latched,
      [this](String::ConstSharedPtr m) {
        status_.controller = QString::fromStdString(m->data);
        // another pre-pose is judged anew
        if (status_.controller != "holding") {
          status_.pose.clear();
        }
      }),
    node->create_subscription<String>("/control/active_policy", latched,
      [this](String::ConstSharedPtr m) {status_.policy = QString::fromStdString(m->data);}),
    node->create_subscription<Bool>("/estop/triggered", rclcpp::SensorDataQoS(),
      [this](Bool::ConstSharedPtr m) {
        status_.estop_triggered = m->data;
        triggered_at_ = Clock::now();
      }),
    node->create_subscription<Bool>("/estop/plugged_in", rclcpp::SensorDataQoS(),
      [this](Bool::ConstSharedPtr m) {
        status_.estop_plugged_in = m->data;
        plugged_at_ = Clock::now();
      }),
    node->create_subscription<String>("/workspace/state", 10,
      [this](String::ConstSharedPtr m) {
        const auto json = QJsonDocument::fromJson(QByteArray::fromStdString(m->data)).object();
        workspace_text_ = json["ready"].toBool() ? "confirmed" : json["reason"].toString();
      }),
    // the leg controller's word on its pose, and what start_checks warns of on the real robot
    node->create_subscription<rcl_interfaces::msg::Log>("/rosout",
      rclcpp::QoS(100).transient_local(),
      [this](rcl_interfaces::msg::Log::ConstSharedPtr m) {
        if (m->name == "lower_control_node") {
          const QString note = pose_note(QString::fromStdString(m->msg));
          if (!note.isEmpty()) {
            status_.pose = note;
          }
        } else if (m->name == "start_checks") {
          // "start check: <item>: <what>"; an item's warning holds until the item is well
          const QString text = QString::fromStdString(m->msg);
          const QString item = text.section(": ", 1, 1);
          if (m->level >= rcl_interfaces::msg::Log::WARN) {
            checks_[item] = text;
          } else {
            checks_.remove(item);
          }
        }
      }),
    node->create_subscription<String>("/agent/state", latched,
      [this](String::ConstSharedPtr m) {agent_text_ = QString::fromStdString(m->data);}),
    node->create_subscription<String>("/agent/model", latched,
      [this](String::ConstSharedPtr m) {agent_model_ = QString::fromStdString(m->data);}),
    node->create_subscription<String>("/agent/log", rclcpp::QoS(200).transient_local(),
      [this](String::ConstSharedPtr m) {add_entry(QString::fromStdString(m->data));}),
    node->create_subscription<Picture>("/agent/picture", rclcpp::QoS(10).transient_local(),
      [this](Picture::ConstSharedPtr m) {take_picture(m);})};
  setEnabled(true);
  refresh();
  refresh_timer_->start(REFRESH_MS);
}

// Show the newest status and lock or unlock the engage button.
void OperatorPanel::refresh()
{
  const auto now = Clock::now();
  status_.estop_heard = now - triggered_at_ < ESTOP_MAX_AGE && now - plugged_at_ < ESTOP_MAX_AGE;
  // a latched message outlives its publisher, so the publisher is asked for
  if (node_->count_publishers("/control/state") == 0) {
    status_.controller.clear();
    status_.policy.clear();
    status_.pose.clear();
  }
  if (node_->count_publishers("/agent/state") == 0) {
    agent_text_ = "not running";
    agent_model_.clear();
  }
  if (node_->count_publishers("/workspace/state") == 0) {
    workspace_text_ = "not heard";
  }
  state_label_->setText(
    QString("Controller: %1   |   Policy: %2   |   Estop: %3   |   Workspace: %4   |   Agent: %5")
    .arg(status_.controller.isEmpty() ? "not running" : status_.controller,
      status_.policy.isEmpty() ? "none" : status_.policy, estop_text(status_), workspace_text_,
      agent_model_.isEmpty() ? agent_text_ : agent_text_ + " (" + agent_model_ + ")"));
  check_label_->setText(QStringList(checks_.values()).join("\n"));
  check_label_->setVisible(!checks_.isEmpty());
  const bool off_pose = !status_.pose.isEmpty() && !status_.pose.startsWith("settled");
  pose_label_->setText("Legs not in the start pose: " + status_.pose);
  pose_label_->setVisible(off_pose);
  const QString block = engage_block(status_);
  engage_button_->setEnabled(block.isEmpty());
  engage_button_->setToolTip(
    block.isEmpty() ? "The policy takes over the legs. Keep the estop in hand." : block);
}

// Call a Trigger service and show its answer.
void OperatorPanel::call(const rclcpp::Client<Trigger>::SharedPtr & client, const QString & what)
{
  if (!client->service_is_ready()) {
    tell(what + ": nothing answers " + client->get_service_name(), false);
    return;
  }
  tell(what + " ...", true);
  client->async_send_request(std::make_shared<Trigger::Request>(),
    [this, what](rclcpp::Client<Trigger>::SharedFuture answer) {
      tell(what + ": " + QString::fromStdString(answer.get()->message), answer.get()->success);
    });
}

// Ask every motion action to cancel all its goals.
void OperatorPanel::cancel_goals()
{
  for (const auto & client : cancels_) {
    if (client->service_is_ready()) {
      // no goal id and no stamp: all goals of the action
      client->async_send_request(std::make_shared<CancelGoal::Request>(),
        [](rclcpp::Client<CancelGoal>::SharedFuture) {});
    }
  }
}

// End the agent's turn, cancel every motion and hold the walking velocity at zero for a moment.
void OperatorPanel::stop_motion()
{
  cancel_goals();
  // SAFETY: on /cmd_vel, which the policies follow before Nav2's own topic
  zeros_left_ = ZEROS;
  zero_timer_->start(ZERO_MS);
  if (!agent_stop_->service_is_ready()) {
    tell("Stop motion: every running goal was asked to stop", true);
    return;
  }
  tell("Stop motion ...", true);
  agent_stop_->async_send_request(std::make_shared<Trigger::Request>(),
    [this](rclcpp::Client<Trigger>::SharedFuture answer) {
      // SAFETY: again, as the agent could still start a goal until its turn had ended
      cancel_goals();
      tell("Stop motion: " + QString::fromStdString(answer.get()->message), answer.get()->success);
    });
}

// Send the line the operator typed to the agent.
void OperatorPanel::send_prompt()
{
  const QString text = input_->text().trimmed();
  if (text.isEmpty()) {
    return;
  }
  if (prompts_->get_subscription_count() == 0) {
    tell("No agent is running", false);
    return;
  }
  std_msgs::msg::String message;
  message.data = text.toStdString();
  prompts_->publish(message);
  input_->clear();
}

// Show the outcome of the last button.
void OperatorPanel::tell(const QString & text, bool good)
{
  answer_label_->setStyleSheet(good ? "" : "color: #c62828;");
  answer_label_->setText(text);
}

// Add an entry of /agent/log to the chat, and its pictures as soon as they are there.
void OperatorPanel::add_entry(const QString & entry)
{
  log_->append(log_html(entry));
  const QStringList ids = picture_ids(entry);
  if (ids.isEmpty()) {
    return;
  }
  // the mark finds the line again however many came or went since
  log_->document()->lastBlock().setUserState(++last_mark_);
  for (const QString & id : ids) {
    wanted_[id] = last_mark_;
    wanted_order_.push_back(id);
  }
  while (wanted_order_.size() > PICTURES) {
    wanted_.remove(wanted_order_.front());
    wanted_order_.pop_front();
  }
  // the picture's topic can be faster than the log's
  const auto early = std::exchange(early_, {});
  for (const auto & picture : early) {
    take_picture(picture);
  }
}

// Decode a picture that an entry named, on the worker thread; one no entry named yet waits.
void OperatorPanel::take_picture(Picture::ConstSharedPtr picture)
{
  const QString id = QString::fromStdString(picture->header.frame_id);
  if (!wanted_.contains(id)) {
    early_.push_back(picture);
    if (early_.size() > PICTURES) {
      early_.pop_front();
    }
    return;
  }
  // SAFETY: off the GUI thread, which the stop button needs
  decoder_.start([this, id, picture] {
      const QImage image = decode(picture->data);
      QMetaObject::invokeMethod(this, [this, id, image] {show_picture(id, image);},
        Qt::QueuedConnection);
    });
}

// Put a decoded picture under its entry's text, and the oldest away when there are too many.
void OperatorPanel::show_picture(const QString & id, const QImage & image)
{
  if (!wanted_.contains(id)) {
    return;
  }
  const int mark = wanted_.take(id);
  wanted_order_.erase(
    std::remove(wanted_order_.begin(), wanted_order_.end(), id), wanted_order_.end());
  const QTextBlock line = line_of(mark);
  // a broken picture leaves its text line
  if (image.isNull() || !line.isValid()) {
    return;
  }
  QScrollBar * bar = log_->verticalScrollBar();
  const bool at_end = bar->value() == bar->maximum();
  QTextDocument * document = log_->document();
  document->addResource(QTextDocument::ImageResource, picture_url(id), image);
  QTextImageFormat format;
  format.setName(picture_url(id).toString());
  const QSize size = shown_size(image.size());
  format.setWidth(size.width());
  format.setHeight(size.height());
  QTextCursor cursor(line);
  cursor.movePosition(QTextCursor::EndOfBlock);
  cursor.insertText(QString(QChar::LineSeparator));
  cursor.insertImage(format);
  shown_.push_back({id, mark, image.size()});
  while (shown_.size() > PICTURES) {
    remove_oldest_picture();
  }
  if (at_end) {
    bar->setValue(bar->maximum());
  }
}

// Take the oldest picture out of the chat; its text line stays.
void OperatorPanel::remove_oldest_picture()
{
  const Shown oldest = shown_.front();
  shown_.pop_front();
  QTextCursor cursor = select_picture(oldest.id, oldest.mark);
  if (cursor.hasSelection()) {
    cursor.removeSelectedText();
    // the line break before it
    cursor.deletePreviousChar();
  }
  // the document keeps a resource for good; an empty one in its place frees the picture
  log_->document()->addResource(
    QTextDocument::ImageResource, picture_url(oldest.id), QVariant());
}

// Return the chat's line with this mark, or an invalid block once the chat has dropped it.
QTextBlock OperatorPanel::line_of(int mark) const
{
  // from the end, where the new lines are
  QTextBlock line = log_->document()->lastBlock();
  while (line.isValid() && line.userState() != mark) {
    line = line.previous();
  }
  return line;
}

// Return a cursor that selects a picture, or one without a selection when the chat dropped it.
QTextCursor OperatorPanel::select_picture(const QString & id, int mark) const
{
  const QTextBlock line = line_of(mark);
  if (line.isValid()) {
    for (auto part = line.begin(); !part.atEnd(); ++part) {
      const QTextFragment fragment = part.fragment();
      if (fragment.charFormat().toImageFormat().name() == picture_url(id).toString()) {
        QTextCursor cursor(line);
        cursor.setPosition(fragment.position());
        cursor.setPosition(fragment.position() + fragment.length(), QTextCursor::KeepAnchor);
        return cursor;
      }
    }
  }
  return QTextCursor(log_->document());
}

// Return the size at which a picture is shown in the chat as wide as it is now.
QSize OperatorPanel::shown_size(const QSize & size) const
{
  // the scroll bar's room is kept free also without one: it would come and go with the size
  const int room = log_->width() - log_->verticalScrollBar()->sizeHint().width() -
    2 * (log_->frameWidth() + static_cast<int>(log_->document()->documentMargin()));
  return size.width() <= room ? size :
         size.scaled(std::max(room, 1), size.height(), Qt::KeepAspectRatio);
}

// Fit the chat's pictures to a new width of the chat.
bool OperatorPanel::eventFilter(QObject * watched, QEvent * event)
{
  if (watched == log_ && event->type() == QEvent::Resize) {
    for (const Shown & picture : shown_) {
      QTextCursor cursor = select_picture(picture.id, picture.mark);
      if (cursor.hasSelection()) {
        QTextImageFormat format = cursor.charFormat().toImageFormat();
        const QSize size = shown_size(picture.size);
        format.setWidth(size.width());
        format.setHeight(size.height());
        cursor.setCharFormat(format);
      }
    }
  }
  return Panel::eventFilter(watched, event);
}

}  // namespace golem_rviz

PLUGINLIB_EXPORT_CLASS(golem_rviz::OperatorPanel, rviz_common::Panel)

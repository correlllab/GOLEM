// Test the panel's buttons against fake services, without a display.
#include <gtest/gtest.h>

#include <QApplication>
#include <QBuffer>
#include <QTextBlock>

#include <functional>
#include <memory>

#include "golem_rviz/operator_panel.hpp"

using std_srvs::srv::Trigger;

// Hold the panel and a node that plays the robot.
class Panel : public ::testing::Test
{
protected:
  // Spin both nodes and Qt until done() or 5 s; return done().
  bool until(const std::function<bool()> & done)
  {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!done() && std::chrono::steady_clock::now() < end) {
      executor.spin_some(std::chrono::milliseconds(5));
      QApplication::processEvents();
      if (beat) {
        std_msgs::msg::Bool on, off;
        on.data = true;
        triggered->publish(off);
        plugged->publish(on);
      }
    }
    return done();
  }

  // Serve a Trigger that counts its calls.
  rclcpp::Service<Trigger>::SharedPtr serve(const std::string & name, int & calls)
  {
    return robot->create_service<Trigger>(name,
             [&calls](Trigger::Request::SharedPtr, Trigger::Response::SharedPtr answer) {
               ++calls;
               answer->success = true;
               answer->message = "done";
             });
  }

  // Connect the panel to the fake robot.
  void SetUp() override
  {
    executor.add_node(robot);
    executor.add_node(node);
    panel.connect_to(node);
    engage = panel.findChild<QPushButton *>("engage");
    stop = panel.findChild<QPushButton *>("stop");
  }

  rclcpp::Node::SharedPtr robot = std::make_shared<rclcpp::Node>("robot");
  rclcpp::Node::SharedPtr node = std::make_shared<rclcpp::Node>("rviz");
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state =
    robot->create_publisher<std_msgs::msg::String>(
    "/control/state", rclcpp::QoS(1).transient_local());
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr triggered =
    robot->create_publisher<std_msgs::msg::Bool>("/estop/triggered", 10);
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr plugged =
    robot->create_publisher<std_msgs::msg::Bool>("/estop/plugged_in", 10);
  bool beat = true;
  golem_rviz::OperatorPanel panel;
  rclcpp::executors::SingleThreadedExecutor executor;
  QPushButton * engage = nullptr, * stop = nullptr;
};

// SAFETY: the engage button is locked until the controller waits, and again without an estop.
TEST_F(Panel, EngagesOnlyWhenTheRobotWaits)
{
  int calls = 0;
  const auto service = serve("/control/confirm_engage", calls);
  EXPECT_FALSE(engage->isEnabled());
  std_msgs::msg::String phase;
  phase.data = "waiting_confirm";
  state->publish(phase);
  ASSERT_TRUE(until([&] {return engage->isEnabled();}));
  engage->click();
  EXPECT_TRUE(until([&] {return calls == 1;}));
  beat = false;
  EXPECT_TRUE(until([&] {return !engage->isEnabled();}));
  engage->click();
  EXPECT_EQ(calls, 1);
}

// SAFETY: a leg controller that holds a pose it did not reach is shown and cannot be engaged.
TEST_F(Panel, LocksWhileTheLegsAreNotSettled)
{
  using rcl_interfaces::msg::Log;
  const auto out = robot->create_publisher<Log>("/rosout", rclcpp::QoS(100).transient_local());
  auto * pose = panel.findChild<QLabel *>("pose");
  const auto hold = [&](const std::string & note) {
      Log log;
      log.name = "lower_control_node";
      log.msg = "legs pre-posed (" + note + ") — holding";
      out->publish(log);
    };
  std_msgs::msg::String phase;
  phase.data = "holding";
  state->publish(phase);
  auto * shown = panel.findChild<QLabel *>("state");
  ASSERT_TRUE(until([&] {return shown->text().contains("holding") &&
      shown->text().contains("Estop: clear");}));
  EXPECT_FALSE(engage->isEnabled());
  hold("NOT SETTLED: max error 0.210 rad after 500 steps");
  EXPECT_TRUE(until([&] {return pose->text().contains("0.210") && !pose->isHidden();}));
  EXPECT_FALSE(engage->isEnabled());
  hold("settled, max error 0.010 rad");
  EXPECT_TRUE(until([&] {return engage->isEnabled() && pose->isHidden();}));
}

// Stop ends the agent's turn, cancels the goals before and after that, and sends zero velocity.
TEST_F(Panel, StopReachesTheAgentTheGoalsAndTheLegs)
{
  using action_msgs::srv::CancelGoal;
  int stops = 0, cancels = 0, zeros = 0;
  const auto agent = serve("/agent/stop", stops);
  const auto skill = robot->create_service<CancelGoal>("/skill/grasp/_action/cancel_goal",
      [&](CancelGoal::Request::SharedPtr request, CancelGoal::Response::SharedPtr) {
        const auto & id = request->goal_info.goal_id.uuid;
        cancels += std::all_of(id.begin(), id.end(), [](auto byte) {return byte == 0;});
      });
  const auto legs = robot->create_subscription<geometry_msgs::msg::Twist>("/cmd_vel", 10,
      [&](geometry_msgs::msg::Twist::ConstSharedPtr m) {zeros += m->linear.x == 0.0;});
  const auto ready = [&] {
      return node->count_subscribers("/cmd_vel") == 1 &&
             node->get_service_names_and_types().count("/agent/stop") == 1 &&
             node->get_service_names_and_types().count("/skill/grasp/_action/cancel_goal") == 1;
    };
  ASSERT_TRUE(until(ready));
  const auto settled = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  until([&] {return std::chrono::steady_clock::now() > settled;});
  stop->click();
  EXPECT_TRUE(until([&] {return stops == 1 && cancels == 2 && zeros >= 10;}))
    << stops << " " << cancels << " " << zeros;
}

// A start check's warning stays while other checks are well, and goes with its own.
TEST_F(Panel, KeepsEachStartChecksWarning)
{
  using rcl_interfaces::msg::Log;
  const auto out = robot->create_publisher<Log>("/rosout", rclcpp::QoS(100).transient_local());
  const auto say = [&](uint8_t level, const std::string & text) {
      Log log;
      log.name = "start_checks";
      log.level = level;
      log.msg = "start check: " + text;
      out->publish(log);
    };
  auto * checks = panel.findChild<QLabel *>("checks");
  say(Log::WARN, "head camera: silent");
  say(Log::INFO, "map: running");
  say(Log::WARN, "clock: off");
  EXPECT_TRUE(until([&] {return checks->text().contains("clock");}));
  EXPECT_TRUE(checks->text().contains("head camera: silent"));
  say(Log::INFO, "head camera: running");
  EXPECT_TRUE(until([&] {return !checks->text().contains("head");}));
  EXPECT_TRUE(checks->text().contains("clock"));
}

// The agent's model and effort stand beside its state, and go with the agent.
TEST_F(Panel, ShowsTheAgentsModel)
{
  using std_msgs::msg::String;
  const auto latched = rclcpp::QoS(1).transient_local();
  auto agent = robot->create_publisher<String>("/agent/state", latched);
  auto model = robot->create_publisher<String>("/agent/model", latched);
  auto * shown = panel.findChild<QLabel *>("state");
  String text;
  text.data = "idle";
  agent->publish(text);
  text.data = "claude-x, medium effort";
  model->publish(text);
  EXPECT_TRUE(until([&] {
      return shown->text().endsWith("Agent: idle (claude-x, medium effort)");
    })) << shown->text().toStdString();
  agent.reset();
  model.reset();
  EXPECT_TRUE(until([&] {return shown->text().endsWith("Agent: not running");}));
}

// A typed line goes to the agent once; without one it stays in the box.
TEST_F(Panel, SendsWhatTheOperatorTypes)
{
  auto * input = panel.findChild<QLineEdit *>("input");
  input->setText("look around");
  Q_EMIT input->returnPressed();
  EXPECT_EQ(input->text(), "look around");
  std::vector<std::string> heard;
  const auto agent = robot->create_subscription<std_msgs::msg::String>("/agent/prompt", 10,
      [&](std_msgs::msg::String::ConstSharedPtr m) {heard.push_back(m->data);});
  EXPECT_TRUE(until([&] {
      if (!input->text().isEmpty()) {
        Q_EMIT input->returnPressed();
      }
      return !heard.empty();
    }));
  EXPECT_EQ(heard, std::vector<std::string>{"look around"});
}

// Hold the chat, and an agent that sends entries and pictures.
class Chat : public Panel
{
protected:
  using Picture = sensor_msgs::msg::CompressedImage;

  // Show the panel, wide enough for a picture smaller than the chat.
  void SetUp() override
  {
    Panel::SetUp();
    chat = panel.findChild<QTextEdit *>("log");
    panel.resize(1200, 500);
    panel.show();
  }

  // Send an entry that names pictures by their ids.
  void say(const std::string & text, const std::string & ids)
  {
    std_msgs::msg::String entry;
    entry.data = R"({"kind": "result", "text": ")" + text + R"(", "pictures": [)" + ids + "]}";
    log->publish(entry);
  }

  // Send a plain picture of this size as jpeg, or `broken` bytes in its place.
  void send(const std::string & id, int width, int height, const std::string & broken = "")
  {
    QByteArray bytes = QByteArray::fromStdString(broken);
    if (broken.empty()) {
      QImage image(width, height, QImage::Format_RGB32);
      image.fill(Qt::darkCyan);
      QBuffer buffer(&bytes);
      image.save(&buffer, "JPG");
    }
    Picture picture;
    picture.header.frame_id = id;
    picture.format = "jpeg";
    picture.data.assign(bytes.begin(), bytes.end());
    pictures->publish(picture);
  }

  // Return the shown pictures' widths, in the order of the chat, and check their shape.
  std::vector<int> widths(double shape = 4.0 / 3.0) const
  {
    std::vector<int> found;
    for (QTextBlock line = chat->document()->begin(); line.isValid(); line = line.next()) {
      for (auto part = line.begin(); !part.atEnd(); ++part) {
        const auto format = part.fragment().charFormat().toImageFormat();
        if (format.isValid()) {
          EXPECT_NEAR(format.width() / format.height(), shape, 0.02);
          found.push_back(static_cast<int>(format.width()));
        }
      }
    }
    return found;
  }

  // Return the chat's text without the pictures' own signs.
  QString text() const
  {
    return chat->toPlainText().remove(QChar(QChar::ObjectReplacementCharacter));
  }

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr log =
    robot->create_publisher<std_msgs::msg::String>(
    "/agent/log", rclcpp::QoS(200).transient_local());
  rclcpp::Publisher<Picture>::SharedPtr pictures =
    robot->create_publisher<Picture>("/agent/picture", rclcpp::QoS(100).transient_local());
  QTextEdit * chat = nullptr;
};

// A picture stands under its own line whichever came first, and never wider than the chat.
TEST_F(Chat, ShowsAPictureUnderItsLine)
{
  say("look: head camera", R"("a")");
  say("later", "");
  ASSERT_TRUE(until([&] {return text().contains("later");}));
  EXPECT_TRUE(widths().empty());
  send("a", 1280, 960);
  ASSERT_TRUE(until([&] {return widths().size() == 1;}));
  const QString plain = chat->toPlainText();
  EXPECT_LT(plain.indexOf("head camera"), plain.indexOf(QChar(QChar::ObjectReplacementCharacter)));
  EXPECT_LT(plain.indexOf(QChar(QChar::ObjectReplacementCharacter)), plain.indexOf("later"));
  // kept at most 960 px wide; then as wide as a narrower chat, and wider again with it
  EXPECT_EQ(widths()[0], 960);
  for (const int width : {900, 1000, 800}) {
    panel.resize(width, 500);
    EXPECT_TRUE(until([&] {
        const int room = chat->viewport()->width();
        return chat->width() < width && widths()[0] <= room && widths()[0] > room - 40;
      })) << width << " " << widths()[0] << " " << chat->viewport()->width();
  }
  // before its entry, two in one entry, and small enough to stay as they are
  send("b", 160, 120);
  send("c", 80, 60);
  until([&] {return false;});
  say("two", R"("b", "c")");
  EXPECT_TRUE(until([&] {return widths().size() == 3;}));
  EXPECT_EQ(widths()[1], 160);
  EXPECT_EQ(widths()[2], 80);
}

// A broken, cut or missing picture leaves its line, and the chat goes on.
TEST_F(Chat, KeepsTheLineOfABrokenPicture)
{
  say("broken", R"("a")");
  say("cut", R"("b")");
  say("missing", R"("c")");
  say("good", R"("d")");
  send("a", 0, 0, "no picture");
  send("b", 0, 0, std::string("\xff\xd8\xff\xe0\x00\x10JFIF", 10));
  send("d", 160, 120);
  EXPECT_TRUE(until([&] {return widths().size() == 1;}));
  for (const char * line : {"broken", "cut", "missing", "good"}) {
    EXPECT_TRUE(text().contains(line)) << line;
  }
}

// Of many pictures the last 24 stay; the older ones become their line, and their memory is free.
TEST_F(Chat, KeepsOnlyTheLastPictures)
{
  const auto name = [](int i) {return "p" + std::to_string(i);};
  for (int i = 0; i < 30; ++i) {
    say("line " + name(i) + ".", "\"" + name(i) + "\"");
    send(name(i), 160 + i, (160 + i) * 3 / 4);
    ASSERT_TRUE(until([&] {
        const auto all = widths();
        return !all.empty() && all.back() == 160 + i;
      })) << i;
  }
  EXPECT_EQ(widths().size(), 24u);
  EXPECT_EQ(widths().front(), 166);
  for (int i = 0; i < 30; ++i) {
    EXPECT_TRUE(text().contains(QString::fromStdString("line " + name(i) + ".")));
    const auto kept = chat->document()->resource(
      QTextDocument::ImageResource, QUrl(QString::fromStdString("picture:" + name(i))));
    EXPECT_EQ(kept.isNull(), i < 6) << i;
  }
  EXPECT_EQ(chat->document()->blockCount(), 30);
}

// Start Qt and ROS, then run the tests.
int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  QApplication app(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}

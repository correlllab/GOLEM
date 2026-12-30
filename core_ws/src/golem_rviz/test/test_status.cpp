// Test when the engage button unlocks and how a log entry reads.
#include <gtest/gtest.h>

#include "golem_rviz/status.hpp"

using golem_rviz::engage_block;
using golem_rviz::Status;

// SAFETY: only a controller that waits for the operator, with a clear estop, may be engaged.
TEST(Status, EngagesOnlyAWaitingControllerWithAClearEstop)
{
  for (const char * waiting : {"holding", "waiting_confirm"}) {
    const QString pose = waiting == std::string("holding") ? "settled, max error 0.010 rad" : "";
    EXPECT_EQ(engage_block({waiting, "", true, true, false, pose}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", false, true, false, pose}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", true, false, false, pose}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", true, true, true, pose}), "") << waiting;
  }
  for (const char * other : {"", "ramping", "prepose", "running", "engaged", "faulted"}) {
    EXPECT_NE(engage_block({other, "", true, true, false, "settled"}), "") << other;
  }
  EXPECT_NE(engage_block(Status()), "");
}

// SAFETY: legs that did not reach the pre-pose, or have not said so, keep the button locked.
TEST(Status, EngagesTheLegsOnlyFromASettledPose)
{
  using golem_rviz::pose_note;
  // golem_control/lifecycle/supervisor.py's words
  const QString off = pose_note(
    "legs pre-posed (NOT SETTLED: max error 0.210 rad after 500 steps) — holding until");
  EXPECT_EQ(off, "NOT SETTLED: max error 0.210 rad after 500 steps");
  EXPECT_TRUE(engage_block({"holding", "", true, true, false, off}).contains("0.210"));
  EXPECT_NE(engage_block({"holding", "", true, true, false, ""}), "");
  const QString on = pose_note("legs pre-posed (settled, max error 0.010 rad) — holding; the");
  EXPECT_EQ(engage_block({"holding", "", true, true, false, on}), "");
  EXPECT_EQ(pose_note("releasing the elastic band: due"), "");
}

// The agent's text cannot bring its own markup, and an unreadable entry is still shown.
TEST(Status, ShowsLogEntriesAsText)
{
  const QString html = golem_rviz::log_html(R"({"kind": "text", "text": "<b>a</b>\nb"})");
  EXPECT_TRUE(html.contains("agent: ") && html.contains("&lt;b&gt;a&lt;/b&gt;<br>b"));
  const QString warning = golem_rviz::log_html(R"({"kind": "warning", "text": "w"})");
  EXPECT_TRUE(warning.contains("warning: ") && !warning.contains("error: "));
  EXPECT_TRUE(golem_rviz::log_html("no json").contains("no json"));
}

// An entry names its pictures; one without, or with something else there, has none.
TEST(Status, FindsAnEntrysPictures)
{
  using golem_rviz::picture_ids;
  EXPECT_EQ(picture_ids(R"({"kind": "result", "text": "look", "pictures": ["a", "", "b", 3]})"),
    QStringList({"a", "b"}));
  for (const char * none : {R"({"text": "x"})", R"({"text": "x", "pictures": "a"})", "no json"}) {
    EXPECT_TRUE(picture_ids(none).isEmpty()) << none;
  }
}

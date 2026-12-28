// Test when the engage button unlocks and how a log entry reads.
#include <gtest/gtest.h>

#include "golem_rviz/status.hpp"

using golem_rviz::engage_block;
using golem_rviz::Status;

// SAFETY: only a controller that waits for the operator, with a clear estop, may be engaged.
TEST(Status, EngagesOnlyAWaitingControllerWithAClearEstop)
{
  for (const char * waiting : {"holding", "waiting_confirm"}) {
    EXPECT_EQ(engage_block({waiting, "", true, true, false}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", false, true, false}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", true, false, false}), "") << waiting;
    EXPECT_NE(engage_block({waiting, "", true, true, true}), "") << waiting;
  }
  for (const char * other : {"", "ramping", "prepose", "running", "engaged", "faulted"}) {
    EXPECT_NE(engage_block({other, "", true, true, false}), "") << other;
  }
  EXPECT_NE(engage_block(Status()), "");
}

// The agent's text cannot bring its own markup, and an unreadable entry is still shown.
TEST(Status, ShowsLogEntriesAsText)
{
  const QString html = golem_rviz::log_html(R"({"kind": "text", "text": "<b>a</b>\nb"})");
  EXPECT_TRUE(html.contains("agent: ") && html.contains("&lt;b&gt;a&lt;/b&gt;<br>b"));
  EXPECT_TRUE(golem_rviz::log_html("no json").contains("no json"));
}

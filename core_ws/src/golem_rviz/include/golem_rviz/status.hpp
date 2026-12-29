// Decide what the operator panel shows and allows; no ROS and no widgets.
#ifndef GOLEM_RVIZ__STATUS_HPP_
#define GOLEM_RVIZ__STATUS_HPP_

#include <QString>
#include <QStringList>

namespace golem_rviz
{

// What the panel knows of the robot.
struct Status
{
  // golem_control's /control/state; empty while no controller publishes it
  QString controller;
  // golem_control's /control/active_policy
  QString policy;
  // whether both estop topics have spoken within the last second
  bool estop_heard = false;
  bool estop_plugged_in = false;
  bool estop_triggered = true;
  // what the leg controller says of the pose it holds (pose_note); empty while it said nothing
  QString pose;
};

// Return the estop's state in a few words.
QString estop_text(const Status & status);

// Return what the leg controller's log line says of its pre-pose ("settled, ..." or "NOT SETTLED:
// ..."), or an empty string for any other line.
QString pose_note(const QString & line);

// Return why the operator may not engage now, or an empty string.
// SAFETY: engaging starts the policy on the legs. Whatever is unknown counts as not ready.
QString engage_block(const Status & status);

// Return one entry of golem_agent's /agent/log (JSON: kind, text) as an HTML line.
// The text is escaped; an entry that cannot be read is shown as it came.
QString log_html(const QString & entry);

// Return the ids of the pictures (/agent/picture) that belong to an entry of /agent/log.
QStringList picture_ids(const QString & entry);

}  // namespace golem_rviz

#endif  // GOLEM_RVIZ__STATUS_HPP_

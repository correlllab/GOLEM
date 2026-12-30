// Decide what the operator panel shows and allows.
#include "golem_rviz/status.hpp"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QRegularExpression>

namespace golem_rviz
{

// Return the estop's state in a few words.
QString estop_text(const Status & status)
{
  if (!status.estop_heard) {
    return "not heard";
  }
  if (!status.estop_plugged_in) {
    return "not connected";
  }
  return status.estop_triggered ? "PRESSED" : "clear";
}

// Return what the leg controller's log line says of its pre-pose.
QString pose_note(const QString & line)
{
  // golem_control's supervisor.py: as it starts to hold the pose, and every 5 s once ready
  static const QRegularExpression held("^legs pre-posed \\(([^)]*)\\)");
  return held.match(line).captured(1);
}

// Return why the operator may not engage now, or an empty string.
QString engage_block(const Status & status)
{
  if (status.controller.isEmpty()) {
    return "no controller is running";
  }
  // the leg controller and the whole-body controller name the same phase differently
  if (status.controller != "holding" && status.controller != "waiting_confirm") {
    return "the controller is " + status.controller;
  }
  // SAFETY: the leg controller holds, and takes a confirm, also from a pose it did not reach, and
  // says so only in its log. The whole-body controller waits only once it is settled.
  if (status.controller == "holding" && !status.pose.startsWith("settled")) {
    return status.pose.isEmpty() ? "the leg controller has not said that the pose is settled" :
           "the legs are not in the start pose: " + status.pose;
  }
  const QString estop = estop_text(status);
  return estop == "clear" ? QString() : "the estop is " + estop;
}

// Return one entry of /agent/log as an HTML line.
QString log_html(const QString & entry)
{
  // kind -> {what stands before the text, colour}
  static const QMap<QString, QPair<QString, QString>> kinds = {
    {"prompt", {"you: ", "#1565c0"}}, {"text", {"agent: ", "#000000"}},
    {"tool", {"tool: ", "#6a1b9a"}}, {"result", {"result: ", "#616161"}},
    {"warning", {"warning: ", "#e65100"}}, {"error", {"error: ", "#c62828"}},
    {"note", {"", "#2e7d32"}}};
  const QJsonObject json = QJsonDocument::fromJson(entry.toUtf8()).object();
  const bool known = json["text"].isString();
  const auto style = kinds.value(json["kind"].toString(), {"", "#000000"});
  const QString text = known ? json["text"].toString() : entry;
  return QString("<span style=\"color:%1; white-space:pre-wrap\"><b>%2</b>%3</span>")
         .arg(style.second, style.first, text.toHtmlEscaped().replace("\n", "<br>"));
}

// Return the ids of the pictures that belong to an entry of /agent/log.
QStringList picture_ids(const QString & entry)
{
  QStringList ids;
  const QJsonArray pictures =
    QJsonDocument::fromJson(entry.toUtf8()).object()["pictures"].toArray();
  for (const auto & id : pictures) {
    if (!id.toString().isEmpty()) {
      ids << id.toString();
    }
  }
  return ids;
}

}  // namespace golem_rviz

# golem_rviz

## Purpose and dependencies

The operator's RViz panel for the H1-2, in the sim and on the real robot. It shows the robot's
state, replaces the `ros2 service call` that engages the controllers, confirms the workspace,
stops a motion and talks to the agent. It needs RViz 2 and Qt 5; each button needs the node it
calls, and says so when that is missing.

## Build and launch

```bash
cd /home/code/core_ws
colcon build --symlink-install --packages-select golem_rviz golem_bringup
source install/setup.bash
```

`golem_bringup`'s `rviz/h12/main.rviz` shows the panel at the bottom. In another RViz window add
it with Panels, Add New Panel, `golem_rviz/OperatorPanel`.

## Public interfaces

| Part | What it uses |
|---|---|
| Status line | `/control/state`, `/control/active_policy`, `/estop/triggered`, `/estop/plugged_in`, `/workspace/state`, `/agent/state`, the agent's model and effort from `/agent/model`, and the warnings of `start_checks` from `/rosout` |
| Confirm engage | `/control/confirm_engage`. Unlocked only while the controller waits for it (`waiting_confirm`, or `holding` with a settled pose) and the estop is connected and clear; the tooltip says what is missing |
| Confirm workspace | `/workspace/confirm`, for the polygon drawn in RViz ([golem_slam](../golem_slam/README.md#workspace-polygon)) |
| Stop motion | `/agent/stop`, then a cancel of every goal of every motion action, and 1 s of zero velocity on `/cmd_vel` |
| Chat | `/agent/prompt`, `/agent/log`, and `/agent/picture` for the pictures the agent got: each under its line, at the chat's width. The last 24 stay; an older, broken or missing one leaves its line |

## Configuration

None. The panel saves only its name in the RViz config.

## Safety and limitations

- **Stop motion is not an emergency stop.** It asks nodes to stop, and a skill can take seconds
  to end. Keep the estop in hand.
- Confirm engage starts the policy on the legs. The controller checks again and may refuse; its
  answer appears beside the buttons.
- The leg controller says only in its log whether it reached the start pose, so the panel reads
  `legs pre-posed (...)` from `/rosout`. Until it hears `settled` the button stays locked, and
  `NOT SETTLED` is shown in red.
- What the operator types can move the robot: the agent does not ask before a motion.
- The panel does not show the elastic band and does not release a latched estop.

## Testing and troubleshooting

```bash
colcon test --packages-select golem_rviz --event-handlers console_direct+
```

The tests run without a display on DDS domain 96, against fake services. RViz says `failed to
load` in the panel's place when the workspace it was started from was not built or sourced.

# golem_agent

## Purpose and dependencies

The `agent` node is the robot as an agent sees it: the newest message of every useful data
source, and clients for the skills, the arms, the hands, Nav2, the vision models and the
memory. It decides nothing and moves nothing by itself. Agent code uses `AgentNode` in its
own process, or a terminal agent (`claude`, `agy`, `codex`) uses its MCP tools, on the login of
your subscription and without an API key. Both robots are supported. It talks to a running bringup; what that does not
start is refused as `no server`.

## Build and launch

In the `ros` container, with a bringup running on the same domain:

```bash
cd /home/code/core_ws
colcon build --symlink-install --packages-up-to golem_agent
source install/setup.bash
ros2 launch golem_agent agent.launch.py use_sim_time:=true robot:=h12
```

With `agent:=claude` it also runs Claude for the prompts on `/agent/prompt`
([Talk to it over ROS](#talk-to-it-over-ros)).

It is ready when it logs `receiving every stream`, or names only streams you do not run.
The H1-2's robot-side bringups start it with `agent:=claude`; pass them `agent:=none` before
starting it by hand. The node starts its MCP server on `http://127.0.0.1:8765/mcp`; without the
`mcp` Python package, an `ros` image built before it was added, rebuild the image or pass
`mcp:=false`.

Then, on the same computer but outside the container:

```bash
core_ws/src/golem_agent/scripts/golem_cli.sh claude                      # chat
core_ws/src/golem_agent/scripts/golem_cli.sh agy --yes -p 'Step 0.2 m left'   # once, sim only
```

A chat asks before every motion. `--yes` does not, and is refused on domain 0 (the chat's own option is not). A one-shot
run without `--yes` can look but not move. `golem_cli.sh` unsets `ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY` and `GOOGLE_API_KEY` before starting the CLI so it always uses
the logged-in subscription account.

### Talk to it over ROS

`agent:=claude` starts the `agent_chat` node. Log Claude in once on that computer (`claude`,
then `/login`), as the user that runs the launch.

```bash
ros2 topic pub --once /agent/prompt std_msgs/msg/String "{data: 'what do you see?'}"
ros2 topic echo /agent/log --qos-durability transient_local
ros2 service call /agent/stop std_srvs/srv/Trigger
```

**Nobody is asked before a motion, on the real robot either** (`golem_cli.sh --unattended`,
which only the chat uses). Keep the estop in hand. A prompt during a turn is refused, not queued.
`/agent/stop` ends the turn, then cancels what the agent moved; it is not an emergency stop.

## Public interfaces

[interfaces.py](golem_agent/interfaces.py) is the list of names, topics and types.

| Member of `AgentNode` | What it gives |
|---|---|
| `latest[name]`, `age(name)` | newest message of a stream (None before the first) and the s since it came: odometry, cameras, detections, maps, plan, workspace, hand poses, grippers, heartbeat, estop |
| `joints[name]` | (rad, rad/s) of every joint |
| `robot_pose(frame='map')` | the base's `TransformStamped`, or None |
| `available()` | which actions and services are up |
| `send_goal(name, goal)` | a `GoalCall`: `feedback`, `done()`, `wait(s)`, `result`, `succeeded`, `error`, `cancel()` |
| `call(name, request)` | a service's rclpy future |
| `cancel_motion()`, `halt_reason()` | stop the running motion; why none may start |

| Topic or service | What it is |
|---|---|
| `/agent/cancel_motion` (Trigger) | cancel the agent's motion; succeeds once none runs, so call it until then |
| `/agent/prompt`, `/agent/log`, `/agent/picture`, `/agent/state`, `/agent/model`, `/agent/stop` | the chat; [chat.py](golem_agent/chat.py) has types and formats |

The MCP tools are the methods of [tools.py](golem_agent/tools.py) that
[toolnames.py](golem_agent/toolnames.py) lists; a tool's docstring is what the model reads. A
motion returns a `goal_id` at once and `wait_goal` follows it. `look` numbers its pictures, and
`point_at` boxes an object in one: `golem_skills` then knows which object the name means. `look`
can also draw TF frames into its picture (`annotated`), as they stood when it was taken, and
objects that `locate` gave a direction. `get_object_pose` converts such an object's pose into a
hand's or the robot's frame; no object becomes a TF frame. `list_topics`, `topic_info`,
`topic_hz` and `topic_echo` inspect any topic like `ros2 topic` does ([topics.py](golem_agent/topics.py)),
one at a time and for seconds only; `topic_echo` refuses what only a simulator knows. `give_feedback` appends the agent's
remarks on the stack to `core_ws/logs/agent_feedback.md` (git-ignored, written as root:
delete it from inside the container). The vision models, saved places and
grip force are only in the Python interface.

```python
grasp = agent.send_goal('grasp', SkillGrasp.Goal(target_object='mug'))   # may raise Refused
grasp.wait(300.0)                             # in the agent's thread, never in a callback
if grasp.succeeded:                           # the hand holds the mug until place opens it
    place = agent.send_goal('place', SkillPlace.Goal(place_target='sink'))
```

## Configuration

The launch arguments; see `ros2 launch golem_agent agent.launch.py --show-args`. The chat runs the
login's default model at the effort set in [chat.py](golem_agent/chat.py) (`EFFORT`).

## Safety and limitations

- **A goal moves the robot.** On domain 0 follow [hardware startup](../../../docs/RUNNING.md#real-robot).
- The agent can read topics but has no tool that publishes to one; do not add one.
- There is no low-level command, `/cmd_vel` or operator gate (leg engagement, elastic band,
  workspace confirmation) to call. Keep new ones out of `interfaces.py`.
- A motion goal needs a live `/safety/heartbeat` and is canceled when it stops or the node
  exits. After a false beat restart the node. A cancel is not an emergency stop.
- One motion goal runs at a time, and the hands' services wait for it too. Hand services need
  no heartbeat, so a hand can let go after an estop.
- Direct Nav2 goals and exploring need a [confirmed workspace](../golem_slam/README.md#workspace-polygon).
- A walk leaves the arms as they are, and does not start with a hand over a table or shelf:
  step back first.
- A hand goal goes straight to its target, without a check for obstacles or the leg balance
  guard that the skills keep. It may be 0.10 m and 0.35 rad from the measured pose at most:
  look first, and prefer a skill.
- **Connect a terminal agent only with `golem_cli.sh`.** It takes away the agent's shell, file and
  web tools. An agent that keeps its shell can publish to `/lowcmd` past every check here.
- Any program on this computer can call the MCP server. Never forward its port.
- A motion that a tool started is canceled after `mcp_lease_sec` (30 s) without a tool call, so an
  approval left waiting that long can end one. The model takes seconds per decision: it
  is no substitute for the operator's estop.
- **Whoever can publish on the robot's domain can prompt the agent**, as they could publish
  `/cmd_vel`. The tool server itself answers this computer only.
- With the split leg controller the H1-2 tips backwards when it places or looks with a block in the
  other hand, and it moves forward up to 0.25 m while it turns, so its hip, knee or arm can hit a table
  nearer than 0.33 m. The agent is not told so, and
  nothing prevents it: the operator has to watch for both.
- The chat runs Claude alone; `agy` and `codex` work only in a terminal.
- Codex has not been tried with the robot's tools. An organization can switch MCP servers off for it;
  the script then says so, and only its admin can allow this one. Codex also keeps some
  built-in tools (`apply_patch`, subagents), in a read-only sandbox.
- `odometry` is the lidar's own frame, upside down on the H1-2. Use `robot_pose()`.
- `look` draws a frame even where something hides it, and is only as right as the camera's mount and
  `camera_info` are.
- Data does not expire by itself: check `age()`, and the stamp of `robot_pose()`.

## Testing and troubleshooting

In the `ros` container, after building:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_agent --event-handlers console_direct+
colcon test-result --verbose --test-result-base build/golem_agent
```

The tests use fake servers on DDS domain 95 and pass with no failures; the copyright check
is skipped. A `nothing from <topic>` warning names a silent stream: check its node with
`ros2 topic info -v <topic>`.

# Common commands

## Purpose and dependencies

Use these H1-2 examples one at a time. Start with the standard RoboCasa
bringup, active arm and leg controllers and a dedicated nonzero DDS domain.
Manipulation needs the model servers, cameras and grippers. Navigation
requires FAST-LIO, SLAM and Nav2.

## Build and launch

Follow [setup](../../../docs/SETUP.md) and [bringup](../../../docs/RUNNING.md).
Open another terminal with `docker exec -it golem_ros bash`. In that shell:

```bash
source /opt/ros/humble/setup.bash
source /home/code/core_ws/install/setup.bash
ros2 topic echo /safety/heartbeat --once
ros2 action list -t
```

Verify a true heartbeat, completed startup and stable stance. Check each
goal’s result before the next.
For the separate whole-body policy use [golem_control](../golem_control/README.md).

## Public interfaces

### Step

Walk relative to the starting base frame. Positive x is forward, y is left
and yaw is counterclockwise. Stop competing velocity publishers and leave
Nav2 idle. Check the path and mapped edge before moving. A step over 0.5 m (0.7 m
with the whole-body policy) or 1 rad is refused. Send several short ones.
The arms stay where they are, with what they hold. A step is refused when the body,
an arm or a held object would come into anything mapped at its height. If something
in a hand keeps the robot from stepping back, raise that hand first. The base
drifts while it moves: a turn over 0.4 rad needs 0.32 m of free room to every side, a step to
the side 0.15 m ahead. Near a table step back first. Smaller turns are not held to that room,
and may bring the hips to a table less than 0.4 m ahead.

```bash
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dy: 0.2}" --feedback
```

One skill runs at a time. A goal sent meanwhile is accepted and aborted at once with
`busy: <skill> is running`; after a cancel, wait for the result before the next goal.
Read `outcome`, `message` and `moved_dx`, `moved_dy`, `moved_dyaw`. A step can
be shortened. Stop arm work on `UNSTEADY`. Check actual pose after `OVERSHOT`.

### Locate and reset memory

Locating an object can move the arms to aim the hand cameras. Keep the
workspace clear. The result reports the camera, pelvis-frame position and
whether it is anchored in `camera_init`.

```bash
ros2 action send_goal /skill/locate custom_ros_messages/action/SkillLocate \
  "{target_object: 'red block'}" --feedback
```

Between episodes, `ros2 service call /golem_skills/reset_memory std_srvs/srv/Trigger`
clears object and hold records without opening the grippers. It refuses
while a skill is active. Restarting the skills node also clears memory.

### Push, pull or turn with one hand

`/skill/apply_wrench` raises a force (at most 20 N) or a torque (at most 2 N·m) at one hand
until it is reached, holds it for `hold_time` and lets go. The feet stay. Bring the hand to
the thing first: it moves at most `max_way` (5 cm by default). `frame_id` is required and says
whose axes the wrench is in; it always acts at the hand's pinch point.

```bash
ros2 action send_goal /skill/apply_wrench custom_ros_messages/action/SkillApplyWrench \
  "{arm: right, wrench: {header: {frame_id: pelvis}, wrench: {force: {x: 10.0}}}, hold_time: {sec: 2}}" \
  --feedback
```

**A pull or a push can tip the robot, and pulling does it sooner.** The skill refuses on the
real robot: it is tried in the simulator only. It needs `golem_safety`'s wrench estimate, so it
refuses on the G1. It lets go once the robot has moved 5 cm from where the push began. The
estimate takes any other touch of the hand or the arm for part of the push. Read `outcome` and
`message`: after `ESTIMATE_LOST` or a message with `SAFETY`, the hand may still press.

### Draw the arms in for a narrow way

`/skill/tuck_arms` brings both hands before the chest, so that the robot is hardly wider than its
body to Nav2 (H1-2 in the simulator: about 0.68 m, 0.76 m with a 5 cm block in a hand, 0.92 m at
'prep'). It takes 5 to 15 s: the hands may go a little apart and back, which brings the elbows in.
No walk does it by itself: call it before a narrow place, not in it, where the arms may have no room
to come in all the way, and when a walk is refused because an arm is over something.

```bash
ros2 action send_goal /skill/tuck_arms custom_ros_messages/action/SkillTuckArms \
  "{timeout: {sec: 90}}" --feedback
```

The arms go by a planned path, or not at all. A hand that holds something stays closed; what does
not fit before the chest is left where it is, and the message says so. It needs `golem_slam` for the
width, and refuses on the G1. **Unmeasured on the real H1-2.**

### Navigate to a remembered object

`/skill/navigate` looks for the object with the head camera. If it is not in
view, the robot searches: it walks with Nav2 to where the
[object memory](../golem_object_memory/README.md) last saw the object and looks
again, then explores until the object is in view. If that place is outside the
polygon, it looks towards it from inside where it can get a similar view. It can
end out of arm's reach.
The arms move to the prep posture first: keep them and the robot's path clear.

**The robot walks only inside a [confirmed workspace polygon](../golem_slam/README.md#workspace-polygon).**
Without one the skill fails after its first look.

```bash
ros2 action send_goal /skill/navigate custom_ros_messages/action/SkillNavigate \
  "{target_object: 'yellow block', explore_timeout: {sec: 300, nanosec: 0}}" --feedback
```

Nav2 runs with the robot's launch, and `embedding_server` and `object_memory` with
`h12_desktop.launch.py` (`use_memory:=false` leaves both out). A failed search says what ended it:

- everything reachable in the workspace has been observed
- the explore limit was reached: `explore_timeout` in the goal, or the skills
  node's parameter of that name (default 600 s) when the goal leaves it 0
- the goal's own `timeout` ran out, which bounds the whole skill
- a cancel, a lost safety heartbeat or a workspace no longer in force

`memory_navigate` (default false) lets `/skill/grasp`
search the same way when its object is not in view. `memory_min_score` drops
weak matches and `memory_max_views` bounds the remembered places visited.

### Grasp

Select the part to grasp, for example a screwdriver handle. Set `arm` to
`left`, `right` or an empty string for automatic selection. `top_down`
overrides the synthesis method. `visual_servo` requires the hand camera.

```bash
# left arm, tabletop object
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'mug', arm: 'left', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

The skill checks the grip and attempts a lift. Read the result for a short
lift or lost object. Verify the measured pose before commanding more motion.

### Place an object already held

To pick and place, send `/skill/grasp`, read its result, then send
`/skill/place`. The hand keeps its grip between the two, and `/skill/step` may
move the robot in between. `/skill/place` refuses while the last grasp's object
was not lifted.

```bash
# set what a hand holds down on the purple block; the skill finds the holding hand
ros2 action send_goal /skill/place custom_ros_messages/action/SkillPlace \
  "{place_target: 'purple block', timeout: {sec: 120, nanosec: 0}}" --feedback
```

For set-down, leave `height` at zero. This needs the held object’s bottom
recorded during grasp. Without that geometry the fallback can drop the
object. A positive `height` requests a drop with the finger contact point
that many metres above the target. Check the reported verification and
retreat status. A failed verification can follow a successful release.

### Grasp-frame targets

Inspect `/left_grasp_frame_pose` and `/right_grasp_frame_pose` before
choosing an absolute pose. An omitted arm retains its target. Both
`upper_control_node` (split) and `whole_body_control_node` in `golem_control`
serve the exact same direct pose-tracking `/grasp_frame_target` contract,
resolving non-`pelvis` TF frames once (collision-free path planning lives in
`golem_ompl` and is called by `golem_skills`). See
[golem_control](../golem_control/README.md).

```bash
# right grasp frame to a point in front of the robot, the wrist level (pelvis frame)
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis},
            pose: {position: {x: 0.40, y: -0.25, z: 0.10},
                   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}},
    timeout: {sec: 30}}" \
  --feedback
```

For interactive goals, run `ros2 run golem_bringup grasp_frame_target_gui`
with a display. Use Sync to measured before adjusting position in metres
or orientation in degrees. Goals are sent directly to `/grasp_frame_target`
without obstacle planning, so keep the workspace clear. On the H1-2, Randomize
left, right and both load a random pose within the arms' reach, which can be
behind or beside the robot. They leave the ticks as they are, turn live sending
off and send nothing until you click Send, which sends only the ticked arms.
Only the goal is checked for self-collision, not the way to it. Goals sent while
one runs wait their turn; Cancel ends all of them.

### Frontier exploration

Start with navigation active and no competing operator stream. Follow the
[navigation demo](../../../docs/NAVIGATION_DEMO.md) for map and goal checks.

```bash
ros2 action send_goal /skill/frontier_explore custom_ros_messages/action/SkillFrontierExplore \
  "{min_frontier_cells: 6, blacklist_radius: 0.4, min_goal_distance: 0.3, goal_timeout: 120.0, timeout: {sec: 300, nanosec: 0}}" \
  --feedback
```

## Configuration

Use `ros2 interface show custom_ros_messages/action/SkillGrasp` or the
corresponding type from `ros2 action list -t` for fields and units.
Inspect `ros2 param describe /golem_skills grasp_method` before changing
the method. The next goal uses the new value.

**Timeouts depend on the skill.** A zero or omitted deadline lets `grasp`
and `place` run until completion, cancellation or failure.
`step` calculates a deadline from the motion. `frontier_explore` uses the
node’s `default_timeout`. Supply a positive duration for an explicit deadline.
Check the action result after cancellation. If acceptance times out, the
client requests cancellation on a late acceptance. Verify that motion has
stopped before retrying. Cancellation can be refused or arrive too late.

## Safety and limitations

**Domain 0 commands hardware.** Coordinate with the operator and follow
[hardware startup](../../../docs/RUNNING.md#real-robot). Use the gantry,
verify the physical estop and starting pose before enabling pre-pose motion.
Do not confirm unexpected movement or `NOT SETTLED`. Confirm separately
only with feet loaded and the operator ready. A silent leg controller can
leave the last targets active. A canceled action is not an emergency stop.

Run `h12_desktop.launch.py` for navigation, perception and skills. Beside `h12_real.launch.py` add
`nav_cmd_vel_topic:=/cmd_vel`. It starts `golem_skills` and the model servers:
don't start another `golem_skills` by hand, or two nodes answer the same goals.
The hand cameras start with the robot's launch.

Its `start check:` lines name the policy the robot runs and say when the
robot's clock is off, the arm planner is missing, or a camera is lost, silent
or slow. They stop nothing and don't see an image lost on the network, so read
them before the first goal and still check the images.

Under `lmg_real.launch.py` `/skill/step` uses the settings measured for the policy the
robot runs, in simulation only, so try it on the gantry first. A policy without measured
settings is refused.

After an estop restart the desktop launch as well as the robot: `golem_skills`
refuses every arm move until then.

Wait for the arm server, grippers and model services. Never send example
coordinates blindly to hardware.

## Testing and troubleshooting

- Check both [closed-loop tests](../../../tests/sim/README.md) for arm motion
  while walking. Use [Blocks](../../../tests/blocks/README.md) for manipulation
  with simulated masks. Check every action result as well as the test exit code.
- Missing arm action — inspect [golem_control](../golem_control/README.md).
- No heartbeat or a latch — inspect [safety events](../golem_safety/README.md#testing-and-troubleshooting)
  and restart the whole bringup after resolving the cause.
- Detection or grip failure — check visibility, target description, selected
  arm and actual gripper state before attempting another goal.

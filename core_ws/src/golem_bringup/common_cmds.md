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
goal’s result before the next. A registered endpoint can still be a stub.
For the separate whole-body policy use [LMG startup](../lmg_deploy/README.md#running-in-the-sim).

## Public interfaces

### Step

Walk relative to the starting base frame. Positive x is forward, y is left
and yaw is counterclockwise. Stop competing velocity publishers and leave
Nav2 idle. Check the path and mapped edge before moving. A step over 0.5 m (0.7 m
with the whole-body policy) or 1 rad is refused. Send several short ones.

```bash
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dy: 0.2}" --feedback
```

Wait for the active step to finish. Overlapping step requests are rejected.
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

Start Nav2, `embedding_server` and `object_memory` first. No bringup starts
the last two. A failed search says what ended it:

- everything reachable in the workspace has been observed
- the explore limit was reached: `explore_timeout` in the goal, or the skills
  node's parameter of that name (default 600 s) when the goal leaves it 0
- the goal's own `timeout` ran out, which bounds the whole skill
- a cancel, a lost safety heartbeat or a workspace no longer in force

`memory_navigate` (default false) lets `/skill/grasp` and `/skill/pick_place`
search the same way when their object is not in view. `memory_min_score` drops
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

### Pick and place

Use this for a new pick followed by release above the destination. The skill
detects the destination first. Budget time for detection, grasp and release.
The inner grasp budget reserves 60 s for placement with a 10 s minimum for
the grasp. The outer timeout still applies.

```bash
ros2 action send_goal /skill/pick_place custom_ros_messages/action/SkillPickPlace \
  "{target_object: 'mug', place_target: 'sink', arm: 'right', timeout: {sec: 300, nanosec: 0}}" \
  --feedback
```

### Place an object already held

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
`golem_upper_ik` and `lmg_deploy` serve the same direct pose-tracking
`/grasp_frame_target` contract, resolving non-`pelvis` TF frames once
(collision-free path planning lives in `golem_ompl` and is called by
`golem_skills`). See
[upper IK](../golem_upper_ik/README.md#grasp-frame-targets) and
[LMG](../lmg_deploy/README.md).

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
without obstacle planning, so keep the workspace clear. On the H1-2,
Sample left, Sample right and Sample both load a random goal from the policy's
training distribution, crouching goals included, and leave the arms' ticks as
they are. They turn live sending off and send nothing until you click Send,
which sends only the ticked arms. Sample both checks that the arms clear each
other at the goal. Goals sent while one runs wait their turn; Cancel ends all of them.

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

**Timeouts depend on the skill.** A zero or omitted deadline lets `grasp`,
`pick_place` and `place` run until completion, cancellation or failure.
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

Run `h12_real_desktop.launch.py` for perception and skills, with the same
command whatever runs onboard. It starts `golem_skills` and the model servers:
don't start another `golem_skills` by hand, or two nodes answer the same goals.
The hand cameras start with it when they are plugged into that computer.

Its `start check:` lines name the policy the robot runs and say when the
robot's clock is off, the arm planner is missing, or a camera is lost, silent
or slow. They stop nothing and don't see an image lost on the network, so read
them before the first goal and still check the images.

Under `lmg_real.launch.py` consider `step_gait:=lmg_deploy`: the default step
settings were measured for the ALMI legs. The policy's own were measured in
simulation only, so try `/skill/step` on the gantry first.

After an estop restart the desktop launch as well as the robot: `golem_skills`
refuses every arm move until then.

Wait for the arm server, grippers and model services. Never send example
coordinates blindly to hardware.

## Testing and troubleshooting

- Check both [closed-loop tests](../../../tests/sim/README.md) for arm motion
  while walking. Use [Blocks](../../../tests/blocks/README.md) for manipulation
  with simulated masks. Check every action result as well as the test exit code.
- Missing arm action — inspect [startup and pairing](../golem_upper_ik/README.md#behavior).
- No heartbeat or a latch — inspect [safety events](../golem_safety/README.md#testing-and-troubleshooting)
  and restart the whole bringup after resolving the cause.
- Detection or grip failure — check visibility, target description, selected
  arm and actual gripper state before attempting another goal.

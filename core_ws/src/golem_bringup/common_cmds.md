# Common commands

Handy `ros2 action send_goal` snippets for driving the H1-2 stack. Run these
from a shell **inside `golem_ros`** with the workspace sourced:

```bash
docker exec -it golem_ros /bin/bash
source /opt/ros/humble/setup.bash
source /home/code/core_ws/install/setup.bash
```

Quick sanity checks:

```bash
ros2 topic hz /lowstate          # sim/robot is alive and publishing state
ros2 action list | grep -E 'skill|grasp_frame_target'
```

**Arms from sliders:** `ros2 run golem_bringup grasp_frame_target_gui` (needs the
container's display) opens GraspFrameTargetGUI: per arm, x/y/z (m) and roll/pitch/yaw
(deg) of its grasp frame in `pelvis`, each a slider with a number field for an exact
value, starting at the measured pose (`--ros-args -p robot:=g1` for the G1). Tick the arms to
move, then Send, or tick "send on slider release or Enter"; Cancel ends the goal in flight.
Home sets the controls to the `home` posture's pose, Sync to measured to the arms' measured
pose. Goals are planned (golem_ompl) by default, with a 120 s timeout covering the planning.

**Timeouts:** every `/skill/*` goal takes a `timeout` Duration. **Omit it (or send
zero) and the skill runs to completion** — it then ends only by finishing,
failing, or being canceled, never on a clock. Give a non-zero `timeout` when you
actually want a bound. Ctrl-C on `send_goal` cancels the in-flight goal.

---

## Real robot: pick up a screwdriver by its handle

Two machines on `ROS_DOMAIN_ID=0`, run natively (no Docker). Every terminal on
both machines first runs:

```bash
export ROS_DOMAIN_ID=0
source ~/GOLEM/core_ws/install/setup.bash
```

**1. Onboard PC — launch** (robot on the gantry, legs hanging free):

```bash
ros2 launch golem_bringup h12_real_robot.launch.py start_position_verified:=true
```

The leg node logs `loaded run config .../config/h12/real.yaml and policy
.../config/h12/policies/almi.yaml`, then `waiting to pre-pose the legs: no
/safety/heartbeat yet`, ramps the legs into the ALMI crouch, then holds and logs
`legs pre-posed (settled, max error ... rad) — holding until the operator
confirms`. If it reports `NOT SETTLED` or the legs jump, Ctrl-C and do not
engage. The confirm is accepted only once the node logs `legs pre-posed (...) —
holding; the policy may start` (every 5 s): 1 s of steady `/lowstate` and the
arm controller commanding; until then it logs `the policy waits: <reason>`.

Two start-up failures to watch for in this terminal:

- **The estop box must be connected before `safety_node` starts.**
  `estop_node` starts at once and `safety_node` (`golem_safety`) 3 s later
  (`safety_delay`). `estop_node` publishes nothing until its first attempt to
  connect ends, and while it is not connected it publishes unplugged and
  triggered. A `safety_node` that sees that, because the first attempt failed
  and no retry had connected by then, or the attempt outlasted the 3 s and then
  failed, latches its estop until restart (`estop_command_written` with the
  reason `External estop triggered`). Other serial devices, such as the gripper
  boards, lengthen the attempt. Restart the whole bringup. An attempt that
  outlasts the 3 s and then connects only delays the start: `safety_node`
  publishes no `/safety/heartbeat` before the first estop sample (and a
  `/lowstate` reporting `mode_machine` 6), so the leg node keeps logging
  `waiting to pre-pose the legs: no /safety/heartbeat yet` and the legs stay at
  zero gain until then.
- **The arms start only once `golem_safety` relays them.** `frame_task_server`
  (`golem_upper_ik`) holds the arms where they are until it sees its commands
  on `/lowcmd`. If that has not happened within 30 s
  (`controller.startup_timeout`), it exits with an error that lists what
  `golem_safety` waits for: `/lowstate` reporting `mode_machine` 6, a first
  estop sample, the paired safety config, no estop latched. Meanwhile
  `safety_node` logs `engage_refused` with the reason, at most once a second.
  The rest of the bringup keeps running, without `/grasp_frame_target`.

The leg controller's input is held like any other: if it crashes or stops,
`golem_safety` keeps relaying its last leg command and only reports it
(`input_quiet` after `relax_safety_split`'s `stale.lower_seconds`, 0.2 s), so the
legs stay on their last target until `golem_safety`'s estop latches or the
bringup stops. Its estop latches on a `/lowstate` joint past `limits.estop` (a
fall can drive one there) or on the hardware estop (triggered, unplugged, or no
sample for 0.5 s), and then writes 50 zero-gain commands and goes silent.

**2. Onboard PC, second terminal — engage** (feet loaded, gantry slack):

```bash
ros2 service call /lowerbody/confirm_engage std_srvs/srv/Trigger
```

A refused confirm answers `refused: ...` with the reason; the leg node logs
`policy started` when it takes the legs. To run another H1-2 policy, launch
with `policy:=fame` or `policy:=walk`. FAME's height command is
`/lowerbody/height` (`std_msgs/Float32`, in the policy's own units):

```bash
ros2 topic pub --once /lowerbody/height std_msgs/msg/Float32 "{data: 0.9}"
```

The IMU trim is live (deg, within ±15; `real.yaml`'s `imu_trim_deg` seeds it):

```bash
ros2 param set /lowerbody_controller_node imu_trim_pitch_deg -2.0
```

**3. Desktop — perception and skills:**

```bash
ros2 launch golem_bringup h12_real_desktop.launch.py
# add use_hand_cameras:=true when the grasp uses visual_servo
```

Wait for `golem_skills` to report ready; it looks for `/grasp_frame_target`, the
grippers and the model servers on startup.

**4. Grasp.** Lay the screwdriver flat in reach of the arm, shaft pointing
straight away from the robot. `top_down` closes the fingers along a horizontal axis
(pelvis ±Y, or turned up to 45° about the vertical) whatever the object's
orientation, so this puts them across the handle. Name
the **handle**, not the tool: the grasp lands on the centroid of what Gemini +
SAM segment, and for the whole screwdriver that sits near the handle–shaft
joint. Pick an arm whose gripper node is running (`ros2 node list | grep
gripper`).

```bash
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'screwdriver handle', arm: 'right', top_down: false, timeout: {sec: 180, nanosec: 0}}" \
  --feedback
```

Drop `top_down: true` to try the heuristic side approaches instead.

**5. Lift.** The grasp skill closes the gripper and stops. Raise the hand
straight up from where it closed with a `/grasp_frame_target` goal 5 cm above
the right grasp frame's measured pose. The action takes absolute targets in
the `pelvis` frame, so read the pose first and send it back with `z` raised
and the orientation kept (an arm without a target, here the left, stays where
it is; use `left` for the left arm):

```bash
ros2 topic echo --once /right_grasp_frame_pose
# copy position and orientation, add 0.05 to position.z:
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis},
            pose: {position: {x: X, y: Y, z: Z_PLUS_0_05},
                   orientation: {x: QX, y: QY, z: QZ, w: QW}}},
    timeout: {sec: 5}}" \
  --feedback
```

Then carry the handle back by raising both arms to the grasp skill's `prep`
posture (its pinch-frame poses in `golem_skills/robots.py`), planned:

```bash
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{left: {header: {frame_id: pelvis},
           pose: {position: {x: 0.2498, y: 0.2810, z: 0.1802},
                  orientation: {x: 0.1638, y: 0.0037, z: -0.0282, w: 0.9861}}},
    right: {header: {frame_id: pelvis},
            pose: {position: {x: 0.2498, y: -0.2810, z: 0.1802},
                   orientation: {x: -0.1638, y: 0.0037, z: 0.0282, w: 0.9861}}},
    plan: true, timeout: {sec: 30}}" \
  --feedback
```

Ctrl-C on a `send_goal` cancels that arm motion; the e-stop stops everything.

---

## Step (`/skill/step`)

Walk the base a short way in its own frame at the goal's start (x forward, y left,
yaw counter-clockwise), arms at `prep`. Nav2 must be idle: the skill drives
`/cmd_vel` itself and aborts if another publisher sends on it. The move is shortened
to the room golem_slam's OctoMap leaves around the body (the message then starts
`shortened:`). To walk up to a table: step back 0.4 m once so the map sees its edge,
then ask more than the room; the robot stops 0.14-0.27 m from the edge (median 0.17 m).

```bash
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dy: 0.2}" --feedback                                    # 0.2 m to the left
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dx: -0.15}" --feedback                                  # 0.15 m back
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dyaw: 0.2}" --feedback                                  # turn 0.2 rad left
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep \
  "{dx: 0.6}" --feedback                                    # up to the table, about 0.17 m from its edge
```

In the RoboCasa Blocks task a 0.2 m side-step takes 7-20 s of sim time and ends within
4 cm / 0.08 rad about four times in five; at the spawn every forward step is refused until
the robot has stepped back far enough for the map to see the table's edge. The result's `outcome` is REACHED (0), BLOCKED, STALLED, TIMEOUT, CANCELED, HALTED or
REFUSED (6), and `moved_dx`, `moved_dy`, `moved_dyaw` are what the base moved.

---

## Locate (`/skill/locate`)

Find a named object and remember where it is, without moving toward it: arms to
`prep`, the head camera, then a hand camera aimed where the skills' object memory last
saw it (a pose solved for that point, the reachable one with the most joint-limit
margin first), then a sweep of both hand cameras (three steps from near to far, the
hands pitched and turned toward the midline, solved for the table's height and
stopping at the first step that finds the object; at most 60 s). The memory feeds the next grasp or
place of that object an aimed look when the head camera cannot see it. At a table the
head camera sees the whole top only from about 0.5 m back, so locate from there, then
step in:

```bash
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep "{dx: -0.4}"
ros2 action send_goal /skill/locate custom_ros_messages/action/SkillLocate \
  "{target_object: 'red block'}" --feedback                 # repeat per object
ros2 action send_goal /skill/step custom_ros_messages/action/SkillStep "{dx: 0.6}"
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'red block', arm: 'left', top_down: true}" --feedback
```

At the table, with both hands free and open, `arm: ''` sweeps both hand cameras when
the head does not see the object, and `arm: 'left'` sweeps with that hand only; every
hand frame also refreshes the other objects the node already knows, so locating each
block once fills the memory, and a place right after a grasp can take its target from
it. The result has `position` (pelvis frame), `anchored` (`camera_init`) and `camera`
(`head`, `left_hand` or `right_hand`). The memory lives in the skills node: restarting
it empties it.

---

## Reset the skills' memory (`/golem_skills/reset_memory`)

Forget every object the skills node remembers, every hold ("held in the right
hand") and the last grasp's outcome, at the start of an episode or after moving
objects by hand. Refused (success false) while a skill goal runs; the reply says
what it cleared. The grippers are not touched.

```bash
ros2 service call /golem_skills/reset_memory std_srvs/srv/Trigger
```

## Frontier exploration (`/skill/frontier_explore`)

Autonomous frontier-based exploration over the slam_toolbox `/map`. Needs nav2 +
slam_toolbox up and the robot in **walk mode** so nav2's `/cmd_vel` is followed.
All numeric goal fields accept `0` to fall back to the node default.

```bash
ros2 action send_goal /skill/frontier_explore custom_ros_messages/action/SkillFrontierExplore \
  "{min_frontier_cells: 6, blacklist_radius: 0.4, min_goal_distance: 0.3, goal_timeout: 120.0, timeout: {sec: 3000, nanosec: 0}}" \
  --feedback
```

Field reference:

| Field | Meaning | Default (0 →) |
|---|---|---|
| `min_frontier_cells` | ignore frontier clusters smaller than this | 6 |
| `blacklist_radius` (m) | blacklist a failed goal within this radius | 0.6 |
| `min_goal_distance` (m) | skip frontiers closer than this to the robot | 0.7 |
| `goal_timeout` (s) | cancel a single nav goal after this | 120 |
| `timeout` (Duration) | overall exploration budget | node default |

---

## Grasp (`/skill/grasp`)

Pick up a named object. Does **not** lift after grasping — the skill computes the
approach and grasp width itself. `arm` is `"left"` or `"right"`; `""` (or
`"none"`) auto-selects the arm currently closest to the object.

```bash
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'vertical fridge handle', arm: 'right', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

```bash
# left arm, tabletop object
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'mug', arm: 'left', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

```bash
# top-down + visual servo: auto arm, steep from above (battery-workcell part).
# No timeout -> runs to completion; cancel with Ctrl-C to stop it.
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'screw', arm: '', top_down: true, visual_servo: true}" \
  --feedback
```

Optional goal fields (omit / `false` / `0` = off):

| Field | Meaning |
|---|---|
| `top_down` | use the `top_down` synthesis method for this goal, overriding `grasp_method` (below): grasps from above with the finger contact point on the object's centre (the midpoint of its cloud's robust horizontal extents, not the mean, which the visible side face pulls toward the camera; midway between its top and the support seen under it, else the cloud's mean height) and the fingers closing along a horizontal axis (pelvis ±Y at yaw 0), pitched 80, 70, 60 or 50° below horizontal (`TOP_DOWN_PITCHES_DEG`) and turned about the vertical. The yaws come from the top face's footprint (its minimum-area rectangle, `common.top_footprint`): first those within ±45° that close the jaws along one of its sides, across the narrowest side first and never along a side wider than 90 mm (`TOP_DOWN_MAX_SPAN_M`); 0, ±15, ±30, ±45° (`TOP_DOWN_YAWS_DEG`) only when none of those is reachable, least misaligned first unless the margin is under 0.05 rad (`MARGIN_FLOOR_RAD`). A top with too few points, no preferred axis (round), a side under 1.5 cm (a strip of a top, `FOOTPRINT_MIN_SIDE_M`) or a top band covering under 60 % of the cloud's extent gets the fixed yaws alone. A hand-camera box reaching either finger link's edge is no sighting. The grip check then expects the footprint's span along the closing axis. The reach check allows for the robot leaning as the arm reaches (`RobotProfile.reach_lean`), and keeps walking until two candidates pass; with the support seen, each grasp backs off so the closed pads end 5 mm above it (`support_clear_shift`). Before the arm moves, the grasp checks them on the reach model (approach, contact and the 10 cm lift, the hand against the scene near the object), starting from the pitch a rule of thumb names for the object's distance, and stops at the first whose arm joints stay 0.1 rad (`MARGIN_ENOUGH_RAD`) from their limits; the reachable ones are tried most margin first, at most two. The log names the chosen pitch, yaw, margin and limiting joint, and so does the result's message when it is not 80°, yaw 0. With none reachable the skill aborts before moving, saying which way the object is out of reach and how far the closest approach fell short. |
| `min_downward_pitch_deg` | every synthesis method keeps only grasps approaching at least this far below horizontal (a *minimum* pitch, not proximity to vertical) |
| `visual_servo` | at the pre-grasp, close the loop on the arm's hand camera: translate (orientation frozen) until the object sits at a fixed setpoint in the camera optical frame — `VISUAL_SERVO_TARGET_XY_M` = (+12, 0) mm laterally, `VISUAL_SERVO_DEPTH_M` = 0.10 m in range — then close **there** instead of running the contact descent. Tolerances are **per axis**, because the camera axes mean different things to a parallel gripper: 1 mm across the jaws (optical X — what a grasp depends on), 2 mm in range (optical Z — whether the jaws close around the part or above it), 5 mm along the jaws (optical Y — the jaws span 106 mm, so this is the forgiving one). 90 s budget (~50 corrections), and it gives up early if the error stops improving. If it loses sight of the object for 5 s, **or** reads it closer than 5.5 cm on two consecutive frames, it backs straight up 5 cm (pelvis +Z) and keeps servoing — up to twice between the two cases. If it still can't converge the skill **aborts** — there is no open-loop fallback, so the result tells you the grasp was never aligned. Each measurement is a box on the hand camera's colour frame, segmented by SAM and lifted with the aligned depth of the same stamp, read straight from the hand camera's topics (`/realsense/<arm>_hand/...`). The box comes from the node's `servo_box_source`: `gemini` (default, seconds per correction) or `detections` (any detector's `DetectionBundle` per hand camera, `servo_detection_topic_<arm>`, yolo_server's by default; the class must name the target). `servo_box_only:=true` skips SAM and lifts the box's centre, with a conservative depth floor. |

**Synthesis method.** Without `top_down`, the grasp candidates come from the
skills node's `grasp_method` parameter (default `heuristic`). Every method
gets the same segmented cloud and runs through the same approach / contact /
servo executor, so switching methods changes only the grasps:

```bash
ros2 param set /golem_skills grasp_method antipodal      # takes effect on the next goal
ros2 param describe /golem_skills grasp_method
```

The method names and what each does are in
`golem_skills/golem_skills/grasp_synthesis/` (registry: `METHODS` in its
`__init__.py`); an unknown name is rejected by `ros2 param set`.
`visual_servo` composes with any of them.

Every target goes through Gemini + SAM, on the head camera and in the visual
servo, in the sim and on the robot alike: the pipeline the sim grasp tables
measure. A battery-workcell YOLO class label as `target_object` (e.g.
`OrageCover`) is sent to Gemini as a readable phrase (`GEMINI_NAMES` in
`skills/grasp_detection.py`); a descriptive name such as
`'orange cover with a pink dot'` is used as given. The servo reads the hand
cameras' colour, aligned depth and intrinsics from their own topics, so it needs
the hand cameras (`use_hand_cameras:=true` on the real robot), not `yolo_server`.

The full sequence runs: pre-grasp standoff → contact move (`APPROACH_DIST −` the
`contact_offset` parameter, default 2.5 cm, = 7.5 cm along the approach) → force close at
`base.GRIP_FORCE_N` → grip check. A contact move that stops before covering a
quarter of its path drops that candidate and tries the next, and a close that
leaves the pads together (`EMPTY_GRIP_MAX_MM`, `skills/grasp.py`), or closer than
half the object's width across the jaws as its cloud measures it
(`GRIP_MIN_WIDTH_FRACTION`), fails the goal. It then lifts the hand 10 cm straight up (`LIFT_HEIGHT`, in 5 cm steps) and checks
the grip again: an object lost in the lift fails the goal, and a lift that stops short
leaves the grasp a success whose message says why.

---

## Pick and place (`/skill/pick_place`)

Grasp a named object, carry it, place it on a named destination and release.
Internally sends its own `/skill/grasp` goal, so everything the grasp section
above says about detection routing still applies to `target_object`. Like
`/skill/grasp`, `arm` is optional — `""`, `"none"`, or omitting it entirely
lets the grasp skill pick the arm nearest the object, and the carry/place/release
motions then follow whichever hand it chose.

```bash
# auto arm, top-down + visual servo pick of a battery-workcell screw onto a plate.
# No timeout -> runs to completion (see the budget note below); Ctrl-C cancels.
ros2 action send_goal /skill/pick_place custom_ros_messages/action/SkillPickPlace \
  "{target_object: 'Screw', place_target: 'plate', top_down: true, visual_servo: true, arm: 'right'}" \
  --feedback
```

```bash
# explicit right arm, graspgen candidates (no orientation bias)
ros2 action send_goal /skill/pick_place custom_ros_messages/action/SkillPickPlace \
  "{target_object: 'mug', place_target: 'sink', arm: 'right', timeout: {sec: 300, nanosec: 0}}" \
  --feedback
```

Optional goal fields (omit / `false` = off):

| Field | Meaning |
|---|---|
| `arm` | `""` / `"none"` / omitted = auto: the grasp skill takes the arm whose gripper is currently closest to the object. Anything other than `left`/`right`/empty aborts the goal. |
| `top_down` | forwarded verbatim to the inner `/skill/grasp` — same family of approaches from above, checked and ranked on the reach model as in the grasp table above. Off by default. |
| `visual_servo` | forwarded verbatim to the inner `/skill/grasp` — same hand-camera alignment and the same abort-on-failure behavior. Off by default. ⚠️ Budget: the servo alone can take 90 s, and pick_place spends its Gemini place-target detect *before* the grasp, so prefer omitting `timeout` (run to completion) when using this. |

The `place_target` is located with Gemini + SAM (not YOLO, whatever
`target_object` routes to) and its **top face** becomes the drop point, anchored
in the `camera_init` world frame so pelvis drift during the long grasp doesn't
move it.

Sequence: detect place target → grasp → lift 10 cm in 5 cm hops → planned carry
to a top-down release pose (the `top_down` grasp orientation, with the finger
contact point `PLACE_HEIGHT` = 10 cm above the place target's top face) → open
the gripper, dropping the object from there. The release pose is the same
whether or not the grasp used `top_down`.

**Budget:** the last 60 s of `timeout` (`PLACE_RESERVE_SEC`) are reserved for
carry/place/release, so a slow Gemini detect can't starve the placement half —
the inner grasp gets everything else. Omit `timeout` to run to completion; the
reserve is then moot (there is no finite budget to split) and the inner grasp is
handed "no deadline" too.

⚠️ With `visual_servo`, a finite `timeout` is easy to under-set. The place-target
Gemini detect runs BEFORE the grasp and can take ~3 min on its own, then 60 s
comes off for the reserve — so a 300 s goal can leave the inner grasp less than
the servo's own 90 s budget. The servo then gets cut off by the goal deadline and
aborts, which reads as a servo failure when it is really budget starvation.

---

## Place (`/skill/place`)

Set down what a hand already holds on a named target: the arms go to `prep`, the
target is found in the head camera (Gemini + SAM), the holding hand is carried
to 8 cm above the release pose (a straight climb and a straight transit, unplanned, as
the grasp approaches; a carry that stops short gives that pose up for the next), descends straight
down to it, is servoed onto it within 5 mm, and the gripper opens. Then the hand climbs
straight up until the open fingers clear the block's top (at least 8 cm) and, unless the legs are near their limits, moves to where its camera sees the
placed object from 0.30 m
(then, if needed, at most two more looks within 0.15 m of the hand), looks,
and the arms go to `prep`, out of the head camera's view (a retreat that fails is named
in the result's message; the release still succeeded). The look verifies the place: the
result says `verified on '<target>': top .. mm above the target's; centre .. mm from
the target's as the look measures it ...` (that offset is the look's, which errs by a few
cm), or the goal fails with `... is not on '<target>': ...` when the object's top is not
within half its height of one object height above the target's (beside the tower, or
not resting on it), or says `placed, not verified: ...` when the
camera did not see it. A seen object is remembered from the hand camera, so the next
place onto it needs no look. It does not grasp first.

```bash
# set what a hand holds down on the purple block; the skill finds the holding hand
ros2 action send_goal /skill/place custom_ros_messages/action/SkillPlace \
  "{place_target: 'purple block', timeout: {sec: 120, nanosec: 0}}" --feedback
```

```bash
# the left hand, released with its finger contact point 15 cm above the bowl's rim
ros2 action send_goal /skill/place custom_ros_messages/action/SkillPlace \
  "{place_target: 'blue bowl', arm: 'left', height: 0.15}" --feedback
```

| Field | Meaning |
|---|---|
| `place_target` | what to place on; located with Gemini + SAM, its **top face** is the place point |
| `arm` | `left` / `right`: the hand that holds the object. `""` / `"none"` / omitted = auto: the one hand whose gripper holds something, else the hand of the node's last grasp, else the hand closest to the target |
| `height` | `0` / omitted = set the object down; > 0 = metres from the top face up to the finger contact point at release (a drop) |
| `timeout` | `0` / omitted = no deadline |

Set down (`height` 0) needs the object grasped by this node's `/skill/grasp` with the
same hand: the grasp records where the object's bottom is in the hand (the support
seen around it), and the first release pose, in the grasp's orientation, leaves that
bottom 2 cm above the target's top face with the object's centre over the face's
centre, then the same turned up to 45 deg about the vertical where the wrist cannot hold
the grasp's heading; when none of these is reachable the place fails with the object
still held and says which way to step (a 10 cm drop cannot stack a cube). Only without
that bottom (another node grasped, or the support was hidden) do the grasp's, the
top-down and the hand's current orientation put the finger contact point 10 cm above
the face, and the object drops. With `height` > 0 the poses are
`height` above the face, then 5 cm higher twice, in the same three orientations. The
skill solves the IK for each pose before moving and skips one the IK does not reach,
so a target out of the holding hand's reach aborts without moving the arm, with the
target's pelvis position and the likely direction (`... too far ahead ..., step
closer`): walk, or hold the object in the other hand. A descent that stops short
backs up to the pre-release pose before the next pose is tried. The result's message
names the pose it released from.

---

## Arm grasp-frame targets (`/grasp_frame_target`)

Move each arm's grasp frame (its pinch point: `left_grasp_frame` /
`right_grasp_frame` on the H1-2's Magpie grippers) to a pose in the **`pelvis`**
frame, or in another TF frame (`map`, `odom`), resolved into the pelvis frame
once when the goal starts. An arm whose target has an empty `frame_id` stays
where it is. `plan: true` has `golem_upper_ik` plan a path first (`lmg_deploy`,
which serves the same action, ignores it). `timeout` counts robot time from the
goal's start, the planning included; `0` is the controller's `controller.timeout`
(5 s in the H1-2 configs), too short for most planned goals. The goal succeeds
once the targets have been held within the controller's tolerance (about 1 mm on
`golem_upper_ik`, 15 mm on `lmg_deploy`); its feedback is each arm's error. A
cancel or the timeout stops the arms where they are. The measured poses are on
`/left_grasp_frame_pose` and `/right_grasp_frame_pose`.

```bash
# right grasp frame to a point in front of the robot, the wrist level (pelvis frame)
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis},
            pose: {position: {x: 0.40, y: -0.25, z: 0.10},
                   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}},
    timeout: {sec: 5}}" \
  --feedback
```

The grasp skill's postures (`prep`, the staging postures) are pinch-frame poses
in `golem_skills/robots.py`; the carry in the screwdriver walk-through above
sends `prep`.

---

## Loco-manipulation game policy (`/marl_deploy_node`)

The Locomanipulation_game MARL policy (`lmg_deploy`) drives all 27
joints: legs walk on `/cmd_vel`, arms hold the rest pose. You drive it yourself (see
`lmg_deploy/README.md` for all launch arguments):

```bash
ros2 launch golem_bringup lmg_sim.launch.py start_position_verified:=true   # lmg_deploy's policies/h12/
ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger         # engage, as on the robot
```

Walk:

```bash
ros2 topic echo /marl_deploy_node/state --once                 # expect "nav" once engaged
ros2 run teleop_twist_keyboard teleop_twist_keyboard           # walk
```

`/cmd_vel` must keep coming: the node zeroes the velocity command 0.5 s after the last message, and treats a
command under 0.05 (norm of m/s, m/s, rad/s) as zero, since the robot stands at its full height only on a zero
command (`lmg_deploy/README.md`). teleop_twist_keyboard publishes only on a key press, so hold or repeat the key,
or stream a command:

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"   # walk; Ctrl-C: zero after 0.5 s
```

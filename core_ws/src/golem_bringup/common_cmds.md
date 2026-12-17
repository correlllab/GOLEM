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
straight away from the robot. `top_down` closes the fingers along pelvis ±Y
whatever the object's orientation, so this puts them across the handle. Name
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

## Grasp skills (`/skill/*_grasp`)

Each grasp strategy is its own action server (all taking
`custom_ros_messages/action/SkillGrasp`):

| Action | Strategy | Notes |
|---|---|---|
| `/skill/heuristic_grasp` | Fixed level-wrist grasps at the object centroid | Fast default, no learned grasp model |
| `/skill/top_down_grasp` | Straight top-down (90°) grasp planned via OMPL directly from `prep` | No staging posture; pairs well with `visual_servo` |
| `/skill/centroid_grasp` | Surface-tilted grasps at the robust top-surface centroid | Shape-blind top-surface baseline |
| `/skill/antipodal_grasp` | 2D PCA on the top slab, closing across the narrowest span | Shape-aware without GraspGenX |
| `/skill/graspgenx_grasp` | 6-DOF grasps from `graspgen_server`, filtered and reach-checked | H1-2 only (needs a GraspGenX gripper model) |

`arm` is `"left"` or `"right"`; `""` (or `"none"`) auto-selects the arm
currently closest to the object.

```bash
# heuristic grasp, right arm
ros2 action send_goal /skill/heuristic_grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'vertical fridge handle', arm: 'right', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

```bash
# antipodal grasp, left arm, tabletop object
ros2 action send_goal /skill/antipodal_grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'mug', arm: 'left', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

```bash
# top-down + visual servo: auto arm, steep from above (battery-workcell part).
# No timeout -> runs to completion; cancel with Ctrl-C to stop it.
ros2 action send_goal /skill/top_down_grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'screw', arm: '', visual_servo: true}" \
  --feedback
```

Optional goal fields (omit / `false` / `0` = off):

| Field | Meaning |
|---|---|
| `min_downward_pitch_deg` | keep only grasps approaching at least this far below horizontal (a *minimum* pitch, not proximity to vertical) |
| `visual_servo` | at the pre-grasp, close the loop on the arm's hand camera until the object sits at `VISUAL_SERVO_TARGET_XY_M` = (+12, 0) mm and `servo_depth` (0.10 m, raised for short parts) in the optical frame, then close there. Needs `yolo_server` running (`use_yolo:=true`, default). |

Every grasp skill detects the target with `yolo_server` on the head camera
(adding `target_object` to `yolo_server`'s live `queries` parameter if needed)
and then calls `sam_server`'s `sam_segment` service with the YOLO box + text
prompt to produce the segmented point cloud (falling back to text-only SAM if
YOLO returns no box).

The full sequence runs: prep → YOLO detect → SAM segment → pre-grasp standoff →
contact move (`APPROACH_DIST −` the `contact_offset` parameter, default 2.5 cm,
= 7.5 cm along the approach) → force close at `base.GRIP_FORCE_N` → grip check
→ 10 cm straight-up lift (`LIFT_HEIGHT`, in 5 cm rungs) → post-lift grip check.

---

## Pick and place (`/skill/pick_place`)

Grasp a named object, carry it, place it on a named destination and release.
Internally calls `/skill/top_down_grasp` when `top_down: true`, else
`/skill/heuristic_grasp`. Like the grasp skills, `arm` is optional — `""`,
`"none"`, or omitting it entirely lets the grasp skill pick the arm nearest the
object, and the carry/place/release motions then follow whichever hand it chose.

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
| `top_down` | True calls `/skill/top_down_grasp`, False `/skill/heuristic_grasp`. Off by default. |
| `visual_servo` | forwarded verbatim to the inner grasp skill — same hand-camera alignment and the same abort-on-failure behavior. Off by default. ⚠️ Budget: the servo alone can take 90 s, and pick_place spends its Gemini place-target detect *before* the grasp, so prefer omitting `timeout` (run to completion) when using this. |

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

Release what a hand already holds above a named target: the arms go to `prep`, the
target is found in the head camera (Gemini + SAM), the holding hand moves to a reachable
pose above the target's top face, and the gripper opens. It does not grasp first, lower
the object onto the target or retreat afterwards.

```bash
# release whatever a hand holds above the purple block; the skill finds the holding hand
ros2 action send_goal /skill/place custom_ros_messages/action/SkillPlace \
  "{place_target: 'purple block', timeout: {sec: 120, nanosec: 0}}" --feedback
```

```bash
# the left hand, released 15 cm above the bowl's rim
ros2 action send_goal /skill/place custom_ros_messages/action/SkillPlace \
  "{place_target: 'blue bowl', arm: 'left', height: 0.15}" --feedback
```

| Field | Meaning |
|---|---|
| `place_target` | what to release above; located with Gemini + SAM, its **top face** is the place point |
| `arm` | `left` / `right`: the hand that holds the object. `""` / `"none"` / omitted = auto: the one hand whose gripper holds something, else the hand of the node's last grasp, else the hand closest to the target |
| `height` | metres from the top face up to the finger contact point at release; `0` / omitted = 0.10 |
| `timeout` | `0` / omitted = no deadline |

The skill tries release poses in order until the arm reaches one: `height` above the
top face, then 5 cm higher twice. Under the game (`arm_controller: lmg_deploy`) it first
tries orientations the arm policy trained on near that point; then, and under
`golem_upper_ik` from the start, the hand's orientation kept and top-down. It solves the
IK for each pose before moving and skips one the IK does not reach, so a target out of
the holding hand's reach aborts without moving the arm (`no release pose above ... is
reachable for the left hand`): walk closer, or hold the object in the other hand. The
result's message names the pose it released from.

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

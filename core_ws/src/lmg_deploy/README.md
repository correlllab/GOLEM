# lmg_deploy

## Purpose and dependencies

`marl_deploy_node` runs the H1-2 whole-body policy. Its two trained actors
control all 27 body joints via the split [safety relay](../golem_safety/README.md).
It uses ROS 2, PyTorch, Pinocchio, the H1-2 model and the Git LFS files in
[policies/h12](policies/h12). No G1 policy ships here.

**Run one controller stack.** Stop the standard H1-2 bringup first.
The policy owns both safety inputs and `/grasp_frame_target`. Never run
`frame_task_server` or `lowerbody_controller_node` alongside it.

## Build and launch

### Running in the sim

Complete [setup](../../../docs/SETUP.md). Choose one unused nonzero DDS
domain for both host terminals. The example uses 42. Start the simulator
alone so the paired wrapper does not launch the standard controllers.

```bash
ROS_DOMAIN_ID=42 docker/scripts/docker_run.sh robocasa --h12 --headless
```

In a second host terminal, start the ROS workspace. The wrapper builds
`core_ws` and opens a shell.

```bash
ROS_DOMAIN_ID=42 docker/scripts/docker_run.sh ros
```

In that container, check the simulated start pose and launch the policy.
Add `use_skills:=true` for frontier exploration. The LMG launch does not
supply the perception and gripper servers for manipulation skills.

```bash
ros2 launch golem_bringup lmg_sim.launch.py start_position_verified:=true use_rviz:=false
```

Open another shell with `docker exec -it golem_ros bash`. Source the workspace
and check that the state is `waiting_confirm`: the robot holds the pre-pose with every
joint in place. Stop velocity publishers and cancel navigation goals before confirming.

```bash
source /opt/ros/humble/setup.bash
source /home/code/core_ws/install/setup.bash
ros2 topic echo /marl_deploy_node/state --once --qos-durability transient_local
```

Only when ready, engage the simulated robot. Wait for `nav` and band release.

```bash
ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger
```

## Public interfaces

| Interface | Contract |
|---|---|
| `/lowstate`, `/safety/heartbeat` | State and permission to start pre-posing |
| `/safety/lowcmd_upper_in`, `/safety/lowcmd_lower_in` | Upper and lower body motor targets |
| `/marl_deploy_node/state` | Latched phase or fault reason |
| `/marl_deploy_node/policy` | Latched `<run>/<agent>` of the running policy, from its export's `source.checkpoint`; empty (unknown) when that names none. Two exports of one checkpoint have the same name |
| `/cmd_vel`, `/nav_cmd_vel` | Operator and Nav2 `Twist` streams, m/s and rad/s |
| `base_pose_topic` (parameter; default empty: none) | `PoseStamped` of `base_footprint` in `odom`, for a policy that sees how far its move still has to go, and for walking to targets. Other policies ignore it |
| `walk_target_topic` (parameter; default empty: none) | `PoseStamped` in `odom`: where `base_footprint` shall stand. `Empty` on `<topic>/cancel` gives it up |
| `/marl_deploy_node/walk_state` | With `walk_target_topic`: latched `<state> <target's header stamp> <reason>`; the states: `none` (no stamp), `walking`, `there`, `done`, `stopping`, `stopped`, `lost`, `strayed` and `refused` (these three with a reason) |
| `/grasp_frame_target` | `GraspFrameTarget` action, one goal at a time |
| `/left_grasp_frame_pose`, `/right_grasp_frame_pose` | Measured grasp poses in `pelvis` |
| `pelvis → stance` | Upright TF frame that maintains target height as the pelvis lowers |

A fresh operator command, including zero, overrides Nav2. After the default
0.5 s timeout a live Nav2 command can take over. With neither stream active
the command goes to zero. At engagement prior commands are cleared, and an input
still being sent (a held joystick, a running Nav2 goal) is ignored until it has sent
zero, or nothing for 0.5 s, once. The robot stands meanwhile, the other input does not
take over, and the log says `IGNORING`. A new command after that moves the robot at once.

Arm targets in other TF frames resolve once, then move with the stance.
Leave an arm’s frame ID empty to preserve it. Every goal is checked against the
robot's own body before the arms move. With `plan` true, `golem_ompl` plans a
path for the torso and both arms (0.2 to 3 s). With `plan` false the joints move
straight to the goal at once, for short steps; that line is checked too. If such a
goal is out of reach, the arms go as near as is safe and it ends `REACHED_APPROXIMATE`;
the feedback and `message` give what is left. The hand gets to the goal's place first
and may stay turned by up to 0.35 rad. A goal
without a clear motion ends `FAILED` with a `message` that starts with
`arm planner: ` and the arms stay still. Send a different goal then, unless it
starts with `arm planner: try again: `, which allows the same one once more. A planned
goal that only a crouch would reach is refused. So is a planned goal if
the robot walks before the arms start, and any goal in a world frame that then waited
over 0.5 s. Goals run one after the other.
The wrist can swing away from the path and walking continues during arm motion. Check `outcome` and `message` after every goal. A timeout returns
`NOT_REACHED`. A fault, episode restart or state older than one second aborts
an active goal. Cancellation does not cancel navigation.

A cancel or a timeout holds the torso and the goal's arms at their measured joints; the
other arm keeps its place. A hand stopped more than 1.5 cm short of where its arm has
arrived lets go of what it pressed on, down to about 10 N. **A load picked up less than 2 s
before can sag then**, by 2 to 4 cm for 0.5 kg. A hand blocked closer to its goal goes on
pressing, also after `REACHED`, with up to about 50 N: send it a goal that leads away.

The arm guard watches the measured joints. When an arm is about to touch the
head, the torso, the pelvis, a hip, a thigh or the other arm, it holds the torso and both arms, and the goal
ends `FAILED` with a `message` that starts with `arm guard: ` and names the two
links. Do not resend the same goal: choose one that is clear of the body. A new
goal starts once the stop has settled for 0.5 s. The legs keep walking.

## Configuration

The [deploy config](policies/h12/h12.yaml) and [export](policies/h12/export.yaml)
must come from the same iteration. See the [deploy schema](config/example.yaml)
and [export schema](config/example.export.yaml) for control rate, observations,
joint limits, command ranges, target tolerances and IMU conventions.
The deploy config's optional `arm_range` lets the elbows and wrists reach nearer the
policy's target limits than it trained. Check that the arm holds such a pose, loaded too:
the margin left is what it holds itself up with.
Inspect `ros2 launch golem_bringup lmg_sim.launch.py --show-args` for startup
settings. The launch selects the robot’s policy folder directly.

### A policy that sees how far its move still has to go

Such an export lists `target_odometry` last in `legs_obs_terms`. The node then adds up the
low-passed velocity command to where the move should end, and gives the policy the way there
from the newest pose on `base_pose_topic`. After a move the gait may go on for up to 2.2 s,
until the robot is within 3 cm and 0.06 rad (`target_odometry.correct`); then the robot
stands until the next move. Send each odometry pose once, with the odometry's own stamp,
from before the first velocity on.

Without the parameter the node refuses to start such a policy, so `lmg_real` cannot run it.
Without poses for 0.3 s, or after a jump, the input is 0 and the gait ends with the command,
until the next velocity command that is not 0.

**Simulation only.** The policy walks to where the poses say its move ends. A jump under
about 10 to 20 cm, or a pose that runs away slower than 1 m/s, is not noticed.

### Walking to a target

With `walk_target_topic` and `base_pose_topic` set, the robot walks to a place and heading
instead of by a velocity. The rule in `target_law.py`, the training's own file, makes the
velocity from the way that is left at every policy step. A policy trained on targets lists
`target` last in `legs_obs_terms`, sees that way too, and does not start without both topics.
Any other policy, the shipped one too, is driven by the same rule.

A policy that always comes to stand beside its target has `target.aim` in its export (m
forward and left): each given target is shifted by it, in the target's own heading.

`walk_state` says `there` within 4 cm and 0.05 rad; the robot may still correct twice.
`done` means 2 s there without a break: it takes no more steps, unless it is pushed more
than 20 cm or 0.3 rad away. After a cancel it is `stopping`, then `stopped` once it takes no
more steps; it does not correct where it stands. The rule never gives up on a target it only fails to reach, so the sender needs a time limit.

The operator's `/cmd_vel`, zero included, ends the walk, and while it is live targets are
refused. A Nav2 command that is not 0 ends it too. Without poses for 0.3 s, or after a jump
of the pose, the robot brakes and says `lost` until the next target. If it walks away from its
target instead (the way grew by 0.30 m over its smallest since it set off), it is given no
target at all, brakes and says `strayed`; in simulation it then came to rest 0.6 to 1.2 m
further on, so keep a stop of your own where there is something to run into.

**Simulation only**, for the reasons above; `lmg_real` passes neither topic.

### Exporting a checkpoint

Follow the [one-iteration rule](policies/README.md). From the separate
Locomanipulation_game checkout, set `checkpoint` to the selected checkpoint
path. Export into a fresh staging directory outside GOLEM.

```bash
stage=$(mktemp -d)
python scripts/skrl/export_marl.py --checkpoint "${checkpoint:?Set the checkpoint path}" \
  --out "$stage/h12"
```

Check the export source and schema, both actor files, the deploy YAML and
the goal pool. Validate parity with the training checkout’s `evals/deploy/parity.py`.
Replace `policies/h12/` as one complete set only after verification. Keep
superseded iterations in Git history. Rebuild with
`colcon build --symlink-install --packages-select lmg_deploy` in `core_ws`
and source the new install. Investigate rejected keys before deployment.

### Restoring the best policy

A `best/<run name>` tag marks the commit whose `policies/h12/` holds the best
policy to date: its message gives the checkpoint, the gate verdict and the
robot bag. To go back to it, restore that folder and rebuild:

```bash
git fetch origin --tags
git checkout best/<run name> -- core_ws/src/lmg_deploy/policies/h12
git lfs pull --include="core_ws/src/lmg_deploy/policies/h12/*"
colcon build --symlink-install --packages-select lmg_deploy   # in core_ws
```

`git tag -l 'best/*'` lists the markers. A new one goes only on a policy that
passed the full deploy gate and has a good robot bag. Never delete a
`best/*` tag.

### IMU calibration

Use [imu_calibration.yaml](config/imu_calibration.yaml) for the active values
and ankle-offset assumptions. Hardware requires the calibrated torso quaternion
from `/lowstate` in `imu_link`. The simulator uses its own calibration.
Keep sensor bias correction separate from the gyro filter. Enable
`rotate_gyro` only for a physical mounting rotation.

For an authorized calibration session, record still `/lowstate` samples
with both soles flat and loaded, supported in the pre-pose. Use a sourced
ROS environment with Pinocchio and rosbags to inspect the recording offline.

```bash
ros2 run lmg_deploy calibrate_imu "${bag:?Set the recording path}" \
  --urdf "${assets:?Set the CL_Assets path}/ros_assets/h1_2_magpie.urdf"
```

Compare both feet. Investigate disagreement above 0.5° before updating
calibration. On sloped floors pair opposite headings at the same spot.
Require two independent estimates within 0.3° in roll and pitch. Record
the method and input bags with the calibration. Verify ankle offsets and
investigate any runtime tilt warning.

## Safety and limitations

### Real robot

Coordinate with the operator. Use [lmg_real](../golem_bringup/launch/h12/lmg_real.launch.py)
on the onboard PC, hardware domain 0, with physical support and estop in hand.
The default launch omits the policy. Physically verify the pose before
setting `start_position_verified:=true`. That flag starts motion to the
pre-pose. Confirmation separately engages the policy. Inspect the
[recorded engagement hazards](../golem_sys_id/reports/2026-12-17_sim_to_real.md)
before any retry.

**Arm goals are checked against the robot's own body only.** The check and the arm guard, which stops an arm already
closing on the body, use the same spheres over the whole torso, head, hips, thighs and arms, for the standard gripper
fingers. They see neither the legs below the thighs nor held objects. The guard's braking distance is a middle value
measured on one real stop and the simulator ([settings](config/example.yaml)): keep people and hands clear.
Planned goals avoid the surroundings only with the launch's `planner_obstacles`; goals with `plan` false never do.
The guard's model is [golem_safety's](../golem_safety/README.md#arm-guard-model).

**There is no fall check in this node.** Stale state can pause publication.
A false heartbeat or heartbeat timeout after startup latches the node silent.
The safety relay can keep commanding the last targets, which cannot balance
the robot. Use the hardware estop for an emergency. Support the robot,
investigate the fault and restart the complete bringup.

## Testing and troubleshooting

From `core_ws` in a sourced ROS container on an unused simulation domain,
run the package tests with no bringup active.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select lmg_deploy
colcon test-result --verbose --test-result-base build/lmg_deploy
```

Check for zero failures. Run the [LMG exploration test](../../../tests/sim/README.md)
for simulation coverage. The standard closed-loop H1-2 test uses different
controllers.

- `waiting_heartbeat` — check safety startup, robot identity and the estop.
- `waiting_confirm` — the pre-pose is held and the confirm will be taken.
- `not_settled` — a joint stays out of place 8 s after the ramp. The node goes on holding and the
  policy does not take over; the log names the joint, its error and its range every 5 s. See what
  holds or loads it. If it does not come in place, stop: support the robot and restart the bringup.
  There is no override.
- The confirm is `refused` — it counts only in `waiting_confirm` and is not remembered. The answer
  says why; confirm again once the pre-pose is held.
- `ARM PLANNER NOT RUNNING` while waiting or in the response to the confirm — `arm_planner_server`
  did not start or has stopped. Planned arm goals will be refused; the rest works. If it stays
  after a few seconds, find the server's error in the launch's output and restart the bringup
  before engaging.
- Unexpected walking — inspect both velocity topics and active Nav2 goals.
- `control ticks` in the log — the node reports each second in which it lost a
  policy step or a tick took over 8 ms, and always the first 30 s after an
  engage. After a tick of 10 to 20 ms the next step runs as soon as it has a
  new `/lowstate`; after a longer one the node skips to its next 10 ms slot. The
  gait follows real time, but at most 30 ms per step. Free the CPU before walking.
  The real H1-2 lost 0.1 to 0.2 % on 2026-12-19 and 12-21.
- `ARM GUARD` in the log — the goal or its path meets the body; send one that is clear.
- `arm planner:` in a goal's message — the reason follows; "is not running" means
  `arm_planner_server` is missing (the lmg launches start it with the policy).
- Refused arm goal — check engagement, band release, TF freshness and state.

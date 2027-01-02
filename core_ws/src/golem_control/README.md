# `golem_control`

## 1. Purpose and dependencies

`golem_control` is GOLEM's unified robot control package for the Unitree H1-2 and G1 humanoids. It owns robot kinematic profiles, IMU/sensor conditioning, the leg policies' observation registry (ALMI, FAME, Walk, HOMIE), lazy-loaded TorchScript/ONNX policy runtimes, velocity arbitration, lifecycle supervision, **one single Pink QP inverse kinematics solver** (`golem_control.ik.solver`), a shared residual-capable `ArmPipeline`, unified `/grasp_frame_target` serving, and the three control nodes (`lower_control_node`, `upper_control_node`, `whole_body_control_node`) plus `joint_state_publisher`.

- **Supported robots:** `h12` (default) and `g1`.
- **Prerequisites:** `golem_safety` (joint tables and sole writer of `rt/lowcmd`), `golem_ros2_models` (URDF and self-collision sphere paths), `unitree_hg`, and `custom_ros_messages`.
- **Licence note:** `golem_control` is MIT licensed, except `policies/homie/` (`deploy.onnx`, `homie_policy.py`, `g1.yaml`, `LICENSE`, `README.md`), which is isolated under CC BY-NC-SA 4.0.

## 2. Build and launch

From `core_ws/` inside the ROS container (`docker/scripts/docker_run.sh ros`):

```bash
colcon build --packages-select golem_control --symlink-install
source install/setup.bash
```

Launch either the split stack or the whole-body stack (never both together):

```bash
# Split stack (upper_control_node + lower_control_node in separate OS processes)
ros2 launch golem_control split_control.launch.py \
    robot:=h12 upper_config:=safety_split safety_config:=default_safety_split \
    lower_config:=sim sim:=true use_sim_time:=true

# Whole-body MARL + single Pink QP IK stack
ros2 launch golem_control whole_body_control.launch.py \
    robot:=h12 sim:=true disable_elastic_band:=true use_sim_time:=true
```

Readiness check: wait for `/control/state` to report `holding` / `waiting_confirm` and `/left_grasp_frame_pose` to publish, then engage via `/control/confirm_engage`.

## 3. Public interfaces

| Interface | Type | Direction | Description |
|---|---|---|---|
| `/lowstate` | `unitree_hg/LowState` | Sub | Measured body joints and IMU (`mode_machine` 6 for H1-2, 5 for G1) |
| `/safety/heartbeat` | `std_msgs/Bool` | Sub | `golem_safety` liveness (`false` or timeout latches fault) |
| `/cmd_vel` | `geometry_msgs/Twist` | Sub | Velocity command (`vx`, `vy` m/s, `wz` rad/s). The split stack walks on nothing else: with `/cmd_vel` quiet it stands |
| `/nav_cmd_vel` | `geometry_msgs/Twist` | Sub | Whole-body stack only: Nav2's velocity command, taken while `/cmd_vel` is quiet |
| `/nav_cmd_pose` | `geometry_msgs/PoseStamped` | Sub | Only with a policy that walks to poses: the way left, in `base_footprint` (x ahead, y left, m; the turn). Below |
| `/control/height` | `std_msgs/Float32` | Sub | Height command in policy units (e.g., m for FAME/HOMIE) |
| `/safety/lowcmd_lower_in`, `/safety/lowcmd_upper_in` | `unitree_hg/LowCmd` | Pub | Body motor commands to `golem_safety` (never `rt/lowcmd`) |
| `/control/state` | `std_msgs/String` (latched) | Pub | Lifecycle state |
| `/control/active_policy` | `std_msgs/String` (latched) | Pub | Active policy name while engaged/running, else `idle` |
| `/control/confirm_engage` | `std_srvs/Trigger` | Srv | Operator confirmation to engage policy once settled |
| `/grasp_frame_target` | `custom_ros_messages/action/GraspFrameTarget` | Action | Direct pose tracking (`left`, `right`, `timeout`; `REACHED`, `NOT_REACHED`, `CANCELED`, `FAILED`) |
| `/left_grasp_frame_pose`, `/right_grasp_frame_pose` | `geometry_msgs/PoseStamped` (25 Hz) | Pub | Measured grasp-frame poses in `pelvis` frame |
| `/joint_states` | `sensor_msgs/JointState` (100 Hz) | Pub | Body joint angles from `joint_state_publisher`; silent before the first `/lowstate` and while the newest is over 0.1 s old |
| `/elastic_band/toggle` | `std_srvs/Trigger` | Cli | Sim-only elastic band release (called at most once) |

**Whole-body policies that walk to poses.** An export with a `waypoint` block holds a policy whose legs see the way left to a pose instead of a velocity. Its order is always relative to the robot: 1 m ahead is `(1, 0, 0)`, after 0.1 m `(0.9, 0, 0)`, and `(0, 0, 0)` is to stay. Without an order it stays: a robot pushed away doesn't walk back. Both velocity topics drive it like any other policy: the node keeps the way at velocity / gain, which needs no odometry, and holds the order to the export's `command_ranges` and the block's top speeds. **The policy that walks to poses has not passed the deploy gate: on the real robot only with the gantry attached and the estop in hand.** Keys and arithmetic: `controllers/waypoint.py`.

**The way left.** The sender keeps the target and sends the way left on `/nav_cmd_pose` with every measured pose, stamped with that pose's time. The node walks each way until its stamp is 0.2 s old, then stays. Any message on `/cmd_vel` or `/nav_cmd_vel`, zeros included, a new engage, or a way that cannot be right (wrong frame, not finite, longer than the block's `cap`, stamped ahead of this computer's clock) ends the walk. Ways then count again only after their sender has paused for 0.5 s. The policies were trained with poses 0.03 to 0.12 s old: once a minute the log says how old they were and the share over 0.12 s. **The node knows no odometry, no obstacles and no workspace.** `/skill/step` checks all three and ends its walk when the measured pose is old or jumps; don't send ways past it. Limits: `inputs/way.py`.

**Goals that follow each other.** A newer `/grasp_frame_target` goal for at least the running one's arms replaces it, and the arms go on without a stop. The old goal ends `NOT_REACHED` with the message `replaced by a newer goal`. The whole-body node replaces it once the new goal's joint solution is found. A goal that cannot run (or, in the whole-body node, has no solution) ends `FAILED`, and the running one goes on. A goal for the other arm alone, or for one of the two arms that move, waits its turn. Canceling the newest goal stops the arms.

## 4. Configuration

Edit per-robot configs in `config/<robot>/`:

- `config/<robot>/robot.yaml` — unified robot profile (schema: `config/example.robot.yaml`).
- `config/<robot>/{sim,real}.yaml` — startup, heartbeat, band, command limits, faults, and IMU trim (schema: `config/example.run.yaml`).
- `config/<robot>/policies/<name>.yaml` — policy runtime, observations, command shaping, and action mapping (schema: `config/example.policy.yaml`).
- `config/<robot>/ik/<name>.yaml` — Pink IK gains, self-collision `d_min`, clips, and planner bounds (schema: `config/example.ik.yaml`).
- `config/<robot>/pairing.yaml` — safety-to-controller pairing table (schema: `config/example.pairing.yaml`).
- `config/imu_calibration.yaml` — static torso-IMU calibrations (`h12`, `h12_sim`, `g1`).

### IMU calibration (H1-2)

Record `/lowstate` in an authorized session, the robot supported and still in the pre-pose with
both soles flat and loaded. Then estimate the offset offline:

```bash
ros2 run golem_control calibrate_imu --robot h12 "${bag:?Set the recording path}"
```

Discard a recording it warns about: the feet disagree by more than 0.5 deg. A floor slope adds to
the estimate, so record pairs on one spot, turned 180 deg, and average each pair. Require two pairs
within 0.3 deg in roll and pitch, and write the method and the bags beside the value in
`config/imu_calibration.yaml`. Measure again after changing an ankle's zero offset.

`gravity_lead_s` there (default 0, off) turns the whole-body policy's projected gravity ahead by the
unfiltered gyro, against an attitude that lags behind the gyro. Only the two actors read it. A policy trained
with it says so in its export (`imu.orientation: calibrated_lead` with its own `gravity_lead_s`), and
setting both is refused. **Untested on the real robot: leave it at 0 there.**

## 5. Safety and limitations

- **Only `golem_safety` writes `rt/lowcmd`.** `golem_control` publishes only to `/safety/lowcmd_*`.
- **Single IK solver:** Both `upper_control_node` and `whole_body_control_node` solve goals with Pink QP IK (`golem_control.ik.solver.IKSolver`) and `SelfCollisionBarrier` (32 closest sphere pairs).
- **Mutually exclusive stacks:** Never run `split_control` (`upper_control_node` + `lower_control_node`) alongside `whole_body_control_node`.
- **Real-robot startup:** Requires `sim:=false` and `start_position_verified:=true` after physically supporting the robot and verifying its start pose.
- **Whole-body faults:** a `/lowstate` older than 0.1 s pauses the commands until a new one comes; after 1 s it also ends the arm goals. A fault of the arms (no IK solution) ends the goal as `FAILED` and holds the arms while the legs go on. A non-finite state, observation or command, or a false or silent heartbeat, silences the node for good: put the robot on the gantry and restart the whole bringup, never the node alone.
- **Whole-body exit:** `whole_body_control_node` sends no last command when it ends, on purpose: zero gains would drop a standing robot at once. **The last stiff joint targets stay active, and nothing balances the robot any more.**
  - Ctrl-C (SIGINT), SIGTERM or a Python exception in its control loop: it drops the arm goals, whose clients may get no result, and goes silent. SIGHUP, SIGKILL or a hard crash ends it at once.
  - `golem_safety`, if it still runs, goes on relaying those targets until the estop latches or another writer sends. It only reports `input_quiet`; the heartbeat stays true. The launch doesn't end and doesn't start the node again.
  - Ctrl-C on the whole bringup ends `golem_safety` too, see its [Estop and exit](../golem_safety/README.md#behavior).
  - **Have the robot hang on the gantry before you stop the software**, and never start the node again under a standing robot: it first moves all 27 joints to the policy's start pose. Steps: [Stopping the real H1-2](../../../docs/RUNNING.md#stopping-the-real-h1-2).
  - The split stack's `lower_control_node` goes silent in the same way. `upper_control_node` ends with zero gains on SIGINT or SIGTERM, so the arms and the torso joint go limp; after SIGHUP, SIGKILL or a hard crash they freeze.
- **Whole-body arm goals:** the joint solution is searched in a process of its own, never in the control tick, so the arms start a moment after a goal is accepted. A goal farther than 15 cm or 0.5 rad from the hand that no start posture reaches ends `FAILED`, and the arms hold; a nearer one is approached as closely as possible and can turn the elbows by up to 1 rad where a wrist is at its limit. Between goals one least-squares step a tick follows the stance; the torso and elbows stay within 0.35 rad of the solved posture. If the search process ends, every arm goal fails and the legs go on; restart the bringup. A goal is `REACHED` after 0.5 s within 15 mm and 0.1 rad.
- **Whole-body tick:** the node runs its tick, `/lowstate` and the heartbeat in one thread and logs its tick times once a minute. The policy was trained at 100 Hz: with more than 1 % of the ticks over 10 ms, don't walk or move the arms.
- **Whole-body arm guard:** when `golem_safety`'s arm guard sees an arm about to touch the body or the other arm on the measured joints, both arms and the torso hold there, the goals end as `FAILED` with a message starting `arm guard: `, and a new goal starts after 0.5 s. A goal whose joint solution would touch is refused the same way before the arms move for it. The legs go on. It is a last stop, not a planner: plan arm paths with `golem_ompl`.
- **Whole-body arm speed:** the arms start and arrive with at most 3 rad/s² (`GENTLE_ACC` in `controllers/whole_body.py`), or the export's `trajectory_max_acc` if that is lower. A goal behind a moving arm, or too near ahead of it, is braked for with up to the export's limit. A hold does not brake: the measured joints are the order from the next tick on.
- **Whole-body holds:** a canceled or timed-out goal holds the measured joints. It drops the push that the controller built up since the goal began and keeps what lifts the hand, so a held load stays up. A hand that something keeps more than 15 mm off its goal drops that too, so a load picked up a moment before can sag. If it was pressing down with more than 5 N and carried no load when the goal began, the arm also gives way for 1 s, by at most 0.05 rad a joint, and a bent wrist does not push back at all. **A hand nearer its goal that pushes up from below, as under a shelf, looks loaded and goes on pushing;** so does one whose earlier goal ended `REACHED` while it pressed. A `REACHED` goal has no hold: cancel a goal to let go. A wrist that something has bent more than about 0.05 rad out of the solver's range pushes back with at most 1 N·m more than carries the hand until the next goal, so it can stay bent.
- **Lazy ML imports:** Importing `golem_control`, `golem_control.model.profile`, or `golem_control.lifecycle.*` never imports `torch`, `onnxruntime`, `pinocchio`, or `pink`.

## 6. Testing and troubleshooting

Run the full test suite from `core_ws/` inside the ROS container:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROS_DOMAIN_ID=97 \
    python3 -m pytest -v src/golem_control/test
```

Pass criteria: all unit tests, golden trace parity checks (`walk`, `almi`, `fame`, `homie`), Pink QP IK & `ArmPipeline` tests, ROS integration tests (`lower_control_node`, `upper_control_node`, `whole_body_control_node`, `joint_state_publisher`, `golem_safety`), lazy-import checks, and linters (`flake8`, `pep257`, `xmllint`) pass.

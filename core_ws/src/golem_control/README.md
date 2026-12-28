# `golem_control`

## 1. Purpose and dependencies

`golem_control` is GOLEM's unified robot control package for the Unitree H1-2 and G1 humanoids. It owns robot kinematic profiles, IMU/sensor conditioning, a unified observation registry (ALMI, FAME, Walk, HOMIE, LMG, and future residual policies), lazy-loaded TorchScript/ONNX policy runtimes, velocity arbitration, lifecycle supervision, **one single Pink QP inverse kinematics solver** (`golem_control.ik.solver`), a shared residual-capable `ArmPipeline`, unified `/grasp_frame_target` serving, and the three control nodes (`lower_control_node`, `upper_control_node`, `whole_body_control_node`) plus `joint_state_publisher`.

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
| `/control/height` | `std_msgs/Float32` | Sub | Height command in policy units (e.g., m for FAME/HOMIE) |
| `/safety/lowcmd_lower_in`, `/safety/lowcmd_upper_in` | `unitree_hg/LowCmd` | Pub | Body motor commands to `golem_safety` (never `rt/lowcmd`) |
| `/control/state` | `std_msgs/String` (latched) | Pub | Lifecycle state |
| `/control/active_policy` | `std_msgs/String` (latched) | Pub | Active policy name while engaged/running, else `idle` |
| `/control/confirm_engage` | `std_srvs/Trigger` | Srv | Operator confirmation to engage policy once settled |
| `/grasp_frame_target` | `custom_ros_messages/action/GraspFrameTarget` | Action | Direct pose tracking (`left`, `right`, `timeout`; `REACHED`, `NOT_REACHED`, `CANCELED`, `FAILED`) |
| `/left_grasp_frame_stream`, `/right_grasp_frame_stream` | `geometry_msgs/PoseStamped` (about 30 Hz) | Sub | Split stack only: the trajectory a streamed goal follows, in `pelvis` frame (below) |
| `/left_grasp_frame_pose`, `/right_grasp_frame_pose` | `geometry_msgs/PoseStamped` (25 Hz) | Pub | Measured grasp-frame poses in `pelvis` frame |
| `/joint_states` | `sensor_msgs/JointState` (100 Hz) | Pub | Body joint angles from `joint_state_publisher` |
| `/elastic_band/toggle` | `std_srvs/Trigger` | Cli | Sim-only elastic band release (called at most once) |

**Following a trajectory.** A goal whose targets have `frame_id: pelvis_stream` holds the trajectory's end pose, in the pelvis frame. While it runs, the arms aim at the newest pose of each targeted arm's stream; once the stream rests at the end pose, the goal settles and ends like a direct one. Send the goal first, then the poses: from the hand's present pose on, each stamped when sent, repeating a pose while the hand is behind. Without such a goal the streams move nothing.

- `FAILED`, arms stopped where they are: no usable pose within 1 s of the start or for 0.2 s later, a pose more than 0.10 m or 0.35 rad from the last one or from the hand, or a second publisher on the topic. Poses that are not finite, not in `pelvis` or stamped more than 0.2 s from now are not usable.
- `NOT_REACHED`, arms stopped where they are: the hand stays more than 10 mm or 0.05 rad behind a repeated pose for 3 s, or the goal's timeout runs out.
- `whole_body_control_node` does not follow streams: it refuses such a goal.

## 4. Configuration

Edit per-robot configs in `config/<robot>/`:

- `config/<robot>/robot.yaml` — unified robot profile (schema: `config/example.robot.yaml`).
- `config/<robot>/{sim,real}.yaml` — startup, heartbeat, band, command limits, faults, and IMU trim (schema: `config/example.run.yaml`).
- `config/<robot>/policies/<name>.yaml` — policy runtime, observations, command shaping, and action mapping (schema: `config/example.policy.yaml`).
- `config/<robot>/ik/<name>.yaml` — Pink IK gains, self-collision `d_min`, clips, and planner bounds (schema: `config/example.ik.yaml`).
- `config/<robot>/pairing.yaml` — safety-to-controller pairing table (schema: `config/example.pairing.yaml`).
- `config/imu_calibration.yaml` — static torso-IMU calibrations (`h12`, `h12_sim`, `g1`).

## 5. Safety and limitations

- **Only `golem_safety` writes `rt/lowcmd`.** `golem_control` publishes only to `/safety/lowcmd_*`.
- **Single IK solver:** Both `upper_control_node` and `whole_body_control_node` use Pink QP IK (`golem_control.ik.solver.IKSolver`) with `SelfCollisionBarrier` (32 closest sphere pairs).
- **Streamed goals follow only the hands:** the solver picks the elbows, so check the arms' path for clearance before streaming. The sender's clock must agree with this computer's to well under 0.2 s; each streamed goal logs how old its poses arrived. Both 0.2 s limits are unmeasured over the real robot's network.
- **Mutually exclusive stacks:** Never run `split_control` (`upper_control_node` + `lower_control_node`) alongside `whole_body_control_node`.
- **Real-robot startup:** Requires `sim:=false` and `start_position_verified:=true` after physically supporting the robot and verifying its start pose.
- **Lazy ML imports:** Importing `golem_control`, `golem_control.model.profile`, or `golem_control.lifecycle.*` never imports `torch`, `onnxruntime`, `pinocchio`, or `pink`.

## 6. Testing and troubleshooting

Run the full test suite from `core_ws/` inside the ROS container:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROS_DOMAIN_ID=97 \
    python3 -m pytest -v src/golem_control/test
```

Pass criteria: all unit tests, golden trace parity checks (`walk`, `almi`, `fame`, `homie`), Pink QP IK & `ArmPipeline` tests, ROS integration tests (`lower_control_node`, `upper_control_node`, `whole_body_control_node`, `joint_state_publisher`, `golem_safety`), lazy-import checks, and linters (`flake8`, `pep257`, `xmllint`) pass.

# `golem_control`

## 1. Purpose and dependencies

`golem_control` is GOLEM's unified robot control package for the Unitree H1-2 and G1 humanoids. It owns robot kinematic profiles, IMU/sensor conditioning, a unified observation registry (ALMI, FAME, Walk, HOMIE, LMG, and future residual policies), lazy-loaded TorchScript/ONNX policy runtimes, velocity arbitration, lifecycle supervision, Pink QP inverse kinematics, and the split and whole-body control nodes.

- **Supported robots:** `h12` (default) and `g1`.
- **Prerequisites:** `golem_safety` (joint tables and sole writer of `rt/lowcmd`), `golem_ros2_models` (URDF and self-collision sphere paths), `unitree_hg`, and `custom_ros_messages`.
- **Licence note:** `golem_control` is MIT licensed, except `policies/homie/` (`deploy.onnx`, `homie_policy.py`, `g1.yaml`, `LICENSE`, `README.md`), which is isolated under CC BY-NC-SA 4.0.

## 2. Build and launch

From `core_ws/` inside the ROS container (`docker/scripts/docker_run.sh ros`):

```bash
colcon build --packages-select golem_control --symlink-install
source install/setup.bash
```

Launch the split lower-body controller in simulation:

```bash
ros2 launch golem_control lower_control.launch.py \
    robot:=h12 config:=sim sim:=true use_sim_time:=true
```

Readiness check: wait for `/control/state` to report `holding` (or `running` when `wait_for_confirm: false`), then engage via `/control/confirm_engage`.

## 3. Public interfaces

| Interface | Type | Direction | Description |
|---|---|---|---|
| `/lowstate` | `unitree_hg/LowState` | Sub | Measured body joints and IMU (`mode_machine` 6 for H1-2, 5 for G1) |
| `/safety/heartbeat` | `std_msgs/Bool` | Sub | `golem_safety` liveness (`false` or timeout latches fault) |
| `/safety/lowcmd_upper_in` | `unitree_hg/LowCmd` | Sub | Split arm controller liveness check |
| `/left_grasp_frame_pose` | `geometry_msgs/PoseStamped` | Sub | Arm startup readiness under sim elastic band |
| `/cmd_vel`, `/nav_cmd_vel` | `geometry_msgs/Twist` | Sub | Velocity commands (`vx`, `vy` m/s, `wz` rad/s); `/cmd_vel` preempts `/nav_cmd_vel` |
| `/control/height` | `std_msgs/Float32` | Sub | Height command in policy units (e.g., m for FAME/HOMIE) |
| `/safety/lowcmd_lower_in` | `unitree_hg/LowCmd` | Pub | Commanded leg targets and gains |
| `/control/state` | `std_msgs/String` (latched) | Pub | Lifecycle phase (`waiting`, `ramping`, `holding`, `running`, `faulted`) |
| `/control/active_policy` | `std_msgs/String` (latched) | Pub | Active policy name while running, else `idle` |
| `/control/confirm_engage` | `std_srvs/Trigger` | Srv | Operator confirmation to engage policy once settled and ready |
| `/elastic_band/toggle` | `std_srvs/Trigger` | Cli | Sim-only elastic band release (called at most once) |

## 4. Configuration

Edit per-robot configs in `config/<robot>/`:

- `config/<robot>/robot.yaml` — unified robot profile (schema: `config/example.robot.yaml`).
- `config/<robot>/{sim,real}.yaml` — startup, heartbeat, band, command limits, faults, and IMU trim (schema: `config/example.run.yaml`).
- `config/<robot>/policies/<name>.yaml` — runtime, observation groups/terms, command shaping, and action mapping (schema: `config/example.policy.yaml`).
- `config/<robot>/pairing.yaml` — safety-to-controller pairing table (schema: `config/example.pairing.yaml`).
- `config/imu_calibration.yaml` — static torso-IMU calibrations (`h12`, `h12_sim`, `g1`).

## 5. Safety and limitations

- **Only `golem_safety` writes `rt/lowcmd`.** `golem_control` publishes only to `/safety/lowcmd_*`.
- **Real-robot startup:** Requires `sim:=false` and `start_position_verified:=true` after physically supporting the robot and verifying its start pose. `real.yaml` must keep `startup.wait_for_confirm: true` and `band.release: false`.
- **Fault latching:** A false or silent `/safety/heartbeat`, stale `/lowstate`, reversed tick, non-finite value, fall, or policy failure latches `faulted` until full bringup restart.
- **Lazy ML imports:** Importing `golem_control` or `golem_control.model.profile` never imports `torch`, `onnxruntime`, or `pinocchio`.

## 6. Testing and troubleshooting

Run the full test suite from `core_ws/` inside the ROS container:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROS_DOMAIN_ID=97 \
    pytest -q src/golem_control/test
```

Pass criteria: all unit tests, ROS integration tests, golden trace parity checks (`almi`, `fame`, `walk`, `homie` to `atol=1e-6`), lazy-import checks, and linters (`flake8`, `pep257`, `xmllint`) pass.

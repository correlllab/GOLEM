# golem_upper_ik

## Purpose and dependencies

`frame_task_server` controls 14 arm joints with Pink IK and holds the H1-2
torso or G1 waist. It needs the [robot models](../golem_ros2_models/README.md),
[body safety relay](../golem_safety/README.md) and ROS 2 interfaces.
Planned goals also need [golem_ompl](../golem_ompl/README.md).

## Build and launch

In `core_ws` inside the ROS container, with bringup stopped:

```bash
colcon build --packages-up-to golem_upper_ik
source install/setup.bash
ros2 launch golem_upper_ik upper_ik.launch.py --show-args
```

Use [paired startup](../../../docs/RUNNING.md#paired-startup) for normal
operation. It includes state publishers, the safety relay and the planner.
For component testing only, use a dedicated nonzero simulation domain with
a running H1-2 simulator, matching safety relay and no other arm controller.

```bash
ros2 launch golem_upper_ik upper_ik.launch.py robot:=h12 config:=safety_split \
  safety_config:=relax_safety_split sim:=true use_sim_time:=true
```

Check for `/left_grasp_frame_pose` before sending an action. To inspect
state without launching an arm controller, use `robot_state.launch.py`
with the matching `robot` and `use_sim_time`.

## Public interfaces

| Interface | Contract |
|---|---|
| `/grasp_frame_target` | `custom_ros_messages/action/GraspFrameTarget`. One goal runs at a time. |
| `/left_grasp_frame_pose`, `/right_grasp_frame_pose` | Measured `PoseStamped` in `pelvis`, at 25 Hz after startup |
| `frame_names`, `frame_targets`, `frame_poses` | Active goal frames, targets and measured poses |
| `/lowstate` and `/lowcmd` | State input and relay feedback for the startup gate. Never publish directly to `/lowcmd`. |
| `topics.low_cmd` | `unitree_hg/msg/LowCmd` output under `/safety/` |
| `/joint_states` | Body joints from `joint_state_publisher`. The hand and gripper drivers supply their own joints. |

### Grasp-frame targets

Send at least one pose with a nonempty `header.frame_id` and a finite,
nonzero quaternion. Leave the other frame ID empty to keep that arm in
place. Positions are in metres. Use the [command examples](../golem_bringup/common_cmds.md)
or inspect the fields with `ros2 interface show custom_ros_messages/action/GraspFrameTarget`.

- `pelvis` moves with the robot. Other frames are transformed **once**
  before waiting for a previous goal. The server waits up to 1 s for TF
  and rejects dynamic transforms older than 0.5 s. Reissue a world target
  after the base moves. The controller does not track it continuously.
- `plan: true` calls `/plan_arm_trajectory` using the paired controller
  config. A direct goal uses IK without an obstacle plan. Check scene
  clearance and planner inputs before choosing a motion. A target out of
  reach is planned to the closest pose the planner can reach
  (`PLANNED_APPROXIMATE`). The arms follow that path, then hold that pose
  rather than the target, so the hold does not chase a gap it cannot
  close. A direct goal (`plan: false`) still steps the IK towards the
  target itself.
- `timeout` counts robot time including planning and execution. Zero uses
  `controller.timeout`. Feedback reports translation error in metres and
  rotation error in radians. The goal must stay within both configured
  tolerances for 0.2 s.
- Read `outcome` and `message`. `REACHED` means settled, `NOT_REACHED`
  means timeout or a hold pinned at a limit, `REACHED_APPROXIMATE` means a
  planned target out of reach settled at the closest pose, with each arm's
  remaining error in the message (aborted, `success` false). `CANCELED`
  means canceled, and `FAILED` covers invalid targets, TF, stale state and
  planning or execution errors. A timeout or cancel requests a stop near measured pose.
  Allow for braking distance. A failed plan before motion leaves the hold.

## Configuration

Select `robot`, `config`, `safety_config` and `sim` together. The launch
checks the pair before starting a node. Use the same controller config
for the planner. Named configs resolve under `config/<robot>/`.

| Robot | Profile | Accepted pairs | Controller keys |
|---|---|---|---|
| H1-2 | [robot.yaml](config/h12/robot.yaml) | [pairing.yaml](config/h12/pairing.yaml) | [schema](config/h12/example.controller.yaml) |
| G1 | [robot.yaml](config/g1/robot.yaml) | [pairing.yaml](config/g1/pairing.yaml) | [schema](config/g1/example.controller.yaml) |

The profile defines frames, held joints, postures and startup order. Joint
slots and limits come from safety. Keep the safety config available to the
controller so the hold accounts for the relay’s torque bounds.

## Safety and limitations

### Behavior

1. Wait for the simulation clock when enabled and fresh finite joint state.
   The first command holds measured pose with gravity compensation.
2. The follow gate waits for the command to appear on `/lowcmd`. It does
   not require the leg input to engage. Once open, it stays open.
3. The controller moves through the startup postures, then sets held
   joints. Goals lock the torso or waist at the start of the move.
4. On normal shutdown, or startup failure after publication, the final
   command releases the arms and H1-2 torso. The G1 waist stays held for
   HOMIE. A crash can leave the last targets active. Support the robot.
   Restart the whole bringup after an estop.

Keep this controller separate from `lmg_deploy`. The collision barrier
uses the installed sphere model. G1 fingers are outside its coverage and
`arms_down` is in self-collision. A deeply overlapping start can make IK
infeasible. Do not rely on the barrier to recover that pose. The configured
state-lag abort applies on hardware domain 0 only. A stale-state abort holds
the last command. The G1 hardware lag threshold is disabled by default.

## Testing and troubleshooting

From `core_ws` in a sourced ROS container on an unused simulation domain,
run the package tests with no bringup active.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_upper_ik
colcon test-result --verbose --test-result-base build/golem_upper_ik
```

The ROS tests use domain 92 and the installed safety node. Keep that domain
free. Check for zero failures and run [both closed-loop tests](../../../tests/sim/README.md).

| Symptom | Check |
|---|---|
| `upper_ik: not starting` | Compare both config names and the sim flag against the pairing table. |
| Follow gate times out | Check clock, state identity, estop samples, relay output and latched faults. |
| IK has no solution | Read the logged closest sphere pairs and `controller.d_min`. Check the initial pose and limits. |
| Planning fails | Verify planner enablement, service availability, fresh obstacle clouds and the goal’s reachability. |
| Tracking stalls | Compare measured pose, command, saturation and safety clipping. Use the rate probes in `tools/`. |

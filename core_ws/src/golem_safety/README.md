# golem_safety

## Purpose and dependencies

`safety_node` is the sole writer of the H1-2 and G1 body command topic.
It uses ROS 2 Humble and `unitree_hg` messages. Controllers send commands
through `/safety/*`. The G1 Dex3 hand driver bypasses this relay.

## Build and launch

Follow [setup](../../../docs/SETUP.md) and [paired startup](../../../docs/RUNNING.md#paired-startup).
Every bringup starts the whole safety layer through one of two launch files. For the
H1-2 that is `estop_node`, then `safety_node`. For the G1 it is `safety_node` alone.

| Launch file | Clock | Estop box (H1-2) |
|---|---|---|
| `safety_sim.launch.py` | the simulator's `/clock`, `sim` true | the one the sim serves |
| `safety_real.launch.py` | wall and boot clocks, `sim` false | the USB box |

In a simulation `estop_node` runs without its raw DDS topic `h12/estop_status_raw`, because it
opens that one on domain 0, the real robot's, whatever `ROS_DOMAIN_ID` says.

Neither takes `sim` as an argument, and each refuses one that contradicts it.
`golem_safety/safety_layer.py` builds both from `layers/<robot>.yaml`, which says what a
robot runs beside `safety_node` ([keys](config/example.layer.yaml)).
**Never start a second safety node on that domain.** On a real robot its estop node
publishes "pressed" and the running relay latches. `safety_real` and the real bringups
therefore look for 2 s for publishers of `/lowcmd` and `/estop/*` and refuse to start when
they find one (`running_stack.py`). A node started by hand with `ros2 run` is not checked.

For package development, run these commands in `core_ws` in the ROS container
with the stack stopped. The last command lists arguments without starting a relay.

```bash
colcon build --packages-up-to golem_safety
source install/setup.bash
ros2 launch golem_safety safety_sim.launch.py --show-args
```

Check `relay_started` for the intended robot, mode, limits and log directory.
A true heartbeat means inputs may engage. Confirm `input_engaged` for each
expected source before relying on its controller.

## Public interfaces

These are the default ROS names. DDS maps `/lowcmd` to `rt/lowcmd`.

| Direction | Topic | Type | QoS | When |
|---|---|---|---|---|
| sub | `/lowstate` | `unitree_hg/msg/LowState` | keep-last 1, best effort | always |
| sub | `/safety/lowcmd_in` | `unitree_hg/msg/LowCmd` | keep-last 1, best effort | `full_body_mode` |
| sub | `/safety/lowcmd_lower_in`, `/safety/lowcmd_upper_in` | `LowCmd` | keep-last 1, best effort | `split_mode` |
| sub | `/estop/triggered`, `/estop/plugged_in` | `std_msgs/Bool` | keep-last 1, best effort | `use_estop:=true` |
| pub | `/lowcmd` | `LowCmd` | reliable, keep-last 1 | always |
| pub | `/safety/heartbeat` | `std_msgs/Bool` | reliable, depth 10 | 10 Hz on the steady clock once relaying can begin: true, then false once the estop latches |

Use either the full-body input or the two split inputs. The relay takes the
newest command per input. Slots remain at zero gain until their input engages.
Joint positions use radians, velocities rad/s and torque N·m.

## Configuration

### Robot profiles

[H1-2](robots/h12.yaml) and [G1](robots/g1.yaml) define joint slots, limits,
`mode_machine` and ankle mode (`mode_pr`). The controllers share these tables.
Use `tools/generate_robot_data.py` with the robot-specific limit sources to
regenerate them. Check H1-2 stop margins against
[the asset table](../../../CL_Assets/robots/h1_2/joint_limits.yaml).

### Configs

Select `robot` and `config` together. Check [the schema](config/example.yaml)
for units, defaults and allowed fields. Match the controller using the
[golem_control pairing tables](../golem_control/README.md#configuration).

| Bringup | Default safety config | External estop |
|---|---|---|
| H1-2 simulation and hardware | [relax_safety_split](config/h12/relax_safety_split.yaml) | Enabled, simulated box or physical box |
| G1 simulation | [sim_split](config/g1/sim_split.yaml) | Disabled |
| G1 hardware | [split](config/g1/split.yaml) | Disabled |

The G1 bringups refuse full-body mode. For simulation use
`safety_sim.launch.py` on a dedicated nonzero domain. The node refuses sim
on domain 0 and simulation time without sim mode. Started without the launch
files, its `use_estop` default is false.

### Arm guard model

`golem_safety.arm_guard.ArmGuard` tells when an arm is about to touch the
robot's own body (standalone library; `golem_control` enforces self-collision in Pink QP IK). It
takes the plain URDF and `arm_guard/<robot>_spheres.yaml` (`spheres_path()`),
which holds spheres over each link; only the H1-2 has one. After a mesh or
finger change renew it with `tools/cover_links.py`. It sees no held objects,
no hand cameras and nothing below the thighs.

## Safety and limitations

### Behavior

- **Startup.** Wait for the first matching `/lowstate` and, with simulation
  time, `/clock`. Check measured limits from startup. A different robot ID
  prevents relay startup. A wrong ankle mode prevents engagement. Expect
  `mode_machine` 6 for H1-2 and 5 for G1. After engagement either mismatch
  latches the estop. There is no first-command distance check.
- **External estop.** When enabled, both box topics must arrive before
  engagement. Triggered, unplugged or silent after the first sample latches
  the estop. A failed connection at startup can latch it too.
- **Silence.** By default, quiet input or state is reported while the last targets
  continue to be relayed. A frozen leg command cannot balance the robot.
  A new writer must wait for `single_writer.handover_seconds` of silence.
  Overlapping writers on one input latch the estop.
- **A paused terminal.** `ros2 launch` stops reading its nodes while its terminal is
  paused (Ctrl-S). `safety_node`, the leg node, the whole-body policy and the arm nodes
  then drop log lines and run on. **A closed terminal or a lost SSH connection ends the
  bringup** (SIGHUP): run it in `tmux` on the robot's computer.
- **Limits.** Non-finite command fields on any body slot latch the estop.
  Measured position, velocity or torque outside estop limits or non-finite
  also latch it. The configured tick-lag check runs only on domain 0.
  In `relax_safety_split`, which the bringups start, a wrist's angle latches only
  0.3 rad beyond its mechanical stop, as a broken reading: contact may push a
  wrist onto its stop and the robot keeps standing. The stop then carries load
  that `tau_est` does not show, so the wrist's torque limit does not bound it.
- **Clipping.** The relay clips position, velocity, feed-forward torque
  and gains. With `limits.clip.total_torque_ratio` it also checks predicted
  torque, `kp × (q_cmd − q) + kd × (dq_cmd − dq) + tau`, against effort times
  the configured ratio. It reduces position error, then velocity demand,
  then feed-forward torque. Gains and damping remain unchanged. The adjusted
  position can lie outside the clip range when measured position does too.
  The bound cannot remove excess damping torque.
- **Stale state.** Beyond `total_torque_state_seconds` the total-torque
  bound pauses. Field clipping still applies. Check `torque_bound_paused`
  and `torque_bound_resumed`. A quiet input is bounded again on fresh state.
- **Optional drive fade.** In a simulation config, set `stale.fade_seconds`
  above one publish period and use positive state and active input timeouts.
  The default is zero (disabled). While feedback is too old for the torque
  bound, the relay holds its last output instead of passing new targets.
  When any engaged input or state exceeds its quiet timeout, the heartbeat
  goes false and `stale_drive_fade` starts for the whole body. Over the
  configured robot-time interval the relay scales stiffness, velocity targets
  and feedforward torque to zero. Existing damping stays active. Fresh
  feedback still limits torque. Returning inputs cannot rearm the relay.
  Support the robot and restart bringup. **Damping cannot hold a stationary
  joint against gravity.** This can cause a fall. Hardware is unvalidated.
- **Estop and exit.** Support the robot. An estop overrides any fade immediately.
  H1-2 sends a zero-gain burst then stops. G1 keeps writing zero commands.
  Investigate the cause and restart the entire bringup. Ordinary shutdown
  stops publication after handling any pending estop response, and sends no
  zero command: the last `/lowcmd` can be a full hold. What the motors do then
  is not established. In one H1-2 recording (`coop150k_standing_2` in
  [the bags](../golem_sys_id/bags/README.md)), Ctrl-C during standing left all
  27 motors holding for 0.22 s. They then switched to mode 0 and the legs
  folded. **Do not rely on this timeout, and do not use Ctrl-C as a stop.**
  G1 behavior after command silence is unmeasured.

## Testing and troubleshooting

From `core_ws` in a sourced ROS container on an unused simulation domain,
run the package tests with no bringup active.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_safety
colcon test-result --verbose --test-result-base build/golem_safety
```

Check for zero failures. The suite covers relay behavior, limits, identity,
clock handling, CRC and ROS integration. See [fixture provenance](test/fixtures/README.md).

| Symptom | Check |
|---|---|
| Startup refusal | Inspect the first fatal message for profile, config, domain or clock mismatch. |
| `relay_held` or `engage_refused` | Check state identity, ankle mode and both estop topics. |
| `input_quiet` or `state_quiet` | Inspect the upstream publisher and DDS timing. The relay may still be commanding motors. |
| `gain_clipped` or `torque_bounded` | Compare the controller gains and targets with the active limits. |
| `estop_command_written` | Preserve the reason and `estop diagnostic` arrays before restart. |

With logging enabled, copy the run directory named by `relay_started` out
before the container exits. Merge the latest run under `/tmp/golem_safety`
with `ros2 run golem_safety combine_chunks.py`.

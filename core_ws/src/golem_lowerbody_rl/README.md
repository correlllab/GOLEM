# golem_lowerbody_rl

## Purpose and dependencies

`lowerbody_controller_node` runs one TorchScript or ONNX policy for the 12
leg joints. It uses ROS 2, `unitree_hg` and [golem_safety](../golem_safety/README.md).
The robot profile selects the policy and its runtime. Fetch weights with
Git LFS during [setup](../../../docs/SETUP.md).

## Build and launch

From `core_ws` in a ROS container with bringup stopped:

```bash
colcon build --packages-up-to golem_lowerbody_rl
source install/setup.bash
ros2 launch golem_lowerbody_rl lowerbody.launch.py --show-args
```

Use [paired startup](../../../docs/RUNNING.md#paired-startup) to supply
state, safety, arm commands and the simulation clock. For an H1-2 run with
a different policy, use the manual flow with `policy:=fame` or `policy:=walk`
on `h12_sim.launch.py`. The default is ALMI. The G1 runs HOMIE.
Never start a second leg node or run this node alongside `lmg_deploy`.

Check the logged run config and policy. Wait for a settled pre-pose and
the readiness message. **Do not confirm a jump or `NOT SETTLED` report.**
On the H1-2 sim, confirm in a second sourced ROS shell on the same domain.

```bash
ros2 service call /lowerbody/confirm_engage std_srvs/srv/Trigger
ros2 topic echo /lowerbody/active_policy --once --qos-durability transient_local
```

Verify that the policy started at zero velocity and the band released.
The G1 sim releases the band before starting automatically.

## Public interfaces

| Interface | Use |
|---|---|
| `/lowstate`, `/safety/heartbeat` | Robot state and relay health |
| `/safety/lowcmd_upper_in`, `/left_grasp_frame_pose` | Arm freshness and simulated startup readiness |
| `/cmd_vel` | `Twist` in m/s and rad/s. Stale or non-finite commands become zero velocity. One still being sent when the policy starts, or when the band lets go, is ignored until it has sent zero, or nothing for `commands.timeout`, once; the log says `IGNORING`. |
| `/lowerbody/height` | `Float32` in policy-specific units. Non-finite values are ignored. |
| `/lowerbody/confirm_engage` | `Trigger` service. Read the response for readiness or refusal. |
| `/lowerbody/active_policy` | Latched `String` containing the active name or `idle` |
| `/safety/lowcmd_lower_in` | Leg PD targets for the relay |
| `/elastic_band/toggle` | Simulation-only release service |

## Configuration

| File under `config/<robot>/` | Controls |
|---|---|
| `robot.yaml` | Leg joints and approved policies. See [robot schema](config/example.robot.yaml). |
| `sim.yaml` or `real.yaml` | Startup, band, commands, IMU trim and fault limits. See [run schema](config/example.run.yaml). |
| `policies/<name>.yaml` | Runtime, weights, observations, command processing and actions. See [policy schema](config/example.policy.yaml). |

Keep joint slots and identity in the safety profile. Live
`imu_trim_{roll,pitch,yaw}_deg` parameters describe level readings within
±15°. Verify the active calibration before changing them. See the
[ALMI interface](policies/almi/README.md) and [HOMIE terms](policies/homie/README.md).
HOMIE is restricted to non-commercial use. Keep its licence and README with the weights.

## Safety and limitations

- Hardware needs physical start-position verification and a separate
  confirmation. Keep the robot supported. Real configs require confirmation
  and forbid band release. The [G1 hardware procedure](../../../docs/g1/first-session.md)
  remains blocked.
- The node waits for a true heartbeat and finite upright state. It ramps
  from measured angles to the pre-pose. Readiness requires a recent full
  second of tick progression matching the node clock and fresh arm commands.
  Simulation also waits for the first arm pose or `band.max_wait`.
  Isaac’s publish-count tick cannot satisfy this clock check.
- The band service toggles. Do not release it manually during automatic
  startup. An `enabled` reply means the band was reattached. The node does
  not retry. A failed G1 release leaves the node holding the pre-pose.
- A false or missing heartbeat after the first beat latches a fault even
  if simulation time pauses. After commands begin, state gaps, reversed
  ticks, invalid state, falls, configured excessive lag or policy failure
  can stop publication. **The safety relay keeps the last leg targets.
  The robot cannot balance on a frozen command.** Maintain support, diagnose
  the fault and restart the bringup. Never restart this node alone: it
  moves the legs as soon as it hears a heartbeat.
- On a real robot `lowerbody.launch.py` starts only with
  `start_position_verified:=true`, as the bringups do. A simulator's run
  config is refused on ROS domain 0. `ros2 run` checks the domain but asks
  for no verified pose.

## Testing and troubleshooting

From `core_ws` in a sourced ROS container on an unused simulation domain,
run the package tests with no bringup active.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_lowerbody_rl
colcon test-result --verbose --test-result-base build/golem_lowerbody_rl
```

Use a domain with interprocess DDS discovery for the safety integration
test. Check for zero failures and review skipped runtime tests. Run
[both closed-loop checks](../../../tests/sim/README.md) for shared changes.

- `lowerbody: not starting` indicates a platform, policy or startup mismatch.
- `the policy waits` identifies a missing prerequisite. Inspect the clock,
  state tick, arm stream and band service before retrying.
- Compare the timing log’s worst state gap and lag with `faults.max_state_gap`
  and `faults.max_latency` on the actual ROS path. A null latency limit
  disables that check. See [the supervisor](golem_lowerbody_rl/supervisor.py)
  for the full transition rules.

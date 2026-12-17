# Control in sim and on the robot

The G1 simulator and hardware use the same Unitree DDS topics, joint slots,
message types and CRC. Check the selected domain and configuration before
launch. **Hardware sessions remain [blocked](first-session.md).**

## The path of a command

```text
frame_task_server (arm IK) -- rt/safety/lowcmd_upper_in --+
                                                          +--> safety_node --> rt/lowcmd  (all 29 motors)
lowerbody_controller_node -- rt/safety/lowcmd_lower_in --+
  (HOMIE)
dex3_hands ------------------ rt/dex3/{left,right}/cmd ---------------------> hands (no safety layer)
everything reads <---------- rt/lowstate, rt/dex3/{left,right}/state
```

The arm controller commands the waist and arms. The leg controller runs
HOMIE. Each input engages independently. See [Safety](safety.md) for startup
checks, how the relay handles silence and what happens when a controller exits.
The hand driver bypasses the relay.

## Sim and real compared

The real and sim values are in pairs of config files; the table names them
instead of copying the numbers.

| | Real G1 | Sim |
|---|---|---|
| DDS domain | 0 | 1 or another test domain; the sim refuses 0 |
| Before the bringup | Unitree's debug mode, entered by the operator (the procedure is not written yet) | every motor off |
| Who holds the robot until the legs stand | a gantry | the elastic band, until the leg node releases it |
| Motor torques | the robot's motor drivers | PD law every physics step, in sim time |
| Silence on `rt/lowcmd` | not measured | `GOLEM_CMD_TIMEOUT` turns the motors off |
| Time | robot time on the boot and steady clocks | robot time is sim time under `use_sim_time`, paced to `GOLEM_SIM_RATE` (default real time); the heartbeat and its watchdogs stay on the steady clock |
| Safety timings | `golem_safety/config/g1/split.yaml` | `sim_split.yaml`: longer stale times, in sim time, where the controllers' wall-time delays on a loaded host add up; estop limits relaxed for the sim's contact spikes |
| Arm speed limits (`controller.v_lim`, `w_lim`, `dq_lim`) | `golem_upper_ik/config/g1/g1_split.yaml`: deliberately low for the first sessions | `sim_split.yaml` |
| The leg node | `golem_lowerbody_rl/config/g1/real.yaml`: starts only with `start_position_verified:=true`, holds the default pose until `/lowerbody/confirm_engage` | `sim.yaml`: always starts, no confirm, releases the band |
| Walking speed limits (`commands.vx`, `vy`, `yaw`) | `real.yaml`: inside the trained ranges | `sim.yaml`: the trained ranges |
| Navigation | on by default (`use_nav`): the MID-360 driver, `golem_slam`'s `config/g1/fastlio.yaml`; not yet run | on by default (`use_nav`): `config/g1/fastlio_sim.yaml` |

| Validation | Hardware procedure incomplete | See [navigation and exploration limits](navigation.md#validation-status) |

## Not known yet

These depend on the robot's side, which is not in the repository:

- how to enter debug mode on our G1, and how to confirm it
  ([First real session](first-session.md#entering-debug-mode-not-yet-written));
- what the robot does if `rt/lowcmd` simply stops;
- which frame (pelvis or torso) the real `rt/lowstate` IMU reports in;
- the real `rt/lowstate` rate and the real Dex3 hand behaviour.

More: [Safety layer](safety.md), [DDS and networking](dds.md), and the package
READMEs listed in [Packages](packages.md).

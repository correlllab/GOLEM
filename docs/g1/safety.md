# G1 safety layer

**Keep the G1 supported on a gantry.** A latched estop turns every body
motor off. A silent controller can leave motors holding the last target.
Neither state balances the robot. The [first hardware session](first-session.md)
remains blocked.

`safety_node` is the sole writer of `rt/lowcmd`. It clips commands, bounds
predicted torque using fresh state and checks measured joint limits.
Dex3 hands bypass this layer. See the [command path](control-path.md)
and [package reference](https://github.com/correlllab/GOLEM/blob/main/core_ws/src/golem_safety/README.md).

## Modes

| Mode | Configs | Input topics | Who commands the legs |
|---|---|---|---|
| split | `split.yaml` (real robot), `sim_split.yaml` (sim) | `rt/safety/lowcmd_upper_in` (arm controller: waist and arms) and `rt/safety/lowcmd_lower_in` (walking node: legs) | the walking node |
| full body | `full.yaml` | `rt/safety/lowcmd_in` | one upstream controller; the bringup refuses this mode |

`golem_bringup`'s `g1_core.launch.py` runs each safety config with exactly one
arm-controller config (`core_ws/src/golem_control/config/g1/pairing.yaml`,
applied by `golem_control.lifecycle.pairing`) and refuses the real
configs in the sim and the `sim_*` ones on the robot. With `sim:=true`, which
the sim bringup passes, `safety_node` refuses ROS domain 0, an unset
`ROS_DOMAIN_ID` included.

## Start-up

1. Verify `mode_machine` 5 and, in simulation, a live `/clock`. The relay
   starts with zero gains. It checks joint limits from the first state.
2. Check for a true `/safety/heartbeat` at 10 Hz. A latch turns it false.
3. Watch for `input_engaged` separately on each input. Unengaged slots stay
   off. The first command has **no distance check**. The arms start from
   measured pose and wait for the relay. The leg node ramps from measured
   positions to its pre-pose. Investigate any `engage_refused` reason.

## Quiet inputs and controller exit

| Event | What the relay does |
|---|---|
| Commands or state go quiet | Reports silence and continues relaying. Silence alone does not latch an estop. |
| Leg node faults | Holds the last leg target. Maintain support and stop the bringup. |
| Arm controller crashes before its final command | Holds the last arm and waist targets. |
| Arm controller sends its shutdown command | Arms go limp, waist stays held and the leg node can keep running. |
| New input writer appears | Accepts handover only after the old writer has been quiet for `single_writer.handover_seconds`. Overlap latches an estop. |

## What latches an estop

A non-finite command, conflicting writers, wrong robot identity after
engagement, or non-finite or out-of-range measured position, speed or
torque latches the estop. Check hanging joints before startup. Hardware
limits can be tighter than simulator limits. The G1 bringup has no external
estop node and its transport-lag check is disabled.

The relay writes zero commands every cycle until restart. **Restart the
whole bringup after a latch.** Restarting only safety can expose the robot
to a controller still holding a target from before the stop.

## Stopping

Ctrl+C, SIGTERM and SIGHUP stop the layer the same way: it stops publishing
`rt/lowcmd` at once (after a latch, it first writes the estop command once if
none has gone out since the latch). The sim then turns every motor off after
`GOLEM_CMD_TIMEOUT` (0.5 s of sim time); what the real G1's motors do when
`rt/lowcmd` stops has not been measured ([Control in sim and on the
robot](control-path.md)). `docker stop` can kill the node before it finishes,
so Ctrl+C the launch first.

## Logs

Events go to the node's ROS logger at their level, so they print as
`[INFO] [<time>] [safety_node]: {...}` (or `[WARN]`, `[ERROR]`) and reach
`/rosout`. Most are one JSON object after the `]: `. The main ones:

| Event | Meaning |
|---|---|
| `relay_started` | The layer is up and streams zero gains; it names the robot, the config, the mode and the log directory. |
| `engage_refused` | A command could not engage; carries the reason. |
| `input_engaged` | An input engaged; `source` names it (`split_mode_upper`, `split_mode_lower`, `full_body_mode`). |
| `input_quiet`, `input_resumed` | An input went quiet (its last command keeps being relayed), or sent again. |
| `state_quiet`, `state_resumed` | `rt/lowstate` went quiet, or came back. |
| `gain_clipped` | A commanded kp or kd above `limits.clip.kp_max` or `kd_max` (once per joint and gain). |
| `torque_bounded` | A command asked a motor for more than its total-torque bound and was cut toward the measured state (the joint, its input, the limit, the asked torque; at most every 5 s per joint while it keeps binding). |
| `estop_command_written` | An estop latched and its first command went out; carries the reason. A limit latch also logs `estop diagnostic` with the commanded and measured joints. |

State and commands are also logged to `.npz` chunks: each run writes its own
`<logging.base_dir>/<YYYYmmdd-HHMMSS>-<pid>/` (`/tmp/golem_safety` in the
G1 configs, inside the container), named in `relay_started`. Copy them out
before the container exits; `combine_chunks.py` (installed in
`lib/golem_safety`) merges one run's chunks.

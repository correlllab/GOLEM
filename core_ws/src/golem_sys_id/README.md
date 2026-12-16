# golem_sys_id

System identification of the H1-2. Its one run puts every body motor at zero torque through
`golem_safety` and records a bag, so the operator can move each joint by hand to its limits
and the measured joint ranges (and the rest of `/lowstate`) can be compared with the robot's
model. `ankle_limits` reports the ankles' stops from such a bag, left against right.

## Running it

The robot hangs from its gantry first: every motor, the legs' included, is off for the whole
run.

```bash
# real robot, onboard PC
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_zero_motors.launch.py

# dry run in the RoboCasa (or Isaac) H1-2 sim, on a sim domain, in golem_ros
ros2 launch golem_sys_id h12_zero_motors_sim.launch.py
```

Move each joint slowly to both of its stops, then Ctrl-C. The bag is
`core_ws/bags/h12_zero_motors_<YYYYmmdd-HHMMSS>` unless `bag_dir` / `bag_name` say otherwise.

The two files start the same nodes; `golem_sys_id/zero_motors_launch.py` builds both (its
docstring and the argument descriptions are the reference). `h12_zero_motors.launch.py` runs
`safety_node` with `sim` and every node with `use_sim_time` false and finds the USB estop box;
`h12_zero_motors_sim.launch.py` sets both true (`safety_node` then refuses ROS domain 0),
records the bag on the sim's `/clock` and opens the sim's estop box,
`socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>`. In order, on the wall clock:

1. at once, `ros2 bag record` of `/lowstate`, `/lowcmd`, `/safety/lowcmd_in`,
   `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in` and `/rosout`
   (`record_bag`, default true);
2. at once, `estop_node`, the hardware estop box, as every H1-2 bringup runs it;
3. after `safety_delay` (3 s), `golem_safety`'s `safety_node` (its `safety.launch.py`,
   `use_estop: true`) on this package's `config/h12/zero_torque_full.yaml`;
4. after `zero_torque_delay` (5 s), `set_zero_torque`.

## Bags

`bags/` holds recordings of the real H1-2 (`.db3` in Git LFS): this package's zero-torque runs and
the `lmg_deploy` runs of the 2026-11-24 ankle zero check and torso-IMU calibration. `bags/README.md`
describes each run, the robot's state on the day and what it showed.
## Wrist step test

`launch/h12_wrist_step.launch.py` (real robot) and `h12_wrist_step_sim.launch.py` (the H1-2
sim) step one wrist joint around where it hangs and record a bag, to measure the joint's
inertia, damping and friction. The robot hangs from its gantry. By default (`hold_arms`) the
shoulders and elbows are held at 0, upper arms down and forearms forward and level; every
other motor is off.

```bash
# real robot, onboard PC (about 30 s per joint, 40 s with the arm hold)
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_wrist_step.launch.py joint:=right_wrist_pitch_joint
# then, on the bag (analysis/README.md):
python3 analysis/extract.py <npz dir> '' core_ws/bags/<bag>
python3 analysis/wrists.py step --bag <npz dir>/<bag>.npz --joint right_wrist_pitch_joint
```

The launch starts the bag, `estop_node`, `golem_safety`'s `safety_node` (`use_estop: true`) on
`config/h12/wrist_step_full.yaml` after `safety_delay` (3 s), and `wrist_step` after
`step_delay` (5 s). With `hold_arms`, `wrist_step` (`golem_sys_id/wrist_step.py`) first ramps
the shoulders' and elbows' gains in at the angles they hang at, moves them to 0 over `arm_move_s`
on a smooth path and lets them settle for 1 s. It then takes the joint's angle q0 from the
latest `/lowstate`, ramps its gains in over 1 s at q0, holds q0 + step, q0, q0 − step, q0
for `hold_s` each, `cycles` times, and ramps the gains out; held arms then move back to where
they hung and their gains ramp out. It sends the zero command and exits. It refuses (exit 1)
any joint but the six wrists, kp above 30, kd above 2, a step above 0.2 rad, or a step within
0.1 rad of `golem_safety`'s joint limits, and with `hold_arms` an `arm_kp` above 60, an
`arm_kd` above 2 or an arm move faster than 0.5 rad/s on average (`golem_sys_id/arm_hold.py`,
shared with `joint_excite`). An arm refusal comes before
it publishes; a step refused after the arms are in moves them back out first. On Ctrl-C the
held forearms drop to hanging. When it
exits (done, refused or interrupted), the launch shuts itself down: the bag is closed with its
`metadata.yaml`, and `safety_node` and `estop_node` stop. If the launch does not exit, Ctrl-C
it; a bag left without `metadata.yaml` is recovered with `ros2 bag reindex <bag>`.

| Argument | Default | Meaning |
|---|---|---|
| `joint` | required | the wrist joint, e.g. `left_wrist_yaw_joint` |
| `kp`, `kd` | 20.0, 0.5 | the joint's gains during the steps (the policies run kp 20) |
| `step` | 0.1 | rad each side of q0 |
| `hold_s`, `cycles` | 1.5, 3 | s per target; repeats of the four targets |
| `hold_arms` | true | hold both shoulders and elbows at 0 through the steps; false leaves them off |
| `arm_kp`, `arm_kd` | 60.0, 2.0 | the arm hold's gains (about 0.08 rad of sag at a level forearm) |
| `arm_move_s` | 4.0 | s per arm move, in and out |

`config/h12/wrist_step_full.yaml` is `zero_torque_full` with kp up to 60 and kd up to 2 on every
joint (the node sends 0 on all but the tested one and the held arms), no feed-forward torque,
and the total-torque bound at 0.05 of the effort on the legs and torso, 0.25 on the shoulder
pitch and roll, 0.50 on the shoulder yaw and elbow, and 0.30 on the wrists.

## Joint excitation

`launch/h12_joint_excite.launch.py` (real robot) and `h12_joint_excite_sim.launch.py` (the
H1-2 sim) excite one joint of the hanging robot and record a bag: `mode:=step` (inertia,
damping, friction), `chirp` (frequency response, actuation delay, the hip roll's series drive)
or `sweep` (friction and damping with gravity separated). The robot hangs from its gantry with
its feet clear. By default (`hold_arms`) the shoulders and elbows are held at 0, as in the
wrist step test, all but the joint under test; every other motor is off. `reports/2026-12-16_sysid_plan.md` gives every
joint's arguments.

```bash
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=right_elbow_joint mode:=step \
  kp:=40.0 kd:=1.0 amplitude:=0.1
python3 analysis/excite.py step --bag <npz> --joint right_elbow_joint
```

The launch starts what `h12_wrist_step` does, with `config/h12/joint_excite_full.yaml` (kp up to
200 and kd up to 5 relayed, no feed-forward torque, the total-torque bound at 0.15 of the effort
on hips, knees and torso, 0.30 on the shoulder pitch and roll, wrists and ankles, and 0.50 on
the shoulder yaw and elbows) and `joint_excite`
(`golem_sys_id/joint_excite.py`). The node ramps the joint's gains in at its angle q0, moves to
q0 + `center_offset`, runs the mode, moves back, ramps out, sends the zero command and exits,
and the launch shuts down with it, as `h12_wrist_step`'s does. It
refuses, before it publishes, a joint in no group of `joint_excite.GROUPS`, a gain, amplitude,
chirp frequency (or peak chirp speed above 3 rad/s) or sweep speed over its group's cap, and an
excursion within 0.1 rad of `golem_safety`'s joint limits. Its arguments: `joint`, `mode`, `kp`,
`kd`, `amplitude`, `center_offset`, `hold_s`, `cycles`, `f0`, `f1`, `duration_s`, `speed`,
`hold_arms` (default true), `arm_kp` (60.0), `arm_kd` (2.0) and `arm_move_s` (4.0) (each
launch argument's description gives units and meaning).

With `hold_arms` the run goes as the wrist step test's: the arm gains ramp in at the hanging
angles over 1 s, the arms move to 0 over `arm_move_s` and settle for 1 s, and only then is q0
read; through the run every arm joint but the one under test stays at 0, and afterwards the
arms move back over `arm_move_s` and the gains ramp out over 1 s. That adds 6 s before the
run and 5 s after it at the defaults. An arm joint under test moves to 0 with the others (its
q0 is then about 0, so `center_offset` is measured from 0), and its gains blend from the
hold's to the request's over the ramp-in and back over the ramp-out. The limit rule applies to
that q0, and a request it refuses moves the arms back out first, then exits 1.
`hold_arms:=false` sends exactly the commands of a run without the hold.

## Analysis and reports

`analysis/` holds the offline scripts that read the bags (`analysis/README.md`: convert them
in the `ros` container, then analyse with numpy), and the wrist step test's fit; they are not
installed. `reports/` holds
what they found: `reports/2026-12-15_joint_limits_and_walking.md` (the measured joint stops
against every model in the stack, and why the robot does not walk straight). The joint-limit
table derived from it is written by `analysis/make_limits_yaml.py`.

## Ankle limits

`ankle_limits` reads a zero-torque bag's `/lowstate` and reports the ankles' stops, left
against right, in rad as `/lowstate` reports them in PR mode (pitch and roll):

```bash
ros2 run golem_sys_id ankle_limits core_ws/bags/<bag>
```

1. every push to each stop (approaches 0.5 s or more apart, within `--window`, 0.03 rad, of
   the extreme), with the other axis at that moment: the linkage makes one axis's stop
   depend on the other;
2. each ankle's pitch range at roll near 0 and roll range at pitch near 0 (within half of
   `--bin`, 0.05 rad), and the right less the left;
3. the pitch range in each roll bin, the left's beside the right's at the same and at the
   mirrored roll; a bin with fewer than `--min-samples` (50) samples is blank. A range that
   shrinks in some bins is a stop only where the push table shows pushes there.

For a usable comparison, move both ankles in one session, with roughly the same force: pitch
to each stop 4 times with the foot square, roll to each stop 4 times with pitch near 0, then
2-3 slow laps around the edge of the range, on the stops. A stop pushed by hand is good to
about 0.01-0.02 rad, so a left-right difference smaller than that is not an offset.

## `set_zero_torque`

Publishes one `unitree_hg/LowCmd` on `golem_safety`'s full-body input at `rate_hz` of robot
time: on every body slot of `golem_safety`'s `robots/<robot>.yaml`, mode `motor_mode` and q,
dq, tau, kp and kd all 0. It refuses a topic outside `/safety/`. On exit it stops, and
`golem_safety` keeps relaying its last command (zero torque) as a quiet input.

| Parameter | Default | Meaning |
|---|---|---|
| `robot` | `h12` | the `golem_safety` robot profile whose body slots are commanded |
| `topic` | `/safety/lowcmd_in` | the `golem_safety` input |
| `rate_hz` | `100.0` | Hz of robot time |
| `motor_mode` | `0` | 0 off (the stack's limp command, as `golem_safety`'s zero command) or 1 on with every gain and torque 0 |

## The safety config

`config/h12/zero_torque_full.yaml` is `golem_safety`'s `relax_safety_full` with two changes,
each commented in the file:

- kp, kd and tau clipped to 0 (`kp_max`, `kd_max`, `torque_ratio` 0): `golem_safety` relays
  no command that drives a motor, whatever an input asks;
- the estop position range widened by 0.5 rad at each end (`limits.estop.position_offset`
  -0.5), so a joint moved onto its hard stop, past the profile's table limit, does not latch
  the estop. The velocity, measured-torque, identity, transport-lag and hardware estop checks
  stay as in `relax_safety_full`. After a latch the motors stay off and the bag keeps
  recording `/lowstate`.

## Tests

In the `ros` container:

```bash
docker/scripts/docker_run.sh ros --restart bash -lc \
  'export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 && source /opt/ros/humble/setup.bash && cd /home/code/core_ws && colcon build --packages-up-to golem_sys_id && source install/setup.bash && colcon test --packages-select golem_sys_id --event-handlers console_direct+; colcon test-result --verbose --test-result-base build/golem_sys_id'
```

`test/test_zero_torque.py` checks the command on every body slot, the refusals, and that
`golem_safety_dump_config` loads the config with zero gains and torque and the widened estop
range; `test/test_ankle_limits.py` the push detection, ranges and report on synthetic traces;
`test/test_launch.py` that the real file passes `safety_node` `sim` and
`use_sim_time` false and the sim file true, the sim's estop port and the refusal of an
existing bag; flake8 and pep257 run on the package.

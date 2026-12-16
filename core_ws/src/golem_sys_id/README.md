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
## Analysis and reports

`analysis/` holds the offline scripts that read the bags (`analysis/README.md`: convert them
in the `ros` container, then analyse with numpy); they are not installed. `reports/` holds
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

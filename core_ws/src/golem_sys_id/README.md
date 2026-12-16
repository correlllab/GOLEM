# golem_sys_id

System identification of the H1-2. Its one run puts every body motor at zero torque through
`golem_safety` and can record a bag, so the operator can move each joint by hand to its limits
and the measured joint ranges (and the rest of `/lowstate`) can be compared with the robot's
model.

## Running it

The robot hangs from its gantry first: every motor, the legs' included, gives zero
torque for the whole run.

```bash
# real robot, onboard PC
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_zero_motors.launch.py

# dry run in the RoboCasa (or Isaac) H1-2 sim, on a sim domain, in golem_ros
ros2 launch golem_sys_id h12_zero_motors_sim.launch.py
```

Move each joint slowly to both of its stops, then Ctrl-C. The launch commands `motor_mode` 1
and records no bag by default; with `record_bag:=true` the bag is
`core_ws/bags/h12_zero_motors_<YYYYmmdd-HHMMSS>` unless `bag_dir` / `bag_name` say otherwise.

The two files start the same nodes; `golem_sys_id/zero_motors_launch.py` builds both (its
docstring and the argument descriptions are the reference). `h12_zero_motors.launch.py` runs
`safety_node` with `sim` and every node with `use_sim_time` false and finds the USB estop box;
`h12_zero_motors_sim.launch.py` sets both true (`safety_node` then refuses ROS domain 0),
records the bag on the sim's `/clock` and opens the sim's estop box,
`socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>`. In order, on the wall clock:

1. at once, `ros2 bag record` of `/lowstate`, `/lowcmd`, `/safety/lowcmd_in`,
   `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in` and `/rosout`
   (`record_bag`, default false);
2. at once, `estop_node`, the hardware estop box, as every H1-2 bringup runs it;
3. after `safety_delay` (3 s), `golem_safety`'s `safety_node` (its `safety.launch.py`,
   `use_estop: true`) on this package's `config/h12/zero_torque_full.yaml`;
4. after `zero_torque_delay` (5 s), `set_zero_torque`.

**Always run it with `motor_mode` 1, the launch default; do not pass `motor_mode:=0`.** In
mode 0 the H1-2's motor drivers brake the motors: a joint moved by hand meets the brake's
resistance instead of moving freely, so the measured stops, coasts and friction are wrong.
Mode 1 keeps the drivers on with every gain and torque 0, and the joints move freely.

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
| `motor_mode` | `0` (the launch files pass `1`) | 0 off (the stack's limp command, as `golem_safety`'s zero command; the drivers brake the motors, so not for moving joints by hand) or 1 on with every gain and torque 0 (every zero-torque run) |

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
range; `test/test_launch.py` that the real file passes `safety_node` `sim` and
`use_sim_time` false and the sim file true, the sim's estop port and the refusal of an
existing bag; flake8 and pep257 run on the package.

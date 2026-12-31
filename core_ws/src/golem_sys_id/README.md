# golem_sys_id

Use this package to record H1-2 joint stops, single-joint responses and hand-camera calibration
views. For existing bags, start with [offline analysis](analysis/README.md).

**Before any hardware launch, follow the [preflight and stop rules](reports/2026-12-16_sysid_plan.md).**
Each launch starts its own safety writer. Stop other controllers and support
the robot on the gantry with its feet clear. Use separate shells for simulation
and hardware. Domain 0 controls the real robot.

## Zero torque

Rehearse in the H1-2 simulator from a sourced ROS container on its nonzero domain.

```bash
ros2 launch golem_sys_id h12_zero_motors_sim.launch.py
```

For an authorized hardware run on the onboard PC, use the hardware shell.

```bash
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_zero_motors.launch.py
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
3. after `safety_delay` (3 s), `golem_safety`'s `safety_node` (`use_estop: true`) on this package's `config/h12/zero_torque_full.yaml`;
4. after `zero_torque_delay` (5 s), `set_zero_torque`.

**Always run it with `motor_mode` 1, the launch default; do not pass `motor_mode:=0`.** In
mode 0 the H1-2's motor drivers brake the motors: a joint moved by hand meets the brake's
resistance instead of moving freely, so the measured stops, coasts and friction are wrong.
Mode 1 keeps the drivers on with every gain and torque 0, and the joints move freely.

## Bags

`bags/` holds recordings of the real H1-2 (`.db3` in Git LFS): this package's zero-torque runs and
the wrist, excitation, IMU and policy recordings. The [bag index](bags/README.md)
lists recording conditions and incomplete runs.

## Joint excitation

`launch/h12_joint_excite.launch.py` (real robot) and `h12_joint_excite_sim.launch.py` (the
H1-2 sim) excite one joint of the hanging robot (including all six wrists) and record a bag:
`mode:=step` (inertia, damping, friction), `chirp` (frequency response, actuation delay, the
hip roll's series drive) or `sweep` (friction and damping with gravity separated). The robot
hangs from its gantry with its feet clear; every other motor is off, except the shoulders and
elbows with `hold_arms:=true` (below). Check the group caps in
`golem_sys_id/joint_excite.py` and the installed launch arguments with `--show-args`.

```bash
export ROS_DOMAIN_ID=0
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=right_elbow_joint mode:=step \
  kp:=40.0 kd:=1.0 amplitude:=0.1
# or a wrist joint (wrist group caps: kp <= 30, kd <= 2, amplitude <= 0.2)
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=right_wrist_pitch_joint mode:=step
```

After extraction, use the matching joint and mode in the analysis shell.

```bash
python3 analysis/extract.py /tmp/excite_npz '' "${bag:?Set the bag path first}"
python3 analysis/excite.py step --bag "/tmp/excite_npz/$(basename "$bag").npz" --joint right_elbow_joint
```

The launch starts the bag, `estop_node`, `golem_safety`'s `safety_node` (`use_estop: true`) on
`config/h12/joint_excite_full.yaml` (kp up to 200 and kd up to 5 relayed, no feed-forward
torque, the total-torque bound at 0.15 of the effort on hips, knees and torso, 0.30 on the
shoulder pitch and roll, wrists and ankles, and 0.50 on the shoulder yaw and elbow) after `safety_delay` (3 s), and `joint_excite`
(`golem_sys_id/joint_excite.py`) after `step_delay` (5 s). The node ramps the joint's gains in
at its angle q0, moves to q0 + `center_offset`, runs the mode, moves back, ramps out, sends
the zero command and exits. When it exits (done, refused or interrupted), the launch shuts
itself down: the bag is closed with its `metadata.yaml`, and `safety_node` and `estop_node`
stop. If the launch does not exit, press the estop box first, then Ctrl-C it; a bag left
without `metadata.yaml` is recovered with `ros2 bag reindex <bag>`. It refuses, before it
publishes, a joint in no group of `joint_excite.GROUPS`, a gain, amplitude, chirp frequency
(or peak chirp speed above 3 rad/s) or sweep speed over its group's cap, and an excursion
within 0.1 rad of `golem_safety`'s joint limits. Its arguments: `joint`, `mode`, `kp`, `kd`,
`amplitude`, `center_offset`, `hold_s`, `cycles`, `f0`, `f1`, `duration_s`, `speed`,
`hold_arms`, `arm_kp`, `arm_kd`, `arm_move_s` (each launch argument's description gives units and
meaning).

**Holding the arms.** With the motors off, the hanging arms rest the wrists 1.5-2 cm from the
thighs, and a wrist under test can touch them. `hold_arms:=true` (default false) first moves the
shoulders and elbows from where they hang to 0 over `arm_move_s` (4 s): upper arms down, forearms
forward and level. It holds them there at `arm_kp` 60 and `arm_kd` 2, all but the joint under
test, and moves them back after the run. The angle q0 is read once the arms are in.

- **Keep everyone and everything clear of both arms from the launch on.** The forearms swing up
  by about 1.4 rad, and back down at the end.
- The arms start only when `/safety/heartbeat` is true, so when the estop box reports late they
  wait. When the heartbeat turns false or stops for 0.5 s, the run ends and does not resume.
- **An early end lets the arms fall**, and after Ctrl-C or a crash all eight joints can stay
  driven for a while (`golem_safety`'s README, "Estop and exit"). Stop with the estop box.

## Hand-camera calibration views

`collect_hand_calibration` moves one arm at a time so that its hand camera sees a fixed
checkerboard from many sides, and saves the images with the robot's poses. Then
[`solve_hand_calibration`](#solve-a-run) works out where the cameras sit.

The collector is a client of `/grasp_frame_target` on a running H1-2 simulator bringup (`lmg_sim`
with `start_position_verified:=true`) and sends no motor command. **It refuses ROS
domain 0 without `--real-robot` ([On the real robot](#on-the-real-robot)).**

Before starting:

- fix a checkerboard with an odd (inner columns + inner rows) where both hand cameras see it whole
  from the `home` posture, beside their fingertips. About A3 with 40 mm squares, standing upright
  about 1 m from the cameras, does. Its place is not needed: each arm finds it by looking;
- measure its squares over a whole row and give their real size: 0.7 mm in 280 mm moved the solved
  cameras by up to 1.7 mm, twice that by up to 3 mm, and mostly without a warning;
- open both grippers: the clearances assume the fingers' widest reach, and closed fingers hide
  more of the image;
- set `scene` in `config/h12/hand_calibration.yaml` to the real plate and post (its defaults cover
  a border of one square and 15 mm);
- state what the arms could hit below the board, or the program does not start. For a table,
  `--surface-below-mm` is its depth below the board's centre and `--surface-extent-mm` the distance
  from there to its **farthest corner**, wherever the robot stands. `--no-surface` says that none is
  within reach. **Nothing else around the board is checked: keep the space between it and the robot
  free;**
- clear the way to `home`: the first move there comes before any board has been seen, and is checked
  against neither the board nor a table;
- start the bringup with `agent:=none` where it has that argument. The agent moves the robot without
  asking, and a goal of its own would replace the collector's;
- let the robot balance for about 75 s first. Its feet creep most at the start, and in the one
  simulator run that waited the solved cameras came out better.

In a terminal of the ROS container, on the simulator's domain, with its Calibration task, which has
no table:

```bash
ros2 run golem_sys_id collect_hand_calibration --cols 8 --rows 5 --square-mm 40 --no-surface
```

It shows each move (arm, distance, closest clearance) and waits for `go`, `skip` or `stop`;
`--auto` moves without asking. **The board stays where it is and nobody comes within reach of
either arm until the run ends:** the second arm starts as soon as the first is home, without a
pause. An arm that does not see the board from home ends with `board not found`.

**Moving the board.** For a small board that one hand sees at a time, near its camera (10 mm squares
at 0.35 m), give `--move-board`. When the first arm is done both arms go home and hold there, and
the program names the hand to put the board in front of. It waits for `go`, with `--auto` too, so it
does not start without a terminal. A stated surface must hold for both places. **The motors stay on
while you are next to the hands, and only this program waits: other programs may still send goals.
Use the estop if an arm moves. Once the board stands, step back out of both arms' reach before you
confirm.** After `go` the arm looks from home and moves only once it sees the board; without it you
are asked again, and `skip` ends the run without that arm.

`--help` lists the other arguments, and `config/h12/example.hand_calibration.yaml` every setting.

#### On the real robot

**Unmeasured on the real H1-2: this has only run in the simulator.** The program publishes no motor
command, but its goals to `/grasp_frame_target` move the arms. Follow the
[hardware startup](../../../docs/RUNNING.md#real-robot), with the robot on the gantry and one person at
the estop the whole time. The computers of the robot and the cameras need clocks that agree.

`--real-robot` allows domain 0. It has to be typed out each time, goes with neither `--auto` nor
`--move-board`, and keeps the same rules on a simulator's domain, to rehearse:

```bash
ros2 run golem_sys_id collect_hand_calibration --cols 8 --rows 5 --square-mm 40 \
  --surface-below-mm <depth> --surface-extent-mm <farthest corner> --real-robot
```

1. **Before the motors are on, mark the board's spot**, its centre at least 1.35 m in front of the
   middle of the robot. With its fingers an arm reaches at most 1.09 m from there. A step, a
   fall or a robot that swings on the gantry comes on top.
2. **Nothing stands in front of the robot yet.** The first `go` takes both arms home, checked
   only against the robot's own body. It is only offered when both are within one hop of home (`move.hop_m`, `hop_rad`), as after the
   bringup's start. From farther away the program ends without moving anything: support the robot
   and restart the bringup.
3. The program asks for the board. Carry it to its spot from the far side, never between it and
   the robot, and step back before you answer: **the motors are on.**
   Before the first move both cameras have to see all of it, its long side upright. An open finger
   hides a corner of a board that is too far to one side, as when the robot stands turned: then
   the program asks again, and the hand's newest picture in the images folder shows what is hidden.
4. Every move asks for a `go`; a move may have several hops, each checked again. The right arm
   starts after a `go` of its own.

The run ends, with the arms held, at the first goal that fails, that the clearance check cancels, or
that ends more than `move.near_enough_m` or `near_enough_rad` from its target. After a refused goal
nothing has moved, and the next one asks again. **Stopping does not release a hand that presses
against something: press the estop, with the robot on the gantry.**

It does not start when images are stamped more than 0.05 s after or 0.25 s before the newest joint
state. A smaller offset between the clocks goes unnoticed.

**Sway.** A look waits until the lidar, at the top of the body, has moved at most 20 mm and 1 deg
end to end within 3 s (`sway`), over the left foot by the leg joints and over the floor by live
odometry. The second also shows a sole that rocks, which no other check here does. Without a quiet
spell within 60 s the program says how far the body moved and asks whether to wait again. The arms
hold meanwhile. The limits are estimates, unmeasured on the real H1-2.

**Coverage.** An arm is covered with 20 different views: two tilted 35 deg or more to each of two of
the board's sides, optical axes and rolls that span 45 and 90 deg, and three views each from the
nearest and the farthest third of the distances. A tilt is the optical axis's against the board's
normal, wherever the board is in the image. The arm stops after 40 attempts and reports what is
missing. `PlannerConfig` in `view_planner.py` has these numbers, which `planner` in the settings
replaces.

It exits 0 when every arm is covered, 1 when the run ended short of that and 2 when it did not
start.

### What a run leaves

`bags/hand_calibration_<YYYYmmdd-HHMMSS>/` (`--out` names another parent folder) is ignored by
Git, since the images show the lab. The images folder's path is printed at the start and the end.

| File | Contents |
|---|---|
| `images/<arm>/view_NNN_frame_K.jpg` | the camera's own JPEG bytes |
| `<arm>/view_NNN.yaml` | one look: whether it was `accepted` and the `reason` if not, the commanded pose, the action's end, and per frame its image's path, stamp, poses, joints, corners and board pose |
| `<arm>/camera_info.yaml`, `tf_static.yaml` | intrinsics with distortion, and the static transforms |
| `run.yaml` | arguments, settings, topics, how the run ended, coverage and gaps |
| `solution.yaml` | where the cameras sit, once the run was solved |

Lengths are m, angles rad and quaternions xyzw. A run whose outcome still says `running` was
killed; the views it has are complete.

- **Poses.** `T_a_b` is the pose of frame b in frame a: `p_a = T_a_b * p_b`. So the board in the
  left foot's frame is
  `inv(T_pelvis_feet.left) * T_pelvis_mount * T_mount_optical * T_cam_board`, where `cam` is the
  optical frame (+X right, +Y down, +Z ahead). `T_mount_optical` is the nominal mount, which a
  solve replaces. Each frame's poses and joints are those at its own stamp; an image without them
  is dropped. `T_odom_pelvis` is null without live odometry.
- **Board frame.** The origin is the middle of the inner corners, +X runs along the columns, +Y
  along the rows and +Z into the board, away from the camera.
- **Corners.** Raw pixels of the saved image, lens distortion included, row by row: corner
  `row * cols + col` is at `((col - (cols - 1) / 2) * square, (row - (rows - 1) / 2) * square, 0)`.
  The first one is that whose outer square, diagonally beyond it, is dark.
- **Which frames to use.** Those of `accepted` views whose `reason` is null. An accepted view may
  hold others: they have a `reason`, and null `corners` and `T_cam_board`.
- **Epochs.** `board_epoch` counts the times the board's place in the foot's frame was lost: the
  foot may have stepped there. Coverage counts only epochs of at least 4 different views
  (`epoch_views`), since the views of an epoch say little without others of the same one, and
  `run.yaml` lists the views of each.
- **Slip.** Within an epoch the left foot stays within 30 mm and 0.06 rad of its place at the
  epoch's first view, by the odometry, and the feet within 15 mm and 0.05 rad of each other
  (`move.foot_*`). The tolerance is that wide because the odometry itself drifts. Each accepted
  view's `slip` has what had added up by then, which the solver does not use, and `odometry`: `ok`,
  `none` or `frozen`. With the last two nothing is known about slip.

### Solve a run

```bash
ros2 run golem_sys_id solve_hand_calibration <the run's folder>
```

It needs no robot. It prints the static transform from each hand's mount to its camera's link, how
far off it may be and whether it is reliable, and writes this to `solution.yaml` in that folder. It
exits 0 when every hand is reliable, 1 when one is not and 2 when nothing was solved or written.

**Nothing uses the result by itself. A person copies the values of a reliable hand** into the static
transforms of `cl_realsense/launch/h12_hand_cameras.launch.py`, **and only from a run on the real
robot:** a simulator run gives the simulator's cameras.

It allows for a left foot that creeps between the views or stepped at a new epoch, for noise in the
arm's reading, and for small errors of `camera_info`. It drops views that disagree with the rest, at
most a fifth. `solve.py` has the method.

- **`reliable` means that the views fit together, and that both hands place the board alike.** It
  takes at least 8 views, a predicted error of at most 1.5 mm and 0.2 deg, an arm that repeats
  within 0.1 deg, camera numbers near `camera_info`'s, and hands that place the board within 3 mm of
  each other. Dropped views that are neighbours, or in the last quarter, mean a possible knock.
  `reasons` says what failed.
- **The hands are not compared** after `--move-board`, with one arm only, or when one hand is not
  reliable by itself. Then nothing checks the zeros of the arm's joints, the square size, or a
  camera that shifted during the run: such hands passed up to 6 mm off.
- **Three errors show in no view:** a wrong zero of the last wrist joint, which turns the solved
  camera by as much, a wrong zero of the torso, and a bowed board (3 mm cost 1.4 mm). Check them by
  hand. A wrist pitch zero 0.5 deg off is often missed too, and cost up to 2.2 mm.
- **The real error can be larger than the predicted one.** In seven simulator runs the cameras were
  0.1 to 1.6 mm off; one hand 1.6 mm off was predicted at 0.7 mm and called reliable. A step of
  20 mm that nobody noticed, or a camera knocked by 3 mm, can pass too.

| In `solution.yaml`, per hand | Meaning |
|---|---|
| `T_mount_optical` | the camera's optical frame in the hand's mount |
| `static_transform` | the same place for the camera's link, to copy |
| `covariance` | 6x6, m and rad, of a small motion in the optical frame: x, y, z, then the turns about them |
| `camera_correction` | what the views say `camera_info` is off by: focal length (share), centre (px), k1 and k2 |
| `noise` | the foot's creep, the arm's repeatability, and whether the foot jumped at a new epoch |

### Safety and limits

- A false or lost `/safety/heartbeat`, a `/lowstate` that is silent or whose tick stands still for
  0.5 s (a paused simulator too), Ctrl-C, `stop`, three failed goals in a row or a board whose
  place is no longer known ends the run with the arms held where they are. A goal under way is
  canceled first, and the program stays for up to 60 s until it has ended. **If it prints that a
  goal was not answered, or a cancel not acknowledged, the arm may still move: use the estop.**
  `run.yaml` then says `arms_held: false`.
- Before a move the hand, its fingers and the arm are checked against the board, its post and the
  surface, along the straight line of each short hop and the straight joint motion. A hop is short
  enough for `golem_control`'s whole-body node to go on from the arm's present posture.
- Every move, the first one home too, is first played on `golem_control`'s own whole-body
  controller, from the measured joints, and `golem_safety`'s arm guard judges it with 25 mm more
  room than it keeps (`RESERVE_M` in `body_moves.py`). A move it could stop is not sent. In six
  simulator runs the moves predicted to have less than 45 mm came up to 14 mm nearer to a stop than
  that; the reserve is unmeasured on the real H1-2. A guard stop still ends the run with the arms held.
- The prediction uses the arm settings of the default whole-body policy, so the program refuses to
  start with another policy, or without the whole-body controller.
- Before an arm first moves the program counts the views within its reach, for up to three minutes.
  With fewer than wanted it asks, with `--auto` too, whether to go on or to move the board.
- A view is only taken when, by the same checks, the arm can go straight home from it, except that
  the board may be in the way: a way home that backs off is looked for when it is time to return.
- When the straight way home is out of the arm's reach or ends too near a joint's limit, home is
  tried by way of the poses the arm has seen the board from, newest first, each route checked like
  any other. Without a clear one the run ends with the arm held.
- A move under way is canceled below `clearance.clearance_m` (30 mm) at the latest. A hand that is
  nearer already may only move away, and the run stops when it does not.
- The arm server can refuse a goal before the arm moves: no joint solution, or its arm guard would
  stop it. A refused view is replaced by another; a refused way home is tried again
  `limits.return_retries` times, `return_wait_s` apart, and then ends the run with the arms held.
- The arm servers know none of these obstacles, only the robot's own body, and go directly to each
  goal. When a hand leaves the checked line the collector cancels the goal once the measured hand
  comes too near a board; the hand still needs its stopping distance.
- The board is remembered relative to the left foot. A foot that moves against the other one, or
  in the odometry, makes the collector look for the board again. Without odometry, or with a frozen
  one, both feet slipping together go unnoticed, which it says.

## Analysis and reports

Run scripts from the package directory unless the [analysis guide](analysis/README.md)
specifies another directory. Use absolute paths for recordings outside the package.

- [Interpret stops and walking data](reports/2026-12-15_joint_limits_and_walking.md)
- [Compare installed models](reports/2026-12-17_robot_model_inventory.md)
- [Validate simulation against the recorded data](reports/2026-12-17_sim_to_real.md)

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

From the repository root with no other ROS container running, use the wrapper.

```bash
docker/scripts/docker_run.sh ros bash -lc \
  'export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 && source /opt/ros/humble/setup.bash && cd /home/code/core_ws && colcon build --packages-up-to golem_sys_id && source install/setup.bash && colcon test --packages-select golem_sys_id --event-handlers console_direct+; colcon test-result --verbose --test-result-base build/golem_sys_id'
```

`test/test_zero_torque.py` checks the command on every body slot, the refusals, and that
`golem_safety_dump_config` loads the config with zero gains and torque and the widened estop
range; `test/test_ankle_limits.py` the push detection, ranges and report on synthetic traces;
`test/test_calibration_*.py` the hand-camera collector: its decisions on a simulated robot, its
route checks, the arm guard's prediction on recorded moves (`test/data`), its files, its node against a fake arm server on domain 61, localhost only,
that the board's place comes out of the yaml of a swaying robot with rendered images, and
the solver on made-up runs with a known camera, with every fault it should report;
`test/test_launch.py` that the real file includes `safety_real.launch.py` and the sim file
`safety_sim.launch.py`, and the refusal of an existing bag; flake8 and pep257 run on the package.

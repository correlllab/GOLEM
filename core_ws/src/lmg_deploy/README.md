# lmg_deploy (LocoMotionGameDeploy)

Runs a two-agent MARL policy from Locomanipulation_game (`LocoManip-Marl-Paper-v0`: LSTM actors, explicit PD at
500 Hz, a 0-20 ms target delay in training) on the H1-2. The policies live one per robot, in `policies/h12/` and
`policies/g1/` (empty so far), **one iteration at a time: a new export replaces the robot's
folder, and old ones are deleted, not kept beside it** (`policies/README.md`). `policies/h12/` holds
Skills200k_s42 at step 105,600 (LocoManip-Marl-Skills-v0: the paper task with the torso unlocked and the arm goals
`golem_skills`' grasp and pick_place send, trained on Locomanipulation_game's fix/integrate branch; its run folder is
`logs/skrl/locomanip_marl/2026-12-13_14-32-12_Skills200k_s42/` there: legs and arms trained together at 100 Hz;
arm goals hold their height over the ground, upright, so the legs crouch for low ones, and the robot keeps walking
during them; a goal's joint solution is drawn from three starts, `arm_ik.solve.draw_from_last`; the arms' agent drives the torso and both arms, 15 joints, steering them to the arm command's coupled
joint solution, re-solved every step, plus the learned residual; each actor observes its reward-share lambda; the /lowstate torso IMU with the calibrated orientation, so it
needs h12's entry in `config/imu_calibration.yaml`); its `export.yaml`'s `source` names the checkpoint. A
**legs** agent that walks on `/cmd_vel`, and an **arms** agent that reaches
wrist-pose goals along an IK trajectory plus a learned residual, given as grasp-frame targets on
`/grasp_frame_target` (Arm goals, below). One node, `marl_deploy_node`, owns all 27 joints. It publishes through the
split safety layer and obeys `/safety/heartbeat`.

Modelled on `golem_lowerbody_rl`'s `lowerbody_controller_node`. The node goes
through the same steps (pre-pose ramp, operator confirm, elastic-band
release) and uses the same heartbeat gate and watchdog: it publishes nothing, and
does not start its pre-pose ramp, until `golem_safety`'s first true `/safety/heartbeat`
(state `waiting_heartbeat`), and a false beat or none for `heartbeat_timeout` (0.5 s) after
the first latches it silent.

## Layout

| File | What it is |
|---|---|
| `lmg_deploy/controller.py` | ROS-free env step: commands (the arm command in the stance frame and its joint solution) → observations (each actor's terms as the export's `legs_obs_terms` / `arms_obs_terms` list them, in the controller's order, any left out) → joint targets; refuses an export format the shipped policy does not use (`_check_format`) |
| `lmg_deploy/kinematics.py` | Pinocchio wrist FK and the wrists' Jacobians over the upper body (torso, left 7, right 7), in the pelvis frame; the upper body's gravity torques and the arm command's coupled joint solve |
| `lmg_deploy/rotations.py` | numpy versions of the isaaclab.utils.math functions training used |
| `lmg_deploy/networks.py` | TorchScript loader for the exported actors |
| `lmg_deploy/gyro_lowpass.py` | `GyroLowpass`, the 2nd-order Butterworth training ran on the torso IMU's angular velocity |
| `lmg_deploy/imu_calibration.py` | the torso IMU's orientation calibration: the correction (`correct_imu`), the export contract (`resolve_calibration`), the kinematic tilt and the estimate, the runtime check (README "IMU calibration") |
| `lmg_deploy/calibrate_imu.py` | `ros2 run lmg_deploy calibrate_imu <bag>`: the calibration from a bag of the robot standing still on both feet |
| `config/imu_calibration.yaml` | each robot's torso-IMU calibration (`h12`, `g1`), with how and when it was measured |
| `lmg_deploy/marl_deploy_node.py` | the ROS node: safety channels, heartbeat, pre-pose, band, operator interface |
| `lmg_deploy/velocity_input.py` | ROS-free: the velocity commands' deadband (`VelocityInput`), and their staleness timeout and priority, the operator's `/cmd_vel` over Nav2's (`VelocitySources`) |
| `lmg_deploy/tick_timing.py` | ROS-free: `is_catch_up`, the node's guard that skips rclpy's catch-up tick after a tick that overran the control period, and nothing after a long tick that did not |
| `lmg_deploy/grasp_server.py` | `/grasp_frame_target`, the `/{left,right}_grasp_frame_pose` topics and the `stance` TF frame: the action server on threads of its own, the goals run by the control tick |
| `lmg_deploy/grasp_goal.py` | ROS-free: the wrist <-> grasp-frame transform from the URDF, the goals' errors and their settle judge |
| `config/example.yaml`, `config/example.export.yaml` | every key of a deploy config and of `export.yaml`, with its meaning and units (nothing loads them; `test/test_example_configs.py` keeps their keys in step) |
| `policies/<robot>/<robot>.yaml`, `{legs,arms}.pt`, `export.yaml`, `arm_goal_pool.npz` | the robot's one policy (`h12/`; `g1/` empty): what the export writes, below; the `.pt` and `.npz` files in Git LFS (`policies/.gitattributes`). One iteration at a time, old ones deleted (`policies/README.md`) |
| `bags/<name>/` | rosbag2 recordings of Explicit500 on the real robot (`policy_bag_walk`: walking to nav2 goals; `reach`: an arm goal, ended by the hardware e-stop), the `.db3` files in Git LFS |
| `test/test_controller.py` | unit tests (rotations vs Isaac Lab, Jacobian, observation layout, arm goals, the stance frame, the arm command's joint solve, `arm_ik`, the reward share, the refused export formats) on the shipped policy's deploy config (`test/shipped_policy.py`: `policies/h12/h12.yaml` with its `export.yaml` over it, as the node loads them) |
| `test/test_node_config.py` | the node refuses, at start, an export it would misread |
| `test/test_grasp_goal.py`, `test/test_grasp_server.py` | the grasp-frame maths; `/grasp_frame_target` over ROS against a stand-in controller (success, timeout, cancel, world frames through TF, the queue, refusals, each with its outcome) and the pose topics |
| `test/sim_drive.py` | a scripted drive in the Robocasa sim (stand, walk, turn, side-step, a `/grasp_frame_target` goal), measured on FAST-LIO's `/Odometry` |
| `test/test_heartbeat_gate.py` | a real node with the shipped policy on a non-zero DDS domain: silent, in `waiting_heartbeat`, until the first beat, then it pre-poses from the pose at the beat; the catch-up tick after an overrun is skipped, a tick after a long one within its period is not |
| `test/test_cmd_vel_input.py` | the velocity commands' deadband, timeout and priority (a live operator beats a Nav2 tail; Nav2 drives only while the operator is quiet), alone and in a real node (the node tests on a non-zero DDS domain) |
| `test/test_imu_calibration.py` | the calibration's math, the export contract in the controller, the estimator on synthetic kinematics |
| `test/test_tick_timing.py` | the catch-up guard: a tick right after an overrun is skipped, one after a long tick within its period is not (`test_heartbeat_gate.py` checks both in a real node) |
| `test/test_gyro_lowpass.py` | the gyro low-pass: a Butterworth at any sample rate, its step response, its restart after a dropout |

## Exporting a checkpoint

A policy's networks are Git LFS files: after cloning, `git lfs install` once and `git lfs pull` fetch them.

These commands are run in Locomanipulation_game. Exporting needs only torch, no simulator:

```bash
P=<GOLEM>/core_ws/src/lmg_deploy/policies/h12
rm -f $P/*                                                                       # the old iteration goes
python scripts/skrl/export_marl.py --checkpoint logs/skrl/locomanip_marl/<run>/checkpoints/agent_<step>.pt \
  --out $P
```

Then rebuild the package (`colcon build --symlink-install --packages-select lmg_deploy`). Replace, never add:
the launches run `policies/h12/h12.yaml` and nothing else, and an older iteration comes back from git history or
by re-exporting the checkpoint its `export.yaml` names.

It writes:
- `legs.pt` and `arms.pt`: the observation scaler, the network and the ±10 clamp. An LSTM actor exports as
  `forward(obs, h, c) -> (action, h, c)`; the node carries `h, c` from step to step and zeroes them at every reset
  (`networks.RecurrentTorchScriptNetwork`).
- `h12.yaml` (the folder's name): the deploy template (Locomanipulation_game's `evals/deploy/hw_deploy_template.yaml`),
  what no run changes: the joint order, the effort limits, the networks' files and sizes, the wrist frames
  (`config/example.yaml`). A `grasp_frame_target` block, when a policy needs other values, is added to it by hand.
- `export.yaml`: everything the run trained with (`config/example.export.yaml` documents every key), loaded over the
  deploy yaml: the rest pose, `target_limits` (GOLEM's position e-stop range: joint -> [low, high], narrowing the
  target bounds), `imu`, the control rate (`control_dt` 0.01; the node runs at its inverse), gains, stance, per-joint
  action scales, the target bounds, the gait clock, the command ranges and low-pass (`command_filter_tau`), `arm_ik`,
  `arm_goal_sampler`, `reward_share` and each actor's observation terms, which the controller checks against its own.
- `arm_goal_pool.npz`: the run's goal pool (`arm_goal_sampler.pool`): per arm the wrist poses in the stance frame and
  a joint solution of each, [torso, the arm's 7]. A goal's joint solution starts at each targeted arm's row nearest
  it, the torso at their mean (as training combines a pair of rows), so a goal from the pool is solved as training
  solved it.
- `imu`: `source: lowstate` and `frame: imu_link` (trained on the torso IMU as /lowstate reports it): the node reads
  `LowState.imu_state`'s quaternion and its gyroscope through `imu.gyro_lowpass_hz` (marl_deploy_node.py's IMU
  section). `orientation: calibrated` (the robot's static offset removed, only `imu.residual_deg` drawn): the deploy
  applies the robot's calibration and refuses to start without one ("IMU calibration" below).
- `joint_vel_lowpass`: the motor drivers' 2nd-order low-pass at ~21 Hz on the hip, knee and torso velocities
  /lowstate reports, which the run trained with. The robot does it itself, so the node reads nothing of it; it is
  there for the MuJoCo evals.
- `arm_goal_sampler.stance_height`: arm goals hold their height over the ground. The node keeps each goal in the
  stance frame, the pelvis with its height set to `stance_height` over the lower sole along the IMU's up, upright on
  the pelvis's heading (its z axis the IMU's up, its x axis the pelvis's laid level), so as the legs lower the pelvis
  a low goal comes within reach, and the pelvis's roll and pitch do not move it. It re-expresses the goal in the
  pelvis frame every step. A goal on `/grasp_frame_target` is a pelvis-frame pose taken into the stance frame when it
  starts, so a pelvis-frame target sent while the pelvis is lowered lands that much lower over the ground, and the
  same pelvis-frame pose sent again holds the pelvis wherever it is. The node broadcasts the stance frame on TF
  (`pelvis` → `stance`, 25 Hz, from the first `/lowstate`): a target with `frame_id: stance` keeps its height over
  the ground whatever the pelvis's height, and a rest posture sent in it brings the pelvis back up. Every goal rides on the stance frame, walking or standing, as in the shipped run (`world_frame_prob` 0);
  the deploy has no world-fixed goals (no odometry in the arm path). In Locomanipulation_game's MuJoCo twin the soles' ground
  is within 1 mm of the true floor standing or crouching, up to 15 mm while walking (a foot on its heel or toe).
- `arm_ik` (the arms trained with `mdp.IKPostureArmAction`, the torso unlocked: `solve.use_torso`): the arms' action
  drives the upper body, policy joints 12-26 (torso, left 7, right 7). Its target moves from its own last value to
  the arm command's joint solution (all 15 joints together, at `trajectory_max_vel` / `trajectory_max_acc`); plus
  each joint's gravity torque at the target over kp (the torso's carrying the torso and both arms; gravity in the
  pelvis frame from the IMU attitude), the pose-error integral (`integral`, once arrived: the target within
  `arrived_tol` of the solution and the solution's wrists within `arrived_reach_tol` of the goal; one coupled step
  over both wrists, the torso's column weighted by `integral.torso_weight`) and the residual (integrated with
  `residual_integrate`, latched on the goal with `freeze`). The solution (`arm_ik.solve`, mdp.ArmTargetsCommand's)
  is training's coupled damped least squares on the URDF's kinematics for both wrists at once (the torso's column
  down-weighted by `solve.torso_weight`, and a pull of the torso toward 0, `solve.torso_center_gain`, that the arms
  take up where they can; each of the three torso settings absent from the export is training's default,
  `controller.TORSO_DEFAULTS`; `kinematics.solve_upper`,
  matched to training's code within 1e-6 rad): `draw_iters` iterations from the pool's nearest rows when a goal is
  set (with `solve.draw_from_last` also from the last solution and from the default angles, each for `draw_iters`,
  keeping the one with the least wrist error plus 1e-3 x |torso|, `kinematics.upper_cost`, the earlier start of
  pool, last, default on a tie: training's `ArmKinematics.solve_best`; absent or false, the pool start alone), then
  `step_iters` every step,
  inside `low` / `high`. Navigation's is the default angles. A goal on one arm
  keeps the other arm's command, but that arm's joints may move in the solution to hold its wrist there while the
  torso turns. `reset` (engage, band release) starts the target at the measured upper body. The node runs numpy's
  OpenBLAS on one thread: its worker threads, woken by the coupled solves, stalled some steps past the 10 ms period.
  Locomanipulation_game's `evals/mujoco/sim.py` (`MarlMujoco`) is
  the same path in numpy.
- `reward_share`: each agent's lambda range in training. Each actor observes its own lambda; the node holds one per
  agent, its `reward_share_legs` / `reward_share_arms` parameters (0.5 by default), clipped into the range.

**Older export formats are refused at start**, with the key that makes them older, not run as if they were this
one (`controller._check_format`, `imu_calibration.resolve_calibration`, the node's IMU check): an IMU other than the
calibrated torso IMU (the `/livox/imu` attitude path, `imu.orientation` raw), no `arm_ik` or one without a term of
this format (its trajectory limits, `arrived_tol`, `arrived_reach_tol`, `integral`, `residual_integrate`, `freeze`,
`solve` and the solve's settings), arms of 14 joints with the torso held (`arm_ik.solve.use_torso` false or absent,
), the arm seed table of exports before LocoManip-Marl-Paper-v0 (`arm_seed_table`,
`arm_goal_frame`, `arm_goal_keeps_walking`), no `arm_goal_sampler` (stance height and pool) or `reward_share`,
`arm_goals: false`, no term lists or terms no shipped actor observes (`base_lin_acc`, `arm_goal`), no `rest_pose`,
and a settle at the mode switch (`settle_to_arm_s`, `settle_to_nav_s`).

Locomanipulation_game's `evals/deploy/parity.py` checks the deploy controller against the training env, step by
step, on the run's physics (Isaac): observations term by term, the networks against skrl, the joint targets, the
rest pose and the arm command's joint solve (`kin/arm_solve`); it syncs the controller's command and action state
to the env's (the stance frame is not compared: the env's goal is synced in the pelvis frame):

```bash
python -m evals.deploy.parity --checkpoint <same> --export $P --deploy_pkg <GOLEM>/core_ws/src/lmg_deploy
```

## Running in the sim

`golem_bringup/launch/h12/lmg_sim.launch.py` starts everything (the policy node comes from the shared
block `h12_locomanipulationgame.launch.py`):
- the state publishers;
- the split safety layer with the real robot's preset (`relax_safety_split`; ankle pitch torque e-stop 95 Nm, above sport mode's 93 Nm peak);
- `marl_deploy_node` with `policies/h12/`, behind `lmg_real`'s operator gates: `start_position_verified:=true`
  (default `false`) starts it, and it holds the pre-pose under the sim's elastic band until `~/confirm_engage`,
  then releases the band;
- SLAM: `golem_slam/launch/navigation.launch.py` with `robot: h12` (FAST-LIO, the floor-level laser scan, slam_toolbox and nav2),
  whose velocity smoother publishes on `/nav_cmd_vel` (`nav_cmd_vel_topic`), which drives the policy while no
  operator `/cmd_vel` is live.

`frame_task_server` and the lower-body RL node stay off, so this node is the only publisher on each safety channel.

Use a domain other than 0; domain 0 is the real robot. The launch refuses to start when `ROS_DOMAIN_ID` is unset or 0.

```bash
export ROS_DOMAIN_ID=42
docker/scripts/docker_run.sh robocasa env GOLEM_SPAWN_BACKOFF=0.3 \
    /home/code/h12_sim_scripts/launch_robocasa.sh --headless --task AirDryFruit --layout 1 --seed 42   # terminal 1
docker/scripts/docker_run.sh ros                                                                     # terminal 2, then:
ros2 launch golem_bringup lmg_sim.launch.py start_position_verified:=true [use_skills:=true]
ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger   # terminal 3: engage, as on the robot
```

**Launch arguments:** `start_position_verified` (default `false`, as in `lmg_real`), `use_slam` (default `true`:
navigation on `/nav_cmd_vel`), `use_rviz`, `prepose_ramp_s`, `prepose_max_vel`,
`safety_config`, `use_skills` (default `false`; `true` starts `golem_skills`, whose `/skill/frontier_explore` explores
the kitchen through Nav2: `tests/sim/test_lmg_explore.sh` runs it closed loop).

**Driving it** (from `docker exec -it golem_ros bash`). The node walks on `/cmd_vel` once engaged, the arms at the
rest pose until the first arm goal:

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"   # walk (clipped to the export's command_ranges; Ctrl-C: zero after 0.5 s)
ros2 topic echo /left_grasp_frame_pose --once   # the measured grasp frame, pelvis frame
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{left: {header: {frame_id: pelvis}, pose: {position: {x: 0.51, y: 0.18, z: 0.16}, orientation: {w: 1.0}}},
    timeout: {sec: 10}}" --feedback               # the right arm, without a frame_id, keeps its command
ros2 topic echo /marl_deploy_node/state         # idle, waiting_heartbeat, preposing, waiting_confirm, nav, arm_goal, fault: ...
```

**Arm goals** (`/grasp_frame_target`, `custom_ros_messages/action/GraspFrameTarget`; `grasp_server.py`). The interface
`golem_upper_ik`'s `frame_task_server` serves too (the action's comments are the contract); only one of them runs.
- Each target is an arm's grasp frame (`left_grasp_frame`, `right_grasp_frame`: the Magpie pinch points, 23 cm along
  the wrist in the URDF). The node takes the fixed wrist -> grasp-frame transform from the URDF it loads and gives
  the policy the `*_wrist_yaw_link` goal that puts the grasp frame on the target.
- `header.frame_id` `pelvis`: relative to the robot now. Any other frame (`odom`, `map`) is resolved into the pelvis
  frame through TF once, when the goal is accepted: the node listens to TF on a node of its own for up to 1 s and
  takes the newest transform (one more than 0.5 s of robot time old is refused). The goal then rides on the stance
  frame ("Exporting a checkpoint"): when the robot walks or sways the target moves with it, and when the legs lower
  the pelvis it keeps its height over the ground. An empty `frame_id` leaves
  that arm's command and posture as they are; a goal without any target, or with a non-finite value, aborts.
- `/cmd_vel` is a stream: the node walks on the newest message and zeroes the velocity command once that message is
  `cmd_vel_timeout` old (0.5 s, wall clock; it cannot be turned off), so a publisher that stops or dies stops the
  robot, and one message (`ros2 topic pub --once`) walks it for 0.5 s. With `nav_cmd_vel_topic` set (the lmg
  bringups pass `/nav_cmd_vel`, Nav2's velocity smoother's output) Nav2's commands are a second stream, with the same
  timeout and deadband, walked on only while the operator's `/cmd_vel` is quiet: an operator message, zero included,
  less than `cmd_vel_timeout` old wins (so a publisher that streams zeros on `/cmd_vel` holds Nav2 off), and Nav2's
  smoother, which keeps republishing its last command for its `velocity_timeout` after Nav2 stops, cannot walk the
  robot against the operator. The node logs each change of the input it walks on. A message whose norm over (vx m/s, vy m/s,
  wz rad/s) is under `cmd_vel_deadband` (0.05; 0: no deadband), or with a non-finite value, is zero velocity. Both
  exist because the legs stand only on a zero command (export.yaml's `zero_cmd_eps`): on any other they run their
  gait in the walking posture, the pelvis about 6 cm lower than standing in the RoboCasa sim, and stay there. After
  a zero the command the policy sees decays through `command_filter_tau`, and the robot stands back up in about 2 s.
  `cmd_vel_timeout` and `cmd_vel_deadband` are node parameters, which no launch file sets.
- Goals run one at a time, in the order they came; the legs keep walking on `/cmd_vel` throughout. A goal succeeds
  once every targeted grasp frame has stayed within the tolerance of its target, as the node keeps it in the stance
  frame, for the settle time, and aborts at its `timeout`
  (robot time from its start; 0: the default); a cancel or the timeout stops the targeted arms and the torso where
  they are (their command, posture and trajectory set to the measured pose and angles; the solve may then turn the
  torso back toward 0, the arms holding their wrists). After any end the arms hold their last
  command. Feedback (25 Hz) is each arm's grasp-frame error, m and rad, pelvis frame (0 without a target). `plan` is
  ignored: the policy moves directly. The result's `outcome` is `REACHED` on success, `NOT_REACHED` at the timeout,
  `CANCELED` on a cancel (of a running or a queued goal) and `FAILED` for every other abort (below).
- Tolerance, settle time and default timeout: the deploy config's `grasp_frame_target` block (`config/example.yaml`),
  else `GRASP_DEFAULTS` in `marl_deploy_node.py`: 15 mm, 0.1 rad, 0.5 s, 10 s, measured in the RoboCasa sim on
  Coop300k_s42 (LocoManip-Marl-Direct-v0); unmeasured on the shipped policy and on the real H1-2. The arms move along
  the policy's joint-space trajectory to the goal's joint solution, not a straight line, so a grasp frame can swing
  well off the line between its start and its target on the way.
- A goal is refused (aborted, with why) until the node has engaged and, in the sim, released the elastic band; a
  fault (the node latching silent), a `/lowstate` older than 1 s (`GRASP_STALE_ABORT_S`; a shorter gap only pauses
  the policy) or the episode's restart aborts the goals in flight.
- `/left_grasp_frame_pose`, `/right_grasp_frame_pose` (`geometry_msgs/PoseStamped`, `pelvis`): the grasp frames by
  forward kinematics of the newest `/lowstate`, 25 Hz, from the first `/lowstate` on (within 1.2 mm and 0.004 rad of
  TF's in the sim).
- `settle_to_arm_s` and `settle_to_nav_s` must be 0: the policy switches to its arm goal at once.

## Real robot

On the onboard PC, run `golem_bringup/launch/h12/lmg_real.launch.py` **instead of**
`h12_real_robot.launch.py`, never beside it. It starts the same drivers, state publishers, estop, safety
layer and `golem_slam` navigation stack, without `frame_task_server`, plus the shared game block on wall-clock time. Keep the lower-body RL controller
off.

```bash
export ROS_DOMAIN_ID=0
ros2 launch golem_bringup lmg_real.launch.py                                # sensors, safety, SLAM
ros2 launch golem_bringup lmg_real.launch.py start_position_verified:=true  # + the policy node
ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger          # engage
```

- `start_position_verified:=true` (default `false`) starts `marl_deploy_node`. It pre-poses all 27 joints, then holds.
- Engaging zeroes the velocity command: a `/cmd_vel` sent before the confirm is dropped, so only a new message
  after `nav` appears moves the robot. A publisher still streaming (e.g. `ros2 topic pub -r`) sets it again on its
  next message.
- The node always waits for `~/confirm_engage`, here as in `lmg_sim`, and never calls the sim's elastic band; neither is an argument.
- Drive with `/cmd_vel` and `/grasp_frame_target` as above.
- Same `safety_config` and `use_slam` arguments as the sim launch.

**Before the first real run:**
- **IMU.** The node reads the torso IMU as `/lowstate` reports it (`imu.source: lowstate`, `imu.frame: imu_link`;
  an export with another source is refused at start): the quaternion, corrected by the robot's calibration for a
  calibrated policy, and the gyroscope through the low-pass the run trained with, `imu.gyro_lowpass_hz` in
  `export.yaml` (`gyro_lowpass.GyroLowpass`, a 2nd-order Butterworth discretized exactly over each sample's dt from
  `LowState.tick`, so training's physics rate and `/lowstate`'s realize the same filter).
- **IMU calibration** for torso-IMU policies (`imu.source: lowstate`): below.
- **Safety-layer gaps.** The safety layer holds the last command on a silent channel. Its stale times only report a quiet input (`input_quiet`): in `relax_safety_split`, the lmg bringups' preset, `stale.lower_seconds` is 0.2 and `stale.upper_seconds` 0 (off), and neither stops the relay. If this node latches silent, the safety layer keeps sending its last targets until it is stopped.

## IMU calibration

The H1-2's torso IMU (`/lowstate` `imu_state`) reads its quaternion about 2-3 deg nose up with the torso level.
The policies train on a level IMU with a small residual (`imu.orientation: calibrated`, `imu.residual_deg` +-1 deg),
so the deploy must remove the robot's offset first. Policies trained before the calibration existed drew that bias in
training (`imu.quat_bias_deg`, `imu.orientation` raw or absent); this deploy refuses them.

**Convention** (training's, Locomanipulation_game's `lowstate_imu.py`): the calibration is the attitude the quaternion
reads with `imu_link` level, (roll, pitch, yaw) deg; reported = true * R_bias in the body frame, R_bias = Rz(yaw)
Ry(pitch) Rx(roll) (Isaac's `quat_from_euler_xyz`), pitch positive nose down, roll positive tilting right. The
correction is corrected = reported * R_bias^-1 (`imu_calibration.correct_imu(quat, gyro, calibration)`). Training
biases the quaternion only, so the gyro is left as reported; `rotate_gyro: true` re-expresses it in the level
frame, for an offset that is a physical mounting tilt (gyro_level = R_bias gyro_imu).

**Where it lives:** `config/imu_calibration.yaml`, one entry per robot named as its policy folder (`h12`, `g1`),
and one for its simulators (`h12_sim`: all zero, the sim's torso IMU being MuJoCo's exact attitude; `lmg_sim` runs
the node with `robot: h12_sim` through `h12_locomanipulationgame`'s `imu_calibration_robot`, and `lmg_real` keeps
the default `h12`):
`roll_deg`, `pitch_deg`, `yaw_deg` (0), `rotate_gyro` (false), or `null` while unmeasured. `marl_deploy_node` reads
its robot's entry (parameters `robot`, default the policy folder's name, and `imu_calibration_file`, default the
installed `config/imu_calibration.yaml`) and passes it to `MarlController(cfg, kin, legs, arms,
imu_calibration={...})`, which applies it inside the controller, so the observations, the arms' gravity offset
(`gravity_b`) and `step()` all see the corrected attitude. The rule, in the constructor
(`imu_calibration.resolve_calibration`):

| `export.yaml` `imu.orientation` | robot calibration set | robot calibration `null` |
|---|---|---|
| `calibrated` (needs `imu.source: lowstate`) | applied, logged | **refused** at start (ValueError) |
| `raw`, absent (older exports) or anything else | refused | refused |

**Measuring it.** Lower the robot onto level floor in the pre-pose, both soles flat, the hoist slack, and record a few
seconds still (`waiting_confirm` is enough): `ros2 bag record /lowstate`. Then, offline (inside the ROS image, or
anywhere with pinocchio and the `rosbags` library: `--msg-dir` unitree_hg's msg folder):

```bash
ros2 run lmg_deploy calibrate_imu <bag> [<bag> ...] --urdf <CL_Assets>/ros_assets/h1_2_magpie.urdf
```

It picks the still samples (every leg joint under 0.2 rad/s, the gyro under 0.1 rad/s, both knees at or below -8 Nm
`tau_est`: carrying weight, in runs of at least 1 s), takes `imu_link`'s tilt from each sole by forward kinematics
(the sole level, yaw unobservable: it stays 0), and fits the quaternion's tilt to it. Each foot gives its own estimate;
their disagreement is the quality check (over 0.5 deg it warns: a foot on its edge, uneven floor, the hoist carrying
weight, a joint zero offset). Write the value in `config/imu_calibration.yaml` with the date, the method and each
bag's numbers, only when two recordings agree within 0.3 deg in roll and pitch. On floor that is not level within
about 0.2 deg, record pairs on one spot, facing forward and turned 180 deg, and compare the pairs' means: a floor
slope flips sign with the turn. A taut hoist is fine when the pre-pose does not stand alone; a sole it lifts shows
in the feet's disagreement.

The H1-2's entry (roll +1.0, pitch -1.7, 2026-11-24) holds only with the right ankle zero offsets set on its motor
controller (motor 10 -3.4, motor 11 4.7 in the Unitree app). Without them the right sole read ~3.4 deg toe-up and
~1.2 deg rolled against the left on flat feet, so the feet disagreed by ~3 deg in every earlier recording. It is the
mean of two pairs of recordings on one spot, facing forward and turned 180 deg (a floor slope flips sign with the
turn, so a pair's mean cancels it), in the pre-pose with the hoist taut (the pre-pose does not balance alone); the
pairs agree within 0.29 roll, 0.04 pitch, and the feet within 0.41 in every recording. The torso accelerometer reads
1.0 roll, 0.65 pitch away from the leg kinematics, floor-free (the quaternion against it: roll -0.2, pitch -2.35):
most likely an IMU board tilted on `torso_link` (else an offset shared by both legs, which a flat-footed stand
cannot see); the kinematic value removes the tilt with the estimator's offset.
`config/imu_calibration.yaml` has the numbers.

**At run time,** once the policy is engaged on the torso IMU and has stood still on both loaded feet at zero command
for 5 s, the node compares the IMU tilt the policy sees with the kinematic one (the estimator's function) and warns
once if they differ by more than 1 deg.

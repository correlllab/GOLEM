# H1-2 system identification, 2026-12-16: runnable checklist

What this session measures, in the order that buys the most model per minute, on the real
H1-2. Every command, script and limit here exists on branch `golem_sys_id/2026-12-15-analysis`.
The new tools (`wrist_step`, `joint_excite`, `analysis/excite.py`, `analysis/imu_static.py`)
were run only in the RoboCasa sim (results at the end), never on the robot.

The findings this plan follows up are in `2026-12-15_joint_limits_and_walking.md`
(sections 6.4 and 7: what is measured, bounded and unidentified).

## 0. Pre-flight (15 min, before any motor is commanded)

- [ ] **Code on the onboard PC.** Branch `golem_sys_id/2026-12-15-analysis` exists only on the
      5070. Max pushes it (or copies `core_ws/src/golem_sys_id` across). Then, on the onboard
      PC: `cd ~/GOLEM/core_ws && colcon build --packages-select golem_sys_id && source install/setup.bash`.
- [ ] `ros2 pkg executables golem_sys_id` lists `set_zero_torque`, `wrist_step` and `joint_excite`.
- [ ] **Nothing else writes `/lowcmd`.** No bringup, `lmg_real`, Unitree sport mode or another
      `safety_node` is running: `ros2 node list` shows none of them. Every launch below starts
      its own `safety_node`, so run **one launch at a time**. The `wrist_step` and
      `joint_excite` launches exit by themselves after "done"; if one doesn't, Ctrl-C it. Check
      it has exited (`ros2 node list` shows no `safety_node`) before the next. A forgotten
      launch keeps recording: one wrote 22 GB in 3 h in a dry run.
- [ ] `export ROS_DOMAIN_ID=0` in every onboard terminal.
- [ ] **Gantry.** The robot hangs with its feet at least 15 cm clear of the floor, and nothing
      within reach of a swinging leg or arm. It must not twist: steady it, then check
      `ros2 topic echo /lowstate --field imu_state.gyroscope` reads < 0.01 rad/s on z. The
      2026-12-15 hang read 0.037 rad/s.
- [ ] **Hardware estop** box connected; press and release it once with
      `h12_zero_motors.launch.py` up, and check `safety_node` latches ("External estop
      triggered"); then restart.
- [ ] **Battery** above 50%; **disk** on the onboard PC: at least 10 GB free in `core_ws/bags`
      (`df -h`).
- [ ] **Right ankle offsets** in the Unitree app are still motor 10 −3.4, motor 11 4.7 (every
      ankle number holds only with them). Write down what the app shows.
- [ ] A second person on the estop for every commanded run (items 3-7).

**Abort rules, every item:** any unexpected motion, a joint that does not start near where it
hangs, a buzz or click, or a `safety_node` estop → press the estop, Ctrl-C, write down the
bag name and what happened. Do not re-run a refused or latched run without understanding why.

## Order and time

| # | item | time | robot state | value |
|---|---|---|---|---|
| 1 | e1: IMU mounting, hung still (and gyro bias) | 10 min | hung, motors off | resolves the trim conflict every policy reads |
| 2 | f: encoders (right ankle residual, left hip roll stop) | 10 min | hung, motors off | limits and ankle zero |
| 3 | a: wrist steps, all 6 | 10 min | hung, one wrist on | wrist pitch/yaw inertia (unidentified) |
| 4 | d: hip-roll chirp and step, both | 6 min | hung, one hip roll on | refit of the hip-roll series drive |
| 5 | b: steps, arms, torso, legs (21 joints) | 35 min | hung, one joint on | armature of every joint (now assumed 0.01) |
| 6 | c: sweeps on the gravity-loaded joints | 15 min | hung, one joint on | friction and damping (now unidentified or gravity-biased) |
| 7 | e2: IMU on the feet (A/B) | 15 min | on its feet, hoist taut, pre-pose | the kinematic IMU calibration, repeated |
| 8 | e3: open-loop straight walk, both ways | 15 min | walking, hoist slack | the +0.021 rad/s left yaw drift |
| 10 | optional: standing under arm motion | 5 min | on its feet, policy engaged, hoist slack, zero /cmd_vel | the real feet's creep under arm goals, the reference for the sim's 30-100 mm/min |
| – | g, h: latency, tau_est | 0 min | from items 3-6 | come out of the same fits |
| 9 | data handling | 15 min | – | bags to Git LFS |

About 2 h 30 min with changeovers, plus 5 min for the optional item 10. If time is short,
stop after item 5.

## Item 1 (e1). IMU mounting offset and gyro bias, hung still: 10 min

**Why:** `golem_lowerbody_rl`'s `real.yaml` uses roll +0.5 / pitch −2.5°, and
`lmg_deploy/config/imu_calibration.yaml` uses roll +1.0 / pitch −1.7° (PR #53, from leg
kinematics on the feet). The IMU's quaternion and its accelerometer also disagree by about
2.3° in pitch (0.68 against 2.96 on 2026-12-15, hung).

**State:** hung, still (pre-flight gyro check), every motor off.

1. `ros2 launch golem_sys_id h12_zero_motors.launch.py bag_name:=0216_imu_hung` and wait 10 s.
2. Put a digital inclinometer (or a phone level zeroed on a known level surface and checked
   by a 180° turn) on the torso's flat reference surface, the top of the torso plate or the IMU
   mount, along the body's x axis, then along y. Read roll and pitch; take a photo of the
   placement. Keep the robot still for 60 s.
3. Measure the gantry's tilt the same way on the hanging frame, so the robot's swing angle is
   known.
4. Ctrl-C.

**Limits:** motors off throughout (`zero_torque_full`).

**Analysis:** on the desktop, after item 9's conversion:
`python3 analysis/imu_static.py --bag <npz>/0216_imu_hung.npz --window 15 70`. This gives the
IMU's quaternion and accelerometer roll/pitch and its gyro bias. Mounting offset = IMU
quaternion − inclinometer, for the quaternion and for the accelerometer.

**Updates:** the one IMU calibration both `lmg_deploy/config/imu_calibration.yaml` and
`golem_lowerbody_rl/config/h12/real.yaml` (`imu_trim_deg`) should share; the gyro bias, if
any, for the same files. The training plant's IMU noise or offset model (LMG), if it carries one.

## Item 2 (f). Encoders: right ankle residual, left hip roll stop: 10 min

**State:** hung, motors off. The same `h12_zero_motors` launch as item 1 can stay up:
`ros2 launch golem_sys_id h12_zero_motors.launch.py bag_name:=0216_encoders`.

1. **Soles flat (right ankle zero).** Move each foot by hand until its sole is level by the
   phone level on the sole (both axes), and hold it 5 s, three times per foot. Call out
   "left flat" / "right flat" so it can be found in the bag by time.
2. **Ankle stops.** The `ankle_limits` procedure (package README): both ankles, pitch to each
   stop 4 times with the foot square, roll to each stop 4 times with pitch near 0, then 2-3
   laps on the stops.
3. **Left hip roll, upper stop.** Move the left leg slowly outward (abduction) to its stop,
   three times; then the right leg's mirror (right hip roll, its lower stop), three times.
   The 2026-12-15 value 3.174 rad came from one run only.

**Limits:** motors off. Move slowly; the hip roll stop is far out, so support the leg's weight.

**Analysis:**
- `ros2 run golem_sys_id ankle_limits core_ws/bags/0216_encoders` (the right ankle's pitch
  residual at both stops; 2026-12-15: +0.021).
- The joint stops: `python3 analysis/limits.py`, after adding `0216_encoders` to
  `sysid_common.ZERO_TORQUE_BAGS`.
- Soles flat: the ankle pitch and roll each time the sole was held level; right − left is the
  residual by the level.

**Updates:**
- The right ankle residual: the calibration entry of CL_Assets' joint table; and either a
  motor 10 offset change in the Unitree app (then re-check, and every ankle and IMU number
  changes) or a software offset. Max decides.
- The left hip roll upper stop: `make_limits_yaml.py` re-run, then CL_Assets' table.

## Item 3 (a). Wrist steps, all six: 10 min

**State:** hung, every motor off except the wrist joint under test.

For each of `left_wrist_roll_joint`, `left_wrist_pitch_joint`, `left_wrist_yaw_joint` and the
three `right_` ones (about 30 s each, plus 8 s of start-up):

```bash
ros2 launch golem_sys_id h12_wrist_step.launch.py joint:=right_wrist_pitch_joint \
  bag_name:=0216_wrist_step_right_wrist_pitch
# the launch exits by itself after "wrist_step: done, zero command sent"; if it doesn't, Ctrl-C
```

**Limits** (enforced by `wrist_step`, which refuses before it publishes): wrist joints only;
kp ≤ 30 (runs 20), kd ≤ 2 (runs 0.5); step ≤ 0.2 rad (runs 0.1); 0.1 rad inside the joint
table. `wrist_step_full.yaml`: no feed-forward torque; the total-torque bound is 0.30 of the
effort (5.7 N·m) on the wrists and 0.05 everywhere else.

**Analysis:** `python3 analysis/wrists.py step --bag <npz>/0216_wrist_step_<joint>.npz --joint <joint>_joint`.
Gives I, b, c and per-step overshoot. Compare I with the URDF links (0.0024 / 0.0121 / 0.0107)
and the MJCF's (0.0019 / 0.0158 / 0.0133).

**Updates:** wrist armature (I − links) and the wrists' damping and friction in CL_Assets'
dynamics table (4090 GOLEM), the MJCFs, and LMG's actuator armature in `assets/h1_2.py`.

## Item 4 (d). Hip-roll series drive: chirp and step, both sides: 6 min

**Why:** `golem_robocasa/h12_drive.py`'s rotor-spring-link model (J 0.08, k 2000, c 10) was
fitted with the link at the MJCF's damping 10 and must be refitted with the new damping.
The robot's 20 Hz hip-roll ringing is what it reproduces.

**State:** hung, one hip roll on at the walking gains.

```bash
# chirp, 1-25 Hz at the policies' hip gains (about 35 s each)
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=left_hip_roll_joint mode:=chirp \
  kp:=200.0 kd:=5.0 amplitude:=0.018 f0:=1.0 f1:=25.0 duration_s:=20.0 \
  bag_name:=0216_excite_left_hip_roll_chirp
# step at the same gains, for the ring-down (about 30 s each)
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=left_hip_roll_joint mode:=step \
  kp:=200.0 kd:=5.0 amplitude:=0.05 cycles:=3 bag_name:=0216_excite_left_hip_roll_step
# each launch exits by itself after "joint_excite: done"; if it doesn't, Ctrl-C
# then the same two for right_hip_roll_joint
```

**Limits** (`joint_excite`'s hip group): kp ≤ 200, kd ≤ 5, amplitude ≤ 0.15, chirp f1 ≤ 30 Hz
and peak target speed 2π f1 amplitude ≤ 3 rad/s (0.018 × 25 Hz: 2.8). The total-torque bound
is 0.15 of the effort (30 N·m) on the hips.

**Analysis:**
- `python3 analysis/excite.py chirp --bag <npz>/0216_excite_left_hip_roll_chirp.npz --joint left_hip_roll_joint`:
  the frequency response q / q_cmd per band. In the sim (which runs `h12_drive.py`) it gave
  gain 0.081 at −82° in 20-25 Hz. The rigid I/b/c fit it also prints is **not valid** for the
  hip roll, whose encoder sits on the rotor side of a spring.
- The drive refit (J, k, c, with the link at the new damping) is a fit of `h12_drive.py`'s model
  to this frequency response and step. It needs writing. It belongs with the c6 session that
  owns `h12_drive.py` and LMG's `evals/mujoco` drive fit (`drive20.json`).

**Updates:** `golem_robocasa/h12_drive.py` (`DRIVE_J`, `DRIVE_K`, `DRIVE_C`, `DELAY_STEPS`) and
LMG's MuJoCo eval plant; the hip rolls' MJCF damping may drop from 10 only after this refit.

## Item 5 (b). Steps on every other joint, hung: 35 min

**Why:** armature is assumed 0.01 on every joint but the wrists. Unitree's own models
disagree (0, 0.01, 0.1), and the big leg motors (M107) are unpublished.

**State:** hung, one joint on. Order: arms, then torso, then legs, so a problem shows on a
light joint first. Each run is about 25 s plus 8 s of start-up.

| joint (both sides) | kp | kd | amplitude | center_offset | note |
|---|---|---|---|---|---|
| shoulder pitch | 40 | 1.0 | 0.1 | 0 | arm hanging |
| shoulder roll | 40 | 1.0 | 0.1 | +0.3 left, −0.3 right | away from the inward stop (0.20-0.22) |
| shoulder yaw | 40 | 1.0 | 0.1 | 0 | |
| elbow | 40 | 1.0 | 0.1 | 0 | |
| torso | 100 | 3.0 | 0.1 | 0 | turns the hanging legs against the upper body; inertia is the legs' about the vertical |
| hip yaw | 100 | 3.0 | 0.1 | 0 | |
| hip pitch | 100 | 3.0 | 0.1 | 0 | leg hanging |
| hip roll | 100 | 3.0 | 0.1 | 0 | (and item 4 at kp 200) |
| knee | 100 | 3.0 | 0.1 | 0.3 | away from its stop (validated in the sim) |
| ankle pitch | 30 | 1.0 | 0.08 | 0 | linkage: 2 motors |
| ankle roll | 30 | 1.0 | 0.08 | 0 | linkage: 2 motors |

```bash
ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=<side>_<joint>_joint mode:=step \
  kp:=<kp> kd:=<kd> amplitude:=<amplitude> center_offset:=<offset> cycles:=2 \
  bag_name:=0216_excite_<side>_<joint>_step
# the launch exits by itself after "joint_excite: done"; if it doesn't, Ctrl-C
```

**Joints safe to step while hung:** every joint above, at these gains, with the robot on the
gantry and the feet clear. `joint_excite` refuses any joint outside its groups, any gain,
amplitude, frequency or speed over its group's cap, and any excursion within 0.1 rad of the
joint table, before it publishes. The **ankles** move through a two-motor linkage: in PR mode
the commanded pitch and roll are joint angles, but the inertia the fit sees includes both
motors reflected through the linkage. The fit gives that total, which is what the sims need
(the URDF holds only the foot). Do not step an ankle with the foot touching anything.

**Limits** (`joint_excite_full.yaml`): kp ≤ 200 and kd ≤ 5 relayed for any joint; no
feed-forward torque; the total-torque bound is 0.15 of the effort on hips, knees and torso
(30-45 N·m) and 0.30 on arms, wrists and ankles. `joint_excite`'s group caps are lower:
arm kp 60, torso 100, knee 150, ankle 40.

**Analysis:** `python3 analysis/excite.py step --bag <npz>/0216_excite_<side>_<joint>_step.npz --joint <side>_<joint>_joint`.
It prints I, b, c, the gravity terms, the actuation delay (item g) and tau_est against the
PD-law torque (item h). Armature = I − the URDF's distal links (`analysis/link_inertia.py`; at
q = 0, so for the knee at +0.3 and the arms in their pose it is approximate).

**Updates:** per-joint armature and damping in CL_Assets' dynamics table and the MJCFs (4090
GOLEM); LMG's per-joint actuator armature in `assets/h1_2.py` (now 0.01 everywhere), so that
training and the sims share the plant.

## Item 6 (c). Sweeps on the gravity-loaded joints: 15 min

**Why:** on hip pitch and roll, knee, shoulder pitch and roll and elbow, gravity acted during
the motors-off coasts, so their friction is unidentified and their damping gravity-biased. A
slow sweep cancels gravity: at each angle it is the same moving up as moving down, so half
the torque difference is c + b v. Two or more speeds separate c from b. Hip yaw is repeated
too, since its left and right friction disagree (0.99 against 0.30 N·m).

**State:** hung, one joint on.

For each of: knee, hip pitch, shoulder pitch, elbow (both sides; hip roll and shoulder roll if
time), and hip yaw (both), run three speeds:

```bash
for v in 0.05 0.1 0.2; do
  ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=<side>_<joint>_joint mode:=sweep \
    kp:=<60 arms | 150 legs> kd:=2.0 amplitude:=0.15 speed:=$v cycles:=2 center_offset:=<as item 5> \
    bag_name:=0216_excite_<side>_<joint>_sweep_$v
  # the launch exits by itself after "joint_excite: done"; if it doesn't, Ctrl-C
done
```

Each speed takes 4 × amplitude × cycles / speed (24, 12, 6 s) plus 12 s. Keep the speed ≤ 0.2
and the amplitude ≥ 0.15: in the sim a sweep at 0.4 rad/s over ±0.15 never reached a steady
speed and overstated c + b v.

**Limits:** `joint_excite`'s sweep speed caps: arms 0.5, legs 0.5, torso 0.3, ankles
0.3 rad/s; and the group gain and amplitude caps as item 5.

**Analysis:** `python3 analysis/excite.py sweep --joint <side>_<joint>_joint <npz>/0216_excite_<side>_<joint>_sweep_0.05.npz <npz>/..._0.1.npz <npz>/..._0.2.npz`:
c (Coulomb, N·m) and b (viscous, N·m·s/rad).

**Updates:** frictionloss and damping in CL_Assets' dynamics table and the MJCFs; Isaac joint
friction in LMG's `assets/h1_2.py` (now none).

## Item 7 (e2). IMU calibration on the feet, A/B: 15 min

**State:** on its feet in the pre-pose, hoist taut, not engaged; the 2026-11-24 procedure
(`bags/imucal_ankle_calibration_2026-11-24_README.txt`: one taped spot, A facing forward, B
turned 180°, 40 s each, two pairs).

```bash
ros2 launch golem_bringup lmg_real.launch.py start_position_verified:=true   # pre-pose only, do not confirm
ros2 bag record /lowstate -o core_ws/bags/0216_imucal_A1   # 40 s, then B1, A2, B2
```

**Analysis:** `ros2 run lmg_deploy calibrate_imu 0216_imucal_A1 0216_imucal_B1 0216_imucal_A2 0216_imucal_B2 --urdf /home/code/CL_Assets/ros_assets/h1_2_magpie.urdf`.
Compare with item 1's hung mounting offset and with PR #53's roll +1.0 / pitch −1.7.

**Updates:** `lmg_deploy/config/imu_calibration.yaml`, and `golem_lowerbody_rl`
`config/h12/real.yaml` `imu_trim_deg` to the same value.

## Item 8 (e3). Open-loop straight walk, both directions: 15 min

**Why:** in every 2026-11 Nav2 walk the robot yawed left about +0.021 rad/s beyond its command
(report section 3). Nav2 hid it by steering. This is a gait effect, not a gyro bias: it showed
in the lidar odometry as well as the torso gyro.

**State:** walking on level open floor, at least 6 m clear, hoist slack but attached, with
item 7's IMU calibration applied.

```bash
ros2 launch golem_bringup lmg_real.launch.py start_position_verified:=true
# engage: ros2 service call /marl_deploy_node/confirm_engage std_srvs/srv/Trigger
ros2 bag record /lowstate /lowcmd /cmd_vel /Odometry /rosout -o core_ws/bags/0216_straight_A
ros2 topic pub -r 20 -t 200 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"   # 10 s
# stop, turn the robot 180 deg by hand, repeat as 0216_straight_B
```

**Limits:** the policy's own; the operator on the estop; abort on any stumble.

**Analysis:** `python3 analysis/walking.py tracking` with the two bags added to its `WALKS`
table (wz bias = measured − 0). The A/B pair cancels floor slope.

**Updates:** report section 3.5; if the drift remains with the IMU calibrated and the right
ankle re-zeroed, it is the policy's (LMG training) and the next check is the same command in
the sim.

## Item 10 (optional). Standing under arm motion: 5 min

**Why:** in the sim (c6), the feet creep 30-100 mm/min while the arms move. The real feet in the
coop150k bags creep only a few mm, but those bags have almost no arm motion. A real standing bag
with skill-like arm goals is the missing reference.

**State:** after item 8, on its feet on level floor, `lmg_real` engaged and standing, hoist
slack but attached, **zero `/cmd_vel`**. `ros2 topic info /cmd_vel` shows no publisher, and
Nav2 has no goal; `lmg_deploy` takes no `/cmd_vel` as zero velocity. The item 7 IMU
calibration is applied. Mark both feet's outlines on the floor with tape before starting.

```bash
# terminal 1 (onboard): lmg_real running and engaged since item 8
# terminal 2 (onboard): record, with the action's hidden topics
ros2 bag record --include-hidden-topics -o core_ws/bags/0216_stand_arm_goals \
  /lowstate /lowcmd /Odometry /tf /tf_static /left_grasp_frame_pose /right_grasp_frame_pose \
  /marl_deploy_node/arm_goal /marl_deploy_node/state /grasp_frame_target/_action/status \
  /grasp_frame_target/_action/feedback /cmd_vel /rosout
# terminal 3: 60 s quiet stand (baseline), then 20 left-arm goals as golem_skills sends them
# under lmg_deploy (stance frame, the 'prep' pinch pose of golem_skills.robots.H12_LMG_PREP as
# home, the right arm holding), then 60 s quiet stand
sleep 60
Q='orientation: {x: -0.1359, y: 0.2319, z: -0.0340, w: 0.9626}'   # H12_LMG_PREP left
PREP='0.40 0.27 -0.03'
for g in '0.48 0.27 -0.03' '0.40 0.18 -0.03' '0.40 0.34 -0.03' '0.40 0.27 0.06' \
         '0.40 0.27 -0.10' '0.46 0.20 0.03' '0.34 0.30 -0.08' '0.48 0.30 -0.08' \
         '0.36 0.22 0.05' '0.44 0.25 -0.12'; do
  for p in "$g" "$PREP"; do
    set -- $p
    echo "$(date +%T.%N) goal left $1 $2 $3" >> core_ws/bags/0216_stand_arm_goals.log
    ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
      "{left: {header: {frame_id: stance}, pose: {position: {x: $1, y: $2, z: $3}, $Q}}, \
        timeout: {sec: 6}}" | grep -E 'outcome|message' >> core_ws/bags/0216_stand_arm_goals.log
    sleep 3
  done
done
sleep 60
# then Ctrl-C the recorder (terminal 2)
```

The ten targets sit within ±0.09 m of `prep` (forward, in, out, up, down and diagonals, the
lowest a place-like height). That's inside the arm policy's training pool around `prep`, and
`lmg_deploy` clips every arm target to its own limits. Each goal runs at most 6 s, then holds
3 s; the whole item takes about 5 min.

**Limits:** the policy's own, and `golem_safety` (`relax_safety_split`) as in every `lmg_real`
run. The operator stays on the estop. Abort if a foot slips, lifts or leaves its tape outline, or
if the stand starts to oscillate.

**Analysis:**
1. Convert: `python3 analysis/extract.py <npz dir> "/Odometry,/marl_deploy_node/state,/rosout" core_ws/bags/0216_stand_arm_goals`.
2. Feet: c6's `real_feet.py` (forward kinematics from `/lowstate`: the left foot's pose in the
   right foot's frame over time; a shift means a foot slid). Run it on the bag over the baseline,
   the goals and the after windows, as c6's README gives.
3. Pelvis: `python3 analysis/walking.py drift --bag <npz>/0216_stand_arm_goals.npz --window <a> <b>`,
   for the same three windows. It gives the pelvis's drift rate (mm/min) and heading change from
   FAST-LIO. On the coop150k quiet stands this is 12-14 mm/min. Over half-minute windows it is
   dominated by sway: a stand oscillating after a walk read 110 mm/min. Use the 60 s windows, and
   read the feet's creep from step 2.
4. Compare the goals window with the baseline. Then compare with the sim's 30-100 mm/min under
   the same goals (c6).

**Updates:** none in GOLEM. It is the reference for c6's sim foot-creep question: foot contact
friction and the plant in LMG training and the MuJoCo evals.

## Items g and h: latency and tau_est (from items 3-6, no extra time)

- **Actuation delay (g):** `excite.py step` and `chirp` fit the delay, 0-20 ms in 2 ms
  steps, from the relayed `/lowcmd` to the joint's response (`/lowcmd` and `/lowstate` are
  both recorded on the onboard PC). The chirp's phase at low frequency checks it.
  **Updates:** `h12_drive.py` `DELAY_STEPS` and LMG's action delay.
- **tau_est (h):** every step and chirp fit prints tau_est / PD-law torque. 1.0 means the
  driver reports the PD torque it applies; another value is the torque constant's error,
  which golem_safety's measured-torque estop (`limits.estop.torque_ratio`) inherits.
  **Effort limits:** not measured. That would need a joint blocked against a load cell at
  full torque, which is not safe on the gantry and is out of scope.

## Item 9. Data handling: 15 min

1. Copy the day's bags from the onboard PC to the desktop:
   `rsync -av unitree@<onboard>:~/GOLEM/core_ws/bags/0216_* core_ws/src/golem_sys_id/bags/`
   (the bags directory's `.gitattributes` already puts `*.db3` in Git LFS; `metadata.yaml`
   stays plain text).
2. Add a 2026-12-16 section to `bags/README.md`: per bag, the item, the joint, the arguments,
   the robot state, and what went wrong if anything (the right ankle's app offsets as read in
   pre-flight).
3. Check every bag has its `metadata.yaml`. If a bag lacks it (a launch killed rather than
   shut down), run `ros2 bag reindex <bag>` on it first; `extract.py` can't open it otherwise.
4. Convert for analysis (in the `ros` container):
   `python3 analysis/extract.py /home/code/core_ws/build/sysid_npz "" <bag> ...`; for item 8 add
   `"/Odometry,/cmd_vel,/rosout"` as the topics.
5. A branch from `main` (`golem_sys_id/2026-12-16-bags`), `git add` the bag directories by
   path, commit, and a pull request like #101. Max merges.

## Sim dry runs of the new tools (2026-12-15, RoboCasa H1-2; its MJCF has damping 10, armature 0.1, frictionloss 0.2 on every joint)

| run | fit | the sim's model |
|---|---|---|
| right wrist pitch, `wrist_step` | I 0.131, b 9.87, c 0.193 | armature 0.1 + links, damping 10, friction 0.2 |
| right elbow, `joint_excite` step (kp 40) | I 0.180, b 10.2, c 0.18, tau_est/PD 0.999 | armature 0.1 + links 0.116, damping 10, friction 0.2 |
| right knee, step about +0.3 (kp 100) | I 0.287, b 10.8, c 0.10, delay 10 ms | armature 0.1 + links (0.31 at q = 0), damping 10, friction 0.2 |
| left hip roll, chirp 1-25 Hz (kp 200) | gain 0.081 at −82° in 20-25 Hz; rigid fit invalid | `h12_drive.py`: documented 0.10 at −86° at 20 Hz |
| right shoulder pitch, sweep 0.167 rad/s | c + b v = 1.89 N·m | 0.2 + 10 × 0.167 = 1.87 |
| right shoulder pitch, sweep at 0.4 rad/s, ±0.15 | 3.46 (overstated: never reached a steady speed) | 2.89 |
| right knee, step with no centre offset | refused (the excursion leaves the joint table's margin) | – |

The sweep's acceleration filter, added after the 0.4 rad/s run, has not been re-run in the sim.

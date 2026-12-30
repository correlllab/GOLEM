# golem_sys_id bags

Recordings of the real H1-2 that its calibration and model are checked against, rosbag2 sqlite3.
The `.db3` files are in Git LFS (`.gitattributes`); `metadata.yaml` stays plain text.

## `PaperV3_100Hz` driven by the agent: steps, Nav2, arm moves, a grasp, 2026-12-30

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `1230_agent_nav_and_arms` | 2026-12-30 14:37 | 1266 s | `lmg_real` with SLAM, Nav2 and the agent onboard, `PaperV3_100Hz` agent_124800, started in the saved place `lab`; confirm at 17.5 s. The operator's prompts and the agent's answers are in `/rosout` (`agent_chat`). The bag ends with the robot engaged and the estop never pressed |

Recorded with `h12_desktop.launch.py bag_name:=`: its topics are `golem_bringup/bag.py`'s, without
pictures or point clouds. There is no `npz/` extraction yet.

- **Control ticks were late in every minute: 2.4 to 17.8 % over 10 ms**, longest 64 ms, against the 1 %
  above which `golem_control`'s README says not to walk or move the arms. The policy kept its balance.
- The node's IMU check, after 5 s standing, read a pitch difference to the kinematics of +1.47 deg,
  over its 1 deg warning; roll -0.62 deg.
- `/skill/step`: two 0.5 m steps ahead (69 s, 80 s) settled 5.5 and 5.7 cm short. A step back of 0.3 m (666 s) needed
  three corrections, and the skill did not see the base come to rest. A step 0.12 m back and 0.20 m to the
  right beside a table (1019 s) went ahead instead and ended on a mapped obstacle; Nav2's guard also
  reported the footprint 0.13 m from the workspace's edge. A step back of 0.24 m (1079 s) ended on an obstacle too.
- Nav2: one goal of the agent's (633-638 s) succeeded, after a first plan refused with "Starting point in lethal space".
- Grasps of a blue block with the left hand: the first closed on nothing (849 s), the second had no reachable approach
  (904 s), the third held and lifted it 10 cm (974 s). It was never placed on the red block: no release pose was
  reachable (999 s), and later the arm guard stopped the left wrist 3 mm from the torso (1123 s).
- The operator moved the arms by hand before 534 s, so the arms' offsets from their targets around
  480-534 s are not a control error.
- The head camera failed to start and delivered nothing at first; it was slow or without depth at times later.

## `PaperV3_100Hz` standing, and a Nav2 drive, 2026-12-30

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `1230_lmg_engage` | 2026-12-30 13:28 | 559 s | `lmg_real` with SLAM, no agent: confirm at 68.5 s, then standing for 490 s without a goal |
| `1230_lmg_engage3` | 2026-12-30 14:29 | 328 s | three starts of `lmg_real` with SLAM, the agent's tool server not running; the third engages at 169.7 s and stands until the operator's estop at 313.8 s |
| `1230_lmg_map2` | 2026-12-30 14:16 | 268 s | engaged at 11.7 s; one Nav2 drive (173-193 s) before any polygon was confirmed; polygon confirmed at 220 s, place `lab` saved at 253 s |

Same topics as `1230_agent_nav_and_arms`, which ran 20 min later on the same policy. No `npz/` extraction yet.

- **Late control ticks follow the cameras that deliver.** All four runs had SLAM and Nav2 onboard:

  | Run | Hand cameras | Head camera | Agent | Ticks over 10 ms, per minute |
  |---|---|---|---|---|
  | `1230_lmg_engage` | no frames | on | off | 0.0-0.1 % |
  | `1230_lmg_engage3` | no frames | off and on | off | 0.0-0.6 % |
  | `1230_lmg_map2` | on | none until about 220 s | off | 0.4-1.1 % |
  | `1230_agent_nav_and_arms`, to 419 s | on | none | on | 2.4-6.6 % |
  | `1230_agent_nav_and_arms`, from 435 s | on | on, at times slow | on | 3.0-17.8 % |

  These are different runs, not a controlled comparison, and no CPU load was recorded: the last two rows also have the
  agent, its images and more motion.
- Standing sway in `1230_lmg_engage`, from `/Odometry` in windows of 30 s after the first: at most 2.0 cm in x and 2.8 cm in y.
  In `1230_lmg_map2` it was up to 7.6 and 3.6 cm before the drive. Whether the rope carried load is not recorded.
- The IMU check, after 5 s standing, read pitch differences of +1.30, +1.23 and +1.40 deg to the kinematics, over
  the 1 deg warning in each.
- The Nav2 drive walked back and forth about 2.5 m in 20 s at up to 0.20 m/s per axis, torso roll within -2.4 to +4.4 deg.

## `PaperV3_100Hz` with the arm residual off: walks, arm goals and a grasp try, 2026-12-23

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `1223_paperv3_100hz_residual_off_engage` | 2026-12-23 14:22 | 337 s | `PaperV3_100Hz` agent_124800 with `arm_residual_scales` 0 (GOLEM PR #150) and the arm guard on, from the settled pre-pose: confirm at 38.3 s, two Nav2 goals (64.2 s, 86.5 s), then `/grasp_frame_target` goals from 135.7 s to 277 s; ended on the operator's estop at 331.7 s |
| `1223_paperv3_100hz_grasp_place` | 2026-12-23 14:41 | 369 s | taken as the same policy (the bag has no `export:` line), recorded from after an engage: `/skill/locate` at 19.3 s and 111.3 s, `/skill/grasp` on a red block at 124.9 s and 171.1 s, one Nav2 goal at 220.6 s, then arm goals from 286.4 s; ended on the operator's estop at 358.7 s. No `/skill/place` ran, whatever the name says |

Same topics and `npz/` extraction as the 2026-12-21 bags below. No camera topic is in either bag:
what follows about images is from the nodes' log lines and from a live check of the topics between the two runs.

**Camera topics:**

- **The skills and YOLO read a hand colour topic that nothing publishes.** The D405 hand cameras publish
  `/realsense/<left|right>_hand/color/image_rect_raw` (and `/compressed`). `golem_skills`
  (`base.py` `COLOR_STREAM`) and `yolo_server` subscribe to `.../color/image_raw/compressed`, the head
  camera's name. In the second bag `yolo_server` logs "no frames received yet" for both hands to the
  end and, after the cameras reconnected, never for the head. The skills node can be started with
  `-r /realsense/<hand>/color/image_raw/compressed:=/realsense/<hand>/color/image_rect_raw/compressed`
  for each hand; `h12_real_desktop.launch.py` has no argument for it.
- **All three cameras can also fail at the source.** Between the runs neither hand camera delivered
  images, and the head delivered colour and raw depth but no `aligned_depth_to_color`, which locate and grasp
  need, although every topic was advertised. The hand drivers logged "Frames didn't arrived within 5 seconds" up to 55 s
  into the second bag, and the first locate failed for want of a head frame. All three devices
  disconnected at 56-61 s and came back; the head was then complete and locate worked. The bag does
  not say what reconnected them. This happened with the hand cameras started 15 s after the head (PR #161).

What the runs showed:

- Walking: all three Nav2 goals succeeded. In the first bag: largest leg-target step in the first 0.5 s
  0.089 rad, walking mean 0.018-0.021 rad, torso pitch -6.4 to -1.0 deg.
- Locate and detection: with the head camera back, Gemini and SAM found the red block each time (score 0.98),
  at pelvis (0.38-0.39, -0.24, 0.07) m.
- **Both grasps failed before the hand left for the block.** Each tried six grasps and ended "no reachable
  grasp". The take-off, 10 cm straight up from the `prep` posture, was refused or stopped short every
  time: "out of reach at this standing height", or 35-69 mm short. The gripper opened and never closed.
- Arm goals in the first bag: 5 refused at 135-150 s because `/plan_arm_trajectory` was not running;
  of the 16 after that 3 reached, 12 refused or left short as out of reach or touching the body, and 1 stopped by the arm
  guard (wrists closing at 0.84 m/s, 170 mm apart).
- Control ticks: at least one tick over 8 ms in nearly every second. The first bag lost 67 policy steps, 49
  of them in one second at 262.6 s (a 141 ms tick). The second lost 212 (about 0.6 %), in bursts of up to 52 in a
  second, one of them 1.5 s after its walk ended. None were lost during the Nav2 walks.
- The node's IMU check, after 5 s standing in the first bag, read roll -0.06 / pitch +1.10 deg against
  the kinematics, over its 1 deg warning.

## Upper-body stops at zero torque, 2026-12-23

| Bag | Start (local) | Length | What was moved |
|---|---|---|---|
| `1223_wrist_limits` | 2026-12-23 14:58 | 330 s | the arms, by hand: both wrists, the left arm, the right shoulder pitch and roll to their stops; **the right shoulder yaw, right elbow and torso not swept** |

`ros2 launch golem_sys_id h12_zero_motors.launch.py record_bag:=false` on the onboard PC, `motor_mode` 1
(the 2026-12-15 runs were in mode 0). The bag holds `/lowstate`, `/lowcmd`, `/safety/lowcmd_in`,
`/safety/heartbeat`, `/estop/*` and `/rosout`; every gain and torque in `/lowcmd` is 0 and `/lowstate`
has no drops. `npz/1223_wrist_limits.npz` is the bag through `analysis/extract.py` with `/rosout`.

The furthest angle held for 0.1 s, against `golem_safety`'s `robots/h12.yaml` (rad; `short` is inside the table):

| Joint | Table | Held | Lower / upper end |
|---|---|---|---|
| left wrist roll | -3.0334 / 2.7809 | -3.0273 / 2.7655 | 0.4 / 0.9 deg short |
| left wrist pitch | -0.4908 / 0.4882 | -0.4864 / 0.4606 | 0.3 / 1.6 deg short |
| left wrist yaw | -1.2227 / 1.2188 | -1.2135 / 1.2119 | 0.5 / 0.4 deg short |
| right wrist roll | -2.7842 / 3.0150 | -2.7947 / 2.9985 | 0.6 deg past / 1.0 deg short |
| right wrist pitch | -0.4605 / 0.4970 | -0.4531 / 0.4881 | 0.4 / 0.5 deg short |
| right wrist yaw | -1.2086 / 1.2512 | -1.1946 / 1.2280 | 0.8 / 1.3 deg short |

- No limit was changed. A stop pushed by hand is good to about 0.01-0.02 rad (0.6-1.1 deg), and a
  softer push reads short. `golem_safety` clips 2 deg inside the table, so inside every stop measured
  here, by 0.4 deg at the left wrist pitch's upper end.
- To repeat: the left wrist pitch's upper stop (0.466 in `joint_limits_test_2`) and the right wrist
  yaw's (one or two pushes here; 1.250 on 2026-12-15).
- The left arm and the right shoulder pitch and roll repeat the table within 1 deg.
- The right shoulder yaw moved only -0.79 to 0.48 (table -3.04 / 2.66) and the right elbow -0.22 to
  2.63 (-0.99 / 3.14), in the last 45 s. Those are not stops. The bag does not say whether
  they were blocked; the right shoulder yaw is the joint of `1221_paperv3_200hz_engage_2`'s torque estop.

## `PaperV3_100Hz` engage and walks, 2026-12-21

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `1221_paperv3_100hz_engage` | 2026-12-21 15:47 | 173 s | `PaperV3_100Hz` agent_124800 (GOLEM PR #140, no leg-target low-pass) on the real robot, from before the pre-pose: confirm at 55.96 s, standing, four Nav2 goals from 82.4 s to 140.9 s, standing; ended on the operator's estop at 171.0 s. No arm goals. Same topics and `npz/` extraction as the `PaperV3_200Hz` bags below |

What it showed (leg-target steps per 10 ms policy step, from `/lowcmd`):

- The engage: the largest leg-target step in the first 0.5 s was 0.090 rad, at the first policy step
  (`1221_paperv3_200hz_engage` and `_2`: 0.247 and 0.405; `0219_gaitsymv2_engage`: 0.186).
- Standing: mean step 0.0005 rad before the walks and 0.0016 rad after, torso gyro RMS 0.01-0.03 rad/s.
- Walking: all four Nav2 goals succeeded. Mean step 0.022-0.024 rad, max 0.55, 1-2 % at 15-25 Hz,
  torso pitch -5.8 to -1.3 deg and roll up to +7.3 deg (mean step of `PaperV3_200Hz` 0.018 rad, of
  `0219_gaitsymv2_engage` 0.009-0.012).
- The node's IMU check, after 5 s standing, read a difference to the kinematics of roll -0.49 / pitch
  +1.34 deg, over its 1 deg warning.

## `PaperV3_200Hz` engages, walks and an arm goal, 2026-12-21

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `1221_paperv3_200hz_engage` | 2026-12-21 15:08 | 161 s | `PaperV3_200Hz` agent_124800 (GOLEM PR #139, no leg-target low-pass) on the real robot, from the start of the pre-pose: confirm at 75.0 s, Nav2 goals at 108.3 s, 126.2 s and 158.8 s. The desktop lost its connection to the robot at 161.4 s, during the third walk: the bag is intact up to there and does not show how the run ended |
| `1221_paperv3_200hz_engage_2` | 2026-12-21 15:26 | 127 s | the second run, from the settled pre-pose: confirm at 44.1 s, one Nav2 goal at 68.7 s, one two-arm grasp-frame goal at 92.0 s; ended by `golem_safety`'s torque estop on the right shoulder yaw at 101.06 s. The bag has no `export:` line, so it does not itself name the checkpoint |

Both were recorded on the operator desktop with `/lowstate`, `/lowcmd`, `/safety/lowcmd_lower_in`,
`/safety/lowcmd_upper_in`, `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in`, `/rosout`,
`/marl_deploy_node/state`, `/nav_cmd_vel` and `/Odometry`. The `npz/` file of each is the bag through
`analysis/extract.py` with `/rosout`, `/marl_deploy_node/state`, `/Odometry` and `/nav_cmd_vel`.

What they showed (leg-target steps per 10 ms policy step, from `/lowcmd`):

- The engages: the first policy step moved the leg targets at most 0.151 and 0.188 rad from the held
  command; the largest step in the first 0.5 s was 0.247 and 0.405 rad (`0219_gaitsymv2_engage`:
  0.151 and 0.186).
- Standing: mean step 0.0003-0.0007 rad, 1-6 % of that small motion at 15-25 Hz, torso gyro RMS
  0.01 rad/s.
- Walking: the three Nav2 goals that ran to their end succeeded. Mean step 0.018 rad, max 0.50,
  1-2 % at 15-25 Hz, torso pitch -7.3 to -1.5 deg and roll up to +7.0 deg (`0219_gaitsymv2_engage`:
  mean step 0.009-0.012 rad).
- The arm goal of the second run, left to [0.611, -0.072, 0.553] m and right to
  [0.251, -0.070, 0.686] m, was not reached. The right shoulder yaw (motor 22) lagged its target by
  about 0.2 rad at -14 to -16 N m from about 94 s to 100.5 s, then moved off at up to 3.7 rad/s or
  more, and the relay tripped at 18.01 N m (limit 18.0). A blocked arm that came free would look like
  this; the bag does not show what, if anything, it touched. The torso stayed within 4.5 deg of
  level until the trip.
- The node's IMU check, after 5 s standing, read a pitch difference to the kinematics of +1.07 deg in
  the first run (over its 1 deg warning) and +0.28 deg in the second; roll -0.41 and -0.16 deg.

## `PaperV2_SysID_gait_sym_v2` engage, walk and arm goals, 2026-12-19

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `0219_gaitsymv2_engage` | 2026-12-19 16:14 | 270 s | `PaperV2_SysID_gait_sym_v2` agent_200016 (GOLEM PR #134, 10 Hz leg-target low-pass) on the real robot, from the settled pre-pose (max error 0.118 rad): `/marl_deploy_node/confirm_engage` at 14.96 s, standing, three Nav2 goals from 66.8 s, grasp-frame goals from 127.9 s, two more Nav2 goals from 203 s, a last arm goal; ended on the operator's estop at 245.8 s. Recorded on the operator desktop: `/lowstate`, `/lowcmd`, `/safety/lowcmd_lower_in`, `/safety/lowcmd_upper_in`, `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in`, `/rosout`, `/marl_deploy_node/state`, `/cmd_vel` (empty), `/nav_cmd_vel`, `/Odometry`. `npz/0219_gaitsymv2_engage.npz` is the bag through `analysis/extract.py` with `/rosout`, `/marl_deploy_node/state`, `/Odometry` and `/nav_cmd_vel` |

What it showed (leg-target steps per 10 ms policy step, from `/lowcmd`):

- The engage: the first policy step moved the leg targets at most 0.151 rad from the held pre-pose
  command (`0217_paperv2_engage`: 0.745), and the largest step in the first 0.5 s was 0.186 rad
  (left ankle pitch), mean 0.009.
- Standing (0.5-4.3 s after the confirm, and 20-66 s): mean step 0.0006-0.0017 rad, max 0.06,
  0-3 % of the motion at 15-25 Hz, torso gyro RMS 0.01-0.04 rad/s, roll and pitch within 2.1 deg.
  `0217_paperv2_engage` stood at 0.057 rad mean and 41 % at 15-25 Hz; `0218_paperv2damped_engage`
  at 0.0016-0.013 rad and 10-15 %.
- Walking on `/nav_cmd_vel` (up to 0.3 m/s forward, 0.2 lateral, 0.5 rad/s yaw): all five Nav2 goals
  succeeded; mean step 0.009-0.012 rad, max 0.37, 1 % at 15-25 Hz, torso pitch -7.0 to -1.0 deg,
  roll up to +5.7 deg.
- Arm goals: seven grasp-frame goals reached within 6.4-13.2 mm; two were in flight at the estop.
  Mean leg step 0.002-0.004 rad, 0-1 % at 15-25 Hz (`0218_paperv2damped_engage`: 0.021 and 28 %).
- After 5 s standing, the node's IMU check read roll -1.42 / pitch -0.03 deg as the policy sees it
  against -1.48 / -0.80 deg by kinematics from the soles (difference +0.06 / +0.77 deg).

## `PaperV2_SysID_damped` walk and arm goals, 2026-12-18

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `0218_paperv2damped_engage` | 2026-12-18 13:43 | 663 s | `PaperV2_SysID_damped` agent_182400 (GOLEM PR #131) on the real robot, recorded from after the engage: the policy is in `nav` from the first message. Nav2 goals from 80 s to 505 s, standing, then five `/grasp_frame_target` goals from 586 s; ended on the operator's estop at 658.5 s. Recorded on the operator desktop: `/lowstate`, `/lowcmd`, `/safety/lowcmd_lower_in`, `/safety/lowcmd_upper_in`, `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in`, `/rosout`, `/marl_deploy_node/state`, `/cmd_vel` (empty), `/nav_cmd_vel`, `/Odometry`. `npz/0218_paperv2damped_engage.npz` is the bag through `analysis/extract.py` with `/rosout`, `/marl_deploy_node/state`, `/Odometry` and `/nav_cmd_vel` |

What it showed:

- `/lowcmd` carries the damped gains (leg kd 7.0 / 8.5 / 2.6 / 1.5, torso kp 300 kd 10).
- Standing before the walk (5-78 s) the leg targets moved a mean 0.0016 rad per 10 ms policy step
  (max 0.31, right ankle pitch), 10 % of their motion at 15-25 Hz, and the torso gyro RMS was
  0.01-0.02 rad/s. `0217_paperv2_engage` stood at 0.057 rad mean, 41 % at 15-25 Hz and 0.12-0.16 rad/s.
- Walking on `/nav_cmd_vel` (up to 0.3 m/s forward, 0.2 lateral, 0.5 rad/s yaw): mean step 0.010 rad,
  gyro RMS 0.09-0.21 rad/s. Six Nav2 goals; one aborted (optimizer failed to compute a path) and one
  failed to make progress, then was preempted.
- Standing after the walk (510-585 s) mean step 0.013 rad; during the arm goals (586-657 s) 0.021 rad
  with 28 % at 15-25 Hz and gyro RMS 0.04-0.07 rad/s. The first four arm goals reached within 10.4 mm;
  the fifth was in flight at the estop.

## `PaperV2_SysID` engage, 2026-12-17

| Bag | Start (local) | Length | What it is |
|---|---|---|---|
| `0217_paperv2_engage` | 2026-12-17 12:49 | 15 s | the first real engage of `PaperV2_SysID` agent_153600 (GOLEM PR #126): `lmg_real.launch.py start_position_verified:=true` on the onboard PC, the pre-pose on its feet with the hoist taut, then `/marl_deploy_node/confirm_engage` at 8.2 s; ended on the operator's estop at 12.5 s. Recorded on the operator desktop: `/lowstate`, `/lowcmd`, `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in`, `/rosout`, `/marl_deploy_node/state`, `/cmd_vel`, `/nav_cmd_vel` (empty), `/Odometry`. `npz/0217_paperv2_engage.npz` is the bag through `analysis/extract.py` with `/rosout`, `/marl_deploy_node/state` and `/Odometry` |

What it showed:

- The pre-pose settled (max error 0.106 rad) and held still (gyro RMS 0.01 rad/s).
- After the confirm the torso stayed within -2.8 to +1.1 deg of pitch and -2.1 to +2.1 deg of roll,
  and the load stayed even (knees -33 / -34 N m `tau_est`), unlike `0216_paper15dof_engage{2,3}`.
- The leg targets moved in large single steps the whole time, not only at the engage: up to
  0.75 rad in one 10 ms step in the first 0.5 s (left ankle pitch) and up to 1.06 rad later
  (left ankle pitch; hip pitch and roll 0.4-0.6), a mean step of 0.05-0.08 rad over the legs. The
  torso shook at 0.10-0.16 rad/s gyro RMS, and the hips yawed apart (left -0.14, right +0.12 rad).
- Item 8's walk was not run.

## System identification, 2026-12-16

The checklist was `reports/2026-12-16_sysid_plan.md` (GOLEM PR #111); item numbers below are its
items. Every bag was recorded on the operator desktop in the `golem_ros` container (`ros2 bag
record` over DDS; `/lowstate` at 499-500 Hz in every bag), every launch on the onboard PC run with
`record_bag:=false`. Unless the table says otherwise the topics are `/lowstate`, `/lowcmd`,
`/safety/lowcmd_in`, `/safety/heartbeat`, `/estop/triggered`, `/estop/plugged_in` and `/rosout`.
The right ankle's zero offsets were the 2026-11-24 ones (motor 10 -3.4, motor 11 4.7), not
re-read in the Unitree app on the day.

The `wrist_step` and `joint_excite` runs used the onboard PC's arm hold (`hold_arms`, default true:
the 8 shoulder and elbow joints held at 0, the arms forward, at kp 60 and kd 2, around each test),
committed there as 3a6dcb2 on `golem_sys_id/hold-arms`. `h12_joint_excite.launch.py` has it as
`hold_arms:=true`, default false; `wrist_step` is not in this repo. In those runs
(items 3-6) every body slot other than the test joint and the held arms carries mode 0, whose
drivers brake the motors (below): the other joints were braked, not free, during the excitation.

| Item | Bags | Start (local) | Length | What it is |
|---|---|---|---|---|
| 1 | `0216_imu_hung` | 10:59:48 | 48 s | hanging still from the gantry, `h12_zero_motors.launch.py` with `motor_mode` 1 (every gain and torque 0). Inclinometer on the torso: about 1.3 deg x, 0.2 deg y |
| 2 | `0216_encoders` | 11:03:36 | 428 s | the same launch; every joint moved by hand to its stops. The ankle pitch stops were not reached here: see `0216_encoders_ankles` |
| 2 | `0216_encoders_ankles` | 14:49:09 | 128 s | the same launch (`motor_mode` 1), both ankles: pitch and roll to every stop, 7-10 pushes each, then laps on the stops |
| 3 | `0216_wrist_step_{left,right}_wrist_{roll,pitch,yaw}` | 11:38-11:43 | 41-57 s | `h12_wrist_step.launch.py joint:=<joint>`, kp 20, arms held. The three left bags end during the arms' return (no `done` in `/rosout`); every step is in them |
| 4 | `0216_excite_{left,right}_hip_roll_chirp` | 11:56, 11:58 | 52, 48 s | `h12_joint_excite.launch.py mode:=chirp`, 1-25 Hz, 0.018 rad, kp 200, kd 5, 20 s |
| 4 | `0216_excite_{left,right}_hip_roll_step` | 11:57, 11:59 | 45, 46 s | `mode:=step`, 0.05 rad, kp 200, kd 5, 3 cycles |
| 5 | `0216_excite_<joint>_step` (21 bags) | 12:01-12:22 | 37-47 s | `mode:=step`, 2 cycles: legs and torso kp 100 kd 3 at 0.1 rad, arms kp 40 kd 1 at 0.1 rad, ankles kp 30 kd 1 at 0.08 rad; knees centred 0.3 rad bent, shoulder rolls 0.3 rad outward. `{left,right}_hip_roll_step_kp100` are the hip rolls at the leg settings. `left_shoulder_pitch`, `right_hip_yaw`, `right_ankle_roll` and `right_hip_roll_kp100` end during the arms' return; every step is in them |
| 6 | `0216_excite_<joint>_sweep_{0.05,0.1,0.2}` (42 bags) | 13:29-14:06 | 35-63 s | `mode:=sweep`, +-0.15 rad at 0.05, 0.1 and 0.2 rad/s, 2 cycles: knees, hip pitch, hip yaw and hip roll at kp 150 kd 2 (knees centred 0.3 rad bent), shoulder pitch, shoulder roll and elbows at kp 60 kd 2 (shoulder rolls 0.3 rad outward) |
| 7 | `0216_imucal_{A1,B1,A2,B2}` | 14:16-14:21 | 22-52 s | `lmg_real.launch.py start_position_verified:=true`, never confirmed: the pre-pose on its feet, hoist taut, on the 2026-11-24 taped spot, A facing forward and B turned 180 deg |
| 8 | `0216_paper15dof_engage{2,3}` | 14:39:12, 14:41:38 | 34, 61 s | `lmg_real.launch.py start_position_verified:=true` and the confirm, with `Paper15DoF_Expanded1M_s42` (GOLEM PR #98), hoist taut; also `/marl_deploy_node/state`, `/Odometry`, `/cmd_vel`. Both ended on the operator's estop. Item 8's walk was not run |

What they showed (the fits: `analysis/`; the arm fits took the test's kp phase, not the arm hold's):

- **Zero-torque mode.** The H1-2's motor drivers brake the motors in mode 0: a joint moved by hand
  resists. Items 1 and 2 ran in mode 1, so their stops and coasts are free; the 2026-12-15 runs
  above were in mode 0.
- **IMU (item 1).** Hanging still, the quaternion reads roll +0.46, pitch +0.05 deg and the
  accelerometer roll +0.66, pitch +2.39 deg: the same 2.3 deg pitch gap as on 2026-12-15. Gyro bias
  at most 0.005 rad/s.
- **IMU on the feet (item 7).** `ros2 run golem_control calibrate_imu --robot h12 0216_imucal_A1 0216_imucal_B1
  0216_imucal_A2 0216_imucal_B2`: roll +1.29, pitch -1.54 deg (pairs +1.40 / -1.55 and +1.17 /
  -1.52), against `imu_calibration.yaml`'s +1.0 / -1.7 (PR #53); not changed. The feet disagree by
  0.40-0.50 deg pitch in all four, the right reading less toe-down.
- **Right ankle zero (item 2).** `ankle_limits 0216_encoders_ankles`, the foot square: the right
  ankle pitch reads +0.028 rad above the left at both stops (-0.855 / +0.552 against -0.883 /
  +0.526; 2026-12-15, in mode 0: +0.021). The roll stops read +0.040 / +0.042 right less left
  (2026-12-15: mirrored within 0.002), not yet explained.
- **Stops (item 2).** The left hip roll's upper stop is 3.178 (2026-12-15: 3.174); hip yaw, hip
  pitch and knee stops repeat 2026-12-15's within 0.01 rad.
- **Joint dynamics (items 3-5).** Against the URDF link inertia at the test pose, the motors add
  about 0.04 (knee), 0.07 (hip yaw), 0.05 (ankles), 0.01 (wrist roll) and 0.006 (wrist yaw, elbow)
  kg m^2; `h1_2_joint_dynamics.yaml` assumes 0.01 (0.02 at the ankles). Damping is well above the
  table on the knees (about 2.9 N m s/rad), hip yaw (1.6), torso (3.8) and the hip pitch and roll
  (about 14, which the rigid fit cannot separate from their series drive). `tau_est` reads 0.40-0.57
  of the PD torque on the ankles, 0.77-0.84 on hip yaw and shoulder yaw, about 0.95 elsewhere.
  Wrist pitch and shoulder yaw fit below their URDF inertia.
- **Hip roll drive (item 4).** The chirp's gain at 20-25 Hz is the sim's (0.081), with about 14 ms
  more lag than `h12_drive.py`.
- **The engage (item 8).** At the confirm the policy moved the leg targets by up to 0.57 rad
  (`engage2`) and 0.75 rad (`engage3`: the right ankle pitch from -0.32 to +0.45) within 30 ms. In
  `engage2` the torso then rocked in pitch to -2 / +8 deg; in `engage3` it held a stance about 8 deg
  pitched from the pre-pose on a lopsided load (right hip roll -76 N m, right knee -60 N m, the left's
  24 and 22) for 45 s. `npz/0216_paper15dof_engage{2,3}.npz` are the two bags converted for
  replay (`python3 analysis/extract.py <dir> "/rosout,/marl_deploy_node/state" <bag>`: `/lowstate`,
  `/lowcmd`, `/rosout`, `/marl_deploy_node/state`).
- The item 6 sweeps' friction and damping are not fitted yet.

## Zero-torque runs, 2026-12-15

`/lowstate` only, at 500 Hz with no drops. Every run: the robot hanging from its gantry, `ros2 launch golem_sys_id h12_zero_motors.launch.py
record_bag:=false` on the onboard PC (`motor_mode` 0: every body motor off, the drivers braking
the motors, so each joint moved by hand against the brake), the bag recorded on the
operator desktop in the `golem_ros` container (`ros2 bag record /lowstate`), the operator moving the
joints by hand. The right ankle's zero offsets on the motor controller were the ones set on
2026-11-24 (Unitree app: motor 10 -3.4, motor 11 4.7; `lmg_deploy/config/imu_calibration.yaml`);
they were not re-checked on the day, and the ankle numbers below hold only with them.

| Bag | Start (local) | Length | What was moved |
|---|---|---|---|
| `joint_limits_test` | 2026-12-15 14:06:53 | 402 s | every joint to both stops; the right ankle swept only from 239 to 251 s (one push to each pitch stop) |
| `ankle_limits_test` | 2026-12-15 14:35:56 | 113 s | both ankles: pitch to each stop with the foot square, roll to each stop with pitch near 0, laps around the range on the stops (12-30 pushes per stop) |
| `joint_limits_test_2` | 2026-12-15 14:39:00 | 435 s | every joint to both stops again, the knees', elbows' and left wrist yaw's ends pushed on purpose; the torso and the left hip roll's upper end not swept |
| `ankle_flat_unloaded_B` | 2026-12-15 15:34:48 | 68 s | hanging (0-21 s), then lowered onto the 2026-11-24 taped spot facing back (turned 180 deg) until both soles sat flat with the hoist carrying almost all the weight; still from 22 s to the end |
| `ankle_flat_unloaded_A2` | 2026-12-15 15:51:39 | 60 s | the same facing forward, each sole pressed flat at heel and toe by hand; hanging to 24 s, soles down and still from 31.5 s |

What they showed (`ros2 run golem_sys_id ankle_limits <bag>` for the ankles):

- The right ankle pitch reads 0.021 rad higher than the left at both stops with the foot square
  (`ankle_limits_test`: -0.871 / +0.560 against -0.893 / +0.541); its upper stop slopes with roll
  (+0.592 at roll -0.27, +0.516 at +0.27) where the left's is flat. The right ankle roll's stops
  are the left's mirrored within 0.002 rad.
- Stops repeat within about 0.01 rad between the two whole-body runs. Against the URDF: the knees
  stop at 2.08-2.10 (2.19), the elbows at 3.14-3.15 (3.18), shoulder roll inward at 0.20-0.22
  (0.19; `golem_safety`'s table 0.38), the left wrist yaw at about +-1.22 (1.27); hip yaw reaches
  about +-0.50 (0.43), ankle roll about +-0.30 (0.262).
- Soles flat with no weight on them (`ankle_flat_unloaded_A2` and `_B` over their soles-down
  stretches, `ros2 run golem_control calibrate_imu --robot h12 <bag> --knee-load-tau -100`: the negative value turns
  off the knee-load filter, which keeps samples with each knee's `tau_est` at or below minus the
  value): each foot's estimate of `imu_link`'s tilt, right less left, is +1.33 pitch / +1.62 roll deg
  facing forward and +1.57 / +1.59 turned, +1.45 / +1.60 for the pair. With the robot's weight on its
  feet (`imucal_A3`-`A5`, the same offsets) the feet agree within 0.4 deg, though the two ankles carry
  nearly equal torque there (12-22 N*m each). The stops, the soles-flat pair and the phone readings of
  `imucal_hang` agree on about 1.5 deg without load: the right ankle gives that much more than the
  left under load (play or compliance), which a zero offset would not do. The offsets were not
  changed on the day.
- Hip roll, low confidence: the right hip roll's range has the left's mirrored width but sits
  +0.019 / +0.026 rad off it (the two whole-body runs), and with both legs hanging limp, where two
  free legs read the same hip roll whatever the pelvis tilt, right less left is -0.034 / -0.035 rad
  (`ankle_flat_unloaded_B`'s hanging stretches; `imucal_hang`: -0.034) but -0.010 in
  `ankle_flat_unloaded_A2`'s. Together they put the left hip roll about 1.5 deg high (outward); joint
  friction can hold a hanging leg off vertical, and `/lowstate` reports the hip roll's rotor, ahead of
  its series spring.

## `lmg_deploy` runs, 2026-11-20 and 2026-11-24

Recorded on the operator desktop with `lmg_real.launch.py` on the onboard PC.

| Bags | What they are |
|---|---|
| `imucal_{A,B,hang,A2,A3,B3,A4,B4,A5}_2026-11-24` | the right-ankle zero check and torso-IMU calibration behind `lmg_deploy/config/imu_calibration.yaml` (roll +1.0, pitch -1.7; GOLEM PR #53): `/lowstate` only, the robot in the pre-pose on its feet with the hoist taut (`imucal_hang`: hanging, motors off). `imucal_*_2026-11-24.json` are `calibrate_imu`'s results |
| `coop150k_walk_ankleoffsets_2026-11-24_{1418,1433}` | walks with the right ankle offsets set, every topic (`ros2 bag record -a`) |
| `coop150k_standing_{1,2}` | the coop150k policy standing. `_2` ends with Ctrl-C on the launch and 12 s more of `/lowstate`: what the motors do once `/lowcmd` stops |
| `lmg_legsenergy200k_s43_2026-11-20_{1157,1449}` | the legsenergy200k s43 policy |
| `policy_bag_walk`, `reach` | real-robot bags of the earlier Explicit500 policy (walk to Nav2 goals, and arm reach; moved from `lmg_deploy/bags/`) |

`imucal_ankle_calibration_2026-11-24_README.txt` describes the 2026-11-24 bags one by one: the
motor 10 / 11 offsets of each, the facing, `calibrate_imu`'s numbers, and what happened in each walk.

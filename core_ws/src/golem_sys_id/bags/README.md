# golem_sys_id bags

Recordings of the real H1-2 that its calibration and model are checked against, rosbag2 sqlite3.
The `.db3` files are in Git LFS (`.gitattributes`); `metadata.yaml` stays plain text.

## Zero-torque runs, 2026-12-15

`/lowstate` only, at 500 Hz with no drops. Every run: the robot hanging from its gantry, `ros2 launch golem_sys_id h12_zero_motors.launch.py
record_bag:=false` on the onboard PC (`motor_mode` 0: every body motor off), the bag recorded on the
operator desktop in the `golem_ros` container (`ros2 bag record /lowstate`), the operator moving the
joints by hand. The right ankle's zero offsets on the motor controller were the ones set on
2026-11-24 (Unitree app: motor 10 -3.4, motor 11 4.7; `lmg_deploy/config/imu_calibration.yaml`);
they were not re-checked on the day, and the ankle numbers below hold only with them.

| Bag | Start (local) | Length | What was moved |
|---|---|---|---|
| `joint_limits_test` | 2026-12-15 14:06:53 | 402 s | every joint to both stops; the right ankle swept only from 239 to 251 s (one push to each pitch stop) |
| `ankle_limits_test` | 2026-12-15 14:35:56 | 113 s | both ankles: pitch to each stop with the foot square, roll to each stop with pitch near 0, laps around the range on the stops (12-30 pushes per stop) |
| `joint_limits_test_2` | 2026-12-15 14:39:00 | 435 s | every joint to both stops again, the knees', elbows' and left wrist yaw's ends pushed on purpose; the torso and the left hip roll's upper end not swept |

What they showed (`ros2 run golem_sys_id ankle_limits <bag>` for the ankles):

- The right ankle pitch reads 0.021 rad higher than the left at both stops with the foot square
  (`ankle_limits_test`: -0.871 / +0.560 against -0.893 / +0.541); its upper stop slopes with roll
  (+0.592 at roll -0.27, +0.516 at +0.27) where the left's is flat. The right ankle roll's stops
  are the left's mirrored within 0.002 rad.
- Stops repeat within about 0.01 rad between the two whole-body runs. Against the URDF: the knees
  stop at 2.08-2.10 (2.19), the elbows at 3.14-3.15 (3.18), shoulder roll inward at 0.20-0.22
  (0.19; `golem_safety`'s table 0.38), the left wrist yaw at about +-1.22 (1.27); hip yaw reaches
  about +-0.50 (0.43), ankle roll about +-0.30 (0.262).

## `lmg_deploy` runs, 2026-11-20 and 2026-11-24

Recorded on the operator desktop with `lmg_real.launch.py` on the onboard PC.

| Bags | What they are |
|---|---|
| `imucal_{A,B,hang,A2,A3,B3,A4,B4,A5}_2026-11-24` | the right-ankle zero check and torso-IMU calibration behind `lmg_deploy/config/imu_calibration.yaml` (roll +1.0, pitch -1.7; GOLEM PR #53): `/lowstate` only, the robot in the pre-pose on its feet with the hoist taut (`imucal_hang`: hanging, motors off). `imucal_*_2026-11-24.json` are `calibrate_imu`'s results |
| `coop150k_walk_ankleoffsets_2026-11-24_{1418,1433}` | walks with the right ankle offsets set, every topic (`ros2 bag record -a`) |
| `coop150k_standing_{1,2}` | the coop150k policy standing |
| `lmg_legsenergy200k_s43_2026-11-20_{1157,1449}` | the legsenergy200k s43 policy |

`imucal_ankle_calibration_2026-11-24_README.txt` describes the 2026-11-24 bags one by one: the
motor 10 / 11 offsets of each, the facing, `calibrate_imu`'s numbers, and what happened in each walk.

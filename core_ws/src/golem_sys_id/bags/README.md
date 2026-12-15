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
  stretches, `ros2 run lmg_deploy calibrate_imu <bag> --knee-load-tau -100`: the negative value turns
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
| `coop150k_standing_{1,2}` | the coop150k policy standing |
| `lmg_legsenergy200k_s43_2026-11-20_{1157,1449}` | the legsenergy200k s43 policy |

`imucal_ankle_calibration_2026-11-24_README.txt` describes the 2026-11-24 bags one by one: the
motor 10 / 11 offsets of each, the facing, `calibrate_imu`'s numbers, and what happened in each walk.

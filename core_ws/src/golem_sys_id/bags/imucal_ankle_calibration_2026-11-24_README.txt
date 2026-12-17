H1-2 right-ankle zero check and torso-IMU calibration, 2026-11-24
=================================================================

Robot: Unitree H1-2 (GOLEM), lmg_real.launch.py on the onboard PC, ROS_DOMAIN_ID 0.
Recorded on the operator desktop in the golem_ros container (/lowstate arrives at 500 Hz, no drops).
Policy: lmg_deploy policies/h12 = Coop300k_s42 at 150k ("coop150k").
Result: GOLEM PR #53 (https://github.com/correlllab/GOLEM/pull/53).

SUMMARY
-------
- The right ankle's encoder zeros were off: with both soles flat, the right sole read ~3.4 deg toe-up and ~1.2 deg
  rolled against the left. The 180-deg turn showed this was the robot, not the floor. That is why every earlier
  calibrate_imu recording failed its feet check.
- The operator set zero offsets on the motor controller through the Unitree app (the setting acts as
  q_reported = q_raw - setting):
    motor 10, right_ankle_pitch:  -3.4   (had no offset)
    motor 11, right_ankle_roll:    4.7   (was 5.9)
  These change /lowstate for every node on the robot.
- With the offsets, the torso-IMU calibration (calibrate_imu, the leg kinematics) is roll +1.0, pitch -1.7 deg.
  The two turned pairs agree within 0.29 roll, 0.04 pitch.
- Open question: the torso accelerometer disagrees with the leg kinematics by +1.0 roll, +0.65 pitch deg with the
  floor cancelled. The quaternion against the accelerometer reads roll -0.2, pitch -2.35 in every bag. The likely
  cause is the IMU board sitting tilted on torso_link (the operator's judgment, not measured). The kinematic value
  removes both that tilt and the estimator's offset, so the policy sees torso_link's attitude.

SETUP
-----
- Every calibration recording: 40 s of /lowstate only (ros2 bag record /lowstate), robot in the pre-pose
  (marl_deploy_node state waiting_confirm, never engaged) on its feet, hoist taut (the pre-pose does not balance
  alone), nobody touching it.
- One taped spot. "A" = facing forward along the tape arrow, "B" = turned 180 deg on the same spot. A floor slope
  flips sign with the turn, so the mean of an A/B pair cancels it.
- Floor by phone level (zeroed on a table, 180-deg check within 0.1/0.2 deg). Signs are from the bubble side:
    left-foot spot:  pitch 0.1 front higher, roll 0.2 left higher
    right-foot spot: pitch 0.2 front higher, roll 0.4 right higher
- Still filter (calibrate_imu defaults): every leg joint < 0.2 rad/s, gyro < 0.1 rad/s, both knees tau_est <= -8 Nm,
  runs >= 1 s. Every calibration bag was still and loaded for its whole length (~4120 samples at stride 5).

FILES
-----
Calibration bags (rosbag2 sqlite3, /lowstate only):

  bag                     motor 10 / 11   facing   calibrate_imu roll / pitch   feet disagree roll / pitch
  imucal_A_2026-11-24     none / 5.9      fwd      +0.08 / -3.57                1.44 / 3.36
  imucal_B_2026-11-24     none / 5.9      back     +0.70 / -2.97                1.03 / 3.27
  imucal_hang_2026-11-24  none / 5.9      -        hanging, motors off (zero gains), phone readings of the soles
  imucal_A2_2026-11-24    -3.4 / 7.1      fwd      -0.21 / -2.05                1.92 / 0.04  (roll went the wrong way)
  imucal_A3_2026-11-24    -3.4 / 5.0      fwd      +0.21 / -2.06                0.41 / 0.04
  imucal_B3_2026-11-24    -3.4 / 5.0      back     +1.17 / -1.42                0.24 / 0.04
  imucal_A4_2026-11-24    -3.4 / 5.0      fwd      +0.68 / -1.99                0.26 / 0.09
  imucal_B4_2026-11-24    -3.4 / 5.0      back     +1.27 / -1.41                0.39 / 0.02
  imucal_A5_2026-11-24    -3.4 / 4.7      fwd      +0.53 / -1.98                0.24 / 0.11

  Pair means (floor cancelled): A3+B3 +0.69 / -1.74, A4+B4 +0.97 / -1.70.
  With motor 11's final 4.7 (+0.3 deg on the right ankle roll) applied in the analysis: +0.98 / -1.69.
  A5 less the forward floor shift of the pairs (-0.39 / -0.30): +0.92 / -1.68.
  -> h12 calibration roll +1.0, pitch -1.7 (PR #53).

  imucal_hang: robot hanging, motors off. The ankles did not move by hand (they stayed at -0.33 rad). Phone on the
  soles: left pitch 3.6 toe-up, roll 0.3; right pitch 0.8, roll 0.4 (no clear bubble side). These readings are
  rough (the foot swung while being measured), and they suggested a smaller pitch offset (~0.035-0.04 rad) than the
  standing recordings (0.059 rad). The standing recordings decided the value.

calibrate_imu output (JSON): imucal_A, A2, A4, A5 .json; imucal_AB (A+B), imucal_A3B3, imucal_A3B3A4B4.

Walking bags (all topics, ros2 bag record -a; motor 10 -3.4, motor 11 4.7):

  coop150k_walk_ankleoffsets_2026-11-24_1418  (71 s, 3.0 GB)
    waiting_confirm -> engaged at 28.0 s (nav) -> Nav2 /cmd_vel 47.7-57.1 s (up to vx 0.30, vy 0.20, wz 0.50)
    -> goal reached 56.2 s -> standing. The stand oscillated from the engage on: the ankle-pitch command swung
    0.3-1 rad peak to peak at ~1.2 Hz with the feet loaded. A sideways rock grew after walking, and at 61.6 s
    safety_node latched its estop: "motor 5 (left_ankle_roll_joint) q out of estop range: -0.261804 (limit -0.262)".
    The hardware estop was pressed at 62.0 s and released at 69.3 s.
  coop150k_walk_ankleoffsets_2026-11-24_1433  (56 s, 2.8 GB)
    Already engaged (nav). Quiet stand (ankle-pitch command std 0.009-0.04 rad), one Nav2 walk ~15-30 s, back to a
    quiet stand within 5 s of stopping (std 0.003-0.005). No estop. Most of the weight is on the right leg (knee
    tau R -60..-62 Nm, L -28..-39 Nm). /cmd_vel was NOT captured (the recorder's topic discovery kept failing on an
    uninstalled unitree_go type); /cmd_vel_nav was (83 msgs).
  In both walks, the IMU calibration was the one in the robot's checkout at the time. This calibration (PR #53)
  was not yet applied.

  Before the offsets, the same policy (coop150k_standing_1, _2, 2026-11-23) settled to a quiet stand after each
  engage (std ~0.003-0.005), and once after walking into a steady oscillation (std ~0.1) that did not grow. One
  tripped run and one clean run with the offsets do not show whether the offsets make the oscillating stand
  more likely.

REPRODUCING THE ANALYSIS
------------------------
In golem_ros (bags under /home/code/core_ws/src/lmg_deploy/bags):
  ros2 run lmg_deploy calibrate_imu imucal_A3_2026-11-24 imucal_B3_2026-11-24 imucal_A4_2026-11-24 \
      imucal_B4_2026-11-24 --urdf /home/code/CL_Assets/ros_assets/h1_2_magpie.urdf
Joint order in /lowstate: 0-5 left hip yaw, hip pitch, hip roll, knee, ankle pitch, ankle roll; 6-11 the same for
the right leg; 12 torso.

CAVEATS
-------
- Every IMU calibration and leg-kinematics result here holds only with motor 10 -3.4 and motor 11 4.7. Re-zeroing
  the motor controller invalidates it.
- Only the left-right difference of the ankles is measured. A zero offset shared by both ankles looks the same as
  an IMU offset. The accelerometer gap above is taken to be the IMU board's tilt, not such a shared offset.
- Free standing, the encoders read the left sole ~1.4 deg toe-down against the right, with both feet flat by eye.
  The left ankle then carries 26 Nm against the right's 13 Nm, so this is probably compliance in the ankle linkage
  under unequal torque. The calibration recordings had matched ankle torques (within 0.4 Nm), so it does not
  affect them.

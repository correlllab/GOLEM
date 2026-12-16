# H1-2: joint limits measured 2026-12-15, the walking bags, and the stack's robot model

Data: `core_ws/src/golem_sys_id/bags/` (GOLEM main, PRs #99-#101).

- **Zero-torque runs:** `joint_limits_test`, `joint_limits_test_2` and `ankle_limits_test`, 2026-12-15. Every motor was off and the joints were pushed by hand.
- **`lmg_deploy` walks:**
  - `coop150k_walk_ankleoffsets_2026-11-24_{1418,1433}`, recorded after the right-ankle encoder offsets were set.
  - `coop150k_standing_{1,2}`, 2026-11-23, recorded before the offsets.
  - `lmg_legsenergy200k_s43_2026-11-20_{1157,1449}`.

Analysis: `/lowstate`, `/lowcmd`, `/cmd_vel`, FAST-LIO `/Odometry` and `/rosout`, converted to numpy and analysed offline by the scripts in `../analysis/` (its README has the commands). The joint-limit table derived from section 1 is written by `../analysis/make_limits_yaml.py`. Nothing in the stack was changed.

## Summary

1. **The model's joint ranges are wrong on both sides.**
   - **Narrower in reality:** the knees stop about 0.1 rad short of the model's 2.19. The elbows stop at 3.14-3.15 (model 3.18), and the wrist yaws at about ±1.20-1.23 (model ±1.27).
   - **Wider in reality:** hip yaw reaches 0.47-0.53 (model 0.43), and ankle roll reaches ±0.29-0.33 (model ±0.262).
   - **Shoulder roll inward stops at 0.20-0.22.** That's about the URDF's 0.19. The safety table's 0.38 is wrong.
2. **The stack has two joint tables that disagree.**
   - `golem_safety`'s `h12.yaml` says shoulder roll ±0.38. Every URDF, `h1_2_magpie.xml` and the RoboCasa MJCF say ±0.19.
   - `h1_2_handless.xml` disagrees with its own URDF (it has 0.38).
   - Everything that loads the URDF (golem_upper_ik's IK, golem_ompl, lmg_deploy) is therefore bound at 0.19 by the URDF. Only the safety layer allows 0.38.
3. **Why it doesn't walk straight.** Once the upside-down lidar frame is corrected, the robot follows `/cmd_vel` with a gain of 0.84-0.94. On top of the command it has a **steady left yaw of about +0.02 rad/s** (≈1.2°/s, roughly 12° per 10 s of open-loop walking), seen in all 5 walk segments across 3 bags. In these bags Nav2 hides it by steering continuously. The legs show a consistent left/right asymmetry:
   - The left hip yaws outward about 0.06 rad more per step.
   - The right leg carries more weight: higher knee torque, about twice the ankle-pitch torque, and the torso rolled 0.6-1.6° right-side-down.
   - After the 2026-11-24 right-ankle offsets, the right leg's stance is 0.05-0.085 s longer than the left's.

   The likely causes, in order: the right ankle's remaining encoder offset (measured 0.021 rad today), the torso-IMU roll offset (+1.0°, not applied in these walks), and the policy's own response to both. Section 3 has the evidence and what's still unproven.
4. **The 2026-11-24 estop was a model-range problem.** `left_ankle_roll` reached -0.2618 against the safety layer's -0.262 estop limit, while the joint can physically reach -0.31. An estop 1° (0.017 rad) inside the current ankle-roll limit would sit at ±0.245, and the walks already reach ±0.26 under load. Section 5 covers this.

5. **The real wrists stay tight; the sim's are too loose.** While walking, real wrist pitch
   and yaw hold within 0.01-0.03 rad of a steady gravity offset from their targets at any
   body motion, and never come within 0.43 rad of a stop. With motors off they decelerate
   at 10-27 rad/s² from Coulomb friction (about 0.05-0.5 N·m depending on the joint and its
   inertia), with viscous damping ≤ 0.4 N·m·s/rad, which the sims get wrong both ways: Isaac
   has no friction, and the MuJoCo models put damping 10 and armature 0.1 on every joint
   (sections 6, 7).

## 1. Measured joint stops (zero torque, pushed by hand)

The extremes are real stops, not glitches:
- The largest change between consecutive 500 Hz samples is 0.046 rad.
- Ticks run every 2 ms, with gaps of at most 4 ms.
- Most stops were held for 0.2-20 s. The knees' upper end and both ankle-roll ends were only touched briefly (0.01-0.05 s), which a hand push onto a hard stop allows.

Accuracy of a hand-pushed stop: about ±0.01-0.02 rad. Not swept: the torso and left hip roll's upper end in run 2. Run 1 covers both.

The table below shows measured min/max over both whole-body runs, the model (`golem_safety` `h12.yaml`, which equals the URDF except for shoulder roll), and measured minus model. A **negative** low gap or a **positive** high gap means the robot goes past the model's limit. **Bold** marks gaps over 0.03 rad.

| slot | joint | model [low, high] | measured [low, high] | low gap | high gap |
|---|---|---|---|---|---|
| 0 | left_hip_yaw | [-0.430, 0.430] | [-0.481, 0.532] | **-0.051** | **+0.102** |
| 1 | left_hip_pitch | [-3.140, 2.500] | [-3.150, 2.540] | -0.010 | **+0.040** |
| 2 | left_hip_roll | [-0.430, 3.140] | [-0.419, 3.174] | +0.011 | **+0.034** |
| 3 | left_knee | [-0.120, 2.190] | [-0.137, 2.085] | -0.017 | **-0.105** |
| 4 | left_ankle_pitch | [-0.897, 0.524] | [-0.895, 0.548] | +0.002 | +0.025 |
| 5 | left_ankle_roll | [-0.262, 0.262] | [-0.310, 0.296] | **-0.049** | **+0.034** |
| 6 | right_hip_yaw | [-0.430, 0.430] | [-0.530, 0.479] | **-0.100** | **+0.049** |
| 7 | right_hip_pitch | [-3.140, 2.500] | [-3.146, 2.546] | -0.006 | **+0.046** |
| 8 | right_hip_roll | [-3.140, 0.430] | [-3.156, 0.447] | -0.016 | +0.017 |
| 9 | right_knee | [-0.120, 2.190] | [-0.138, 2.103] | -0.018 | **-0.087** |
| 10 | right_ankle_pitch | [-0.897, 0.524] | [-0.884, 0.596] | +0.013 | **+0.072** |
| 11 | right_ankle_roll | [-0.262, 0.262] | [-0.288, 0.325] | -0.026 | **+0.063** |
| 12 | torso | [-2.350, 2.350] | [-2.363, 2.363] | -0.013 | +0.013 |
| 13 | left_shoulder_pitch | [-3.140, 1.570] | [-3.144, 1.582] | -0.004 | +0.012 |
| 14 | left_shoulder_roll | [-0.380, 3.400] (URDF -0.19) | [-0.204, 3.407] | **+0.176** (URDF -0.014) | +0.007 |
| 15 | left_shoulder_yaw | [-2.660, 3.010] | [-2.657, 3.044] | +0.003 | **+0.034** |
| 16 | left_elbow | [-0.950, 3.180] | [-0.965, 3.147] | -0.015 | **-0.033** |
| 17 | left_wrist_roll | [-3.010, 2.750] | [-3.033, 2.781] | -0.023 | **+0.031** |
| 18 | left_wrist_pitch | [-0.4625, 0.4625] | [-0.491, 0.488] | -0.028 | +0.026 |
| 19 | left_wrist_yaw | [-1.270, 1.270] | [-1.228, 1.230] | **+0.042** | **-0.040** |
| 20 | right_shoulder_pitch | [-3.140, 1.570] | [-3.160, 1.564] | -0.020 | -0.006 |
| 21 | right_shoulder_roll | [-3.400, 0.380] (URDF 0.19) | [-3.406, 0.218] | -0.006 | **-0.162** (URDF +0.028) |
| 22 | right_shoulder_yaw | [-3.010, 2.660] | [-3.039, 2.658] | -0.029 | -0.002 |
| 23 | right_elbow | [-0.950, 3.180] | [-0.986, 3.137] | **-0.036** | **-0.043** |
| 24 | right_wrist_roll | [-2.750, 3.010] | [-2.784, 3.015] | **-0.034** | +0.005 |
| 25 | right_wrist_pitch | [-0.4625, 0.4625] | [-0.461, 0.497] | +0.002 | **+0.035** |
| 26 | right_wrist_yaw | [-1.270, 1.270] | [-1.215, 1.277] | **+0.055** | +0.007 |

What matters:
- **Narrower than the model, so the model allows motion the robot can't make:** knees (both ~0.1), elbows (0.03-0.04), wrist yaw (left both ends, right low end, 0.04-0.06), and shoulder roll inward against the safety table (0.16-0.18). The sims, the IK and the planner can command these joints into their stops.
- **Wider than the model, so the robot moves where the model says it can't:** hip yaw (0.05-0.10), ankle roll (0.03-0.06), right ankle pitch's upper end (0.07), hip pitch's upper end (0.04). Under load, the safety layer's estop (table −0.0001 rad) trips here. That's what happened on 2026-11-24.
- **Repeatability:** the two whole-body runs agree within about 0.01 rad at nearly every stop that was pushed in both.
- **Ankles** (`ankle_limits_test`, from `bags/README.md`):
  - With the foot square, right ankle pitch reads 0.021 rad higher than the left at both stops (-0.871/+0.560 against -0.893/+0.541).
  - The right's upper pitch stop slopes with roll (+0.592 at roll -0.27, +0.516 at +0.27); the left's is flat.
  - Roll stops mirror each other within 0.002.
  - Pitch and roll are coupled through the ankle linkage. A rectangular pitch×roll limit, as every model uses, is only an approximation.
- **Motor `mode` in `/lowstate`:** a fixed value per motor (10 on hips, knees and torso; 1 on ankles and arms) that didn't change with the mode-0 command. It's a motor status code, not the commanded mode, and doesn't affect the analysis.

## 2. Walking bags: what each one holds

| bag | what happened |
|---|---|
| `coop150k_walk_ankleoffsets_2026-11-24_1418` (71 s) | engaged at 28.0 s; Nav2 walk 47.7-56.4 s (3.3 m); estop at 61.6 s: `motor 5 (left_ankle_roll_joint) q out of estop range: -0.261804 (limit -0.262)` |
| `coop150k_walk_ankleoffsets_2026-11-24_1433` (56 s) | already engaged; Nav2 walk 18.1-27.4 s (5.3 m); quiet stand; no estop |
| `coop150k_standing_1` (178 s, 2026-11-23, before the offsets) | engaged at 41.3 s; Nav2 walks 85.5-93.3 s and 116.4-126.7 s (the second turns 185°); arm goal at 163.8 s |
| `coop150k_standing_2` (130 s, before the offsets) | engaged at 16.9 s; Nav2 39.6-71.0 s, mostly turning in place. **FAST-LIO diverged later in this bag:** 188 m of "path" |
| `lmg_legsenergy200k_s43_2026-11-20_1157` / `_1449` | pre-pose, then the operator pressed the hardware estop 0.4 s after engaging (`External estop triggered`). No walking. **FAST-LIO diverged** while the robot stood (8.6 m and 122 m of "path"), so these bags' odometry is unusable |

Every walk was Nav2-driven, so the robot walked closed-loop: Nav2 steered against any drift. There's no open-loop straight-line walk in the data. The drift below is the gap between commanded and measured velocity.

## 3. Why the robot doesn't walk straight

### 3.1 Frame correction

FAST-LIO's `/Odometry` is in the MID-360's raw, upside-down frame (CLAUDE.md §6, `h12_real_drivers`). Read as-is, y and yaw have the wrong sign: in the 185° turn the command is wz +0.27 rad/s and the raw odometry reads -0.30. Everything below rotates the odometry 180° about x first. The torso gyro, which doesn't involve the lidar, confirms the sign.

### 3.2 Command tracking (5 walk segments, 69 s of FAST-LIO at 30 Hz, lag fitted per segment: 0.4-0.7 s)

| | measured = gain × command + bias |
|---|---|
| vx | 0.86 × cmd + 0.014 m/s |
| vy | 0.84 × cmd − 0.010 m/s |
| wz | 0.94 × cmd **+ 0.021 rad/s** |

Per segment, measured minus commanded wz: +0.024, +0.033, +0.013, +0.030, +0.018 rad/s. All five are positive, meaning a left turn. Walking forward also adds a small rightward slide (vy ≈ −0.06 × vx_cmd). The two partly cancel in position, but heading drifts left steadily. That's what an operator sees as "doesn't walk straight", and it's why Nav2 keeps commanding vy −0.06 to −0.16 m/s and a biased wz on "straight" path segments.

### 3.3 Left/right asymmetry in the legs

The right leg is mirrored into the left's convention, so a difference of 0 means symmetric.

**During the walks** (1418 / 1433 / standing_1; all three agree in sign):

| | left | right | right − left |
|---|---|---|---|
| hip yaw, mean | +0.069 / +0.075 / +0.075 | +0.042 / +0.050 / +0.038 | **−0.027 / −0.025 / −0.037** (left toes out more) |
| hip yaw, outward peak per step | +0.18 / +0.20 / +0.19 | +0.12 / +0.13 / +0.14 | **left swings ~0.06 further out** |
| ankle pitch, mean | −0.41 | −0.45 / −0.47 / −0.49 | **−0.04 / −0.06 / −0.08** (right more toe-down) |
| ankle pitch tracking error (q_cmd − q) | +0.08 / +0.06 / −0.02 | +0.20 / +0.17 / +0.12 | **+0.11 / +0.11 / +0.13** |
| ankle pitch torque, N·m | +6 / +5 / −2 | +15 / +14 / +9 | right about twice the left |
| knee torque, N·m | −52 / −50 / −61 | −59 / −65 / −58 | right higher in 2 of 3 |
| torso IMU roll, deg | | | +1.2 / +1.6 / +0.7 (right side down) |

**Stance timing** (knee-load hysteresis, 10-12 steps per leg per segment):

| walk | left stance / swing, s | right stance / swing, s |
|---|---|---|
| 1418 (after offsets) | 0.297 / 0.400 | **0.345** / 0.351 |
| 1433 (after offsets) | 0.284 / 0.413 | **0.369** / 0.324 |
| standing_1 (before offsets) | 0.313 / 0.386 | 0.312 / 0.376 |

**Standing** (4 segments): torso roll +0.6 to +1.2° (right side down) in all 4. In 3 of the 4 (not the 1433 stand), the hips also stand in a fore-aft split with opposing torques: hip pitch left −0.37 to −0.38 against right −0.44 to −0.48, torques −12 to −35 against +22 to +49 N·m.

### 3.4 Interpretation

The policy walks favouring its right leg and toes its left foot out further. Both turn the robot left: a longer right stance and a more toed-out left foot each yaw a biped toward the left. Candidate causes, strongest first:

1. **Right-ankle encoder offset (residual).** After the 2026-11-24 app offsets, the right ankle pitch still reads 0.021 rad high (measured today at both stops), and its upper stop depends on roll where the left's doesn't. The policy therefore thinks its right foot is 0.021 rad more toe-up than it is. In the walks, the right ankle sits more toe-down with twice the torque and a larger tracking error. The stance-timing asymmetry shows up only in the walks after the offsets were set (one walk before against two after: suggestive, not proven).
2. **Torso-IMU roll offset.** `lmg_deploy/config/imu_calibration.yaml`'s roll +1.0° / pitch −1.7° (PR #53) was not in the robot's checkout for any of these walks. The bags show +0.6 to +1.6° roll throughout. A policy that reads a false lean toward one side shifts its weight and foot placement to correct it, and that alone can produce a steady turn.
3. **The policy itself.** Coop150k is an early checkpoint. Its gait in the sim with a symmetric model hasn't been checked for the same yaw bias, so part of the drift may be learned.
4. **Model mismatch in the legs.** In the model, ankle roll stops at ±0.262; the robot's goes to ±0.30. Hip yaw is wider still. With no actuator torque there, the policy can be pushed into ranges it never saw in training. This adds to the asymmetry but doesn't explain its direction.

Not identifiable from this data: PD gains, armature, friction and damping, link masses and inertias, the hip-roll series drive (J, k, c), and delays. Zero-torque hand moves don't excite these, and the walks are closed-loop.

### 3.5 What would settle it

1. An open-loop straight walk with a constant `/cmd_vel` (vx 0.3, vy 0, wz 0, about 10 s) with the current checkout, IMU calibration applied. Record `/lowstate`, `/Odometry` and `/cmd_vel`. Then repeat facing the other way to rule out floor slope.
2. The same command in the RoboCasa sim on the same policy, to separate the policy's own bias from the robot's.
3. Re-check the right ankle's zero: square both soles by phone level and compare the encoders, as on 2026-11-24. Then correct the remaining 0.021 rad of pitch on the motor controller, or in software, and repeat step 1.

## 4. How the stack's robot model matches the data

These are the sources that define or use H1-2 joint limits. The file:line details come from an audit of the repo, spot-checked for shoulder roll and the knee.

| consumer | where its limits come from | shoulder roll inward | knee max | ankle roll | hip yaw |
|---|---|---|---|---|---|
| `golem_safety` `robots/h12.yaml` (← `tools/h12_joint_limits.py`) | own table; its docstring says "the H1-2's own limits, not its URDF's" | **0.38** (robot: 0.20-0.22) | 2.19 (robot: 2.09) | 0.262 (robot: 0.29-0.33) | 0.43 (robot: 0.48-0.53) |
| CL_Assets URDFs (all 7, identical) | own | 0.19 | 2.19 | 0.262 | 0.43 |
| `h1_2_magpie.xml`, robosuite `robot.xml` (RoboCasa sim) | own, equal to the URDF | 0.19 | 2.19 | 0.262 | 0.43 |
| `h1_2_handless.xml` | own | **0.38**, disagrees with its URDF | 2.19 | 0.262 | 0.43 |
| Isaac (`CL_isaaclab_sim`) | binary USD, not read; `h1_2_magpie/config.yaml` says it was converted from `h1_2_magpie.urdf`; soft limit factor 0.95 | 0.19 (assumed from the URDF) | 2.19 (assumed) | 0.262 (assumed) | 0.43 (assumed) |
| `golem_upper_ik` IK, `golem_ompl` | the narrower of the URDF (via Pinocchio) and safety table ± clip offset | 0.19 (URDF binds) | n/a | n/a | n/a |
| `lmg_deploy` | URDF via Pinocchio, then its export's `target_limits` | 0.189 | 2.169 | 0.221 (target) | 0.409 |
| `golem_lowerbody_rl` | hard-coded `clip_targets` per policy | n/a | 2.18 | 0.182 | 0.37 (FAME 0.36) |

Velocity and effort limits agree in every source.

**The knee, elbow and wrist-yaw limits are too wide in every model.** The sims, IK and planner can command those joints into hard stops the robot can't pass. The **ankle-roll and hip-yaw limits are too narrow in every model.** Under load the real robot goes past them, and that trips the safety layer's position estop. **The safety table's shoulder roll (0.38) is wrong by 0.16-0.18.**

Other model differences that affect walking, from the same audit:
- **Two IMU trims that disagree.** `golem_lowerbody_rl` `real.yaml` uses roll 0.5 / pitch −2.5°; `lmg_deploy` uses roll 1.0 / pitch −1.7°. Only the second is backed by measurement (PR #53).
- **Ankle-pitch defaults** differ between policies (−0.4 ALMI, −0.2 WALK/FAME and the RoboCasa spawn, −0.322 lmg, −0.15 Isaac). That's by design per policy, but it means each policy's standing ankle sits at a different distance from its stops.
- **Ankle gains in the bags** were kp 80 / 40. The current `lmg_deploy` export uses 60 / 40, so the walks ran an older export.

## 5. Recommendations

1. **One source of truth for joint ranges.** Use the measured stops minus a margin, and generate the URDF limits, the MJCF ranges and `golem_safety`'s table from that one source. Today they're three hand-kept copies.
   - Where the robot is **narrower** than the model (knees, elbows, wrist yaw, shoulder roll in the table), the model must narrow. Otherwise the sims, IK and planner command into hard stops.
   - Where the robot is **wider** (hip yaw, ankle roll), widening the model changes what the policies train on. Decide that per policy. Until then, keep training at the current range, but widen the **safety estop** to the measured stops so normal walking loads don't latch it.
2. **The estop "1° inside the limits" rule** only works if "the limits" means the measured stops.
   - 1° inside today's table puts ankle roll at ±0.245, and the walks reach ±0.26 under load: the robot would estop more, not less.
   - Measured stops minus 1° gives ankle roll about ±0.27-0.31 and knee about 2.07.
   - Because the ankle linkage couples pitch and roll, the ankle estop needs about 0.02 rad more margin than a box limit suggests.
3. **Fix the encoder and IMU offsets before tuning gait.** Re-zero the right ankle pitch (0.021 rad), apply the PR #53 IMU calibration everywhere the robot walks, and make `golem_lowerbody_rl`'s trim agree with it. Then repeat the open-loop straight walk (3.5).
4. **Fix the two inconsistent files now:** `h1_2_handless.xml`'s shoulder roll (0.38, against its URDF's 0.19), and `golem_safety`'s shoulder roll (0.38, against the robot's 0.20-0.22).

## 6. Wrists: tracking while walking and motors-off friction

The question: in Isaac training (wrist kp 20 / kd 1, armature 0.01, no friction), the wrists
swing about 0.19 rad past their targets into the hard stops while the body sways, and an estop
1° inside the stops trips on every contact. Do the real wrists do the same?
`analysis/wrists.py`.

### 6.1 While walking (the 4 coop150k bags, 5 Nav2 walks, 67 s; wrist kp 20, kd 1, mode 1)

- **Wrist pitch sits at a steady offset from its command; it doesn't swing.** Signed
  q − q_cmd: left mean +0.048 (std 0.008, range +0.028 to +0.077), right mean +0.063 (std
  0.0095, range +0.024 to +0.101). It has the same sign on both sides and in every bag: the
  gripper sagging under gravity against kp 20, about 1.0-1.3 N·m. Around that offset (the
  error less its 1 s mean), the 99th percentile is 0.007-0.015 rad.
- **Wrist yaw:** no offset (mean +0.004 / −0.003), std 0.013 / 0.006, range within ±0.036.
- **No pendulum response.** Pooled pitch and yaw |q − q_cmd| has a median of 0.028-0.034 and
  a 95th percentile of 0.068-0.076 at every torso angular speed from 0 to 1.5 rad/s. It goes
  above 0.1 only at < 0.1 rad/s (0.3% of samples), from the steady pitch offset.
- **Stops are never reached:** the wrists come no closer than 0.43 rad to a measured stop
  while walking, and 0.17 rad in all the engaged time (an arm goal). Wrist |dq| while
  walking is at most 0.6-1.0 rad/s. Real wrist targets while walking stay within pitch
  −0.10 to +0.13 and yaw ±0.2.

### 6.2 Motors off (zero-torque runs)

| joint | coasts | stops in (median) | linear deceleration, rad/s² (median [IQR]) | linear fit better |
|---|---|---|---|---|
| left wrist roll | 98 | 0.058 s | 24 [16-35] | 80% |
| left wrist pitch | 61 | 0.040 s | 29 [16-37] | 84% |
| left wrist yaw | 46 | 0.040 s | 26 [14-37] | 61% |
| right wrist roll | 116 | 0.042 s | 33 [22-43] | 84% |
| right wrist pitch | 79 | 0.054 s | 16 [10-29] | 85% |
| right wrist yaw | 87 | 0.058 s | 15 [8-29] | 78% |

Coasts start from about 0.8-0.9 rad/s and exclude any that end within 0.03 rad of a stop.

- **The decay is mostly linear, which points to Coulomb (gear) friction.** Median R² is
  0.96-0.99 for the linear fit against 0.91-0.95 for the exponential. Read as viscous
  damping instead, the time constant would be 13-27 ms.
- **Friction torque is the effective inertia × the deceleration.** The coasts alone can't
  give the inertia; section 6.4 brackets it and gives the torques.
- **Static friction, weak evidence.** With motors off, wrist pitch stays still
  (|dq| < 0.02) 71-79% of the time the shoulder or elbow swings above 0.5 rad/s, with up to
  14 holds of 0.3 s or more per run. The operator may have been holding the gripper to move
  the arm, which would look the same.
- **Caveat:** a hand may have braked some coasts. The agreement across 6 joints and 487
  events argues for friction in the joint. Confidence: medium.

### 6.3 Conclusion

The real wrists hold within about 0.01-0.03 rad of a steady gravity offset from their
targets at any body motion, and stay at least 0.43 rad from their stops. The sim's 0.19 rad
swings come from a wrist model with no friction. The sim needs the robot's Coulomb friction on
wrist roll, pitch and yaw: set so the sim decelerates at the measured A (section 6.4), which
with armature 0.01 is about 0.2-0.5 N·m (with kp 20, a 0.01-0.025 rad deadband, matching the
real swing). The real gains don't need raising. Two checks for the sim: a released wrist at
0.8 rad/s should stop in about 0.05 s, and the static pitch sag at kp 20 should match the
real +0.05-0.06 rad (this checks the gripper's mass and centre of mass).

### 6.4 Inertia, damping and armature

Two fits, with the inertia bracketed because neither measures it cleanly for pitch and yaw.

**Coast-downs, Coulomb plus viscous** (`analysis/friction.py`; 5-95% from 300 bootstrap
resamples of whole coasts). Deceleration = A + B × speed, so A = Coulomb / I and B =
viscous / I, both independent of the inertia:

| joint | A, rad/s² [5-95%] | B, 1/s [5-95%] |
|---|---|---|
| left wrist roll | 18.8 [14.2, 21.5] | 5.0 [2.3, 12.4] |
| left wrist pitch | 18.9 [14.9, 24.0] | 6.4 [1.2, 10.7] |
| left wrist yaw | 23.4 [15.3, 28.2] | 0.5 [−1.1, 12.6] |
| right wrist roll | 27.0 [23.5, 30.6] | 2.4 [0.8, 4.8] |
| right wrist pitch | 9.8 [5.4, 13.9] | 13.4 [6.6, 24.8] |
| right wrist yaw | 9.7 [6.2, 12.1] | 9.5 [5.9, 18.1] |

**Powered fit** (`analysis/wrists.py ident`; the 4 coop150k bags' engaged time, kp 20 / kd 1):
tau = I·ddq + b·dq + c·sign(dq) + an offset per window, with tau from the motor's estimate and
from the PD law (they agree). The acceleration comes from differentiating the encoder twice,
and its noise biases I low, so these are **lower bounds** on the total inertia (rotor plus
distal links):

| joint | I lower bound, kg·m² (5-95%, two torque sources) | URDF distal links, kg·m² |
|---|---|---|
| left wrist roll | 0.0086-0.0127 (0.0058-0.0160) | 0.0024 |
| left wrist pitch | 0.0048-0.0049 (0.0036-0.0060) | 0.0121 |
| left wrist yaw | 0.0073-0.0093 (0.0062-0.0105) | 0.0107 |
| right wrist roll | 0.0104-0.0132 (0.0090-0.0146) | 0.0024 |
| right wrist pitch | 0.0062-0.0064 (0.0055-0.0073) | 0.0121 |
| right wrist yaw | 0.0052-0.0067 (0.0042-0.0080) | 0.0107 |

(URDF links from `analysis/link_inertia.py`, pinocchio, arm at q = 0.)

- **Roll inertia is identified:** 0.009-0.013 total, so about 0.006-0.011 of rotor armature
  beyond the links.
- **Pitch and yaw inertia are not identified.** The lower bound sits below the URDF's links
  alone. With an armature like roll's, about 0.01, the totals would be about 0.022 (pitch) and
  0.021 (yaw), if the URDF's gripper inertia is right. Section 6.5's step test measures them.
- **Viscous damping:** the powered fit gives |b| ≤ 0.33 N·m·s/rad, with its sign varying. The
  coasts give B × I = 0.004-0.30 over the inertia bracket, at most 0.36 at B's 95% bound.
  **Damping is ≤ 0.4 N·m·s/rad, best about 0.05-0.15**: about 100 times below the MuJoCo
  models' 10.
- **Armature:** about 0.01 kg·m² (0.005-0.015), from roll. That matches Isaac's 0.01 and
  Unitree's own G1 model (armature 0.01, damping 0.05, friction 0.1-0.2 on its small arm
  joints). It is about 10 times below the MuJoCo models' 0.1.
- **Coulomb friction:** A × I, over the inertia bracket: left roll 0.16-0.23, right roll
  0.28-0.33, left pitch 0.09-0.42, right pitch 0.06-0.22, left yaw 0.17-0.48, right yaw
  0.05-0.20 N·m.
- **For a sim:** whatever its inertia, frictionloss = A × I_sim and damping = B × I_sim make
  it decelerate as the robot does. With armature 0.01 that is frictionloss about 0.2-0.5 and
  damping about 0.01-0.3.

### 6.5 The wrist step test (ready, not run on the robot)

To measure pitch and yaw inertia, `launch/h12_wrist_step.launch.py` steps one wrist joint of
the hanging robot around where it hangs, through `golem_safety` on
`config/h12/wrist_step_full.yaml` (the package README has the procedure and its refusals).
`analysis/wrists.py step` fits the response with the same torque model, now with the
acceleration well excited. It takes about 30 s per joint.

Checked in the RoboCasa H1-2 sim, whose wrist has damping 10, armature 0.1 and frictionloss
0.2 (right wrist pitch, 12 steps of ±0.1 rad at kp 20, kd 0.5):

| | fit [5-95%] | the sim's model |
|---|---|---|
| inertia, kg·m² | 0.131 [0.130, 0.132] | 0.1 armature + the model's links (0.012 in the URDF) |
| damping, N·m·s/rad | 9.87 [9.87, 9.87] | 10 |
| Coulomb friction, N·m | 0.193 [0.190, 0.197] | 0.2 |

No step settled within 2% in its 1.5 s hold. That is the sim's damping of 10 against kp 20,
together with its friction.

## 7. The other joints: damping, armature and friction

The MuJoCo models (`h1_2_magpie.xml`'s default class "h1_2", and the RoboCasa sim's robosuite
`robot.xml`) put damping 10, armature 0.1 and frictionloss 0.2 on every joint. The motors-off
coasts (`analysis/friction.py`) give, per joint:

| joint | coasts | A, rad/s² [5-95%] | B, 1/s [5-95%] | URDF links, kg·m² | damping upper bound, N·m·s/rad (B 95% × (links + 0.1)) |
|---|---|---|---|---|---|
| left hip yaw | 27 | 9.7 [6.2, 14.6] | −1.2 [−8.8, 8.1] | 0.092 | 1.55 |
| left hip pitch | 53 | 3.1 [2.5, 4.1] | −0.5 [−3.4, 1.6] | 2.115 | 3.49 |
| left hip roll | 32 | 2.4 [1.8, 3.6] | −0.2 [−4.0, 1.6] | 2.106 | 3.45 |
| left knee | 37 | 2.7 [0.6, 3.8] | 1.9 [−1.1, 9.0] | 0.312 | 3.73 |
| left ankle pitch | 37 | 9.0 [5.6, 13.5] | 10.9 [4.0, 15.8] | (linkage) | n/a |
| left ankle roll | 75 | 13.5 [8.0, 20.5] | 19.6 [10.4, 32.2] | (linkage) | n/a |
| right hip yaw | 39 | 2.9 [1.7, 4.8] | 6.7 [2.2, 9.4] | 0.092 | 1.81 |
| right hip pitch | 39 | 2.6 [2.0, 3.5] | −1.0 [−2.6, 0.3] | 2.115 | 0.60 |
| right hip roll | 35 | 2.7 [1.9, 4.2] | −1.0 [−4.1, 0.7] | 2.106 | 1.51 |
| right knee | 27 | 3.3 [2.5, 4.6] | 1.0 [−1.5, 2.4] | 0.312 | 0.97 |
| right ankle pitch | 59 | 13.9 [9.1, 18.4] | 6.9 [0.1, 17.3] | (linkage) | n/a |
| right ankle roll | 79 | 6.5 [2.4, 11.9] | 21.4 [12.7, 30.6] | (linkage) | n/a |
| torso | 33 | 2.3 [1.5, 3.6] | 0.6 [−2.9, 3.8] | 0.963 (see below) | 4.01 |
| left shoulder pitch | 30 | 2.3 [1.4, 3.5] | 0.3 [−1.8, 2.3] | 0.447 | 1.24 |
| left shoulder roll | 4 | too few coasts | | 0.336 | |
| left shoulder yaw | 78 | 7.5 [5.8, 9.6] | 9.2 [5.5, 11.5] | 0.123 | 2.57 |
| left elbow | 39 | 2.3 [1.3, 3.6] | 5.7 [2.9, 8.3] | 0.116 | 1.79 |
| right shoulder pitch | 39 | 1.3 [0.8, 2.1] | 5.5 [3.2, 7.2] | 0.448 | 3.92 |
| right shoulder roll | 25 | 1.8 [1.1, 2.8] | 1.1 [−1.3, 3.2] | 0.336 | 1.40 |
| right shoulder yaw | 84 | 7.1 [5.2, 8.9] | 10.1 [8.7, 12.8] | 0.123 | 2.87 |
| right elbow | 59 | 2.9 [1.6, 4.5] | 5.8 [2.6, 8.7] | 0.116 | 1.87 |

- **Damping 10 is too high on every joint.** With an armature of at most 0.1, the 95% upper
  bound on viscous damping is 0.6-4.0 N·m·s/rad on the legs, torso, shoulders and elbows. The
  bound scales with the armature assumed: armature on the big leg motors is not measured here,
  and if it were well above 0.1 the hip and knee bounds would rise with it.
- **Friction is identified only where gravity doesn't act during a coast.**
  - Hip yaw, with the leg hanging, has a vertical axis: Coulomb about 0.3-0.9 N·m (A × links).
  - On hip pitch and roll, knee, shoulder pitch and roll, and elbow, gravity acts during the
    coasts. The coasts kept are the decelerating ones, which favour swings against gravity, so A
    there overstates friction.
  - The torso's coasts turn the hanging upper body against the legs, so its inertia is neither
    the URDF's 0.96 nor known.
- **Ankles:** their motors drive the joint through a linkage whose inertia the URDF doesn't
  hold, so A and B can't be turned into torques without the linkage's reflected inertia.
- **Armature:** not identified for any joint but wrist roll (section 6.4). These coasts give
  ratios to the inertia, not the inertia.

## Confidence

| item | confidence |
|---|---|
| joint stops, pushed in both runs | high (±0.01-0.02 rad) |
| stops only touched briefly (knee max, ankle-roll ends) or swept once (torso, left hip roll max) | medium |
| left yaw bias +0.02 rad/s beyond the command | medium-high: 5 of 5 segments agree in sign, but walks are closed-loop and the lidar sits ahead of the pelvis (lever arm) |
| leg asymmetries (hip yaw, right-ankle load) | high, within these walks |
| cause ranking (ankle offset, IMU roll, policy) | low-medium: the data is consistent with it, not proof; needs 3.5 |
| wrists stay tight while walking (6.1) | high |
| wrist decelerations A, B (6.4) | medium-high: 487 coasts, event-level bootstrap; a hand may have braked some |
| wrist roll inertia, armature ~0.01 (6.4) | medium |
| wrist pitch and yaw inertia | not identified: the step test (6.5) measures it |
| wrist damping ≤ 0.4, every other joint ≤ 0.6-4 with armature ≤ 0.1 (6.4, 7) | medium: bounds, with the armature assumed |
| friction on the gravity-loaded joints and the ankles (7) | not identified |
| PD, armature (but wrist roll), hip-roll drive, delay | not identified |

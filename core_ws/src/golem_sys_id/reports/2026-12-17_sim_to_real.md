# H1-2 Sim-to-Real & Robot-Model Audit (2026-12-16 SysID)

**Date:** 2026-12-17  
**Dataset:** 82 real-robot rosbag2 recordings (`core_ws/src/golem_sys_id/bags/0216_*`, 10.71 GB, all LFS blobs verified) + `bags/npz/0216_paper15dof_engage{2,3}.npz`  
**Pipeline:** `core_ws/src/golem_sys_id/analysis/sysid_0216.py` (deterministic, byte-identical across runs, 82/82 bags extracted, 0 errors)  
**Companion inventory (Phase A):** [`2026-12-17_robot_model_inventory.md`](2026-12-17_robot_model_inventory.md)  
**Proposed CL_Assets table (not applied):** [`proposed_cl_assets_h1_2_dynamics.yaml`](proposed_cl_assets_h1_2_dynamics.yaml)

---

## Executive Summary — Top 10 Findings

1. **Both RoboCasa/MJCF (`damping=10`, `armature=0.1`, `frictionloss=0.2`) and Isaac training (`damping=0`, `armature=0.01`, `friction=0`) strongly mismatch the real H1-2's passive dynamics.** Gravity-canceling multi-speed sweeps (`0216_excite_*_sweep_{0.05,0.1,0.2}`, 42 bags) measure real Coulomb friction of **1.40–2.19 N·m** on legs (7–11× MJCF `0.2`, ∞× Isaac `0`) and **0.81–1.47 N·m** on shoulders/elbows (4–7× MJCF `0.2`). Step fits (`0216_excite_*_step`, 21 bags) measure viscous damping of **0.0–1.5 N·m·s/rad** on knees/hip yaw/ankles/elbows/wrists (6–100× below MJCF's `10.0`, well above Isaac's `0.0`). In Item 8 open-loop engage replays (`0216_paper15dof_engage{2,3}`), replacing MJCF's `damping=10, gravcomp=1` with our measured dynamics cuts wrist RMSE by **2.8–3.8×** (`0.033–0.038` → `0.010–0.012 rad`), arm RMSE by **1.8–1.9×**, and `engage3` leg RMSE by **23%** (`0.083` → `0.064 rad`).
2. **Real wrist friction is 5–20× smaller than the invalid 2026-12-15 mode-0 brake coasts currently used in LMG Isaac training (`mdp/joint_friction.py`).** Mode-1-active wrist step fits (`0216_wrist_step_*`, 6 bags, `R² = 0.998–0.9997`) measure Coulomb friction **0.00–0.29 N·m** and viscous damping **0.00–0.26 N·m·s/rad** (matching `0.2 N·m` order of magnitude, NOT the 12-15 mode-0 brake coasts that forced `A = 9.7–27 rad/s²` and `B = 0.5–13.4 1/s`).
3. **The "wrist pitch inertia below URDF" riddle is half test-pose geometry and half genuine gripper over-modeling.** During `0216_wrist_step_*`, `wrist_yaw` sat at `±0.66 to ±0.82 rad` (~45°), reducing pose-exact URDF wrist-pitch link inertia from `0.0121` to `0.0075–0.0079 kg·m²` and raising wrist-roll link inertia from `0.0024` to `0.0059–0.0060 kg·m²`. Even at the exact test pose, real wrist-pitch total inertia (**`0.0060–0.0066 kg·m²`**, 5–95% `[0.0050, 0.0078]`) sits **below** both URDF (`0.0075–0.0079`) and MJCF (`0.0090–0.0097`), proving both models overestimate Magpie gripper pitch inertia by ~20–40%.
4. **The hung hip-roll 1–25 Hz chirp reveals a 12 Hz resonance peak (`gain 0.21`) and `-198°` phase at 20 Hz (`0.090 @ +161.6°`), contradicting `h12_drive.py`'s `k=2000` (`0.087 @ -100°`, off by 98° / ~14 ms at 20 Hz and 3–5× low in gain at 4–12 Hz).** Both legs agree tightly (`0216_excite_{left,right}_hip_roll_{chirp,step,step_kp100}`): `J = 0.129–0.134 kg·m²`, `k = 515–537 N·m/rad`, `c = 7.9–9.1 N·m·s/rad`, `b_link = 14.5–15.9 N·m·s/rad`, `delay = 8.0–8.9 ms` (`R² = 0.983–0.990`). However, `engage2` standing replay shows `k = 525` adds `0.036 rad` of static standing sag vs `0.005 rad` for `k = 2000`, indicating load-dependent stiffness or servo/torque-loop roll-off rather than a purely linear `525 N·m/rad` mechanical spring. `hip_pitch` steps also exhibit a ~20–25 Hz bounce and high apparent damping (`10.6–11.6 N·m·s/rad`).
5. **The quick-read "14 ms knee/hip-yaw delay" was an artifact of the motor drivers' 19–21 Hz velocity low-pass filter, NOT actuation delay.** Direct `tau_est` onset (`0216_excite_*_step`) shows true command→torque round-trip latency is **4–6 ms** across all 13 leg/torso joints (`460–490 Hz` update rate) and **8–10 ms** across all 14 arm/wrist joints, because **all 14 arm motors update at only ~235 Hz** (repeated every other 500 Hz `/lowstate` frame — modeled by no simulator). `ls_dq` on hips, knees, and torso fits a **19.0–20.6 Hz 2nd-order Butterworth** (`R² = 0.997–0.999`, group delay `10.9–11.9 ms`), confirming `h12_drive.py`'s `21.0 Hz` within `1.3 Hz`.
6. **Gantry suspension does NOT weld the base: free-base recoil reduces apparent leg/torso inertia by 30–56% during hung steps.** Torso IMU gyroscope measurements (`ls_gyro`) directly prove anti-phase body recoil (`torso_step`: `d(gyro_z)/d(dq) = +0.453` vs floating-base Schur complement prediction `0.436`; `hip_pitch`: `-0.093`; `hip_yaw`: `-0.079`; `knee`: `-0.035`). Comparing measured step inertia against fixed- vs free-base URDF CRBA brackets motor armature at **~0.03–0.05 kg·m²** on knees/hip yaw, **~0.018–0.025** on elbows, **~0.004–0.008** on wrist roll/yaw, and **0.054–0.064 kg·m²** on ankles (linkage-reflected, vs URDF foot-only `0.0051/0.0008`, 3–6× above Isaac `0.01` and 2.5–3× above the 12-15 `0.02` guess).
7. **Ankle `tau_est / tau_PD = 0.33–0.78` is caused by Unitree's two-motor PR linkage splitting single-axis torque onto BOTH slots.** When only one ankle PR axis is excited and the partner slot is `mode=0`, `ls_tau` on the uncommanded partner slot correlates at **`r = ±0.93 to ±0.98`** carrying `20–52%` of the commanded torque. This impacts `golem_safety` e-stop margins: pure ankle pitch torque bleeds ~45% into the ankle roll `tau_est` slot (which carries the stricter `40 N·m` e-stop limit), while under-reporting pitch `tau_est` by 24–56%.
8. **The "unexplained +0.041 rad right-minus-left ankle roll stop offset" (`0216_encoders_ankles`) is mechanical inversion/eversion asymmetry evaluated without mirroring roll sign.** Left (`[-0.290, +0.265]`, width `0.554 rad`) and right (`[-0.249, +0.307]`, width `0.556 rad`) both roll ~0.02 rad farther outward than inward. Once mirrored (`-right_roll`), the true left-vs-right roll zero residual is **`+0.0163 rad` (`0.93°`)**, alongside the **`+0.0272 rad` (`1.56°`)** right-ankle pitch residual (consistent with 2026-12-15's `+0.021 rad`). All mode-1 hip/knee stops repeat 2026-12-15 within `≤0.008 rad`, confirming `left_hip_roll` upper stop `+3.1776 rad` (`0216_encoders`).
9. **Torso IMU calibration (`0216_imucal_{A1,B1,A2,B2}`) measures roll `+1.29°` `[+1.22°, +1.30°]`, pitch `-1.53°` `[-1.56°, -1.47°]`** (exact match to `lmg_deploy calibrate_imu` to `0.0005°`; floor slope `-0.34°` pitch canceled identically across both A/B pairs). This agrees within `0.29° / 0.17°` with `lmg_deploy/config/imu_calibration.yaml` (`+1.0° / -1.7°`), but disagrees by `0.79° / 0.97°` with `golem_lowerbody_rl/config/h12/real.yaml` (`+0.5° / -2.5°`). Hanging still (`0216_imu_hung`), quaternion vs accelerometer pitch differs by **`-2.34°` `[-2.36°, -2.33°]`**; gyro bias is `[-0.0008, +0.0044, +0.0048] rad/s`.
10. **Critical inter-model divergences remain independent of hardware:** `LMG/third_party/CL_Assets` is stale (`ed592de` vs GOLEM `ce819a7`), `h1_2_magpie.usd` has 4 kg phantom sensor mass & old limits (unpatched in `CL_isaaclab_sim`), MJCF grippers have `gravcomp="1"` (weightless in RoboCasa), `ARM_TARGET_MIN_INSET` differs by `0.066 rad` (`0.101` in LMG vs `0.035` in GOLEM), and contact models differ (`pyramidal, impratio=1` in MuJoCo evals vs `elliptic, impratio=20` in RoboCasa/`lmg_sim`).

---

## 1. Phase B Tooling Validation (Before Real-Robot Results)

Every fitter in `core_ws/src/golem_sys_id/analysis/` was validated blind before interpreting real-robot data:

| Validation test | Method & ground truth | Max recovery error | Status |
|---|---|---|---:|
| **CDR extractor** (`cdr_extract.py`) | Compare pure-Python sqlite3/CDR decode vs `extract.py` (`rosbag2_py`) on `0216_paper15dof_engage{2,3}.npz` | **`0.0` (exact bit-for-bit `np.array_equal`)** | PASS |
| **URDF CRBA** (`urdf_kinematics.py`) | Compare pure-Python CRBA diagonal vs Pinocchio `pin.crba` on `h1_2_magpie.urdf` at arbitrary bent 27-DoF pose | **`1.33e-15 kg·m²`** | PASS |
| **URDF FK / IMU cal** (`fit_imu_feet`) | Compare pure-Python URDF FK + Gauss-Newton vs `ros2 run lmg_deploy calibrate_imu` on `0216_imucal_{A1..B2}` | **`0.0005°`** (`+1.2852°/-1.5345°` vs `+1.285°/-1.535°`) | PASS |
| **Synthetic CI suite** (`test_sysid_0216.py`) | 7 pytest tests (`hold_arms` phase selection + bad-slot guard, rigid step/ankle linkage, gravity-canceling sweep, 2-DOF SEA, static+feet IMU, ankle stops, determinism) | All within tight assertions (`R² > 0.99`, `test_flake8` + `test_pep257` clean in `golem_ros`) | **9/9 PASS** |
| **MuJoCo blind dry run — rigid step** (`validate_sim_dry_run.py`) | Replay real `0216_excite_left_knee_step` `/lowcmd` in welded MuJoCo (`arm=0.05, b=2.5, c=0.8, d=6 ms, tau_scale=0.90`) | `I`: `0.019` (5.2%), `b`: `0.13` (5.2%), `c`: `0.09 N·m`, `d`: `2.0 ms` (1 grid step), `tau_scale`: `0.0045` (0.5%), `R² = 0.9999` | PASS |
| **MuJoCo blind dry run — rigid sweep** (`validate_sim_dry_run.py`) | Replay real `0216_excite_left_knee_sweep_{0.05,0.1,0.2}` `/lowcmd` in welded MuJoCo (`c=0.8, b=2.5`) | `c`: **`0.047 N·m` (5.8%)**, `b`: `0.33 N·m·s/rad` (13%) | PASS |
| **MuJoCo blind dry run — hip-roll SEA** (`validate_sim_dry_run.py`) | Replay real `0216_excite_left_hip_roll_{chirp,step}` `/lowcmd` in welded MuJoCo + `SeriesDrive` (`J=0.08, k=2000, c=10, b_link=4, d=8 ms`) | `J`: `0.009` (11%), `k`: **`19.9` (1.0%)**, `c`: `0.95` (9.5%), `b_link`: `0.39` (9.7%), `d`: **`0.52 ms`**, `R² = 0.9994` | PASS |
| **Determinism** (`sysid_0216.py`) | Run full 82-bag pipeline twice with `--seed 0`, `diff -u results_0216.yaml` | **0 bytes diff** (runtime ~2m30s on 4 CPU cores, 0 errors) | PASS |

---

## 2. Real-Robot Measurements (All 27 Joints & Subsystems)

![27-joint real-robot SysID summary](figures_2026-12-16/summary_27joints.png)

### 2.1 All 27 Body Joints — Output-Error Step Fits (Items 3 & 5)

All 27 step bags passed `hold_arms` slot integrity (only test slot + held arm slots `(13,14,15,16,20,21,22,23)` commanded). `I_URDF_fix` and `I_URDF_free` are computed at each bag's actual median test pose `q_test` (fixed-base CRBA vs 6-DOF floating-base Schur complement). Because the gantry hoist strap allows base pitch/roll/yaw recoil (verified directly by `ls_gyro`), the true motor armature of heavy leg/torso joints sits inside `[I - I_fix, I - I_free]`. All fits achieve `R² = 0.988–0.9998` (`1.0–6.0 mrad` position RMS).

| Slot | Joint | Source bag | `I_tot` [5–95%] (kg·m²) | `I_URDF` fix / free | Armature fix / free | `b_step` (N·m·s/rad) | `c_step` (N·m) | Delay `q` / `tau_est` (ms) | `ls_dq` LPF / Bus (Hz) | `tau_est / PD` [5–95%] | `R²` / RMS (mrad) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `left_hip_yaw` | `0216_excite_left_hip_yaw_step` | `0.1173` `[0.110, 0.127]` | `0.1105` / `0.0603` | `+0.007` / `+0.057` | `0.00` | `1.77` | `2` / `4` | `19.4` (B2) / `457` | `0.849` `[0.83, 0.87]` | `0.9990` / `2.8` |
| 1 | `left_hip_pitch`† | `0216_excite_left_hip_pitch_step` | `0.9745` `[0.440, 1.021]` | `2.1060` / `1.0228` | *compliant*† | `10.63`† | `0.00` | `0` / `6` | `20.2` (B2) / `464` | `0.980` `[0.97, 0.99]` | `0.9937` / `5.0` |
| 2 | `left_hip_roll`† | `0216_excite_left_hip_roll_step` | `0.4290` `[0.301, 0.541]` | `2.0858` / `1.3367` | *SEA §2.4*† | `16.76`† | `0.00` | `0` / `6` | `20.6` (B2) / `464` | `0.966` `[0.95, 0.98]` | `0.9884` / `3.9` |
| 3 | `left_knee` | `0216_excite_left_knee_step` | `0.3174` `[0.307, 0.324]` | `0.3124` / `0.2155` | `+0.005` / `+0.102` | `1.48` | `1.77` | `2` / `6` | `19.0` (B2) / `465` | `0.980` `[0.97, 0.99]` | `0.9998` / `1.0` |
| 4 | `left_ankle_pitch`‡ | `0216_excite_left_ankle_pitch_step` | `0.0632` `[0.060, 0.067]` | `0.0051` / `0.0051` | **`+0.058`**‡ | `0.00` | `0.91` | `4` / `6` | `48` / `483` | **`0.763`**‡ | `0.9981` / `2.8` |
| 5 | `left_ankle_roll`‡ | `0216_excite_left_ankle_roll_step` | `0.0639` `[0.052, 0.070]` | `0.0008` / `0.0008` | **`+0.063`**‡ | `0.00` | `1.04` | `0` / `4` | `56` / `490` | **`0.329`**‡ | `0.9909` / `4.8` |
| 6 | `right_hip_yaw` | `0216_excite_right_hip_yaw_step` | `0.1129` `[0.106, 0.118]` | `0.1137` / `0.0612` | `-0.001` / `+0.052` | `0.00` | `1.74` | `2` / `4` | `19.4` (B2) / `475` | `0.855` `[0.84, 0.87]` | `0.9993` / `2.3` |
| 7 | `right_hip_pitch`† | `0216_excite_right_hip_pitch_step` | `0.5375` `[0.416, 0.641]` | `2.1033` / `1.0262` | *compliant*† | `11.62`† | `0.00` | `0` / `6` | `20.2` (B2) / `463` | `0.981` `[0.97, 0.99]` | `0.9902` / `6.0` |
| 8 | `right_hip_roll`† | `0216_excite_right_hip_roll_step` | `0.4322` `[0.327, 0.532]` | `2.0916` / `1.3387` | *SEA §2.4*† | `18.82`† | `0.00` | `0` / `4` | `20.6` (B2) / `471` | `0.952` `[0.93, 0.97]` | `0.9905` / `3.4` |
| 9 | `right_knee` | `0216_excite_right_knee_step` | `0.3115` `[0.293, 0.328]` | `0.3098` / `0.2134` | `+0.002` / `+0.098` | `1.23` | `1.78` | `2` / `6` | `19.0` (B2) / `469` | `0.986` `[0.98, 0.99]` | `0.9995` / `1.9` |
| 10 | `right_ankle_pitch`‡ | `0216_excite_right_ankle_pitch_step` | `0.0690` `[0.066, 0.075]` | `0.0051` / `0.0051` | **`+0.064`**‡ | `0.00` | `0.76` | `2` / `4` | `47` / `488` | **`0.436`**‡ | `0.9991` / `2.0` |
| 11 | `right_ankle_roll`‡ | `0216_excite_right_ankle_roll_step` | `0.0547` `[0.053, 0.057]` | `0.0008` / `0.0008` | **`+0.054`**‡ | `0.02` | `0.86` | `4` / `6` | `46` / `480` | **`0.782`**‡ | `0.9994` / `1.5` |
| 12 | `torso` | `0216_excite_torso_step` | `0.3522` `[0.340, 0.366]` | `0.9137` / `0.4333` | *base recoil* | `3.54` | `0.50` | `0` / `6` | `19.2` (B2) / `460` | `0.928` `[0.91, 0.95]` | `0.9998` / `1.3` |
| 13 | `left_shoulder_pitch` | `0216_excite_left_shoulder_pitch_step` | `0.6895` `[0.647, 0.728]` | `0.4977` / `0.4094` | `+0.192` / `+0.280` | `2.80` | `0.00` | `0` / `8` | `40` / `236` | `1.104` | `0.9988` / `2.4` |
| 14 | `left_shoulder_roll` | `0216_excite_left_shoulder_roll_step` | `0.7149` `[0.619, 0.817]` | `0.4037` / `0.3658` | `+0.311` / `+0.349` | `1.43` | `0.93` | `0` / `10` | `26` / `236` | `0.902` | `0.9970` / `3.0` |
| 15 | `left_shoulder_yaw` | `0216_excite_left_shoulder_yaw_step` | `0.0699` `[0.062, 0.075]` | `0.1030` / `0.0945` | `-0.033` / `-0.025` | `1.28` | `0.06` | `0` / `8` | `55` / `236` | `0.834` | `0.9982` / `4.0` |
| 16 | `left_elbow` | `0216_excite_left_elbow_step` | `0.1251` `[0.122, 0.131]` | `0.1094` / `0.1042` | `+0.016` / `+0.021` | `0.49` | `1.19` | `4` / `10` | `33` / `230` | `1.058` | `0.9997` / `1.5` |
| 17 | `left_wrist_roll` | `0216_wrist_step_left_wrist_roll` | `0.0093` `[0.0085, 0.0100]` | `0.0060` / `0.0059` | `+0.0033` | `0.00` | `0.17` | `4` / `8` | `42` / `228` | `0.436` | `0.9984` / `3.6` |
| 18 | `left_wrist_pitch` | `0216_wrist_step_left_wrist_pitch` | `0.0066` `[0.0058, 0.0078]` | `0.0075` / `0.0072` | **`-0.0009`** | `0.26` | `0.00` | `4` / `8` | `46` / `234` | `1.057` | `0.9983` / `4.6` |
| 19 | `left_wrist_yaw` | `0216_wrist_step_left_wrist_yaw` | `0.0188` `[0.0181, 0.0197]` | `0.0107` / `0.0105` | `+0.0080` | `0.00` | `0.29` | `2` / `10` | `43` / `238` | `1.242` | `0.9997` / `1.9` |
| 20 | `right_shoulder_pitch` | `0216_excite_right_shoulder_pitch_step` | `0.6770` `[0.653, 0.741]` | `0.4979` / `0.4068` | `+0.179` / `+0.270` | `3.00` | `0.00` | `0` / `8` | `34` / `231` | `0.863` | `0.9991` / `2.0` |
| 21 | `right_shoulder_roll` | `0216_excite_right_shoulder_roll_step` | `0.6738` `[0.592, 0.697]` | `0.4064` / `0.3694` | `+0.267` / `+0.304` | `2.69` | `0.56` | `0` / `10` | `22` / `230` | `1.061` | `0.9990` / `1.8` |
| 22 | `right_shoulder_yaw` | `0216_excite_right_shoulder_yaw_step` | `0.0907` `[0.082, 0.098]` | `0.1038` / `0.0956` | `-0.013` / `-0.005` | `1.20` | `0.14` | `0` / `8` | `55` / `237` | `0.988` | `0.9989` / `3.1` |
| 23 | `right_elbow` | `0216_excite_right_elbow_step` | `0.1307` `[0.124, 0.137]` | `0.1088` / `0.1033` | `+0.022` / `+0.027` | `0.70` | `0.80` | `2` / `8` | `35` / `235` | `0.917` | `0.9997` / `1.6` |
| 24 | `right_wrist_roll` | `0216_wrist_step_right_wrist_roll` | `0.0117` `[0.0108, 0.0126]` | `0.0059` / `0.0058` | `+0.0058` | `0.00` | `0.24` | `2` / `8` | `46` / `238` | `1.221` | `0.9979` / `4.1` |
| 25 | `right_wrist_pitch` | `0216_wrist_step_right_wrist_pitch` | `0.0060` `[0.0050, 0.0071]` | `0.0079` / `0.0078` | **`-0.0019`** | `0.18` | `0.15` | `4` / `8` | `46` / `236` | `0.676` | `0.9979` / `5.3` |
| 26 | `right_wrist_yaw` | `0216_wrist_step_right_wrist_yaw` | `0.0173` `[0.0162, 0.0184]` | `0.0107` / `0.0104` | `+0.0066` | `0.16` | `0.12` | `0` / `8` | `41` / `227` | `0.691` | `0.9985` / `3.8` |

*Notes:* † Rigid fits on `hip_roll` and `hip_pitch` cannot separate series compliance from link inertia (see §2.4). ‡ Ankles are driven by two linkage motors; URDF models only the foot (`0.0051 / 0.0008 kg·m²`), so armature here is the total linkage-reflected motor+pushrod inertia (see §2.5). `(B2)` = 2nd-order Butterworth cutoff (`R² = 0.997–0.999`, group delay `10.9–11.9 ms`); remaining joints report 1st-order LPF `fc`.

**Direct IMU Proof of Gantry-Hung Base Recoil:**
During `0216_excite_torso_step`, torso IMU yaw rate correlates with joint speed at **`d(gyro_z)/d(dq) = +0.453`** (vs floating-base Schur complement `I_free / I_fix = 0.436`): the legs counter-rotate by 55% of `dq`. Anti-phase recoil is likewise directly observed on `hip_pitch` (`-0.093`), `hip_yaw` (`-0.079`), `hip_roll` (`-0.068`), and `knee` (`-0.035`). This invalidates the assumption that braking non-test joints makes the base world-fixed, and explains why naive fixed-base `I - I_URDF` went negative on torso/knee/hip yaw.

![Knee step fit](figures_2026-12-16/step_left_knee_joint.png)

### 2.2 Gravity-Canceling Multi-Speed Sweeps (Item 6 — 42 Bags, 14 Joints)

In each 0.02 rad angle bin on trimmed constant-speed legs (`0.05, 0.10, 0.20 rad/s`), `0.5 * (tau_up - tau_down)` cancels gravity identically. Notice that across `0.05 → 0.20 rad/s`, `c + b·v` is nearly flat or slightly decreasing (`b ≈ -0.8 to +1.0 N·m·s/rad`, `R² ≤ 0.16`) because **Stribeck stiction drop and stick-slip** dominate over the narrow `0.15 rad/s` velocity span (`p90|ddq|` reaches `4–14 rad/s²` during slow `hip_yaw`/`knee` sweeps). Therefore, sweeps cleanly identify **Coulomb friction `c`** (tight 5–95% CIs of `±0.07–0.26 N·m`), while **viscous damping `b`** is better identified by high-speed steps (§2.1, `1–4 rad/s`).

| Joint | `c_sweep` [5–95%] (N·m) | `b_sweep` [5–95%] (N·m·s/rad) | `0.05 / 0.10 / 0.20` rad/s median (N·m) | `n` bins | `tau_est / PD` | Source bags |
|---|---:|---:|---|---:|---:|---|
| `left_hip_yaw` | **`1.73`** `[1.60, 1.82]` | `-1.45` `[-1.85, -0.96]` | `1.67 / 1.68 / 1.43` | 38 | `0.983` | `0216_excite_left_hip_yaw_sweep_*` |
| `right_hip_yaw` | **`1.44`** `[1.27, 1.59]` | `-0.58` `[-1.66, +0.43]` | `1.43 / 1.45 / 1.33` | 38 | `0.984` | `0216_excite_right_hip_yaw_sweep_*` |
| `left_hip_pitch` | **`1.58`** `[1.43, 1.72]` | `-0.81` `[-2.11, +0.65]` | `1.62 / 1.56 / 1.33` | 31 | `0.984` | `0216_excite_left_hip_pitch_sweep_*` |
| `right_hip_pitch` | **`1.50`** `[1.35, 1.63]` | `+0.35` `[-0.70, +1.40]` | `1.66 / 1.41 / 1.50` | 31 | `0.984` | `0216_excite_right_hip_pitch_sweep_*` |
| `left_hip_roll` | **`1.40`** `[1.31, 1.47]` | `-0.35` `[-0.99, +0.39]` | `1.38 / 1.37 / 1.29` | 31 | `0.984` | `0216_excite_left_hip_roll_sweep_*` |
| `right_hip_roll` | **`1.67`** `[1.60, 1.75]` | `+0.12` `[-0.37, +0.61]` | `1.65 / 1.64 / 1.66` | 31 | `0.985` | `0216_excite_right_hip_roll_sweep_*` |
| `left_knee` | **`2.06`** `[1.89, 2.20]` | `-0.61` `[-1.72, +0.53]` | `2.09 / 2.08 / 1.87` | 35 | `0.988` | `0216_excite_left_knee_sweep_*` |
| `right_knee` | **`2.19`** `[1.93, 2.45]` | `-0.67` `[-2.70, +1.02]` | `2.28 / 2.18 / 1.96` | 35 | `0.991` | `0216_excite_right_knee_sweep_*` |
| `left_shoulder_pitch` | **`0.86`** `[0.78, 0.92]` | `-0.44` `[-1.10, +0.33]` | `0.84 / 0.79 / 0.78` | 28 | `1.073` | `0216_excite_left_shoulder_pitch_sweep_*` |
| `right_shoulder_pitch` | **`0.81`** `[0.73, 0.89]` | `+0.23` `[-0.50, +1.18]` | `0.82 / 0.90 / 0.78` | 29 | `0.888` | `0216_excite_right_shoulder_pitch_sweep_*` |
| `left_shoulder_roll` | **`1.19`** `[0.95, 1.44]` | `+0.98` `[-0.35, +2.39]` | `1.41 / 1.31 / 1.32` | 27 | `0.917` | `0216_excite_left_shoulder_roll_sweep_*` |
| `right_shoulder_roll` | **`1.16`** `[0.97, 1.35]` | `+0.37` `[-0.86, +1.74]` | `1.11 / 1.18 / 1.16` | 27 | `1.051` | `0216_excite_right_shoulder_roll_sweep_*` |
| `left_elbow` | **`1.47`** `[1.40, 1.54]` | `-0.78` `[-1.22, -0.34]` | `1.45 / 1.36 / 1.29` | 30 | `1.044` | `0216_excite_left_elbow_sweep_*` |
| `right_elbow` | **`1.04`** `[0.94, 1.11]` | `-0.11` `[-0.54, +0.43]` | `1.04 / 1.07 / 1.01` | 33 | `0.928` | `0216_excite_right_elbow_sweep_*` |

![Left knee sweep](figures_2026-12-16/sweep_left_knee_joint.png) ![Left elbow sweep](figures_2026-12-16/sweep_left_elbow_joint.png)

### 2.3 Wrists Deep-Dive (Item 3 — 6 Bags)

During all 6 `0216_wrist_step_*` runs, `wrist_yaw` was parked at `±0.66 to ±0.82 rad` (~45°), rotating the Magpie gripper's principal inertia axes relative to `wrist_roll` and `wrist_pitch`:

| Wrist joint | Test pose `(roll, pitch, yaw)` (rad) | `I_URDF(q=0)` | `I_URDF(q_test)` | `I_MJCF(q_test)` | **Real `I_tot` [5–95%]** | Real `b` (N·m·s/rad) | Real `c` (N·m) | Invalid 12-15 mode-0 `c` (`mdp/joint_friction.py`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `left_wrist_roll` | `(-1.39, -0.04, +0.80)` | `0.0024` | `0.0060` | `0.0073` | **`0.0093`** `[0.0085, 0.0100]` | `0.00` | `0.17` | `0.21–0.35` (brake) |
| `right_wrist_roll` | `(+1.09, +0.11, -0.77)` | `0.0024` | `0.0059` | `0.0072` | **`0.0117`** `[0.0108, 0.0126]` | `0.00` | `0.24` | `0.21–0.35` (brake) |
| `left_wrist_pitch` | `(-1.41, -0.03, +0.82)` | `0.0121` | `0.0075` | `0.0090` | **`0.0066`** `[0.0058, 0.0078]` | `0.26` | `0.00` | `0.40–0.65` (brake) |
| `right_wrist_pitch` | `(+1.09, +0.15, -0.77)` | `0.0121` | `0.0079` | `0.0097` | **`0.0060`** `[0.0050, 0.0071]` | `0.18` | `0.15` | `0.40–0.65` (brake) |
| `left_wrist_yaw` | `(-1.40, -0.03, +0.72)` | `0.0107` | `0.0107` | `0.0133` | **`0.0188`** `[0.0181, 0.0197]` | `0.00` | `0.29` | `0.45–0.75` (brake) |
| `right_wrist_yaw` | `(+1.09, +0.13, -0.66)` | `0.0107` | `0.0107` | `0.0133` | **`0.0173`** `[0.0162, 0.0184]` | `0.16` | `0.12` | `0.45–0.75` (brake) |

**Conclusions on wrists:**
1. Comparing against `I_URDF(q_test)` rather than `q=0` explains most of the apparent `wrist_pitch` deficit, **but real `wrist_pitch` total inertia (`0.0060–0.0066`) is still 15–25% below URDF link-only (`0.0075–0.0079`) and 30–38% below MJCF link-only (`0.0090–0.0097`)**. Real Magpie gripper pitch inertia is overestimated in URDF/USD and especially MJCF (solid `1000 kg/m³` STL assumption).
2. `wrist_roll` and `wrist_yaw` add **`+0.003–0.008 kg·m²`** motor armature over URDF (`+0.002–0.006` over MJCF), consistent with small planetary/harmonic rotors (`~0.005–0.008 kg·m²`, slightly below Isaac's `0.01`, 15× below MJCF's `0.10`).
3. Real wrist Coulomb friction is **~0.15–0.25 N·m** and viscous damping **~0.0–0.26 N·m·s/rad** — far below MJCF's `damping=10` and well below the invalid 12-15 mode-0 brake values in `mdp/joint_friction.py`.

![Left wrist pitch step](figures_2026-12-16/step_left_wrist_pitch_joint.png) ![Left wrist yaw step](figures_2026-12-16/step_left_wrist_yaw_joint.png)

### 2.4 Hip-Roll Series-Elastic Drive Deep-Dive (Item 4 — 6 Bags)

Jointly fitting the 1–25 Hz chirp (`kp=200, kd=5`) and both step bags (`kp=200/kd=5` and `kp=100/kd=3`) with `onset_weight=1.0`:

| Parameter | Left hip roll [5–95%] | Right hip roll [5–95%] | `h12_drive.py` (RoboCasa) | LMG Isaac Training DR |
|---|---:|---:|---:|---|
| Rotor inertia `J` (kg·m²) | **`0.134`** `[0.098, 0.142]` | **`0.129`** `[0.107, 0.144]` | `0.080` | `0.080` (fixed) |
| Spring stiffness `k` (N·m/rad) | **`537`** `[418, 644]` | **`515`** `[423, 712]` | `2000` | `U(1500, 2600)` |
| Spring damper `c` (N·m·s/rad) | **`7.9`** `[7.3, 9.6]` | **`9.1`** `[8.3, 11.0]` | `10.0` (on `b_link=10`) | `U(5, 20)` (on `b_link=0`) |
| Link damping `b_link` (N·m·s/rad) | **`14.5`** `[13.0, 15.9]` | **`15.9`** `[14.4, 16.8]` | `10.0` (MJCF) | `0.0` |
| Total delay (ms) | **`8.0`** `[7.6, 9.5]` | **`8.9`** `[8.5, 10.0]` | `4.0` (+~4 ms ROS stack) | `U(0, 20)` |
| Natural freq `f_res` (Hz) | **`10.4`** | **`10.4`** | `25.6` | `22.2–29.2` |
| Step `R²` / Chirp log err | `0.983` / `0.0505` | `0.990` / `0.0541` | — | — |
| **20 Hz gain / phase (unwrapped)** | **`0.090 @ -198.6°`** (model `0.092 @ -195.0°`) | **`0.090 @ -198.2°`** (model `0.088 @ -198.4°`) | **`0.087 @ -100.0°`** (ref `0.10 @ -86°`) | — |
| **12 Hz gain / phase** | **`0.217 @ -107.4°`** (model `0.195 @ -130.9°`) | **`0.209 @ -113.5°`** (model `0.178 @ -135.2°`) | **`0.079 @ -57.6°`** (2.7× too low) | — |

**Critical physical caveat (hung chirp vs standing load):**
The broadband 1–25 Hz chirp unequivocally shows the hung hip roll peaks at **~12 Hz** (`gain 0.21`) and crosses **`-198°` at 20 Hz** (98° / **13.7 ms** more lag than `h12_drive.py`, reproducing the session's quick-read "~14 ms more lag"). However, in our loaded standing `engage2` replay (§2.8), replacing `k = 2000` with a linear mechanical spring `k = 525` increases standing hip-roll error from `0.005 rad` to `0.036 rad` due to static spring deflection under ~25 N·m standing load. This implies the hung 12 Hz compliance is **not purely a linear `525 N·m/rad` mechanical spring** — it likely combines (a) gear-mesh backlash / low-load compliance at ±0.018 rad chirp amplitude that stiffens under standing load, (b) internal torque-loop bandwidth roll-off (~12–15 Hz, which also explains why `hip_pitch` steps show a 20–25 Hz onset bounce and `b_app ≈ 11 N·m·s/rad`), and/or (c) gantry pelvis-roll compliance. Do **not** blindly lower static mechanical `k` to `525` in sims without measuring loaded static deflection (§6).

![Left hip roll SEA](figures_2026-12-16/sea_left_hip_roll.png) ![Right hip roll SEA](figures_2026-12-16/sea_right_hip_roll.png)

### 2.5 Ankles Linkage Deep-Dive (Item 5 — 4 Bags)

- **Reflected inertia:** `left/right_ankle_pitch` = **`0.0632 / 0.0690 kg·m²`** (`I_foot_URDF = 0.0051` → reflected linkage **`0.0581 / 0.0639 kg·m²`**); `left/right_ankle_roll` = **`0.0639 / 0.0547 kg·m²`** (`I_foot_URDF = 0.0008` → reflected linkage **`0.0630 / 0.0539 kg·m²`**). Every sim except MJCF (`0.10`) severely underestimates ankle inertia (Isaac `0.01` is **6× too low**; 12-15 guess `0.02` is **3× too low**).
- **Why `tau_est / PD` reads `0.33–0.78`:** Directly inspecting BOTH ankle slots during single-axis ankle steps proves that Unitree's PR firmware drives BOTH physical pushrod motors A & B, and `ls_tau` reports individual motor (or cross-coupled) torques rather than orthogonal PR generalized torque:

| Single-axis step bag | `lc_mode(partner)` | `tau_est(self) / tau_PD` | `tau_est(partner) / tau_PD` | `corr(tau_PD, self)` | `corr(tau_PD, partner)` |
|---|---:|---:|---:|---:|---:|
| `0216_excite_left_ankle_pitch_step` | `0` | **`+0.717`** | **`+0.455`** | `+0.970` | **`+0.971`** |
| `0216_excite_left_ankle_roll_step` | `0` | **`+0.318`** | **`-0.470`** | `+0.980` | **`-0.980`** |
| `0216_excite_right_ankle_pitch_step` | `0` | **`+0.434`** | **`-0.203`** | `+0.937` | **`-0.932`** |
| `0216_excite_right_ankle_roll_step` | `0` | **`+0.730`** | **`+0.524`** | `+0.978` | **`+0.980`** |

This explains the session's "0.40–0.57" quick read: single-axis pitch/roll torque splits across both motors, so `tau_est` on the commanded slot captures only one motor's projection while 20–52% appears on the partner slot with `|r| = 0.93–0.98`!

![Left ankle pitch step](figures_2026-12-16/step_left_ankle_pitch_joint.png)

### 2.6 IMU Static & Feet Calibration (Items 1 & 7 — 5 Bags)

| Measurement | Source bag(s) | Roll [5–95%] (deg) | Pitch [5–95%] (deg) | Notes |
|---|---|---:|---:|---|
| Static hung — **Quaternion** | `0216_imu_hung` (48 s, mode 1) | **`+0.463°`** `[+0.449, +0.477]` | **`+0.048°`** `[+0.043, +0.053]` | `rpy` mean `[+0.46, +0.05, -8.96]°` |
| Static hung — **Accelerometer** | `0216_imu_hung` | **`+0.661°`** `[+0.656, +0.666]` | **`+2.393°`** `[+2.380, +2.406]` | `\|acc\| = 9.956 m/s²` (`+1.5%` scale bias) |
| Static hung — **Quat − Acc gap** | `0216_imu_hung` | `-0.199°` `[-0.211, -0.187]` | **`-2.345°`** `[-2.359, -2.329]` | Repeats 2026-12-15's 2.3° internal EKF/accel bias |
| Static hung — **Inclinometer** | Torso reference plate | `~0.2°` (y) | `~1.3°` (x) | Consistent with `~1.3–1.5°` quaternion mount offset |
| Static hung — **Gyro bias** | `0216_imu_hung` | `x: -0.0008` `[-0.0012, -0.0004]` | `y: +0.0044` `[+0.0042, +0.0045]` | `z: +0.0048` `[+0.0046, +0.0050]` rad/s (`max 0.047`); matches LMG DR center `(-0.0006, +0.0044, +0.0050)`! |
| Feet cal — **Pair 1 (`A1, B1`)** | `0216_imucal_{A1,B1}` | `+1.405°` | `-1.553°` | Floor slope est: `(-0.09°, -0.34°)` |
| Feet cal — **Pair 2 (`A2, B2`)** | `0216_imucal_{A2,B2}` | `+1.166°` | `-1.516°` | Floor slope est: `(-0.27°, -0.34°)` (exact pitch repeat!) |
| Feet cal — **4-bag pooled** | `0216_imucal_{A1..B2}` | **`+1.285°`** `[+1.221, +1.298]` | **`-1.535°`** `[-1.559, -1.465]` | L/R foot disagreement `0.36–0.50°` pitch (from right ankle compliance/residual) |
| *Config: `lmg_deploy`* | `imu_calibration.yaml` (11-24) | `+1.0°` | `-1.7°` | Diff vs today: `-0.29°` roll, `-0.17°` pitch (**consistent within 0.3°**) |
| *Config: `golem_lowerbody_rl`* | `config/h12/real.yaml` | `+0.5°` | `-2.5°` | Diff vs today: **`-0.79°` roll, `-0.97°` pitch (mismatch)** |

### 2.7 Encoders and Mode-1 Stops (Item 2 — `0216_encoders`, `0216_encoders_ankles`)

- **Whole-body mode-1 vs 2026-12-15 mode-0 (`CL_Assets/robots/h1_2/joint_limits.yaml`):** Every stop actually reached in `0216_encoders` (all 6 hip joints, both knees' lower stops, left shoulder roll upper, left shoulder pitch lower, right wrist pitch lower) repeats 2026-12-15 within **`0.0004–0.0082 rad`**. Specifically, **`left_hip_roll_joint` upper stop = `+3.1776 rad`** (vs 2026-12-15 `+3.1744 rad`, delta `+0.0032 rad`), confirming it is real hardware geometry, not a single-run glitch. (Knee upper stops, torso, and most arm ends were not swept in `0216_encoders`.)
- **Ankle stops (`0216_encoders_ankles`, 100% mode 1, 7–10 pushes per stop):**
  - **Square-foot pitch (`|roll| < 0.025 rad`):** Left `[-0.8830, +0.5257]`, Right `[-0.8554, +0.5524]` → **Right − Left pitch residual = `+0.0272 rad`** (`+0.0277` lower, `+0.0268` upper; `1.56°`, +0.006 rad above 12-15's `+0.021 rad` due to free mode-1 pushes).
  - **Square-foot roll (`|pitch| < 0.025 rad`):** Left `[-0.2897, +0.2647]` (width `0.5544`, midpoint `-0.0125`), Right `[-0.2492, +0.3067]` (width `0.5560`, midpoint `+0.0288`).
  - **Resolution of the "+0.041 rad roll stop offset":** Un-mirrored `right − left` equals `+0.0405 / +0.0420 rad` (`+0.0413 rad`) ONLY because both ankles roll `~0.02 rad` farther outward than inward (mirrored inversion/eversion asymmetry), which doubles when subtracted without sign flip. Mirroring right roll (`right_lo + left_hi = +0.0155 rad`, `right_hi + left_lo = +0.0170 rad`) reveals identical travel width (`0.554` vs `0.556 rad`) and a clean **`+0.0163 rad` (`0.93°`) mirrored roll zero residual** from the asymmetric Unitree app motor 10/11 offsets (`-3.4 / +4.7`).

![Mode-1 ankle stop envelope](figures_2026-12-16/ankle_stops_envelope.png)

### 2.8 Item 8 Open-Loop Engage Plant Replays (`0216_paper15dof_engage{2,3}`)

Replaying the exact recorded `/lowcmd` stream (`0.5 s` pre-pose + `2.5 s` post-engage, taut hoist matching the real robot's `hoist taut`, `SOLE_Z = -0.045 m`) tests the plants' response to the policy's `0.57–0.75 rad` leg target jumps:

| Bag & Plant Variant | Fall? | Pre-pose `legs` (rad) | 1.0 s Transient `legs` / `hr` / `ank` (rad) | Full 2.5 s `legs` / `arms` / `wrists` (rad) | Torso pitch / roll RMSE (deg) | `tau_legs` RMSE (N·m) |
|---|---|---:|---:|---:|---:|---:|
| **`engage2` — `lmg_eval_robocasa`** (`d=10, gc=1, k=2000`) | No | `0.0399` | `0.0226` / `0.0075` / `0.0180` | `0.0233` / `0.0176` / `0.0325` | `1.98°` / `0.67°` | `5.0` |
| **`engage2` — `lmg_eval_isaac`** (`d=0, gc=0, k=2000`) | No | `0.0392` | `0.0291` / `0.0188` / `0.0251` | `0.0295` / `0.0109` / `0.0172` | `1.75°` / `0.76°` | `5.8` |
| **`engage2` — `golem_robocasa`** (`d=10, gc=1, imp_kd, ellip`) | No | `0.0399` | `0.0272` / **`0.0075`** / `0.0200` | `0.0291` / `0.0176` / `0.0325` | `2.19°` / `0.61°` | `6.0` |
| **`engage2` — `measured_sysid`** (Phase C params, `gc=0, k=525`) | No | `0.0405` | `0.0269` / `0.0350` / `0.0201` | `0.0258` / **`0.0092`** / **`0.0118`** | `2.10°` / `0.71°` | `6.0` |
| **`engage3` — `lmg_eval_robocasa`** | No | `0.0281` | `0.0794` / `0.1091` / `0.0967` | `0.0722` / `0.0196` / `0.0384` | `1.94°` / `2.22°` | `12.6` |
| **`engage3` — `lmg_eval_isaac`** | No | `0.0353` | `0.0818` / `0.1262` / `0.0988` | `0.0810` / `0.0138` / `0.0158` | **`1.45°`** / `1.64°` | `14.3` |
| **`engage3` — `golem_robocasa`** | No | `0.0284` | `0.0892` / `0.1119` / `0.1085` | `0.0834` / `0.0198` / `0.0384` | `2.31°` / `2.08°` | `14.0` |
| **`engage3` — `measured_sysid`** | No | `0.0319` | **`0.0748`** / **`0.1087`** / **`0.0908`** | **`0.0642`** / **`0.0110`** / **`0.0102`** | `1.74°` / `2.30°` | **`11.6`** |

**Key takeaways:** (1) All 4 plants reproduce the engage motion without falling (`1.5–2.3°` pitch RMSE), confirming the engage failure is a policy property rather than a broken deploy/sim sign convention. (2) Removing `damping=10` and `gravcomp=1` (`measured_sysid`) slashes wrist RMSE **2.8–3.8×**, arm RMSE **1.8–1.9×**, and `engage3` leg RMSE **23%**. (3) On `engage2` (lighter standing load), `k=525` degrades hip-roll tracking (`0.035` vs `0.0075 rad`), confirming that static standing hip-roll stiffness is closer to `k ~ 1500–2000 N·m/rad` than `525`.

![Engage 2 plant replay](figures_2026-12-16/engage_replay_0216_paper15dof_engage2.png) ![Engage 3 plant replay](figures_2026-12-16/engage_replay_0216_paper15dof_engage3.png)

---

## 3. Model-vs-Real Comparison Tables

Verdicts: **`consistent`** (model inside measured 5–95% interval or recoil bracket), **`mismatch`** (outside interval, with size & direction), **`not identifiable`** (from these hung bags, with reason).

| Parameter | Real H1-2 [5–95% / bracket] | Isaac Training (LMG) | MuJoCo Evals (`robocasa` / `isaac`) | GOLEM RoboCasa Sim | `lmg_deploy` / `golem_safety` |
|---|---|---|---|---|---|
| **Armature — knees & hip yaw** | `[0.002, 0.102]` (knee), `[0.00, 0.057]` (hip yaw) (est. `~0.03–0.05`) | `0.01` — **mismatch** (~3–5× low vs midpoint) | `0.10` (**mismatch** 2–3× high) / `0.01` (**mismatch** low) | `0.10` — **mismatch** (2–3× high) | N/A |
| **Armature — ankles** | **`0.054–0.064`** `[0.052, 0.070]` | `0.01` — **mismatch** (**6× too low**) | `0.10` (**mismatch** +65% high) / `0.01` (**mismatch** 6× low) | `0.10` — **mismatch** (+65% high) | N/A (URDF foot-only) |
| **Armature — elbows** | **`0.016–0.027`** `[0.012, 0.033]` | `0.01` — **mismatch** (~2× low) | `0.10` (**mismatch** 4–5× high) / `0.01` (**mismatch** 2× low) | `0.10` — **mismatch** (4–5× high) | N/A |
| **Armature — wrist roll / yaw** | **`0.003–0.008`** `[0.003, 0.009]` | `0.01` — **mismatch** (+25–150% high) | `0.10` (**mismatch** **15× high**) / `0.01` (**mismatch** high) | `0.10` — **mismatch** (**15× high**) | N/A |
| **Wrist pitch total `I` (at `q_test`)** | **`0.0060–0.0066`** `[0.0050, 0.0078]` | `0.0175–0.0179` (`I_URDF+0.01`) — **mismatch** (**2.8× high**) | `0.109` (**17× high**) / `0.019` (**3× high**) | `0.109` — **mismatch** (**17× high**) | URDF `0.0075–0.0079` (**mismatch** +20% high) |
| **Armature — hip pitch / torso / sh. p&r** | *Confounded by base recoil & compliance* | `0.01` — **not identifiable** | `0.10` / `0.01` — **not identifiable** | `0.10` — **not identifiable** | N/A |
| **Coulomb friction — legs** | **`1.40–2.19 N·m`** (sweeps) | `0.0` — **mismatch** (missing `1.4–2.2 N·m`) | `0.2` (**mismatch** **8–11× low**) / `0.0` (**mismatch**) | `0.2` — **mismatch** (**8–11× low**) | N/A |
| **Coulomb friction — sh. p/r & elbows** | **`0.81–1.47 N·m`** (sweeps) | `0.0` — **mismatch** (missing `0.8–1.5 N·m`) | `0.2` (**mismatch** **4–7× low**) / `0.0` (**mismatch**) | `0.2` — **mismatch** (**4–7× low**) | N/A |
| **Coulomb friction — ankles** | **`0.76–1.04 N·m`** (steps) | `0.0` — **mismatch** (missing `~0.9 N·m`) | `0.2` (**mismatch** **4–5× low**) / `0.0` (**mismatch**) | `0.2` — **mismatch** (**4–5× low**) | N/A |
| **Coulomb friction — wrists** | **`0.00–0.29 N·m`** (steps) | `0.21–0.75 N·m` (12-15 mode-0) — **mismatch** (**2–4× high** on pitch/yaw, invalid) | `0.2` (**consistent**) / `0.0` (**mismatch** low) | `0.2` — **consistent** | N/A |
| **Viscous damping `b` — legs & arms** | Knees `1.2–1.5`, elbows `0.5–0.7`, ankles/wrists `0.0–0.26`, torso `3.5` | `0.0` (wrists `0.01–0.2` brake) — **mismatch** (low on legs/arms) | `10.0` (**mismatch** **7–50× high**) / `0.0` (**mismatch** low) | `10.0` — **mismatch** (**7–50× high**) | N/A |
| **Hip-roll SEA `(J, k, c, d)`** | Hung chirp: `J=0.13, k=525, c=8.5, d=8.5 ms` (`-198° @ 20 Hz`); standing `k` stiffer | `J=0.08`, `k~U(1500,2600)`, `c~U(5,20)`, `b_l=0` — **mismatch** (`J` 38% low, `k` 3–5× high vs hung chirp) | `J=0.08, k=2000, c=10/16, d=4 ms` — **mismatch** (`-100°` vs `-198° @ 20 Hz`) | `J=0.08, k=2000, c=10, d=4 ms` — **mismatch** (98° phase gap @ 20 Hz) | N/A |
| **Actuation + bus delay** | Legs/torso **`4–6 ms`** (`475 Hz`), arms **`8–10 ms`** (`235 Hz`) | `U(0, 20) ms` — **consistent** (brackets both) | `4 ms` cmd / `0 ms` obs — **consistent** (legs), **mismatch** (arms 4–6 ms low) | `4 ms` + ~4 ms ROS stack — **consistent** | ~4 ms stack loop — **consistent** |
| **`ls_dq` velocity LPF (`LAG_SLOTS`)** | **`19.0–20.6 Hz`** 2nd-order Butterworth (`gd 11–12 ms`) | `21.0 Hz` — **consistent** (within `1.3 Hz`) | `21.0 Hz` — **consistent** | `21.0 Hz` — **consistent** | `export.yaml` metadata `21 Hz` — **consistent** |
| **Gripper gravity (`gravcomp`)** | Real weight `~0.35–0.45 kg` (`gravcomp=0`) | `0.45 kg, gravcomp=0` — **consistent** (mass slightly high) | `robocasa`: **`gravcomp=1` mismatch**; `isaac`: `gravcomp=0` **consistent** | **`gravcomp=1` — mismatch** (weightless hands!) | URDF `0.45 kg` |
| **Torso IMU calibration** | **`+1.29° / -1.53°`** `[+1.22,+1.30] / [-1.56,-1.47]` | `±1.0°` residual DR — **consistent** (after cal) | `0° / 0°` (ideal sim) — N/A | `0° / 0°` (ideal sim) — N/A | `lmg_deploy` `+1.0°/-1.7°` **consistent** (`0.3°`); `lowerbody_rl` `+0.5°/-2.5°` **mismatch** (`1.0°`) |
| **Right ankle pitch residual** | **`+0.0272 rad`** (`1.56°`, mode 1) | `±0.04 rad` encoder DR — **consistent** (bracketed) | `0 rad` — **mismatch** (unmodeled) | `0 rad` — **mismatch** (unmodeled) | `joint_limits.yaml` `+0.021 rad` (**consistent** within `0.006 rad`) |
| **`tau_est / tau_PD` scale** | Legs/arms `0.85–1.06`; **ankles `0.33–0.78` + partner cross-talk `±0.20–0.52`** | `1.0` (ankle gain DR `U(0.5, 1.2)`) — **consistent** for gain, **mismatch** for cross-talk | `1.0` — **mismatch** on ankles | `1.0` — **mismatch** on ankles | `golem_safety` assumes `1.0` — **mismatch** (ankles) |
| **Foot contact friction / solver** | *No walking/contact slip test in 0216 bags* | `U(0.1, 1.25)` PhysX — **not identifiable** | `pyramidal, impratio=1, mu=1` — **not identifiable** | `elliptic, impratio=20, mu=1` — **not identifiable** | N/A |

---

## 4. Ranked Sim-to-Real Gaps (by Operational Impact)

### Rank 1 — Standing Still Under Arm Motion (Sim creeps 30–100 mm/min vs real few mm; V2g stepping in place)
- **Primary causes proved by these bags:**
  1. **Missing leg & ankle static Coulomb friction (`0.0 N·m` Isaac / `0.2 N·m` MJCF vs real `1.4–2.2 N·m` hips/knees and `0.8–1.0 N·m` ankles):** On the real robot, `~1.5–2.2 N·m` of stiction per leg joint + `~0.9 N·m` per ankle axis holds the stance **dead still** against small arm-reaction perturbations without micro-oscillating. In zero-friction Isaac (`0.0 N·m`) and low-friction MuJoCo (`0.2 N·m`), every tiny policy dither translates directly into micro-slip and creep (`30–100 mm/min`), pushing V2g-family policies over their stepping threshold.
  2. **6× underestimated ankle inertia in Isaac (`0.01` vs real `0.054–0.064 kg·m²`):** Makes simulated ankles 6× twitchier to high-frequency policy actions than the real pushrod linkage, amplifying stance oscillation.
  3. **What these bags CANNOT settle:** Item 10 (standing under arm motion with feet taped) did not run, and none of the 82 bags directly measure sole-floor contact friction, torsional patch friction, or MuJoCo `pyramidal/impratio=1` vs `elliptic/impratio=20` micro-slip. Isaac's wide lower friction DR tail (`U(0.1, 1.25)`) likely also teaches policies to step defensively against low-friction slip.

### Rank 2 — Arm Tracking Precision (~50 mm, 0.2 rad in sim)
- **Primary causes proved by these bags:**
  1. **MJCF `damping=10` + `gravcomp=1` vs real `b = 0.0–0.7` (elbows/wrists), `1.2–3.0` (shoulders) and real hand weight:** Directly proven by Item 8 engage replays, where fixing `damping` and `gravcomp` cut wrist tracking error by **2.8–3.8×** (`0.038 → 0.010 rad`) and proximal arm error by **1.8–1.9×**.
  2. **Missing shoulder/elbow Coulomb friction in Isaac (`0.0` vs real `0.81–1.47 N·m`):** Under `lmg_deploy`'s arm gains (`kp=80–160`), `1.2 N·m` of unmodeled stiction creates `~0.010–0.015 rad` steady-state joint deadband (`~15–20 mm` at the hand) that Isaac training never sees.
  3. **Invalid 12-15 wrist friction in Isaac (`2–4×` too high) + overestimated wrist pitch inertia (`20–40%` high in URDF/MJCF) + unmodeled 235 Hz / 8–10 ms arm bus latency:** Policies trained on heavy-brake wrists at 500 Hz behave differently on the real low-friction, 235 Hz wrists.

### Rank 3 — Engage Transition (`0216_paper15dof_engage{2,3}`)
- **Evidence:** All 4 MuJoCo plants stayed upright under taut hoist and tracked the engage transient to `1.5–2.3°` pitch RMSE (`0.064–0.083 rad` leg RMSE on `engage3`), confirming that the `0.57–0.75 rad` initial target jump is a **policy property**, not a deploy/plant sign error.
- **Residual plant gaps affecting engage stability:** (a) Hip-roll 12 Hz compliance / `-198°` phase lag at 20 Hz (plus `hip_pitch` compliance/bounce), (b) ankle `0.06 kg·m²` reflected inertia and `+0.027 rad` right-ankle pitch residual, and (c) `1.5–2.2 N·m` leg stiction.

### Rank 4 — Heading Drift While Walking (+0.021 rad/s left yaw drift on real robot)
- **Evidence from these bags:**
  1. **Uncompensated right-ankle zero residuals:** `+0.0272 rad` (`1.56°`) pitch residual AND **`+0.0163 rad` (`0.93°`) mirrored roll residual** (`0216_encoders_ankles`), plus `0.40–0.50°` L/R foot pitch disagreement under load (`0216_imucal_*`). An asymmetric ankle zero biases left vs right push-off and stance roll, generating systematic yaw torque every stride.
  2. **Left vs right leg friction/stiction asymmetry:** `left_hip_yaw` (`1.73` vs right `1.44 N·m`), `right_hip_roll` (`1.67` vs left `1.40 N·m`), `left_elbow` (`1.47` vs right `1.04 N·m`).
  3. **IMU gyro z-bias (`+0.0048 rad/s`) and roll offset (`+1.29°` vs `+1.0°` in `imu_calibration.yaml`):** Gyro z-bias is small (`23%` of `+0.021 rad/s`, and `lmg_deploy` policies don't integrate heading from gyro directly), while a `0.3°` roll residual biases lateral balance slightly.
  4. **What these bags cannot settle:** Item 8's walk did not run, so we cannot isolate what fraction of `+0.021 rad/s` comes from right-ankle offsets vs foot-sole wear/compliance vs policy asymmetry.

### Rank 5 — E-Stop Margins (`golem_safety`)
- **Evidence from these bags:**
  1. **Ankle PR linkage `tau_est` cross-coupling (§2.5):** A pure ankle pitch torque shows up at `45%` magnitude on `ls_tau[ankle_roll]` (which has a `40 N·m` e-stop limit vs `95 N·m` on pitch), while `ls_tau[ankle_pitch]` reads only `44–72%` of commanded PR pitch torque. `golem_safety` currently assumes `1:1` decoupled PR `tau_est`.
  2. **`ARM_TARGET_MIN_INSET` mismatch (`0.101` in LMG vs `0.035 rad` in GOLEM):** GOLEM's clip sits `0.066 rad` closer to the e-stop than LMG training expects, shrinking the overshoot buffer on fast wrist/arm moves.
  3. **Mode-1 stops confirmed:** All reached mode-1 stops match `CL_Assets/robots/h1_2/joint_limits.yaml` within `≤0.008 rad` (inside the `1° = 0.0175 rad` e-stop offset), so existing position e-stop margins remain valid.

---

## 5. Gaps Between Our Own Models (Independent of Real Hardware)

From the Phase A inventory (`2026-12-17_robot_model_inventory.md`), our own simulators and deployment configs disagree with each other on **10 major axes**:

1. **Armature (10× gap):** MJCF / RoboCasa / `robocasa` evals use `0.10 kg·m²` everywhere (hip rolls `0.01`); LMG Isaac training & `isaac` evals use `0.01`; `CL_isaaclab_sim` uses `0.0`.
2. **Passive damping (∞ gap):** MJCF / RoboCasa use `10.0 N·m·s/rad` on every joint (even wrists!); Isaac training & `isaac` evals use `0.0` (except invalid mode-0 wrist damping).
3. **Invalid 2026-12-15 mode-0 wrist friction:** Present ONLY in LMG Isaac training (`mdp/joint_friction.py`), absent in MuJoCo evals and RoboCasa.
4. **Explicit vs implicit `kd`:** GOLEM RoboCasa integrates `kd` implicitly in `dof_damping` (`unitree_interface.py`); LMG Isaac & MuJoCo evals use explicit 500 Hz PD; `CL_isaaclab_sim` uses 200 Hz PhysX implicit PD.
5. **Contact solver:** MuJoCo evals use `cone=pyramidal, impratio=1`; RoboCasa / `lmg_sim` use `cone=elliptic, impratio=20`; Isaac uses PhysX convex hull + `U(0.1, 1.25)` friction DR.
6. **Gripper mass, inertia & `gravcomp`:** RoboCasa / `robocasa` evals set `gravcomp="1"` (weightless 0.506 kg hands, +30% wrist pitch `I` vs URDF); Isaac training & `isaac` evals have `gravcomp=0` (`0.450 kg` URDF hands); `h1_2_magpie_homie.urdf` has `0.615 kg`.
7. **Hip-roll SEA link damping:** `h12_drive.py` & `robocasa` evals run `c=10` on top of MJCF `dof_damping=10`, whereas `isaac` evals run `c=16` and Isaac training runs `c~U(5,20)` on `dof_damping=0` (`Skills-v0` disables SEA completely).
8. **Delays & bus rates:** Isaac draws `0–20 ms` action / `0 ms` obs; MuJoCo evals use `4 ms` cmd / `0 ms` obs; RoboCasa uses `4 ms` cmd + ~4 ms ROS stack; `CL_isaaclab_sim` uses `0 ms` delay and a 50 Hz throttled SHM state writer.
9. **Submodule & USD skew:** `LMG/third_party/CL_Assets` (`ed592de`) lags `GOLEM/CL_Assets` (`ce819a7`: measured limits, upside-down MID-360, handless shoulder roll fix); `h1_2_magpie.usd` carries 4×1 kg phantom sensor links & old limits (unpatched in `CL_isaaclab_sim`).
10. **Arm target clip inset & IMU trim:** LMG training clips arms at `0.101 rad` vs GOLEM `0.035 rad` (`export.yaml` IK bounds still pre-12-15); `lmg_deploy` IMU trim (`+1.0°/-1.7°`) disagrees with `golem_lowerbody_rl` (`+0.5°/-2.5°`).

---

## 6. Concrete Recommendations & Next SysID Session Plan

### 6.1 Single Source of Truth in `CL_Assets` (Proposed — Not Applied)
1. **Adopt `CL_Assets/robots/h1_2/joint_dynamics.yaml`** (drafted in [`proposed_cl_assets_h1_2_dynamics.yaml`](proposed_cl_assets_h1_2_dynamics.yaml)) as the single source of truth for per-joint `armature`, `damping`, `frictionloss`, bus update rates, `ls_dq` Butterworth cutoff (`20 Hz`), and hip-roll drive parameters, applied via `apply_joint_dynamics.py` to MJCF/robosuite and read programmatically by LMG Isaac & MuJoCo evals (mirroring `joint_limits.yaml` + `test_limits_parity`).
2. **Bump `LMG/third_party/CL_Assets`** from `ed592de` to `ce819a7+` and regenerate `h1_2_magpie.usd` (fixing massless sensor links and measured joint limits for `CL_isaaclab_sim`).
3. **Fix Magpie gripper mass/inertia and remove `gravcomp="1"`** in `h1_2_magpie.xml` and `robosuite_assets/grippers/magpie_*_gripper.xml`: weigh one real Magpie gripper + measure its CoM/inertia (likely `~0.30–0.38 kg` hollow plastic, ~25–40% lower pitch inertia than current URDF/MJCF) and set `gravcomp="0"` everywhere.

### 6.2 Per-Consumer Parameter Updates (Proposed)
- **GOLEM RoboCasa (`CL_Assets` MJCF, `h12_drive.py`):**
  - Replace MJCF default class `damping=10, armature=0.1, frictionloss=0.2` with per-joint values from `proposed_cl_assets_h1_2_dynamics.yaml` (knees/hip yaw `arm~0.04, b~1.3, c~1.7–2.1`; ankles `arm~0.06, b~0.2, c~0.9`; elbows `arm~0.02, b~0.6, c~1.2`; wrists `arm~0.005, b~0.15, c~0.2`).
  - Set `gravcomp="0"` on Magpie grippers.
  - Keep `LAG_HZ = 20.0–21.0 Hz` 2nd-order Butterworth on `LAG_SLOTS` (confirmed to `1.3 Hz`!) and consider adding a 235 Hz sample-and-hold + `+4 ms` lag on arm slots `13–26`.
  - Hold off on changing `h12_drive.py`'s `k=2000` to `525` until the next session separates loaded static spring stiffness from dynamic servo bandwidth (§6.4); in the meantime, evaluate `delay_steps = 3–4` (`6–8 ms`) to better match real phase lag.
- **LMG Isaac Training (`assets/h1_2.py`, `locomanip_marl_env_cfg.py`, `mdp/joint_friction.py`):**
  - **Delete invalid 2026-12-15 mode-0 wrist friction** in `mdp/joint_friction.py`; replace with real mode-1 friction DR across **all 27 joints**: legs `c ~ U(0.8, 2.5) N·m, b ~ U(0.0, 2.5)`, ankles `c ~ U(0.4, 1.3), b ~ U(0.0, 0.6)`, shoulders/elbows `c ~ U(0.5, 1.8), b ~ U(0.3, 3.0)`, wrists `c ~ U(0.05, 0.35), b ~ U(0.0, 0.30)`.
  - Update per-joint **armature** in `assets/h1_2.py`: ankles `0.01 → 0.06`, knees/hips `0.01 → 0.04`, elbows `0.01 → 0.02`, wrists `0.01 → 0.006`.
  - Widen hip-roll SEA DR to randomize `J ~ U(0.07, 0.14)` (currently fixed `0.08`) and lower `k` tail (e.g., `U(600, 2200)` once loaded stiffness is verified), and consider adding compliance DR on `hip_pitch`.
  - Re-examine foot friction DR lower tail (`U(0.1, 1.25)` → `U(0.35, 1.25)` unless slippery floors are required) to curb V2g in-place stepping.
  - Align `ARM_TARGET_MIN_INSET` (`0.101` vs GOLEM `0.035 rad`) and update `export.yaml`'s `arm_ik.solve` bounds.
- **LMG MuJoCo Evals (`evals/mujoco/sim.py`):**
  - Align contact solver with `lmg_sim` (`elliptic`, `impratio=20`) or report both, enable `gravcomp=0`, adopt the shared `joint_dynamics.yaml`, and default `--obs_delay_ms` to match the real stack (`2–4 ms`).
- **GOLEM Deploy & Safety (`lmg_deploy`, `golem_lowerbody_rl`, `golem_safety`):**
  - Keep `lmg_deploy/config/imu_calibration.yaml` at `+1.0° / -1.7°` or update to `+1.29° / -1.53°` (0.29°/0.17° shift); **fix `golem_lowerbody_rl/config/h12/real.yaml`** (`+0.5° / -2.5°` is ~1° off in both axes).
  - Re-zero the right ankle in the Unitree app to remove the `+0.027 rad` pitch and `+0.016 rad` mirrored roll residuals, then re-verify stops.
  - Document (and account for in `golem_safety` torque limits) the PR ankle `tau_est` cross-coupling (`~45%` pitch torque appearing on the roll slot).

### 6.3 Ordered Next Real-Robot SysID Session Plan

1. **Item 10 — Standing still under arm motion with feet taped (highest priority):** Run `lmg_real` standing on the taped spot while commanding deterministic arm sweeps/steps; record `/lowstate`, `/lowcmd`, `/Odometry` + video/tape marks of sole creep. Directly settles standing-creep, contact friction, and V2g stepping hypotheses.
2. **Loaded hip-roll & hip-pitch static stiffness + 1–30 Hz chirp:** (a) With robot standing on feet (or pelvis mechanically braced against a rigid frame to eliminate gantry recoil!), apply slow ±20–60 N·m hip-roll and hip-pitch torque ramps while measuring link angle externally (inclinometer/camera) vs rotor `ls_q` to measure true static mechanical stiffness `k_static`; (b) run a **1–30 Hz chirp** on both `hip_roll` AND `hip_pitch` (braced pelvis) to separate mechanical spring resonance from motor torque-loop bandwidth.
3. **Pelvis-braced step tests on high-recoil joints (`knee`, `hip_yaw`, `torso`, `shoulder_pitch`, `shoulder_roll`):** Repeating 2-cycle steps with the pelvis clamped/braced eliminates the 30–56% gantry recoil bracket and pins exact rotor armatures to `±0.005 kg·m²`.
4. **Weigh & swing-test one Magpie gripper off-robot (or wrist-pitch step at `wrist_yaw = 0`):** Measure exact mass, CoM, and pitch/yaw inertia of the real Magpie gripper to fix URDF/MJCF/USD gripper inertia permanently.
5. **Re-zero right ankle + short straight walk test (`heading drift` check):** Trim Unitree app motor 10/11 offsets to zero out the `+0.027 rad` pitch and `+0.016 rad` mirrored roll residuals, then run two 10 m straight walks to test whether the `+0.021 rad/s` left yaw drift disappears.
6. **Ankle PR motor-to-PR torque calibration check:** Command simultaneous `(pitch, roll)` static holds against a handheld scale/block with BOTH ankle slots in `mode=1` to fit the exact 2×2 `ls_tau` Jacobian for `golem_safety`.

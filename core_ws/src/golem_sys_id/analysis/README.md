# golem_sys_id analysis

Offline analysis of this package's bags, behind
`../reports/2026-12-15_joint_limits_and_walking.md` and the H1-2 joint-limit table
`h1_2_joint_limits.yaml`. Plain scripts, not installed; run them from this directory.

## 1. Convert the bags (in the `ros` container)

`extract.py` reads each bag with rosbag2_py and writes one `.npz` per bag. The scripts below
read `core_ws/build/sysid_npz/` by default (`--npz-dir` for another directory):

```bash
docker/scripts/docker_run.sh ros bash -lc '
  source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash &&
  cd /home/code/core_ws/src/golem_sys_id/bags &&
  python3 ../analysis/extract.py /home/code/core_ws/build/sysid_npz "" \
    joint_limits_test joint_limits_test_2 ankle_limits_test &&
  python3 ../analysis/extract.py /home/code/core_ws/build/sysid_npz \
    "/Odometry,/cmd_vel,/cmd_vel_nav,/marl_deploy_node/state,/rosout,/goal_pose" \
    coop150k_walk_ankleoffsets_2026-11-24_1418 coop150k_walk_ankleoffsets_2026-11-24_1433 \
    lmg_legsenergy200k_s43_2026-11-20_1157 lmg_legsenergy200k_s43_2026-11-20_1449 \
    coop150k_standing_1 coop150k_standing_2'
```

`git lfs pull --include="core_ws/src/golem_sys_id/bags/**"` first: the `.db3` files are in Git LFS.

## 2. Analyse (anywhere with numpy and PyYAML)

| command | report section |
|---|---|
| `python3 limits.py` | 1: each joint's measured range against golem_safety's table and the URDF; the stop checks (largest sample-to-sample change, time held on each stop, reported motor mode) |
| `python3 make_limits_yaml.py <out.yaml>` | the joint-limit table: measured stop, uncertainty, source, e-stop (1 deg inside; ankles 1 deg + 0.02 rad), target clip (2 deg inside; ankles' recommended 2 deg + 0.02 rad) |
| `python3 walking.py overview` | 2: each walking bag's states, cmd_vel windows, odometry span, events |
| `python3 walking.py tracking` | 3.1-3.2: FAST-LIO body velocity (the upside-down MID-360 rotated back) against /cmd_vel |
| `python3 walking.py legs` | 3.3: left against right leg in stand and walk |
| `python3 walking.py gait` | 3.3: stance and swing time per leg, torso gyro yaw rate |
| `python3 walking.py drift --bag <npz> [--window START END]` | a standing bag's pelvis drift rate and heading change from FAST-LIO (the 12-16 plan's item 10) |
| `python3 wrists.py walk --limits <h1_2_joint_limits.yaml>` | 6.1: each wrist's tracking while walking, its distance to the measured stops, error against body angular speed |
| `python3 wrists.py split` | 6.1: the walks' wrist error as a steady offset and a swing |
| `python3 wrists.py coast` | 6.2: motors-off coast-downs: deceleration, Coulomb against viscous fits |
| `python3 wrists.py stiction` | 6.2: how much a motors-off wrist stays still while the arm swings |
| `python3 wrists.py ident` | 6.4: the wrists' powered fit of inertia, damping and friction (walking bags; inertia a lower bound) |
| `python3 wrists.py step --bag <npz> --joint <wrist joint>` | 6.5: fit a wrist step-test run (`launch/h12_wrist_step.launch.py`) |
| `python3 link_inertia.py <urdf> <out.json>` (ros container, pinocchio) | 6.4, 7: each joint's distal-link inertia about its axis |
| `python3 friction.py <link_inertia.json>` | 6.4, 7: every joint's coast-downs, deceleration = A + B × speed, and the damping bound |
| `python3 joint_dynamics.py <friction.py --out json> <out.yaml>` | the best-estimate armature, damping and frictionloss table (`h1_2_joint_dynamics.yaml`), with sources and confidences |
| `python3 excite.py step\|chirp --bag <npz> --joint <joint>`, `python3 excite.py sweep --joint <joint> <npz> ...` | fit a `joint_excite` run (`../reports/2026-12-16_sysid_plan.md`) |
| `python3 imu_static.py --bag <npz> [--window START END]` | the torso IMU's static roll/pitch (quaternion and accelerometer) and gyro bias |

`sysid_common.py` holds the paths, the joint table (golem_safety's `robots/h12.yaml`, with the
URDF's shoulder roll) and the odometry frame correction.

## 3. Full 2026-12-16 SysID pipeline (single entry point)

`analysis.sysid_0216` runs the complete, deterministic 2026-12-16 audit across all 82 `0216_*`
bags with a pure-Python sqlite3/CDR extractor (no ROS runtime required, verified bit-for-bit
against `extract.py`), pose-exact URDF CRBA inertia and forward kinematics, fixed `hold_arms`
modal-gain phase selection, explicit models (rigid step, gravity-canceling sweep, 2-DOF
hip-roll SEA, ankle linkage, `tau_est` ratio, static IMU, feet-based IMU calibration, mode-1
stops), 5-95% bootstrap intervals, pinned Git LFS SHA-256 hashes, and diagnostic PNG figures:

```bash
cd core_ws/src/golem_sys_id
nice -n 19 python3 -m analysis.sysid_0216 \
  --bags bags --out /tmp/sysid_0216_out --workers 4
```

Outputs in `--out`:
- `results_0216.yaml` and `results_0216.json`: deterministic machine-readable measurements;
- `figures/`: step fits, sweep fits, hip-roll SEA Bode + onset plots, ankle stop envelope, and
  the 27-joint summary bar chart.

### Validation

- Synthetic unit tests (CI-fast, inside `golem_ros` or host Python):
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:$PYTHONPATH python3 -m pytest test/test_sysid_0216.py`
- Blind MuJoCo dry-run validation (requires `mujoco`):
  `nice -n 19 python3 -m analysis.validate_sim_dry_run --bags bags --out /tmp/sysid_0216_dry_run.json`

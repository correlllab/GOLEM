# golem_sys_id analysis

For individual scripts, work from this directory inside a sourced ROS
environment. For the full dataset, use the pipeline in section 3.
See [interpretation and limits](../reports/2026-12-15_joint_limits_and_walking.md)
before using any estimates. **Mode-0 coast recordings include motor braking.**

## 1. Convert bags with the ROS wrapper

`extract.py` reads each bag with rosbag2_py and writes one `.npz` per bag. The scripts below
read `core_ws/build/sysid_npz/` by default. Use `--npz-dir` for another directory.
Run the following from the repository root with no other ROS container running.

```bash
git lfs pull --include="core_ws/src/golem_sys_id/bags/**"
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

## 2. Analyse (anywhere with numpy and PyYAML)

| command | output |
|---|---|
| `python3 limits.py` | each joint's measured range against golem_safety's table and the URDF; the stop checks (largest sample-to-sample change, time held on each stop, reported motor mode) |
| `python3 make_limits_yaml.py <out.yaml>` | a candidate joint-limit table with measured stop, uncertainty, source, e-stop (1 deg inside; ankles 1 deg + 0.02 rad), target clip (2 deg inside; ankles' recommended 2 deg + 0.02 rad) |
| `python3 walking.py overview` | each walking bag's states, cmd_vel windows, odometry span, events |
| `python3 walking.py tracking` | FAST-LIO body velocity (the upside-down MID-360 rotated back) against /cmd_vel |
| `python3 walking.py legs` | left against right leg in stand and walk |
| `python3 walking.py gait` | stance and swing time per leg, torso gyro yaw rate |
| `python3 walking.py drift --bag <npz> [--window START END]` | a standing bag's pelvis drift rate and heading change from FAST-LIO |
| `python3 wrists.py walk --limits <h1_2_joint_limits.yaml>` | each wrist's tracking while walking, its distance to the measured stops, error against body angular speed |
| `python3 wrists.py split` | the walks' wrist error as a steady offset and a swing |
| `python3 wrists.py coast` | motors-off coast-downs: deceleration, Coulomb against viscous fits |
| `python3 wrists.py stiction` | how much a motors-off wrist stays still while the arm swings |
| `python3 wrists.py ident` | the wrists' powered fit of inertia, damping and friction (walking bags; inertia a lower bound) |
| `python3 wrists.py step --bag <npz> --joint <wrist joint>` | fit a wrist step-test run (historical `0216_wrist_step_*` bags or `h12_joint_excite.launch.py mode:=step`) |
| `python3 link_inertia.py <urdf> <out.json>` (ros container, pinocchio) | each joint's distal-link inertia about its axis |
| `python3 friction.py <link_inertia.json>` | every joint's coast-downs, deceleration = A + B × speed, and the damping bound |
| `python3 joint_dynamics.py <friction.py --out json> <out.yaml>` | the historical mode-0 brake fit (`h1_2_joint_dynamics.yaml`), with sources and confidences |
| `python3 excite.py step\|chirp --bag <npz> --joint <joint>`, `python3 excite.py sweep --joint <joint> <npz> ...` | fit a recorded `joint_excite` run |
| `python3 imu_static.py --bag <npz> [--window START END]` | the torso IMU's static roll/pitch (quaternion and accelerometer) and gyro bias |

`sysid_common.py` holds the paths, the joint table (golem_safety's `robots/h12.yaml`, with the
URDF's shoulder roll) and the odometry frame correction.

## 3. Full 2026-12-16 SysID pipeline (single entry point)

From the repository root, fetch the LFS recordings as in section 1.
Run the following offline to check input hashes and fit the 82 `0216_*`
recordings. The extractor reads SQLite/CDR directly without ROS.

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

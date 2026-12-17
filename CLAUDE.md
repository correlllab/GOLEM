# CLAUDE.md / AGENTS.md — GOLEM developer guide for coding agents

The packages both robots run (`golem_safety`, `golem_upper_ik`, `golem_slam`,
`golem_lowerbody_rl`: their per-robot configs and launch files, and the
bringups that include them), the H1-2's raw-frame lidar, the RoboCasa sims'
Unitree DDS interfaces, the leg node's start-up on both robots, the `ros`
container's mounts and checks, the HOMIE licence rule, the package tables,
the G1's packages and the closed-loop tests were checked against the code on
2026-11-05; the RoboCasa sim's single entry point and loop (§2, §3, §8), the
Isaac sim's elastic band and topic list (§8), the Livox pins (§8), the safety
config counts (§8) and the development and pull-request rules (§5) on
2026-11-19; the RoboCasa sims' elastic band (§8) on 2026-11-22; the single
platform (§2, §3, §9) and the RoboCasa sims' GPU requirement (§8) on 2026-11-09; the models
(`golem_ros2_models`, `CL_Assets/g1`), the robot selection, the rest of the G1
text (its sim and invariants), the `mode_machine` identity check and the
stale-install pitfall on 2026-10-28; the DDS-domain rules and the H1-2 claims
beside them on 2026-10-26; the rest was verified on 2026-07-12. Where older
docs or script comments disagree with the code, the code wins (known stale
spots are flagged inline).

## 1. Project overview

GOLEM (Generalized Open Layered Embodied Modules) is the software stack for two
Unitree humanoids, the H1-2 and the G1 (29 DoF, two Dex3-1 hands). The H1-2 has
MuJoCo/RoboCasa and Isaac Lab simulators and a ROS 2 Humble workspace
(drivers, upper-body IK control, lower-body RL locomotion, safety layer,
perception model servers, and an LLM-callable skills layer), all running in
separate Docker containers that share one DDS domain. The G1 has its own
package in the same workspace (`dex_3`, the Dex3-1 hands) and a RoboCasa sim
(no Isaac). Both robots' models are in `CL_Assets`, installed for ROS by one
package, `golem_ros2_models`. Both robots run one safety layer,
`golem_safety`, one arm IK controller, `golem_upper_ik`, and one leg
controller, `golem_lowerbody_rl` (HOMIE's walking policy on the G1), each
configured per robot, and start from one bringup package, `golem_bringup`. Each robot speaks its own Unitree DDS interface
(`rt/lowcmd` / `rt/lowstate`, and on the G1 also `rt/dex3/*`) identically
against its sim and the real robot, so code moves between them unchanged. The
G1 runs in Unitree's debug mode: Unitree's own controller is released, and the
stack drives every motor on `rt/lowcmd`, as on the H1-2. The stack runs on one
platform, x86 Linux with an NVIDIA GPU. An Apple Silicon Mac runs a reduced
RoboCasa sim of either robot at real time (no model servers or Isaac; the lidar
cast on the CPU, with fewer points): `docs/MAC.md`.

The H1-2 is the default everywhere. `GOLEM_ROBOT=g1` or `--g1` on a simulator or
stack wrapper selects the G1 where the attached robot matters: the sim and
`docker_stack.sh`'s bringup (§3). Every `ros` container builds and runs both
robots' packages (`docker_run.sh ros` takes no `--g1` or `--h12` flag). The G1
pages are in `docs/g1/` (start at `docs/g1/index.md`).

## 2. Repo layout

| Path | What it is |
|---|---|
| `docker/` | the images and containers (Dockerfiles, `docker-compose.yml`, the G1 overlay `docker-compose.g1.yml`, `scripts/`; the Mac's arm64 images in `docker/mac/` with the overlay `docker-compose.mac.yml`, `docs/MAC.md`) |
| `core_ws/` | the ROS 2 workspace — where the bulk of development happens (see §4); the G1's own package is `core_ws/src/dex_3/`, the safety layer, arm controller, arm planner, leg controller, SLAM/navigation and skills both robots run in `core_ws/src/golem_safety/`, `core_ws/src/golem_upper_ik/`, `core_ws/src/golem_ompl/`, `core_ws/src/golem_lowerbody_rl/`, `core_ws/src/golem_slam/` and `core_ws/src/golem_skills/` |
| `golem_robocasa/` | RoboCasa/MuJoCo simulator for both robots: one entry point and loop (`golem_sim.py`), a robot object each (`h12_robot.py`, `g1/g1_robot.py`) and the ROS/DDS bridges |
| `CL_isaaclab_sim/` | Isaac Lab simulator, H1-2 only (`sim_main.py`, DDS bridges, tasks) |
| `CL_Assets/` | both robots' URDFs, MJCFs, meshes and self-collision models (the G1's in `CL_Assets/g1/`), Isaac USD (Git-LFS submodule); `golem_ros2_models` installs the models for ROS, and the sims read them directly |
| `unitree_sdk2_python/` | vendored Unitree DDS SDK (Python) |
| `tests/` | simulator regression and acceptance tests (`tests/README.md`); the G1 acceptance tests are in `tests/g1/`, the closed-loop test of both robots in `tests/sim/`, the Isaac sim's in `tests/isaaclab/`, and the wrappers' and pins' in `tests/docker/` |
| `tools/` | standalone debug tools (`read_lowstate.py`, which prints the real G1's `rt/lowstate`) |
| `docs/` | user-facing docs: `SETUP.md`, `RUNNING.md`, `DDS_TUNING.md`, `DOCKER_TESTING.md`, `NAVIGATION_DEMO.md`, and the G1's in `docs/g1/` |
| `docker/BUILD.md` | deep dive on the image/build system — read it before touching any Dockerfile |

Most of the tree is **git submodules** (`git submodule update --init --recursive`
is mandatory) and large assets are **Git-LFS** (`git lfs install`).

## 3. Containers: always use the provided scripts

Never `docker run` the images by hand — the scripts wire up `docker/.env`, DDS
domain safety checks, bind-mount pre-creation, robot selection and stable
container names. They can be invoked from any directory.

### Scripts

| Script | Verified arguments | Notes |
|---|---|---|
| `docker/scripts/docker_build.sh [profile ...]` | `isaac`, `robocasa`, `ros` (no args = all three) | `golem_base` is built first automatically for `robocasa`/`ros`; `isaac` is self-contained. The images serve both robots. |
| `docker/scripts/docker_run.sh <profile> [--restart] [cmd...]` | `isaac`, `robocasa`, `ros`; `--restart` right after the profile replaces an existing container; then optionally `bash` (shell instead of default launcher) or any command; a leading `-flag` (e.g. `--headless`) is forwarded to the default launcher; on simulator profiles (`robocasa`, `isaac`), `--g1` / `--h12` anywhere in the arguments select the robot (`ros` takes no robot flag) | Container names: `golem_ros`, `golem_sim_robocasa`, `golem_sim_isaac`, for either robot. Simulator profiles print `robot: h12` or `robot: g1` before the domain check. `robocasa` and `ros` are pinned (CPU pinning, below); `isaac` never is. |

Paired startup: `docker/scripts/docker_stack.sh up robocasa|isaac [--headless|--gui] [--g1|--h12]`.
Use `restart`, `stop`, or `logs` with the same simulator name. It prepares the
workspaces before physics and gates bringup on a fresh DDS state sample from a
simulator of the selected robot (`wait_for_sim.py`). The bringup it starts is
`golem_bringup h12_sim.launch.py`, or `golem_bringup
g1_sim.launch.py` for the G1 (with only `use_rviz` set).
`GOLEM_ASSETS_DIR` and `GOLEM_CACHE_DIR` relocate host mounts. Shell exports
win over `docker/.env`. Existing single-service containers require explicit
`--restart`. See `docs/DOCKER_TESTING.md` for the smoke test.

Default launchers (compose `command`): `docker/scripts/launch_isaac.sh`,
`launch_robocasa.sh`, `launch_ros.sh`. The `ros` launcher colcon-builds
`core_ws` (incrementally, on every start) and **drops to a shell — it does not
launch bringup**.

### Robot selection

`docker/scripts/docker_common.sh` owns this, and the platform too: on Darwin
arm64 (or `GOLEM_PLATFORM=mac`) every wrapper adds `docker-compose.mac.yml`
(the arm64 images of `docker/mac/`, no NVIDIA runtime, `GOLEM_RENDER=cpu`,
`GOLEM_LIDAR_POINTS` 6000 for the H1-2 and 10000 for the G1 unless set; RViz on a virtual display, at `http://localhost:6080/vnc.html`; the colcon build trees in Docker volumes, not the checkout), refuses Isaac, and `docker_stack.sh` starts `h12_mac_sim` or
`g1_mac_sim`; on Linux nothing changes (`docs/MAC.md`). On simulator and stack wrappers,
the robot is `--g1`/`--h12` on the wrapper, else `GOLEM_ROBOT` from the shell,
else from `docker/.env`, else `h12`. The selection means "which robot is
attached" and matters only where that is inherent: which robot the RoboCasa sim
runs, and which bringup `docker_stack.sh` starts and which sim
`wait_for_sim.py` expects. Every `ros` container serves both robots (`docker_run.sh ros`
takes no `--g1`/`--h12` flag and uses `core_ws/cyclonedds.xml` directly): the
base compose file bind-mounts `tools/` (at `/home/code/tools`, for
`read_lowstate.py`) read-only into the `ros` service, and `CL_Assets/g1` into
both services. No container mounts the leg policies: `golem_lowerbody_rl`
installs their weights, HOMIE's included, and the sims read none of them. For
`g1` the simulator and stack wrappers:

- add `docker/docker-compose.g1.yml` to the `robocasa` service: it sets
  `GOLEM_ROBOT=g1` and passes the G1 sim knobs (§8);
- check in `prepare_mounts` that the G1 sim's `CL_Assets/g1` files (its MJCF,
  URDF and meshes) exist and are not LFS pointers, before any container starts
  (every `ros` container, either robot, gets the same check of the
  `CL_Assets/g1` files `golem_ros2_models` installs);
- refuse the Isaac simulator.

`launch_ros.sh` builds every package in `core_ws`, the G1's included,
whatever `GOLEM_ROBOT` says, so one `ros` container runs either robot's
bringup. `golem_ros2_models` installs both robots' models from `CL_Assets`, and
`golem_upper_ik` loads the G1's only when a node runs with `robot:=g1`. Both
robots use the same images and container names, so the wrappers run one robot
at a time on a host.

### CPU pinning

On a hybrid CPU (an Intel P-core/E-core part such as the i7-14700F: P-cores 0-15,
E-cores 16-27) the sim's physics thread otherwise lands on an E-core about half
the time, so `docker/scripts/docker_common.sh`'s `configure_cpus` pins the
`robocasa` container to the P-cores (`cpu_core` in sysfs) and the `ros` container
to the E-cores (`cpu_atom`); the measured real-time factors are in
`docs/superpowers/specs/2026-11-05-sim-speed-results.md`. `docker_run.sh` (`robocasa`, `ros`),
`docker_stack.sh up|restart robocasa`, the closed-loop tests (`tests/sim`,
`tests/g1`, `tests/stack` on RoboCasa) and the `tests/robocasa` unit-test runners
apply it, and print `cpus: sim <list>, ros
<list>` (or `cpus: not pinned`) beside the `robot:` line; the Isaac simulator is
never pinned. A pinned service gets `cpuset:` from
`docker/docker-compose.cpus-sim.yml` or `docker-compose.cpus-ros.yml`, added
only when pinned, so an unpinned run has no `cpuset` key.

- `GOLEM_CPU_PINNING=0` pins nothing (the explicit lists below included).
- `GOLEM_SIM_CPUSET` / `GOLEM_ROS_CPUSET` (docker's `--cpuset-cpus` lists, e.g.
  `0-15`) win over the detection and pin without a hybrid CPU. A list naming a
  CPU that is not in `/sys/devices/system/cpu/online` fails before any container
  starts, naming the knob. All three knobs are in `docker/.env.example`.
- On `ROS_DOMAIN_ID=0`, the real robots' bus (the real G1's laptop `golem_ros`),
  nothing is pinned and the `ros` container keeps every core; an explicit
  `GOLEM_ROS_CPUSET` there is refused with a message.

### Simulator knobs

The compose files pass the RoboCasa sims' knobs from the shell or `docker/.env`:
`GOLEM_DISPLAY=auto|gui|headless` (the wrappers' display mode), `GOLEM_CAMERAS=0`,
`GOLEM_SPAWN_BACKOFF=<m>`, `GOLEM_CMD_TIMEOUT=<sim-s>`.
The H1-2 sim's motors have the real robot's drive behaviour by default
(`golem_robocasa/h12_drive.py`): the hip rolls are series-elastic (the robot's 20 Hz
hip-roll resonance; rt/lowstate reports the rotor), rt/lowcmd reaches the motors a few
ms late, and the hip, knee and torso velocities are low-passed at 21 Hz as the motor
drivers report them, so a policy that rings at 20 Hz on the robot rings in the sim too.
`GOLEM_H12_DRIVE_MODEL=0` gives the ideal motors of before (rigid joints, PD on the true
state).
Each driven H1-2 motor's kd is MuJoCo's joint damping for the step, integrated implicitly
(`golem_robocasa/unitree_interface.py`), as a motor servo much faster than the 2 ms step would
be: an explicit kd is stable only while kd·dt/I < 2, which the wrists under `golem_upper_ik`'s
kd 12 break at their measured armature. A motor at its torque limit keeps the explicit, clamped
PD for that step, the hip rolls' rotor PD stays explicit (`h12_drive.py`), and `tau_est` reports
the PD's whole torque. `GOLEM_H12_IMPLICIT_KD=0` keeps every kd explicit. The G1's motors are
unchanged.
`GOLEM_SPAWN_MARGIN=<m>` sets the minimum spawn clearance from non-floor geoms
(the H1-2's default 0.20, which a task env can set via `spawn_margin`, as
`battery_env.py` does; the G1's 0.05). Both robots' spawn searches
(`robosuite_common.place_robot_collision_free`) back the robot off, and shift it
sideways where that is not enough, until the clearance holds; it must
also hold in each robot's limp sag poses and along `golem_upper_ik`'s start-up arm moves
(`STARTUP_ARM_STAGES` in `h12_robot.py` and `g1/g1_robot.py`, kept equal to each `robot.yaml` by
`tests/docker/test_sim_startup_poses.py`), which run while the band still holds it. `GOLEM_CAMERA_SCALE=<f>`
(H1-2 default 0.5 of the real 1280x720), `GOLEM_CAMERA_DEPTH=0` and
`GOLEM_CAMERA_POINTCLOUD=0` tune the H1-2's RoboCasa cameras.
`GOLEM_SIM_RATE=<factor>|max` sets the sims' target real-time factor (default
1, real time; §8). The G1's own knobs are in §8.

### DDS domain safety

`ROS_DOMAIN_ID=0` is the **real robots' command bus**. The run scripts refuse to
start a sim on it (the `ros` profile asks for interactive confirmation). Unset/empty defaults to `1` (the sim domain). Set it in
`docker/.env` (copy from `docker/.env.example`; also holds `GEMINI_API_KEY`,
which the `ros` container needs for the vision servers and `golem_skills`, and
`GOLEM_ROBOT`).

The real G1 is commanded from the laptop wired to it, through
`docker/scripts/docker_run.sh ros` on domain 0 (the H1-2 runs natively on
its onboard PC). Both robots use the default CycloneDDS configuration
(`core_ws/cyclonedds.xml`) as is.

**One robot stack per DDS domain.** The two stacks share node, action and DDS
topic names, with identical `unitree_hg` types. Each robot's sims report its
real robot's `rt/lowstate` `mode_machine`: 6 for the H1-2, 5 for the G1.
`wait_for_sim.py` refuses a simulator of the other robot by that value, but it
runs only in `docker_stack.sh` (`GOLEM_WAIT_FOR_SIM=1`) and in
`tests/stack`. `docker_run.sh ros` followed by a manual `ros2 launch` is not
guarded by the wrappers. `golem_safety` checks `rt/lowstate`'s value too (§8),
but that does not replace one stack per domain: the stacks share the
`rt/safety/*` input topics and the node and action names, `golem_safety` does
not check which robot an input command was written for, and `golem_upper_ik`
does not check `rt/lowstate`'s `mode_machine`.

## 4. `core_ws/src` packages

24 ROS packages in 21 top-level directories: 23 (the H1-2's, the shared ones
and the nine shared `golem_*` packages) and the G1's own package, `dex_3`
(below). Note two name mismatches: dir
`FAST_LIO` → package `fast_lio`; dir `unitree_ros2` is not itself a package (it
nests `unitree_api`, `unitree_go`, `unitree_hg`, `unitree_ros2_example`).

| Directory | Role | What it does | Key entry points |
|---|---|---|---|
| `golem_safety` | **safety (both robots)** | C++. The only writer of `/lowcmd` (§8): streams zero gains from the robot's first `/lowstate` (under `use_sim_time`, from the first `/clock` too) with that `/lowstate`'s `mode_machine`, engages each `/safety/*` input on its own first valid command and relays it, clips it, bounds each motor's total torque (`limits.clip.total_torque_ratio`, §8), checks every `/lowstate` (robot identity, estop limits) and latches an estop until restart. A robot profile (`robots/<robot>.yaml`, the joint table `golem_upper_ik` and `golem_lowerbody_rl` read) and configs per robot (`config/h12/`, `config/g1/`) | `safety_node` (`robot`, `config`, `sim`, `use_estop` parameters; `use_sim_time` needs `sim`); `launch/safety.launch.py` (`safety_node` after `start_delay`), which both robots' bringups include |
| `golem_upper_ik` | **controller (upper body, both robots)** | Pink IK on the 14 arm joints with the torso (H1-2) or waist (G1) held; a self-collision barrier from each robot's sphere model and SRDF, and `plan: true` goals planned by `golem_ompl`'s `arm_planner_server` (`/plan_arm_trajectory`) (the G1's spheres were packed on the rubber-hand G1: none on the Dex3-1 fingers; its torso spheres stand inside the torso's flanks, so `home` keeps the H1-2's 20 mm `d_min`; its `arms_down`, where the real hands rest on the hips, is in self-collision); the follow gate; the safety/controller config pairing (each robot's `config/<robot>/pairing.yaml`, applied by `golem_upper_ik.pairing`) that `upper_ik.launch.py` checks; each robot's data (IK and held joints, frames, each arm's grasp frame, named postures) is `config/<robot>/robot.yaml` | `frame_task_server` (`/grasp_frame_target`; `/{left,right}_grasp_frame_pose`), `joint_state_publisher`; `launch/upper_ik.launch.py` (the pairing check, then `frame_task_server` after `start_delay`) and `launch/robot_state.launch.py` (`robot_state_publisher` on the robot's URDF + `joint_state_publisher`), which both robots' bringups include |
| `golem_ompl` | **planner (both robots)** | Collision-free arm paths for any arm controller: `arm_planner_server` serves `/plan_arm_trajectory` (`custom_ros_messages/PlanArmTrajectory`), a pose goal per arm (its IK from `golem_upper_ik`'s seeds, taking the first converged solution the planner reaches) or a joint goal, from the caller's last command, in the caller's clip range, timed at its waypoint period, frame speed and acceleration bound. Its OMPL planner, `ReducedJointPlanner`, plans in the 14 arm joints, against the robot's self-collision model, the planner frames' workspace bounds of the `golem_upper_ik` controller config it runs (the H1-2's set none; an unset key keeps `PlannerConfig`'s default, so the G1's keep x and z at most 0.50 m) and the observed obstacles (`obstacle_topics`): each plan voxelises the latest cloud of each topic, less the robot and the grasp frames' start and goal, and a topic without a fresh cloud refuses it (`golem_ompl/README.md`). By default the SLAM OctoMap and the head camera's points (the H1-2's bringups); the Mac's bringups pass the OctoMap alone, the G1's the OctoMap with `use_nav` (no head-camera cloud) and none without it; it imports `golem_upper_ik`'s robot model, profile, IK solver and configs | `arm_planner_server` (`robot`, `config`); `launch/planner.launch.py`, which both robots' bringups include beside `frame_task_server`, on its controller config |
| `golem_bringup` | **bringup (both robots)** | Launch package that starts the whole H1-2 (`launch/h12/`) or G1 (`launch/g1/`), sim or real (§6), plus one operator tool: `grasp_frame_target_gui`, sliders and number fields per arm that send `/grasp_frame_target` goals (planned by default) | top-level + building-block launch files, RViz configs; `grasp_frame_target_gui` (`robot`, default `h12`) |
| `golem_ros2_models` | **description (both robots)** | Installs both robots' models from `CL_Assets`: the H1-2 with its Magpie grippers and the G1 with its Dex3-1 hands, each a Pinocchio URDF, a ROS copy with `package://golem_ros2_models/...` URIs, the meshes, and a sphere-packed self-collision model with its SRDF. No nodes and no joint table (that is `golem_safety`'s robot profile) | `golem_ros2_models.paths`; `launch/display.launch.py` (`robot:=h12|g1`) |
| `golem_lowerbody_rl` | **controller (lower body, both robots)** | One leg node for both robots, run from config, with no robot or policy name in its code: a robot's `config/<robot>/` (`robot.yaml`: leg joints and the policies it may run; `sim.yaml` and `real.yaml`: start-up, band, command and fault limits of the run) and each policy's spec in `config/<robot>/policies/<name>.yaml` (runtime, TorchScript or ONNX; observation terms; command processing; action mapping); joint slots and `mode_machine` come from `golem_safety`'s robot profile. The H1-2 runs the TorchScript walking, FAME RMA stand/squat and ALMI stand/walk policies, one per run (`policy:=`, `almi` by default in every bringup); the G1 runs HOMIE's ONNX walking policy (its weights under their own licence in `policies/homie/`, §8). ROS only (no Unitree SDK): consumes `/lowstate`, `/cmd_vel` and `/lowerbody/height`, publishes the 12 leg joints' PD setpoints on `golem_safety`'s `/safety/lowcmd_lower_in` | `lowerbody_controller_node` (`/lowerbody/confirm_engage`, `/lowerbody/active_policy`); `launch/lowerbody.launch.py` (`robot`, `config`, `policy`, `sim`; refuses a run config for the other platform, a real-robot run config without the operator's confirm, or an unlisted policy before any node starts: `lowerbody: not starting: ...`), which `h12_lowerbody.launch.py` and `g1_core.launch.py` include; the H1-2's top-level files, which include the leg block last, run the same check first (`golem_bringup.h12_legs.leg_check`) |
| `lmg_deploy` | controller (whole body, MARL) | The loco-manipulation game's two-agent (legs + IK arms) MARL policy, run by the `lmg_*` bringups. It reads the torso IMU as `/lowstate` reports it, with the robot's calibration removed (`config/imu_calibration.yaml`). It serves `/grasp_frame_target` and publishes `/{left,right}_grasp_frame_pose`, the arm interface `golem_upper_ik` serves too (never both at once), and broadcasts its stance frame on TF (`pelvis` → `stance`: the pelvis at its standing height over the ground, upright, where it keeps arm goals; a target given in `stance` does not sink with a lowered pelvis). It walks on `/cmd_vel` as a stream: a command older than `cmd_vel_timeout` (0.5 s) or under `cmd_vel_deadband` (0.05, norm of m/s, m/s, rad/s) is zero velocity, on which alone the legs stand at their full height. Under the `lmg_*` bringups Nav2's velocity smoother publishes on `/nav_cmd_vel` instead (`nav_cmd_vel_topic`), a second stream it walks on only while no operator `/cmd_vel` is live. Policies live one per robot, `policies/h12/` and `policies/g1/` (empty), **one iteration at a time: a new export replaces the folder and old ones are deleted** (`policies/README.md`) | `marl_deploy_node` |
| `golem_slam` | SLAM + navigation (both robots) | One navigation graph for both robots (FAST-LIO deskewed cloud → self filter → floor alignment (`level_odom`)/OctoMap and `level_cloud` → scan → slam_toolbox → Nav2 MPPI, every Nav2 command through the velocity smoother; the local costmap's footprint widened by the arms, `dynamic_footprint`, the body alone during an arm goal), with the dynamic `body → pelvis` transform (`body_to_pelvis`, following the torso or waist joints) and a static `<lidar link> → livox_frame`. `navigation.launch.py robot:=h12\|g1` picks the robot's config directory, `config/<robot>/`: FAST-LIO (`fastlio.yaml`, the G1 sim's `fastlio_sim.yaml`), the MID360 driver config (`MID360_config.json`, real robot, read by the real-driver launches), Nav2 (`nav2.yaml`), OctoMap (`octomap.yaml`) and the pipeline profile (`pipeline.yaml`: lidar link, scan band, `level_odom` values, the arm links of `dynamic_footprint`); slam_toolbox's `config/slam_toolbox.yaml` is shared; `config/example.<kind>.yaml` annotate every key and are not installed | `launch/navigation.launch.py`, `body_to_pelvis`, `config/` |
| `golem_skills` | **skills (both robots)** | Action servers for the 15 `/skill/*` atomic skills an LLM can call (frontier exploration lives here); the `robot` parameter picks the H1-2's or the G1's profile (`robots.py`). See §7. | `skills` (SkillsNode) |
| `golem_sys_id` | system identification (H1-2) | Zero-torque runs for comparing the robot with its model: `set_zero_torque` publishes mode 1 (the launch default; always use it: in mode 0 the drivers brake the motors and the joints resist being moved by hand) and zero q, dq, tau, kp and kd on every body slot of `/safety/lowcmd_in`, through `golem_safety` on its own config (`config/h12/zero_torque_full.yaml`: gains and torque clipped to 0, the estop position range widened by 0.5 rad), while the operator moves each joint by hand to its stops and, with `record_bag:=true`, a bag records `/lowstate` (robot on its gantry: every motor at zero torque) | `set_zero_torque`; `launch/h12_zero_motors.launch.py` (real robot: [bag], `estop_node`, `safety_node`, `set_zero_torque`) and `launch/h12_zero_motors_sim.launch.py` (the same in the H1-2 sim) |
| `golem_object_memory` | memory (robot-agnostic) | The spatial-memory branch's visual memory, its store, FAISS index and retrieval ported from EmbodiedAgent: timestamped head-camera frames with the pose each was taken from, indexed with SigLIP embeddings from `model_server`'s `/embed`, recalled by text; a hit is the observation pose, not the object's position. Its node captures a frame every 2 s with `map -> pelvis` and serves `/skill/retrieve_memory`; no bringup starts it yet, and the Gemini rerank is not ported | `object_memory` (`/skill/retrieve_memory`); `launch/object_memory.launch.py` |
| `model_server` | model server | ROS service servers wrapping ML models: Gemini VLM, SAM3 segmentation, GraspGenX grasp generation, YOLO detection, SigLIP image and text embeddings (`/embed`) | `gemini_server`, `sam_server`, `graspgen_server`, `yolo_server`, `embedding_server` |
| `custom_ros_messages` | interfaces (both robots) | 23 actions (16 `Skill*`, `FrameTask`, `NamedConfig`, `GraspFrameTarget`, `DualArm`, …), msgs, srvs (`GeminiQuery`, `SamSegment`, `GraspGen`, `SetHandPose`, …) | rosidl only |
| `magpie_control` | driver (gripper/sensors) | Dynamixel gripper node (`/left|right/gripper/*` services, DeliGrasp action), F/T + tactile sensor nodes | `gripper_node`, `ft_sensor_node` |
| `magpie_msgs` | interfaces | Gripper/manipulation interfaces (`GripperState`, `SetGripperPosition/Force`, `DeliGrasp`, …) | rosidl only |
| `estop` | safety (hardware) | Serial e-stop bridge → ROS Bool (real robot only; launched by real bringup, not sim) | `estop_node` |
| `cl_realsense` | perception util | Point-cloud accumulator (tf2 + Open3D) for the RealSense cams; ships the real cameras' launch files | `pc_acc`; `launch/h12_headcamera.launch.py` (`h12_real_drivers`), `launch/h12_hand_cameras.launch.py` (`h12_real_desktop`) |
| `FAST_LIO` (`fast_lio`) | SLAM (vendored) | LiDAR-inertial odometry/mapping from the Livox cloud (used by `golem_slam`) | `fastlio_mapping` |
| `livox_ros_driver2` | driver (vendored) | Livox MID360 lidar driver (builds via its own `build.sh humble`) | `livox_ros_driver2_node` |
| `unitree_ros2/*` | interfaces (vendored) | Unitree IDL packages — `unitree_hg` `LowCmd_`/`LowState_` are the stack's spine | rosidl only |

### The G1 package

Built in every `ros` container, for either robot (§3). Its interfaces are in
`custom_ros_messages`; its README has the details, and `docs/g1/packages.md`
indexes the packages the G1 runs.

| Directory | Role | What it does | Key entry points |
|---|---|---|---|
| `dex_3` | driver (hands) | Dex3-1 hands on `rt/dex3/<side>/*`: `/<side>/hand/{set_pose,open,close,release}`; bypasses the safety layer | `dex3_hands`; `launch/hands.launch.py` |

Third-party/vendored (do not refactor): `FAST_LIO`, `livox_ros_driver2`,
`unitree_ros2`, plus the top-level `unitree_sdk2_python`,
Unitree's G1 models in `CL_Assets/g1` (kept byte-for-byte upstream; its
`README.md`), MuJoCo-LiDAR's MID-360 scan pattern in
`golem_robocasa/third_party/mujoco_lidar/` (MIT; its `README.md`), and HOMIE's policy in
`core_ws/src/golem_lowerbody_rl/policies/homie/` (non-commercial licence, §8).

## 5. Ownership & scoping convention

Development is **scoped to a single package**. Each package (the ROS 2
controller, the lower-body RL package, the skills
package, the model servers, the simulators, the G1 packages, …) has its own
owner; several are separate git submodules with their own history. Rules of
thumb:

- Confine a change to the package it belongs to. If a task seems to require
  edits across packages, stop and coordinate first.
- Shared infra — `golem_bringup`, `custom_ros_messages`/`magpie_msgs`
  (both robots use `custom_ros_messages`), `docker/`, `golem_safety`,
  `golem_upper_ik`, `golem_ompl`, `golem_lowerbody_rl` and `golem_slam` (both robots run them), the simulators — affects everyone.
  Treat changes there as interface changes: minimal, deliberate, announced.
- Submodule packages must be committed and pushed in the submodule repo, then
  the pin bumped here. Never leave a submodule pointing at an unpushed commit.

### Development practice

- **Start from the request, and stay inside it.** Do what was asked, in the
  package it belongs to. When the work turns up something else (a bug next
  door, a refactor that would help, a flaky test), write it down and report it;
  do not fix it in the same change. If the task cannot be done without growing,
  stop and say what it now needs before going on.
- **Read before writing.** Read the package's README, its tests and the code
  you will change. Find out how the thing is tested and run that test before
  the first edit, so you know what passed beforehand.
- **Branch first.** Never commit to `main`. One branch per change, named for it
  (`golem_slam/inflation_radius`, `tests/estop-server`). Commit or push only
  when asked.
- **Keep refactors and behaviour changes apart.** A commit either moves code
  without changing what it does, or changes what it does; a reviewer must be
  able to tell which from the message. A rename, a deletion and a new feature
  are three commits, and usually three pull requests.
- **Prove it by running it.** A change is not done until the test that covers
  it has run and passed on the final code. Which tests gate which area:

  | You changed | Run at least |
  |---|---|
  | a `core_ws/src` package | that package's tests (its README's Tests section) |
  | `golem_robocasa/` | `tests/robocasa/run_in_container.sh`, `tests/robocasa/g1/run_in_container.sh`, both `tests/robocasa/surface/run.sh`, `tests/sim/test_sim_stack.sh --h12` and `--g1` |
  | `CL_isaaclab_sim/` | `tests/isaaclab/run_in_container.sh`, `run_smoke.sh`, and the GPU check of what you touched |
  | `docker/` or a launcher | `python -m unittest discover -s tests/docker` |
  | a bringup or anything both robots run | the closed-loop test of **both** robots |

  A test you could not run (no GPU, no Mac, no robot) is named as not run, never
  left out.
- **Measure before claiming.** A performance claim needs a before and an after
  taken on the same machine in the same session, repeated, with the numbers in
  the report. "Should be faster" is not a result.
- **Report failures as they are.** Say which tests failed, with the line that
  failed. A failure that was already there is reported as already there, with
  how you know (the same test run on `main`); it is not grounds to skip the
  test or to weaken it. Never edit a test to make it pass without saying what
  the test was protecting.
- **A new feature is off until someone turns it on,** wherever the shared
  infra is concerned: a flag or knob whose default keeps today's behaviour, as
  the sims' opt-in knobs do.
- **Leave no debris.** No debug prints, scratch scripts, commented-out code or
  one-off measurement files in the tree. Do not add files you did not create
  for the change (`git add` by path, never `git add -A` on a tree with
  untracked data such as `core_ws/bags/`).
- **Update the docs the change makes wrong** in the same change: this file,
  the package README, the test README. Describe what the code does now.

### Pull requests

A pull request is one reviewable idea. Someone who has not followed the work
must be able to read it in one sitting and say yes or no.

- **One concern per pull request.** If the title needs "and" or ";" it is two
  pull requests. A feature in a submodule and an unrelated refactor here do not
  share one because they were written in the same session.
- **Small enough to review.** Aim under about 400 changed lines outside tests
  and generated files. Past that, split it: the mechanical part first (renames,
  moves, deletions, with no behaviour change), then the behaviour change on top.
- **The description states**, in this order: what changes and why, in two or
  three sentences; what was run and its result (a table of test and outcome);
  what was **not** run and why; any failure that predates the change; anything
  the reviewer must do (merge order, a re-pin, a rebuild, a stale install to
  delete).
- **Submodules go first.** Open the submodule's pull request, link it, and say
  in this repo's pull request that it pins that commit. Merge the submodule's
  with a merge commit, so the pinned hash stays on its `main`; after a squash or
  rebase, re-pin before merging here.
- **Shared infra gets its own pull request** and says so in the title
  (`golem_safety: ...`, `docker: ...`, `golem_robocasa: ...`), with the effect
  on each robot and on sim and real spelled out.
- **Do not merge your own pull request,** and do not push to a branch someone
  else opened unless asked.

## 6. Bringup: how the robot starts

### The H1-2 (`golem_bringup`, `launch/h12/`)

`golem_bringup` starts the robot from launch files only (its one node, `grasp_frame_target_gui`, is an operator tool no launch file starts). Sim vs real is **separate top-level launch files**
(no top-level file takes a `sim:=` argument); each one only includes the shared
building blocks below and sets `use_sim_time` plus its platform's arguments,
including `h12_control.launch.py`'s `sim`, which has no default.

| Top-level launch file | Scenario | Includes |
|---|---|---|
| `h12_sim.launch.py` | **sim** (`use_sim_time=true`), plus the camera optical-frame static TF and rviz (`use_rviz`). Runs the real robot's operator gates: the estop (the sim serves the box) and the legs' `/lowerbody/confirm_engage` | state, control (`sim:=true`, `estop_node` on the sim's estop box, the real defaults `relax_safety_split` and `safety_split` and the real stagger), lowerbody (run config `sim`: the real start-up and faults, plus the band release), vision models (`use_skills`), navigation (always) |
| `h12_real_robot.launch.py` | **real robot, onboard PC** (native, `ROS_DOMAIN_ID=0`) | real_drivers, navigation, state, control (`sim:=false`, the USB estop box, the defaults `relax_safety_split` and `safety_split`), lowerbody (run config `real`). Leg control is interlocked behind `start_position_verified:=true` (default **false**) |
| `h12_real_desktop.launch.py` | **real: companion x86 desktop** — rviz, plus the hand cameras with `use_hand_cameras:=true` (default **false**); beside the game (`lmg_real` on the onboard PC) pass `arm_controller:=lmg_deploy` (default `golem_upper_ik`), which `golem_skills` fits its postures to (§7) | vision models (`use_yolo:=true`, `arm_controller`) |
| `h12_safety_grippers.launch.py` | real: actuation-only debug bringup | control (`sim:=false`, estop + safety, no IK), grippers |
| `lmg_sim.launch.py` | **sim**, loco-manipulation game: the `lmg_deploy` MARL policy (its one H1-2 policy, `policies/h12/`) owns all 27 joints, behind `lmg_real`'s operator gates (`start_position_verified:=true` + `/marl_deploy_node/confirm_engage`; the sim's estop box), then releases the band. Refuses an unset or 0 `ROS_DOMAIN_ID` | state, control (`sim:=true`, no IK, the sim's estop box, the real `safety_delay`), locomanipulationgame, navigation (`use_slam`), `golem_skills` (`use_skills`, default false: `/skill/*` without the service waits, on the H1-2's Nav2 footprint, with `arm_controller: lmg_deploy`) |
| `lmg_real.launch.py` | **real, onboard PC**, loco-manipulation game, run *instead of* `h12_real_robot`. The policy, on the calibrated torso IMU of `/lowstate`, is behind `start_position_verified:=true` + `/marl_deploy_node/confirm_engage`; with no fall check, a stale input only pauses it while `golem_safety` holds its last targets | real_drivers, the hand cameras (`use_hand_cameras`, default true; not also from `h12_real_desktop`), state, control (`sim:=false`, no IK), locomanipulationgame, navigation (`use_slam`) |

| Building block | Starts |
|---|---|
| `h12_state.launch.py` | `golem_upper_ik`'s `robot_state.launch.py` (`robot: h12`, `urdf_file` passed on): `joint_state_publisher` (the 27 body joints from `/lowstate`) + `robot_state_publisher` |
| `h12_control.launch.py` | `estop_node` (on `estop_serial_port`: empty finds the real USB box, the sims pass `socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>`) → `golem_safety`'s `safety_node` (its `safety.launch.py`: `robot: h12`, `safety_config`, `sim`, always `use_estop: true`) → `golem_upper_ik`'s `frame_task_server` (its `upper_ik.launch.py`: `robot: h12`, `frame_task_config`; `use_frame_task`), staggered by `safety_delay` (3 s) / `frame_task_delay` (5 s), passed on as each file's `start_delay`; with `use_frame_task`, `golem_ompl`'s `arm_planner_server` (its `planner.launch.py`: `robot: h12`, `frame_task_config`) at once. `sim` has no default: a launch without it fails before any node starts. With `use_frame_task` it includes `upper_ik.launch.py` first, which refuses a `frame_task_config` that does not run with `safety_config` (`golem_upper_ik.pairing`) before anything starts. Only the pairs in `golem_upper_ik/config/h12/pairing.yaml` start, by name (a path only if its file name is a paired name); the H1-2 pairs no sim config, so its sims run the real pairs |
| `h12_lowerbody.launch.py` | `golem_lowerbody_rl`'s `lowerbody.launch.py` (`robot: h12`, `policy:=`, run config `lowerbody_config`, `sim`, every argument passed), behind `start_position_verified`; a policy the H1-2 does not list is refused. `h12_sim` and `h12_real_robot` include it last and put its check (`golem_bringup.h12_legs.leg_check`, with the arguments they pass it) first, so a refused policy or run config starts no node |
| `golem_vision_models.launch.py` | gemini + sam servers, [yolo], graspgen + `golem_skills` (`use_skills`; its `arm_controller` from the argument of that name, default `golem_upper_ik`) |
| `h12_real_drivers.launch.py` | Livox MID360 (no extrinsic rotation: the points and `/livox/imu` are both in the sensor's raw, upside-down frame, the URDF's `livox_link` and `livox_imu_link`), RealSense head camera, `h12_grippers.launch.py` (left+right `gripper_node`) |
| `h12_locomanipulationgame.launch.py` | `marl_deploy_node` (behind `start_position_verified`) |
| `golem_slam/launch/navigation.launch.py` | the shared nav stack, included with `robot: h12` (FAST-LIO → pointcloud_to_laserscan → slam_toolbox → nav2; `golem_slam`'s `config/h12/`) |

`golem_bringup` has one more top-level file, `h12_real_slam.launch.py`
(`ros2 launch golem_bringup h12_real_slam.launch.py`): real robot sensors + SLAM/navigation
only, on wall time — real_drivers, state, navigation; no estop, safety or IK, so
no joint is commanded. Record its runs with `ros2 run golem_slam record_slam_bag --name <name>`.

Humble includes are not scoped: an argument passed to one include stays set
for the includes after it, so pass consistent values (all four blocks share
`use_sim_time`).

**The H1-2's start-up** (`h12_control.launch.py`; `golem_safety`'s and
`golem_upper_ik`'s READMEs have the details):

- `safety_node` writes nothing until `/lowstate` reports `mode_machine` 6, then
  streams zero-gain `/lowcmd` stamped with it (in the sim, also not before the first
  `/clock`). It engages each input on
  that input's first valid command once `/lowstate` reports `mode_machine` 6 and `mode_pr` 0,
  and once a first estop sample has arrived;
  until then it logs `engage_refused` with the reason, at most once a second.
- **`/safety/heartbeat` means relaying can begin.** `safety_node` publishes no
  beat until those two conditions hold; then it beats true at 10 Hz, and false
  once its estop latches (false from the start if it latched first).
  `golem_lowerbody_rl` pre-poses the legs only from the first beat, and
  `lmg_deploy` publishes and pre-poses only from it too; `golem_skills`
  halts its arm moves until the first true beat, for good after a false one,
  and while no beat has come for its `heartbeat_timeout` (0.5 s), and the halt
  cancels the arm goal in flight (§7).
- **`frame_task_server` needs `golem_safety` relaying.** It waits up to
  `controller.state_timeout` (5 s) for a fresh `/lowstate`, then holds the
  measured pose until it sees its commands on `/lowcmd` (the follow gate), for
  up to `controller.startup_timeout` (30 s). If `golem_safety` has not relayed
  them by then, it sends one zero-gain command and exits 1 with an error that
  lists the causes: no `/lowstate` reporting `mode_machine` 6 (an H1-2 sim
  started before the sims reported 6), no first estop sample, a safety config that does not pair with its controller
  config, or an estop latched at this start-up (the limit checks run from
  boot, in the sim from the first `/clock`, so a joint already past
  `limits.estop` latches it) or in an earlier
  run. The other nodes keep running, without its actions
  (`/grasp_frame_target`).
- **The estop, in the sim as on the real robot.** Every H1-2 bringup starts
  `estop_node` and has `safety_node` read `/estop/triggered` and
  `/estop/plugged_in` (`h12_control.launch.py` has no `use_estop` argument): no
  input engages before the first sample, a sample that says triggered or
  unplugged latches the estop until restart, and so does no new sample for
  `estop.timeout_seconds` (0.5 s) once the first has arrived. The real box is an
  Arduino on USB serial; the H1-2's RoboCasa and Isaac sims serve the same lines
  (`ESTOP,BOOT`, then `ESTOP,0|1` at 50 Hz) on `127.0.0.1:<15700 +
  ROS_DOMAIN_ID>` (`golem_robocasa/estop_server.py`, `CL_isaaclab_sim`'s copy),
  which `estop_node` opens as a pyserial `socket://` URL. ENTER on the sim's
  terminal (or the RoboCasa viewer) toggles the button; a stopped sim reads as
  unplugged. The G1 has no estop node (`use_estop: false` in `g1_core`).
- **The estop start-up.** `estop_node` publishes nothing until its
  first attempt to connect ends; that attempt probes every serial port it finds
  (up to about 3.25 s for each port that opens, so another serial device such as
  a gripper board lengthens it). When an attempt fails, it publishes unplugged
  and triggered until a retry, once a second, connects. **A `safety_node` that
  is running while `estop_node` reports a failed connection latches until
  restart**: when the first attempt fails and no retry has connected by
  `safety_delay` (3 s), or the first attempt outlasts `safety_delay` and then
  fails. A first attempt that outlasts `safety_delay` and then connects only
  delays the start: no input engages and no heartbeat goes out until its first
  sample, so the legs pre-pose and the arms start late. `safety_delay` must
  cover the time `estop_node` takes to connect (the comment in
  `h12_control.launch.py`).
- **The leg node** (`golem_lowerbody_rl`'s `lowerbody_controller_node`, its
  README; the values are the run config's, `config/h12/{sim,real}.yaml`, which
  differ only in the sim's band release and IMU trim) is
  silent until the first true heartbeat and an upright, finite `/lowstate`. It
  then ramps the legs over 2 s to the policy's crouch and holds there. The
  policy may start once `/lowstate` is steady over the last 1 s window (1 s
  of the tick or of the node's clock, sim time with `use_sim_time`, whichever
  comes first: the tick advancing at the node clock's rate, so Isaac's tick,
  which counts publishes, never qualifies; the windows follow one another, so
  a recent stall or a slowed tick makes it not ready again within 1 s), the arm controller's commands are fresh within 0.5 s and,
  in the sim, the arm controller's first `/left_grasp_frame_pose` has come (or
  `band.max_wait`, 34 s); the node logs why it waits. It then holds, in the
  sim as on the real robot, until `ros2 service call /lowerbody/confirm_engage
  std_srvs/srv/Trigger` (refused at any other time), and runs the policy. A
  `/cmd_vel` older than 0.5 s is zero velocity; `/lowerbody/height`
  (`std_msgs/Float32`) is the policy's height command. Once the legs are
  commanded, a `/lowstate` gap over `max_state_gap` (0.25 s, in the sim too;
  `/lowstate` has its own executor thread), a tick that goes back, a
  non-finite value or non-unit IMU quaternion, a fall, a policy step that
  fails or gives non-finite targets, and in every phase a false heartbeat or
  none for 0.5 s after the first, stop it for good: it logs the fault once,
  publishes nothing more and stays up. In the sim it calls
  `/elastic_band/toggle` once, when the service is there, once the policy runs
  and `/left_grasp_frame_pose` has come (or `band.max_wait` after the policy started);
  the reply is final (a failure is logged as `elastic band release failed:
  ...` and the band stays on), and a success resets the policy at once.

**Wiring a new package into bringup:** add it as `exec_depend` in
`golem_bringup/package.xml`, add a `launch_ros.actions.Node(...)` entry to the
relevant launch file (put node params in a YAML under `golem_bringup/config/<robot>/`,
installed through `setup.py`'s `data_files` — the top-level YAML key must match the
node `name`), and gate optional nodes with
`IfCondition(LaunchConfiguration(...))`. Add the node to the building block it
belongs to (or a new block included by the top-level files), not to a top-level
file; see `h12_lowerbody.launch.py` as the model. For the G1 the node
goes into `launch/g1/g1_core.launch.py`, with the same `exec_depend`.

### The G1 (`golem_bringup`, `launch/g1/`)

Two top-level files include one shared core, `g1_core.launch.py`, with `sim`
and `use_sim_time` set for their platform. The docstring of each file is its
reference.

| Launch file | Scenario | Starts |
|---|---|---|
| `g1_sim.launch.py` | **G1 sim** (sim time; `sim_split` for `golem_safety` and the controller, `golem_lowerbody_rl`'s `config/g1/sim.yaml`). Always starts the leg node, running HOMIE. `use_nav` (default true) adds shared navigation (`golem_slam`, FAST-LIO odometry), `use_skills:=true` starts `golem_skills` on its G1 profile (`robot: g1`; including `/skill/frontier_explore`) | `g1_core` |
| `g1_real_robot.launch.py` | **real G1** in Unitree's debug mode, every node in the laptop's `golem_ros` container on domain 0 (`split` and `g1_split`, `golem_lowerbody_rl`'s `config/g1/real.yaml`). The leg node only with `start_position_verified:=true` (default **false**): without it the leg motors stay off and the arms run. `use_nav` (default true) adds the MID-360 driver and `golem_slam`; no skills yet | `g1_core` |
| `g1_core.launch.py` | shared core, starting `golem_safety`'s and `golem_upper_ik`'s nodes through their launch files (`safety.launch.py`, `upper_ik.launch.py`, `robot_state.launch.py`), as the H1-2's blocks do: `robot_state_publisher`, `golem_upper_ik`'s `joint_state_publisher` (`robot: g1`), `golem_safety`'s `safety_node` (`robot: g1`, `safety_config`, `sim`, `use_estop: false`: the G1 has no estop node), `golem_ompl`'s `arm_planner_server` (its `planner.launch.py`: `robot: g1`, `controller_config`), then `golem_upper_ik`'s `frame_task_server` (`robot: g1`, `controller_config`) after `controller_delay` (2 s), then `golem_lowerbody_rl`'s `lowerbody_controller_node` (its `lowerbody.launch.py`: `robot: g1`, `policy: homie`, run config `lowerbody_config`) after `locomotion_delay` (2 s more: always in the sim, with `start_position_verified` on the real robot); [`dex3_hands`] (`use_hands`), [rviz] (`use_rviz`), [`golem_slam`] (`use_nav`), [`golem_skills`] (`use_skills`) | — |

The core refuses to start on a bad combination, before any node starts:
`pairing_refusal` in `core_ws/src/golem_upper_ik/golem_upper_ik/pairing.py`,
which `golem_upper_ik`'s `upper_ik.launch.py` applies (`upper_ik: not starting:
...`; `g1_core` includes it first), and `lowerbody_refusal` in
`core_ws/src/golem_lowerbody_rl/golem_lowerbody_rl/launch_check.py`, which
`golem_lowerbody_rl`'s `lowerbody.launch.py` applies when the legs start
(`lowerbody: not starting: ...`; included second), are the rules:

- **Config pairing.** The safety config must be one of the G1's pairs
  (`split` or `sim_split`; `full` is refused), and each runs with exactly one
  controller config (`config/g1/pairing.yaml` in `golem_upper_ik`: `g1_split`,
  `sim_split`), which `controller_config` defaults to. The real
  robot refuses every `sim_*` config, and the sim refuses the real ones
  (`split`, `g1_split`). The leg node's run config must be for the platform
  (its `sim` key), and a real robot's must wait for the operator's confirm and
  release no band; a real G1 whose legs are not verified starts no leg node,
  so its run config is not checked.
- **The leg interlock.** On the real G1 the leg node starts only with
  `start_position_verified:=true`, set only after checking the robot is in a
  safe start pose; the argument refuses nothing. The bringup writes `rt/lowcmd` from the
  moment `safety_node` starts, so the operator puts the G1 into Unitree's debug
  mode, on a gantry, before launching, a manual step that nothing in this stack
  performs or checks (its procedure is not written yet:
  `docs/g1/first-session.md`). The gantry carries the robot while the legs are
  off, and the split estop turns every motor off.
- **Navigation.** `use_nav` (default true on both G1 bringups, as on the
  H1-2's) adds `golem_slam`; on the real G1 it also starts the MID-360 driver
  (`launch/g1/g1_real_drivers.launch.py`, `golem_slam/config/g1/MID360_config.json`)
  and FAST-LIO on `config/g1/fastlio.yaml`. Not yet run on the real G1.

**The G1's start-up** (`g1_core.launch.py`'s docstring; `golem_safety`'s,
`golem_upper_ik`'s and `golem_lowerbody_rl`'s READMEs have the details):

- `safety_node` writes nothing until `rt/lowstate` reports `mode_machine` 5, then
  streams zero-gain `/lowcmd` (every motor off) stamped with it (in the sim, also not
  before the first `/clock`), checks
  every `/lowstate` against the estop limits from the first sample (in the
  sim, from the first `/clock`), and engages
  each input on that input's own first valid command once `/lowstate` reports
  `mode_machine` 5, as on the H1-2; until then it logs `engage_refused`. Its
  heartbeat is the H1-2's: none until `/lowstate` reports 5, then true at
  10 Hz, false once latched.
- `frame_task_server` holds the measured pose until its follow gate sees
  `golem_safety` relay its commands, which happens on its first command, with
  or without the leg node; then it moves the arms to `home` and the waist
  to its hold. It stops with an error if `/lowstate` is not fresh within
  `controller.state_timeout` (5 s), if nothing is relayed within
  `controller.startup_timeout` (30 s), or if the moves take longer than
  `controller.startup_move_timeout` (30 s). The leg motors stay off until the
  leg node commands them.
- The leg node is the H1-2's (`golem_lowerbody_rl`'s
  `lowerbody_controller_node`, above), running HOMIE on `config/g1/sim.yaml`
  or `real.yaml`, with the same start-up and faults. It sends nothing until
  the first true `/safety/heartbeat` and an upright, finite `rt/lowstate`.
  Then it ramps the legs over 2 s to HOMIE's default pose and holds it until
  `rt/lowstate` has been steady for 1 s (its tick advancing at the node
  clock's rate) and the arm controller's commands are fresh. On the real robot
  it also holds until `ros2 service call /lowerbody/confirm_engage
  std_srvs/srv/Trigger`. In the sim it also holds until the first
  `/left_grasp_frame_pose` (`frame_task_server` publishes it after its start-up moves),
  or `band.max_wait` (30 s) after the legs reached the pose: the policy must
  not run long under the sim's elastic band (about 1.5 s or more there, and
  the robot stumbles at the release). Then, with `config/g1/sim.yaml`'s
  `band.release_before_policy`, the node calls `/elastic_band/toggle` once while
  the legs hold the pose, and starts the policy only on its success reply, which
  the sim sends once the band has let go after its lowering: HOMIE never runs
  under the band. A failed or `enabled` reply holds the pose under the band for
  good and the policy never starts; with no reply it waits. (The H1-2's sim keeps
  the other order: the policy starts, then the toggle once
  `/left_grasp_frame_pose` has come or `band.max_wait` after the start.) The reply
  is final. A false heartbeat, or none for 0.5 s after the first, stops it for
  good in every phase.
- After any estop, restart the whole bringup.

## 7. Skills (`golem_skills`) — the LLM-callable layer

Each skill is a mixin class in `golem_skills/skills/` with one
`_exec_<name>()` method; `SkillsNode` registers one action server per entry in
the `SKILL_ACTIONS` table (`base.py`). All types are
`custom_ros_messages/action/Skill*`; every goal has a `timeout` Duration
(0 = no deadline for `grasp`, `pick_place` and `place`; `frontier_explore` uses its
`default_timeout` parameter, 300 s; `step` derives one from the distance); every result is
`success` + `message`; feedback is `phase` + `progress`.

| Action server | Status |
|---|---|
| `/skill/grasp`, `/skill/pick_place`, `/skill/place`, `/skill/step`, `/skill/locate`, `/skill/frontier_explore` | **implemented** |
| `/skill/open_door`, `/skill/close_door`, `/skill/open_lid`, `/skill/close_lid`, `/skill/navigate`, `/skill/press`, `/skill/slide_rack`, `/skill/turn_lever`, `/skill/twist_knob` | stubs — goal accepted, then aborted with "not implemented" |

`custom_ros_messages` also defines `SkillRetrieveMemory`, which
`golem_object_memory`'s `object_memory` node serves (no bringup starts it yet; its README). On the G1, `golem_skills` starts when `use_skills:=true`
is passed to `g1_sim.launch.py` (with `robot: g1` and `wait_for_services:
false`, so it starts immediately without waiting for the perception and hand
services), serving `/skill/frontier_explore` and the manipulation skills.

The node's read-only `robot` parameter (`h12` by default, `g1`) picks a
profile in `golem_skills/robots.py`: the frames the grasp and pick_place
skills plan for (the GraspGenX-convention frame) and drive (each arm's
pinch frame, `golem_upper_ik`'s grasp frame), the hand, the postures (the
pinch frames' poses in the pelvis frame, by forward kinematics of
`golem_upper_ik`'s named configs: the H1-2's `prep` and staging postures) and
the GraspGenX gripper. The skills know no
arm controller by name: they use only the shared arm interface
(`/grasp_frame_target`, `/{left,right}_grasp_frame_pose`). Postures are
pelvis-frame poses, reached within 35 mm and 0.15 rad (the H1-2's postures end pinned at a wrist yaw limit about 2-3 cm short), and detected targets are
anchored in FAST-LIO's `camera_init`. On the G1 the grasp closes the Dex3-1 through
`dex_3`'s `/<arm>/hand/{open,close}` (the grip check reads the finger joints
on `/joint_states`), starts from its `home` posture, and plans for
`<arm>_dex3_grasp_frame` on `golem_upper_ik`'s `<arm>_grasp_frame` (the node
broadcasts both on `/tf_static`, the grasp frame from `golem_upper_ik`'s
profile; their offsets are from the URDF, unmeasured). The G1 refuses `graspgenx*` (GraspGenX has no Dex3-1 model) and
`visual_servo` (no hand cameras) before the arm moves, so it runs
`heuristic`, `antipodal`, `centroid` and `top_down`. `top_down` (both robots) is a
family of approaches from above at the object's centre (its cloud's robust extents'
midpoint, which a visible side face does not pull toward the camera as it does the
mean; in height midway between its top and the support under it when that is seen), pitched 80-50 deg and turned up to 45 deg about the
vertical with the closing axis horizontal (first the yaws that square the jaws with the
top face's footprint, its narrowest side spanned first and never a side wider than the
jaws open; the fixed yaws 0, ±15, ±30, ±45 only when none of those is reachable, least
misaligned first; the fixed yaws alone when the footprint has no axis); the grasp checks them on the reach model
(approach, contact, 10 cm lift, the hand against the scene) before the arm moves and
takes the one whose arm stays furthest from its joint limits, stopping at the first
0.1 rad clear once two have passed, and aborts before moving when none is reachable. The node's
`grasp_prefer_pitch_deg` (default 0, none) puts a candidate at that pitch first whenever
one passes with 0.1 rad of margin, over another pitch with more; the result names the
executed candidate's pitch, yaw and margin. The
check allows for the standing H1-2 leaning as the arm reaches (the profile's `reach_lean`:
the pelvis 4 cm back, 6.5 cm out to the reaching arm's side and turned 6.5 deg toward
it, measured in the sim): the pre-grasp, contact and lift are checked where the
world-anchored target lies once the pelvis has moved so. With the support under the object
seen, each grasp is backed off along its approach so the Magpie's closing pads, which swing
about 2 cm deeper as they close, end 5 mm above the support instead of pressing it. With the node's `visual_servoing` (default false, on a robot with hand cameras) every
grasp runs that servo, as if the goal asked for it, and the servo also turns the jaws about the
pelvis vertical to square them with the target's top-face footprint (within 0.10 rad, at most
0.26 rad a step), and every set-down place servoes its descent (`skills/place_servo.py`): at the
pre-release pose the free hand takes an aimed look at the target, then the holding hand steps
down 2 cm at a time, each step aimed at the target's top-face centre measured again in the free
hand's camera, until it is 3 cm above the release; the release moves by that measurement (at
most 8 cm from the aim), and the place's own descent and drift fixes finish there. A lost
target lifts the hand 2 cm and looks once more; hands nearer than 10 cm, 8 measurements or 45 s
hand over with the last estimate. The H1-2's `visual_servo`
reads each hand camera's colour, aligned depth (paired by stamp) and intrinsics
from its own `/realsense/<arm>_hand/` topics; the node's `servo_box_source`
parameter picks what boxes the target there (`gemini`, the default, through
`gemini_query`; `detections`, any detector's `DetectionBundle` per hand camera,
`servo_detection_topic_<arm>`, yolo_server's by default), and `servo_box_only`
(default false) lifts the box without SAM (`skills/grasp_servo.py`,
`box_sources.py`). When the head camera gives no box, mask or cloud
for the target, the H1-2's grasp looks with a hand camera (`skills/hand_look.py`):
the requested arm, or both without one, goes to a look pose (aimed at a remembered
point, or a sweep step; below), a planned move, the other arm at `prep`, and the same pipeline
(the box source's boxes, SAM, the aligned depth at the frame's stamp) runs on the
hand image; place looks with the free hand. The result names the camera that
found the target.

The skills node keeps an object memory (`target_memory.py`): the last point where
each named object was seen and its top-face centre, anchored in `camera_init`, with
its age and source. Every detection writes it, every hand-camera look frame also
refreshes the other objects the node knows by name (`memory_refresh`, default true:
one box query and one mask each, at most 8), a grasp marks the object held by its arm
(a later grasp or place of it is refused, saying so, until that gripper reads empty
or a grasp is asked of that hand), and a place moves it to the release point. A box
cut by a hand image's edge is no sighting. An entry aims a look for 15 min or until
the pelvis has moved 2.5 m (the world frame drifts about 2 % of the path walked); it
stands in for a detection as a place target only while FRESH: seen by a hand camera,
or set down by `/skill/place` with its top known from the release (the hand at the
opening, the grasp's bottom point and the object's height), at most 180 s ago, the
pelvis within 0.15 m of where it was then, not held since. `ros2 service call /golem_skills/reset_memory std_srvs/srv/Trigger`
forgets every remembered object, every hold and the last grasp's outcome (for a new
episode, or after objects were moved by hand); it is refused while a skill goal
runs, and its reply says what it cleared. Before it, grasp, place and `/skill/locate` move the arms to `prep` (out of the head
camera's view) only when the head may see the target: not when the memory has a usable
entry for it that projects outside the head image (`hand_look.head_may_see`; at a
table the head sees over the blocks), and then the hand look starts from where the
arms are. The detection order of grasp, place and `/skill/locate` is: the head
camera; for place, a fresh entry; when the memory has the object, a hand camera
aimed at it (`look_aim.py`: a pose solved per rung of the profile's aim ladder, the
hand pitched 30-75 deg below horizontal and turned toward the midline, that puts the
point in the image band the Magpie fingers leave visible with the whole object framed,
the arm on its side first, each rung at four rolls about the optical axis, plus the
hand's pose now shifted without turning; the reach model, stepping golem_upper_ik's IK
from the measured joints, ranks them by the joint that moves most, nearest first: a
look that moves no arm joint over 1.5 rad, keeps 0.05 rad inside the limits and stays
8 cm above the support goes as a direct, split move, unplanned; a farther one, planned,
only when no near one sees it and no hand holds anything; at most three moves); then a
sweep (both hands at once, three steps from near to far, solved for the support's
height: the lowest bottom the memory knows, else the head camera's scene, else the
0.85 m and 0.75 m Blocks tables in turn; each arm's roll chosen the same way, the
design's roll 0 first while near; it stops at the first step that finds the object,
and takes no step after 60 s; the looking hand opens first, since closed fingers hide
the image; an arm that does not look keeps its pose); for a grasp, a fresh entry
then stands in as its coarse target (its point, which top_down grasps as the centroid,
and the bottom seen under it, so the height is known); else an abort saying where the
memory places it. Place looks only with the free hand, and with neither when it
cannot tell which hand holds. `/skill/locate` (`SkillLocate`: `target_object`, an
optional `arm`; the result's `position` in the pelvis frame, `anchored` in the
memory's frame and the `camera`) runs that order without moving toward the object:
from a step back, where the head sees a table's whole top, or at the table with
both hands free, it fills the memory before a grasp or place. A grasp that sees its
object but reaches no candidate ends saying where it is and what to do, and the memory
keeps it: refused before moving, the base step after which an approach passes on the
reach model however the step lands (`step_search.search_step`: 6-24 cm forward, 6-18 cm
back, 8-20 cm sideways, the forward diagonals, turns of 0.3 rad, each also 5 cm shorter and longer and 3 cm to
either side; the widest-passing first), as `step dx=+0.06 dy=+0.00`, or that no step
helps and why (a step that passes only if it lands exactly is named, without a phrase) (a
joint, or the scene beside the object: try the other arm); stopped short while
executing, a step toward the object of the shortfall plus 1 cm, at least 6 cm. A grasp
goal that ends (its timeout, a cancel) with the hand at the object opens it and, once `SkillsBase.gripper_released` reads it open, climbs
straight up before returning. A staging (or reset) posture the arms do not reach is tried once more from
`prep`; still not reached, without a halt or a cancel, the grasp goes on from where the
hand is, the candidates checked on the reach model from there with every transit step
required. A pre-grasp the arm stops within 5 cm of is a reach shortfall (a step hint);
one it stops farther from is a route failure, which gives no step. The pelvis moving
more than 10 cm or turning more than 15 deg from where the grasp saw its object stops
the grasp (the robot walked; the hand opens and climbs at the object). The post-grasp lift goes along the pelvis's up stated in
`camera_init`, whose own +Z points down (the raw, upside-down MID-360 frame). Its execution was run
in the sim from a synthetic object cloud; a perception-driven grasp has not
run on it (the head camera does not see the RoboCasa counter tops), nor has
`pick_place`.

`/skill/place` (`SkillPlace`: `place_target`, `arm`, `height`) sets down what a
hand holds on a named target, without grasping first: arms to `prep`, the target
found in the head camera (Gemini box, SAM mask), a carry to 8 cm above the release
pose (a straight take-off to that height when the hand is lower, then a straight transit, unplanned;
a carry that stops short gives the pose up for the next), a straight unplanned world-anchored descent, unplanned world-frame
drift fixes to within 5 mm, and the hand opened. With the node's `place_pair_correction` (default false), at the pre-release pose, when the aim stands at least 0.43 m ahead of the pelvis (nearer, the head does not see the target's top whole past the hand), one head frame stamped after the rest is boxed and masked for both objects: the target's centre from its whole top face, the held block's from its camera-facing sides and its size (`pair_measure.py`; the palm hides its top), and the release moves by their difference from the aim, at most 3 cm; anything missing, cut or implausible keeps the planned release, and every outcome is logged (`place: pair: ...`). With `height` 0 (the default) the
release pose leaves the held object's bottom (from the grasp: the support seen
around the object, `GraspOutcome.bottom_in_hand`) 2 cm above the target's top face,
its centre over the face's centre (moved up to 1 cm, half the way, toward the centre of a remembered block under the target, so a tower's upper blocks keep their centre of mass over it: `tower_aim_shift`), in the orientation of the grasp, then turned up to
45 deg about the vertical (the object level in each), and nothing else, tried most
arm joint-limit margin along the carry first; those the IK reaches only within 0.005 rad
of a joint limit are tried last (those at the limit only on the descent first), and a carry
of one that stops short backs out along its route, the object held, before the next; the
result says whether the released one had margin or was at a joint limit. With the node's `place_reoriented_releases` (default false) the set-down poses also
include the held cube turned with the hand by 90 or 180 deg about each of its horizontal axes
(another face down, still flat), each then turned 0 or 45 deg either way about the vertical;
every candidate is checked on the reach model, and those passing with at least 0.1 rad of joint
margin go first, nearest lmg_deploy's arm goal pool (its installed `policies/<robot>/`, pinch
poses in the `stance` frame, m + 0.5 x rad, `goal_pool.py`) first, then by margin; without the
pool or the `stance` frame, by margin alone. It assumes a cube. None of
them reached fails the place, the object still held, with the base step after which one would be reachable (`step_search`: the two candidates nearest to passing re-checked from the same steps, 6-24 cm forward, 6-18 cm back, 8-20 cm sideways, the forward diagonals and turns; `step dx=.. dy=..`), or saying no step is known to help.
Only without that bottom (or without this hand's grasp) do the grasp's orientation,
top-down and the hand's current one put the finger contact point 10 cm above the
face, and the object drops. With
`height` > 0 the contact point goes `height` above the face, then 5 cm higher twice.
Every pre-release and release pose is solved on `golem_upper_ik`'s IK model first,
and one the IK does not reach is skipped without moving the arm; a descent that
fails backs up to the pre-release pose; with none reached the goal aborts saying
where the target is in the pelvis frame and which way it is likely out of reach.
After the release the hand waits until two successive gripper states that arrived after the open command read at least 90 mm and the held width plus 2 cm, the second not falling (`SkillsBase.gripper_released`, up to 2 s; else it does not move and the place says the gripper did not read open), logs the gripper states from the open to 1 s into the climb, climbs straight
up, orientation kept, until the open pads' lowest point is 5 cm above the released object's top (at least 8 cm; about 9 cm for
the 5 cm blocks; 10 cm when the object's height or bottom is unknown), and only then turns or moves sideways
(no verification look goes lower than that), looks at what it placed (only when the legs are not within 0.16 rad of a limit, `SkillsBase.leg_balance`; else "placed, not verified", and the hand goes in toward `prep` in 3 cm goals) and goes to its `prep` pose straight (unplanned, position and orientation interpolated), then the
arms to `prep`; a retreat that fails is named in the
result, not a failure. The look (H1-2: hand cameras) first moves the open hand straight up from the release,
its orientation kept, to where its camera sees the expected top 0.30 m away, and runs
the looks' pipeline on one frame; when that sees nothing, the look posture's pose and
the aimed look's poses within 0.15 m of the hand (the straight look within 0.22 m), no farther from the body than it and turned at most 0.5 rad from the release orientation (a look that turns the hand more swings the arm), nearest the body first (3 looks at
most, each in short unplanned goals: planned, such a short move was routed through a
wide swing that tipped the robot over; a move that stops short ends the looks; with the node's `place_look_guard` (default false) no look goes more than 1 cm wider, |y| in the pelvis frame, than the hand after the climb, and before each look after the first the legs' least margin is read: under 0.21 rad, or no fresh reading, ends the looks, "placed, not verified"): seen, the object is written to the object memory as a hand-camera sighting (a
following place onto it finds it fresh) and judged on the target when its top stands
within half the object's height of one object height above the target's top; the look's horizontal offset is
reported, not judged (it read 26-46 mm where the blocks stood 4-21 mm off). A sighting more than 7 cm from the target the release was aimed at and higher than the object would stand on it is the look's error: not judged, not remembered, "placed, not verified". A verified
object is remembered where the hand released it, at the height the look saw; an
object seen beside the tower (too low) or not resting on it (too high) fails the goal. Not seen, or on the G1, the goal succeeds as "placed, not
verified" and the memory keeps the release point. With no `arm`, the hand is the one
whose gripper holds something, else the hand of the node's last grasp, else the
closest to the target. Run in the RoboCasa sim on the H1-2 under `lmg_deploy`, not
on the G1 or under `golem_upper_ik`.

`/skill/step` (`SkillStep`: `dx`, `dy` m, `dyaw` rad in `base_footprint` at
acceptance; the result adds an `outcome` and the `moved_*` the base did) walks the
base a short way, a side-step, a step back or a small turn, so grasp and place
stay atomic. The target is anchored in `odom` (`level_odom`'s `odom ->
base_footprint`), the arms go to `prep` first, and the skill drives `/cmd_vel`
itself at 20 Hz on the odometry averaged over 0.6 s (the pelvis sways with every
step), scaled up to the smallest command the leg policy walks on per direction
(`step_min_cmd`, measured on ALMI), re-arming a gait that fades. It then
publishes zeros, waits for the base to be still, and corrects up to four times,
at once if the base drifts (ALMI keeps stepping after a zero command). Tolerance
4 cm and 0.08 rad: in the RoboCasa Blocks task about four moves in five end
`REACHED`, a 0.2 m side-step in 7-20 s. It drives `/cmd_vel` only while Nav2 is
idle: it waits for 1.2 s with no other publisher and aborts `BLOCKED` on one
during the move; with `step_nav_cmd_vel_topic` set (Nav2 on its own topic, as
`lmg_sim`'s `/nav_cmd_vel`; default '', `/cmd_vel` alone) a non-zero message
there counts too, and after its own Nav2 leg it also waits out Nav2's zeros. Under `step_profile: lmg` with `step_lmg_hold_max` set (default 0, off), a translation longer than it is walked in holds of at most that length, each followed by a turn back to the target's yaw (the game's legs turn on a straight walk). With `step_lmg_heading_gain` set (default 0, off), each translation hold is re-aimed every 0.5 s on the averaged odometry yaw: a yaw command toward the target's yaw (the gain plus an integral term, at most 0.3 rad/s) and its linear command turned to keep its direction in `odom`. With `step_lmg_pose_gain` also set (default 0, off), the linear command instead steers toward the target's position in `odom` (the gain times the offset in the base's frame, `vx` and `vy` each capped at the lmg limits, at least 0.08 m/s). With `step_lmg_creep_tol` set (default 0: `step_lin_tol`), an approach's creep hold uses that translation tolerance (at most `step_creep_band`), so a coarse `step_lin_tol` does not leave the creep unwalked. With `step_settle_before_prep` (default false), a goal whose arms start away from `prep` first publishes zeros until the legs stand steady (at most `step_steady_wait`), then moves them either way. It also stops on a false or silent heartbeat, odometry older
than 0.5 s, a stall (4 s without progress), a cancel or its deadline, and
publishes zero on every exit. The move is bounded by `golem_slam`'s OctoMap
(`/octomap_point_cloud_centers`): a step asked past the room is shortened (the
result's message starts `shortened:`; `REFUSED` when nothing is left) so the
pelvis keeps 0.17 m from the nearest mapped obstacle ahead, 0.30 m behind and
0.40 m beside. The map holds a table's near edge (0.03-0.10 m nearer than the
truth, nearer the more the robot has moved) only once the robot stood 0.55 m or
more from it: until then a forward step is capped at 0.10 m, and none is allowed
while the head camera sees a support in its blind range (nearer than 0.5 m). A
forward move ending within 0.30 m of the obstacle walks there, then creeps in
0.3 s pulses, measured on odometry from the camera's edge seen at the start
(beyond 0.5 m) or else the map. So, at a table: step back 0.4 m once, then ask a
forward step longer than the room (e.g. `dx: 0.6`): in the sim it ended 0.14-0.27 m
from the edge (median 0.17 m; 3 of 11 within 0.16-0.21 m), never nearer than 0.10 m on
the way. SAFETY: while it drives, a mapped obstacle nearer than 0.08 m ahead
makes it step back and end `BLOCKED` (ALMI can walk on 0.15 m after a stop). The legs are read with
the balance guard's rule (`balance_guard.lean_warning`) in each settle, before each
correction and before a gait re-arm: on a trip the step commands zero and ends
`UNSTEADY` without correcting; it ends `REACHED` only after the legs stood steady
(least margin at least 0.16 rad, not closing faster than 0.05 rad/s) for 1 s, else
`UNSTEADY`. Two corrections that each grew the error end it `STALLED`. A correction never walks back against
the goal's direction of travel (ALMI lurched 0.16-0.19 m forward after forward corrections
from rest): a step that ends past its target beyond tolerance ends `OVERSHOT` (success
false, `moved_*` filled), after the same steady-legs test. On a marginal stance (legs not steady) every
goal is stopped except a straight step back of at least 0.12 m: it runs as one continuous
walk at 0.15 m/s, from a least leg margin of 0.14 rad up (refused below), and ends
`REACHED` only on steady legs (from 0.149-0.184 rad it restored 0.211-0.217 rad in the sim).
Moves over
0.5 m or 1 rad go through one Nav2 goal in `map` first (refused when Nav2 is
not up). Not run on the real robot.

Every arm move is a goal on `/grasp_frame_target` (`GraspFrameTarget`, the
interface `golem_upper_ik` and `lmg_deploy` both serve), and a relative move
starts from the measured pose on `/{left,right}_grasp_frame_pose`. SAFETY: an
unplanned move that asks a hand for more than 0.10 m or 0.35 rad from its measured
pose is sent as a straight line of goals that size, each reached before the next
(`base.py` `_send_grasp_move`, which every arm move goes through): the controller
runs a direct goal as fast as its joint limits allow (0.5-1.15 m/s for 0.3-0.4 m),
which made the standing H1-2 stumble; planned moves go as one goal. A goal the
controller aborts for anything but its timeout or a hold pinned at a joint
limit (the result's `outcome`: `FAILED`, not `NOT_REACHED`) halts the arms for
the rest of the skill goal, except a planning failure (a `FAILED` message that
starts `planning failed:`: `golem_upper_ik` plans before it moves, so the arms
have not moved), which fails only that move. A posture whose plan fails is tried again: the hands climb
5 cm straight up and the plan is asked once more, then the hands take an unplanned
route over the top (up, across 5 cm above the higher end, down onto the posture). A plan refused for an obstacle at the posture itself (`goal brings ... of an
obstacle`, e.g. a tower under the staging posture) goes to that route at once, and the
posture keeps going there for the rest of the grasp goal (`blocked_postures`). Arm moves need a live
`/safety/heartbeat`:
`golem_skills` refuses to send one before the first true beat, after a false
beat (until the node restarts) and when the last beat is older than
`heartbeat_timeout` (0.5 s), and it cancels the move in flight on the server,
so the skill fails with the halt reason. Grippers, navigation and
`frontier_explore` do not depend on it.
SAFETY: a balance guard (`balance_guard.py`) watches the leg joints on `/joint_states`
against `golem_safety`'s robot profile during every arm goal. It warns within 0.13 rad of
a limit, or within 0.16 rad while that margin shrinks faster than 0.05 rad/s (clean
reaches in the Blocks sim stay 0.155 rad inside). While it warns, an unplanned goal that
brings each hand no farther from its shoulder (within 1 cm) and turns it at most 0.35 rad
runs on (it relieves the lean); every other goal, planned ones included, is stopped, and
within 0.04 rad of a limit every goal stops. A stopped move never sends a hand outward: a
hand whose start is nearer its shoulder goes back there, any other is pulled straight in
toward its shoulder, 5 cm at a time and at most 15 cm, at its height and orientation,
until the margin is back at 0.15 rad. Nothing latches: the move fails, and a skill goal
that then fails ends its message with the guard's reason, "the stance is marginal (<joint>
<margin> rad from its limit; ...): step to re-place the feet (step dx=-0.12 dy=+0.00)",
the step its caller can chain before retrying (a 12 cm walk back, the step skill's
recovery goal for a marginal stance). While the guard warns, a posture move
(`goto_posture`, e.g. to `prep`) is not planned: a hand already at its posture stays, the
others go straight in short unplanned goals when each ends no farther from its shoulder,
and a posture that would take a hand outward is refused with that reason. `leg_balance()`
returns the least margin, its joint and whether the stance is marginal (under 0.16 rad),
for a skill deciding whether to make a move that leans.
With the node's `contact_guard` (default `off`; `observe`, `on`), during servo, descent,
release and climb arm moves each moving arm is watched (`contact_guard.py`): an arm joint
measured past its target clip (`contact_guard_clip_inset`, 0.1015 rad inside its golem_safety
profile limit: the e-stop 1 deg inside it, the arm policy's clip 0.084 rad inside that) for
`contact_guard_proximity_sec` (0.05 s), deeper than `contact_guard_depth` (0 rad), means contact or load is pushing it toward its e-stop:
`observe` logs it, `on` also stops the move, backs the hand off `contact_guard_backoff_m`
(0.02 m) along the reverse of the move, orientation kept, and fails the move (the skill's own
failure handling follows). The arm's elbow and wrist tracking error (`/joint_states` against
golem_safety's relayed `/lowcmd` targets) over `contact_guard_rad` (0.15) for
`contact_guard_sec` (0.1 s) is only logged: in the Blocks sim 1 in 18 such moves crossed it far
from any e-stop.
With the node's `reach_margin_from_clip` (default false), the reach model measures each grasp
and place candidate's joint margin from `lmg_deploy`'s installed target clip (its policy's
`export.yaml` `target_limits`) wherever that is nearer than the joint's limit, so candidates
rank by how far they keep from where the arm policy stops commanding (a wrist pinned at its clip
rests up to 0.07 rad past it under the hand's weight, 0.084 rad from its e-stop).

Skills consume the `/grasp_frame_target` arm action, the gripper services, and the
`model_server` perception services (`gemini_query`, `sam_segment`, `graspgen` —
this is why the `ros` container needs `GEMINI_API_KEY`). There is currently no
autonomous LLM orchestrator in-repo that calls them; they are invoked over ROS
(by a human or an external agent).

Verified invocation examples (from a shell inside `golem_ros`):

```bash
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'vertical fridge handle', arm: 'right', timeout: {sec: 60, nanosec: 0}}" \
  --feedback

ros2 action send_goal /skill/frontier_explore custom_ros_messages/action/SkillFrontierExplore \
  "{min_frontier_cells: 6, blacklist_radius: 0.6, min_goal_distance: 0.7, goal_timeout: 120.0, timeout: {sec: 1800, nanosec: 0}}" \
  --feedback

# non-skill but useful: move the right arm's grasp frame (pelvis frame; the
# H1-2's prep posture) along a planned path; the timeout (robot time) covers
# the planning too, and 0 is the controller's 5 s
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis}, pose: {position: {x: 0.25, y: -0.281, z: 0.18},
    orientation: {x: -0.1638, y: 0.0037, z: 0.0282, w: 0.9861}}}, plan: true, timeout: {sec: 30}}"
```

## 8. Do-not-break rules

### The simulators are shared infra — don't modify them casually

`CL_isaaclab_sim` and `golem_robocasa` should generally not be modified unless
necessary, and their **default behaviors must be preserved**. Everyone's
sim-vs-real workflow depends on them behaving like the real robot.
`golem_robocasa/golem_sim.py` is the one RoboCasa entry point and physics loop for both
robots: it picks the robot (`--h12`/`--g1`, else `GOLEM_ROBOT`, else `h12`) before either
robot's imports and runs that robot's object (`h12_robot.H12Robot`, `g1/g1_robot.G1Robot`:
spawn, band, sensors, DDS interface, locking and what only it serves) through the same loop,
so a change to the loop is made once. Both robots hang from an elastic band on
`torso_link` until `/elastic_band/toggle` (or SPACE in the viewer) releases it. By default it
plays the training env's hoist (`mujoco_env.BandLowering`, each robot's `BAND_*` values): a rope
hooked above the shoulders lifts the robot until its feet hang clear of the floor, and once
every leg motor is held (on, kp > 0, in the latched `rt/lowcmd`) lowers it onto its feet, so the
feet carry the weight before the release (the H1-2 all of it; the G1 about 75 %, in two stages:
light contact once the legs are held, the rest once the arm controller holds the waist too, since
a lower body under a limp waist folds);
a release (the toggle or SPACE) asked for while a lowering stage is under way waits for the
lowering's end, and the toggle's reply comes once the band has let go (`ElasticBand.toggle`);
`golem_sim.py --no_band_lowering` keeps the fixed anchor the sims had before, at the waist with
the feet on the floor. Both
sims render their cameras and the MID-360's rays through EGL on an NVIDIA GPU:
without one (MuJoCo not on EGL, no EGL device, a software renderer) the sim
stops at start, once its command line is parsed and before it builds a scene or
starts ROS or DDS, with one message (`sim_common.require_gpu`). The one way past
it is the Mac images' opt-in `GOLEM_RENDER=cpu` (OSMesa for the cameras, the
MID-360 cast exactly on the CPU by `mid360.CpuCaster`; `sim_common.require_renderer`,
`mid360.make_caster`). The H1-2
stays the default, and nothing on the G1 path may change its behaviour. The robots share
`sim_common.py`, `measurement_bridge.py`, the pacer in `sim_timing.py` and the `mujoco_sensors` node in
`mujoco_ros_bridge.py`; each has its own sensor suite
(`h12_sensors.py`, `g1/g1_sensors.py`) and Unitree DDS interface
(`unitree_interface.py`, `g1/unitree_interface.py`), which share their command
path in `unitree_common.py`. Both sims stop the collisions inside each RoboCasa
fixture with moving parts, and between those parts and the static scene, once
`env.reset()` has built the kitchen (`sim_common.exclude_fixture_collisions`);
the robot, the objects and loose fixtures (on a free joint, such as a blender
lid) collide with everything as before.

### Simulators mimic the real robot's topic surface

They should publish only what the real robot publishes and consume only what
it consumes. Verified current surface:

**RoboCasa, H1-2 (`golem_robocasa/golem_sim.py`)** — publishes `/clock`, the real
RealSense drivers' topics, frame names and camera TF (`/tf_static` + `/tf`) for
`/realsense/{head,left_hand,right_hand}` — colour, depth and aligned depth with
their camera_info, and `depth/color/points` — as captured from the robot in
`golem_robocasa/realsense_profile.yaml`, `/livox/lidar` (CustomMsg), `/livox/pointcloud`, `/livox/imu`,
`/{left,right}/gripper/state`, and `rt/lowstate` over Unitree DDS after every
physics step (with the real robot's `mode_machine`, 6, a millisecond sim-time
tick, `rpy` and a CRC); consumes `rt/lowcmd` and the `/{left,right}/gripper/*`
services/DeliGrasp action. Every body motor is off until the first `rt/lowcmd`
with a valid CRC, `mode_machine` 6, `mode_pr` 0 and finite values (other frames
are dropped); after that, `GOLEM_CMD_TIMEOUT` of silence turns every motor off
until frames return. Its MID-360 is the model both robots share
(`golem_robocasa/mid360.py`): the real scan pattern, 20,000 points a 10 Hz
frame (`GOLEM_LIDAR_POINTS`, which only the Mac's compose file passes to it) on lines 0-3, each point's `offset_time` the time of the pose it was cast
from, and each ray without a return a point at (0, 0, 0), as the real driver
publishes it; `/livox/lidar` and `/livox/pointcloud` carry the same frame. Its rays are
read from depth images rendered on the GPU (`mid360.GpuCaster`, as on the G1),
and `GOLEM_LIDAR_SELF_FILTER=0` keeps the robot's own returns. On both robots the
casts run on a thread of their own beside the physics, and when they fall a frame
behind (under load, or faster than real time) the physics waits for them
(`mid360.ScanRing`): the real-time factor drops, and no frame trails the sim by
more than one frame.
Both sims pace to `GOLEM_SIM_RATE`, the target real-time factor in sim seconds
per wall second (`sim_common.sim_rate_from_env`, `sim_timing.RealtimePacer`):
unset or empty is 1, real time, the default; `2` runs twice real time, `0.5`
half; `max` (any case) never sleeps; anything else stops the sim at start. The
sim logs `sim rate: ...` at start. At any rate the pacer repays at most 0.1 s of
wall lag, so a pause is not caught up. Every rate the robot sees counts sim time (the grippers'
state and DeliGrasp settles included), though the G1's head camera drops a frame
that falls due while it is still rendering the last (`g1/g1_sensors.py`), where the
H1-2's cameras and the lidar make the physics wait; only the viewer, the logs and
their rate limits, and the limits that end a wait once the physics has stopped run
on wall time. Faster than real time gives every ROS node (FAST-LIO,
Nav2, the leg policy, `golem_safety`) less wall time per sim second: a stack that
falls behind sends stale commands, and `GOLEM_CMD_TIMEOUT` (sim time) turns the
motors off as at 1x. The closed-loop tests are gates only at 1x: `tests/sim`
and `tests/g1` pass the shell's `GOLEM_SIM_RATE` (never `docker/.env`'s) and
their summaries print the rate the sim logged; `tests/stack` and the surface
probe clear it.
(Trust the code over any topic list repeated elsewhere: the sensor suite in
`h12_sensors.py`, the grippers in `magpie_hand_bridge.py`, `/clock` and the
opt-in odom in `mujoco_ros_bridge.py`, Unitree DDS in `unitree_interface.py`.)

**RoboCasa, G1 (`golem_sim.py --g1`, `golem_robocasa/g1/`)** — publishes `/clock`,
the Livox MID-360 as its driver does in CustomMsg mode (`/livox/lidar`,
`/livox/imu`, no `/livox/pointcloud`), the head RealSense D435
(`/realsense/head/*` and its `/tf_static`), and over Unitree DDS `rt/lowstate`
and `rt/dex3/{left,right}/state`, and serves `/elastic_band/toggle`
(`std_srvs/srv/Trigger`, as the H1-2 sim does); consumes `rt/lowcmd` and
`rt/dex3/{left,right}/cmd`. It plays the robot in Unitree's debug mode: every
motor is off until the first `rt/lowcmd` with a valid CRC, `mode_machine` 5
and `mode_pr` 0, and the elastic band (above) holds the robot until the
toggle (or SPACE in the viewer) releases it; the G1 bringup's leg node
calls it. It reads none of HOMIE's files. (Trust `g1/g1_sensors.py` for
the ROS side, `g1/unitree_interface.py` for the DDS side and `g1/g1_robot.py`
for the band.) Its knobs are `GOLEM_LIDAR`, `GOLEM_LIDAR_POINTS` (points per
frame, default the real sensor's 20,000), `GOLEM_LIDAR_HZ`, `GOLEM_CAMERAS`,
`GOLEM_CAMERA_HZ`,
`GOLEM_CAMERA_SCALE` (G1 default 0.5), `GOLEM_CMD_TIMEOUT`,
`GOLEM_SPAWN_BACKOFF`, `GOLEM_SPAWN_MARGIN`, `GOLEM_SIM_ODOM`, `GOLEM_SIM_EXPERIMENT`,
`GOLEM_SIM_RATE` (as on the H1-2, above). Their
defaults are in the code
that reads them: `SensorConfig` in `g1/g1_sensors.py` (sensors),
`unitree_common.py` (the command timeout), `g1/g1_robot.py`
(spawn), `golem_sim.py` (odom), `measurement_bridge.py` (experiment) and `sim_common.py`
(rate); the compose files pass them
(`docker/docker-compose.g1.yml` the G1-only ones). The G1 sim ignores the H1-2-only
knobs (`GOLEM_SPAWN_OFFSET`, `GOLEM_HAND_CAMERA_RES`,
`GOLEM_CAMERA_DEPTH`, `GOLEM_CAMERA_POINTCLOUD`). The sim logs its real-time factor
every 30 s of sim time, with the sensors' counts.

The measured surface of each RoboCasa robot is checked in as a golden:
`tests/robocasa/surface/{h12,g1}.json`, compared by
`tests/robocasa/surface/run.sh h12|g1` (see its README). A change that alters
what the sim publishes re-records the golden in the same commit.

**Isaac (`CL_isaaclab_sim/sim_main.py`, H1-2 only)** — publishes `rt/lowstate`
(`mode_machine` 6) and optional `rt/inspire/state` over CycloneDDS, `/clock`,
three RealSense RGBD camera streams with camera info,
`/livox/{lidar,pointcloud,imu}`, and two aliases of its own that the real robot
does not publish, `/lidar/first_link` (the point cloud) and `/imu/base_link`
(`ros_sensor_bridge.py`); stack code must not depend on the aliases. Consumes
`rt/lowcmd` and optional `rt/inspire/cmd`. The default asset is the floating-base Magpie H1-2; `--hand_type inspire`
selects the Inspire fixture. Magpie exposes the real gripper state, services,
and DeliGrasp action through a native ROS process inside the Isaac container.
With `--elastic_band` (opt-in, refused with `--fix_base`; without it the robot floats free,
the default) it hangs the robot from the RoboCasa H1-2 sim's fixed elastic band (`golem_sim.py
--no_band_lowering`'s, at the waist: no hook, lift or lowering) on `torso_link` and
serves `/elastic_band/toggle` (`std_srvs/srv/Trigger`), checked by
`tests/isaaclab/run_elastic_band.sh`.
Its H1-2 (the USD) keeps the MID-360 upright, unlike the RoboCasa sim and the
real robot's raw frame, so `golem_slam`'s H1-2 configs do not match Isaac's lidar.
Its `rt/lowstate` tick counts publishes, not milliseconds, so
`golem_lowerbody_rl`'s readiness check never passes there: the leg node
pre-poses the legs and holds them, the policy never starts, and the node logs
that the tick is off its clock. `tests/stack` skips `isaac locomotion`
(`run_all.sh`; `run.sh` refuses it).
See `tests/README.md` for saved CPU and cross-container integration tests.

### Ground truth must NEVER be on by default

Sims may *optionally* publish ground-truth data (true base/object poses), but
it must be opt-in. Rationale: any node that consumes ground truth "cheats" —
it works in sim and silently fails on the real robot, where no such topic
exists. Keeping it off by default keeps the sim honest and protects
sim-to-real transfer.

- **RoboCasa complies, for both robots:** ground-truth `/odom` + `odom→pelvis`
  TF is gated by `GOLEM_SIM_ODOM` (default `'0'` = off, read in `golem_sim.py`). No stack opts in: every bringup's navigation runs on FAST-LIO, and the G1 bringup and tests refuse it. Keep it that way. The
  experiment surface (`/sim/ground_truth`, `/sim/reset_objects`) is gated by
  `GOLEM_SIM_EXPERIMENT` (`measurement_bridge.py`). The closed-loop tests
  (`tests/g1`, `tests/sim`) run the sim with both off (`GOLEM_SIM_ODOM=0`,
  `GOLEM_SIM_EXPERIMENT=0`), refuse a `GOLEM_SIM_ODOM` that turns it on, and
  record the robot's state inside the sim process instead of publishing it.
- **Isaac:** no full-scene ground-truth publisher or per-step scene JSON conversion.
- **Known deviations (do not make worse):** RoboCasa always publishes privileged task signals
  (`/robocasa/success`, `/robocasa/reward`, `/robocasa/task_goal`,
  `/robocasa/task_name`), for both
  robots. Never make robot-stack code *depend* on any of these, and don't add
  new ungated ground-truth publishers.

### Do NOT bump the `livox_ros_driver2` submodule

Pinned at **`13eb05e`** ("support Mid-360s Lidar, Ubuntu 24.04 and ROS2 Jazzy").
Leave it there. A bump to `4a1def9` on 2026-08-05 broke both sim images and was
reverted; the same trap is still armed.

Why it breaks: the driver and Livox-SDK2 are **separate upstream repos that ship
paired halves of the same feature**, and each is pinned on its own: the driver
by the submodule, the SDK by a full commit hash in every Dockerfile that builds
it (`08f523c`, checked out in `RosDockerfile` §2, `RobocasaDockerfile` and both
`docker/mac/` images; `tests/docker/test_source_pins.py` keeps them on one
commit). A driver newer than the pinned SDK calls symbols that SDK lacks:
`4a1def9` (Avia2) calls `kLivoxLidarDoubleEchoData` /
`LivoxLidarDoubleEchoRawPoint`, which arrive with SDK commit `08f523c`, and
against an older SDK it fails with "was not declared in this scope". So a
driver bump is never one change in one place.

The failure can be silent. Upstream's `build.sh` ends in `popd`, so it exits 0 even
when its colcon build fails. An image that does not check the result (the x86
`RobocasaDockerfile`) builds "successfully" with `/opt/livox_ws/install/livox_ros_driver2/` holding
only `package.*` stubs — no `local_setup.bash`, no Python module — and you find
out at runtime:

```
ModuleNotFoundError: No module named 'livox_ros_driver2'   # h12_sensors.py, or g1/g1_sensors.py for the G1
```

If you genuinely need a newer driver (Avia2/Mid-360s hardware), do it in one
change: bump the submodule and the SDK commit in **every** Dockerfile that
builds the SDK together, keep the hashes identical (the images must agree on
the `CustomMsg` wire format; `test_source_pins.py` fails otherwise), and assert
in the image build that the driver built
(`python3 -c 'from livox_ros_driver2.msg import CustomMsg'`), so a mismatch
fails the build instead of shipping broken. `docker/mac/RobocasaDockerfile`
has that assertion; the x86 `RobocasaDockerfile` does not yet.

### Comments and docstrings

Comments are written for a person reading and annotating the code who has
never seen an earlier version of it. They say what the code does **now** and
why, never what it used to do or what was tried. Change history belongs in the
commit message and the PR; git already has it.

**Every definition gets one purpose line.** Every Python module, class,
function and method has a docstring whose first line is one imperative
sentence saying what it does (`"""Start the policy from the held pre-pose."""`,
PEP 257). C++ classes and functions get the same as a `//` line above the
declaration, shell functions as a `#` line above. Every test's purpose line
says what it proves (`"""A false heartbeat stops the legs for good."""`). Add
more lines only for what a caller must know: units, frames, side effects,
threads, what it raises.

**Inside a body, comment sparingly**, only what the code cannot say for itself:

- units and frames (`# rad, pelvis frame`, `# s of sim time`);
- why a non-obvious constant, ordering, sleep or workaround is needed, as a
  present-tense constraint (`# 59.6.0: colcon's python_setup_py fails on 69+`,
  not `# downgraded from 69, colcon broke`);
- invariants a caller or a later edit must keep.

**Safety invariants start with `SAFETY:`**, so a reviewer can find every one
with `grep -rn 'SAFETY:'`. Use it where the comment states what must hold to
keep the robot or the people near it safe: the single writer of `rt/lowcmd`,
the estop latch, heartbeat gating, start-up interlocks, limits and clipping,
what happens to the motors on a fault or an exit
(`# SAFETY: golem_safety keeps relaying the last leg command after a fault;
it does not balance the robot.`).

**Allowed notes**, and only in these forms:

- `TODO(<owner>): <what is missing and why>`; a bare `TODO` is deleted;
- a link to a doc section, README or upstream issue that holds the long
  explanation, instead of repeating it;
- `unmeasured on the real <robot>` beside a value not yet checked on hardware.

**Never write:**

- change narration: `# now uses X instead of Y`, `# was 0.5, bumped to 0.8`,
  `# fixed the TF extrapolation bug`;
- dated or attributed notes: `# 2026-07-12 (max): ...`, `# per review`;
- status chatter: `# new`, `# updated`, `# temporary`, `# deprecated, keep for now`;
- commented-out code: delete it, git remembers;
- a restatement of the line or identifier it sits above (`# increment i`);
- a copy of a list the code or a config owns (topics, package names, paths,
  tuning values): point at the source instead.

**Configs, launch files, scripts and build files are documented more heavily
than code**, because nobody can read a function body to learn what a value or
a step does:

- **YAML configs:** each directory of configs has an `example.yaml` (or
  `example.<kind>.yaml` where one directory holds several schemas) that
  contains every key, with a comment on each giving its meaning, units and
  allowed values. The real configs beside it comment a value only to say why
  it was chosen. A test or the loader keeps the example's keys in step with
  the schema where the package already validates its configs.
- **Launch files:** a module docstring saying what the file starts, in what
  order and under which conditions; every `DeclareLaunchArgument` has a
  `description=` with the meaning, units and allowed values; every included
  file and every node has a comment saying why it is there.
- **Shell scripts:** a header with usage, arguments, environment variables
  read, and exit codes; a comment above each step.
- **Dockerfiles and compose files:** a comment above each stage and layer
  saying what it installs and why, and why each pin is the version it is.
- **CMake:** a comment on each target and option.

Functional comments are not comments for this rule and stay as they are:
shebangs, encoding lines, `noqa`, `type: ignore`, `pragma`, `NOLINT`,
`# syntax=` directives, licence and copyright headers, and docstrings that
code reads (`argparse` descriptions from `__doc__`).

**Dead code is deleted**, not commented out or kept "in case": code with no
caller outside its own tests, settings nothing reads, and dependencies nothing
imports.

When you change behaviour, rewrite the comments and docstrings next to it to
describe the new behaviour.

### Other invariants

- **`golem_safety` is the only writer of the body command topic, on both
  robots.** Its `safety_node` is the only publisher of `rt/lowcmd` (ROS
  `/lowcmd`), which drives every body motor (the G1 runs in Unitree's debug
  mode).
  Controllers publish only to its `rt/safety/*` inputs: `golem_upper_ik`
  refuses a command topic outside them, and `golem_lowerbody_rl` publishes
  only on `/safety/lowcmd_lower_in`. The exception is
  `dex_3`, which writes `rt/dex3/<side>/cmd` directly, with no safety layer.
- **Quiet inputs are held and reported, not estopped.** Once an input has
  engaged, an input with no new command for its `stale.*_seconds` keeps its
  last command relayed (`input_quiet`, then `input_resumed`), and a quiet
  `rt/lowstate` leaves the relay running (`state_quiet`, `state_resumed`). This
  includes the G1's split mode: a leg-node fault silences
  `lowerbody_controller_node`, and `golem_safety` keeps relaying its last leg command,
  which does not balance the robot, instead of turning every motor off.
- **The estop latch** is one way until restart. It latches on a command with a
  non-finite value, a second live writer on an input (a new writer is accepted
  after `single_writer.handover_seconds`, 0.5 s, of quiet), a measured joint
  past `limits.estop` or not finite (checked from boot, on both robots; under
  `use_sim_time` from the first `/clock`), another
  robot's `mode_machine` once an input has engaged, the transport-lag check
  (`control.state_lag_ms`, on domain 0; off in every G1 config), and with
  `use_estop` a hardware estop that is triggered, unplugged or silent. What it
  writes comes from the config's `estop_response`:
  - H1-2 (all 7 configs): 50 zero-gain commands (mode 0, every value 0), then
    no `rt/lowcmd` until restart.
  - G1 (all 3 configs): the estop command, written every cycle until restart
    (`mode: zero`, `after: keep_writing`: every motor off, so the robot drops;
    support it).
- **The total-torque bound.** With `limits.clip.total_torque_ratio` (every config sets it;
  each config's comment says why its values), `golem_safety` cuts every command it relays so that each motor's predicted torque,
  kp (q_cmd - q) + kd (dq_cmd - dq) + tau from the newest `/lowstate`, stays within the
  joint's effort times that ratio, which the loader keeps at or under its estop torque
  limit: q_cmd moves toward the measured q (never past it), then dq_cmd and tau toward 0;
  kp, kd and the damping -kd dq are never changed, so it never adds torque. A `/lowstate`
  older than `limits.clip.total_torque_state_seconds` (0.02 s) relays unbounded, the estop
  command is never bounded, and the bound never latches (`torque_bounded`, rate-limited).
- **Robot identity.** `golem_safety` checks every `rt/lowstate` against its
  robot profile's `mode_machine`, 6 for the H1-2 and 5 for the G1: no input
  engages without it, another value latches the estop once engaged, and every
  command it writes carries the profile's `mode_machine`. Each robot's sims
  report the real value, and `wait_for_sim.py` checks the same values (§3).
- **The controller's exit is one last command.** On SIGINT or SIGTERM, or a
  start-up that fails after its first command, `golem_upper_ik`'s
  `frame_task_server` sends its upper-body slots one command with mode 0 and
  zero kp, kd and tau on the IK joints, then stops publishing. The held joints
  get the same, except on the G1 (the profile's
  `shutdown_keeps_held_joints`). On the H1-2 `golem_safety` relays
  it, so the torso and arms go limp and stay so (the quiet input keeps its last
  command relayed). On the G1, in split mode (the only one its bringups run),
  it relays it too: the waist keeps its hold angle, gains and torque and only
  the arms go limp, while the leg node keeps the legs. No estop latches.
- **`golem_safety`'s own exit** (SIGINT, SIGTERM, SIGHUP): it stops publishing
  at once (an estop burst in progress is finished first, and with
  `keep_writing` the estop command is written once if none has been since the
  latch). Once `rt/lowcmd` falls silent, the sims turn every body motor off
  after `GOLEM_CMD_TIMEOUT` (0.5 s of sim time); what the real robots do then
  has not been measured.
- **Robot time.** `golem_safety`, `golem_upper_ik`, `golem_lowerbody_rl`,
  `golem_skills` and `dex_3` measure rates, freshness and fault windows and
  timeouts on robot time, the sim's `/clock` under `use_sim_time` and the steady
  (`golem_safety`: boot) clock otherwise (the real robots, unchanged), so under
  `use_sim_time` a rate follows `/clock`'s steps (about one cycle per step while a
  step is no longer than the period; a longer step gets up to two `golem_safety`
  writes, or a catch-up burst from `golem_upper_ik`'s publisher), keeping on the
  steady clock only
  the liveness checks that must fire while `/clock` stops (`golem_safety`'s
  heartbeat and its readers' silence checks) and the exits; `safety_node`
  refuses `use_sim_time:=true` without `sim:=true`, and every node of a sim
  bringup runs with `use_sim_time` true (`golem_bringup/test/test_sim_time.py`).
- **One robot stack per DDS domain** (§3). Never run the H1-2's and the G1's
  stacks on one domain.
- **HOMIE's policy is non-commercial.**
  `core_ws/src/golem_lowerbody_rl/policies/homie/` holds OpenHomie's
  pretrained policy and its code (`homie_policy.py`, `mujoco_deploy_g1.py`,
  `g1.yaml`), CC BY-NC 4.0 by its `LICENSE` (its README says CC BY-NC-SA 4.0):
  treat it as CC BY-NC-SA 4.0, unlike the MIT `golem_lowerbody_rl` around it,
  whose `config/g1/policies/homie.yaml` transcribes its values. Keep its
  `LICENSE` and `README.md` beside the files (the package installs both with
  `deploy.onnx`), and keep `homie_policy.py` inside `policies/homie/`.
- MuJoCo is pinned in the `robocasa` image (`3.17.0`, with robosuite and
  RoboCasa patched for it in `docker/patches/`): the sims call its API
  directly, so bump it together with those patches. The `ros` image keeps
  `golem_base`'s MuJoCo, which nothing the workspace runs imports (HOMIE's
  vendored `mujoco_deploy_g1.py` does, and nothing runs it).
- `numpy<2`, `setuptools==59.6.0`, `wheel<0.44` are deliberately re-clamped in
  the Dockerfiles; add new pip deps at the END of a Dockerfile (layer-order
  discipline; in `RosDockerfile`, before its final clamp, which must stay its
  last pip step), each through a lock step (`-c /opt/golem-locks/<step>.txt`,
  enforced by `tests/docker/test_source_pins.py`). Details in `docker/BUILD.md`.

## 9. Running the robot — the standard three-terminal flow

Everyone runs their package through bringup, which starts the whole robot.

### Quick reference: simulators and containers

Run every command from the repo root, on the host, unless it says "in
`golem_ros`". The same commands work on x86 + NVIDIA and on an Apple Silicon
Mac: the wrappers detect the Mac and select its images, its compose overlay and
its bringups (`h12_mac_sim`, `g1_mac_sim`) automatically (§3, `docs/MAC.md`).

| | x86 Linux + NVIDIA | Apple Silicon Mac |
|---|---|---|
| Simulators | RoboCasa (both robots), Isaac (H1-2 only) | RoboCasa only, headless (no MuJoCo viewer) |
| Bringup | `h12_sim` / `g1_sim` | `h12_mac_sim` / `g1_mac_sim` (no model servers or skills) |
| RViz | on the host's X display (`--gui`, or `DISPLAY` set) | in a browser at <http://localhost:6080/vnc.html> |
| Build | `docker/scripts/docker_build.sh robocasa ros` | `docker/scripts/docker_build.sh` (about 35 min) |

**Build once**, and again after a change to a Dockerfile or the locks:
`docker/scripts/docker_build.sh [robocasa] [ros] [isaac]`. Changes to the code in
`core_ws` need no image rebuild. The `ros` container rebuilds the workspace
incrementally every time it starts. The sims run the checkout's `golem_robocasa`
from a bind mount, so restarting the sim container picks up a change.

**There are two ways to run the stack:**

1. **One command (`docker_stack.sh`)**: starts the sim and the `ros` container
   detached. `ros` builds `core_ws`, waits for a sim of the selected robot, then
   launches the platform's default bringup. Use this to run the stack as it is.
2. **Three terminals (`docker_run.sh`)**: the sim in the foreground in terminal
   1, a shell in `golem_ros` in terminal 2 where you `ros2 launch` a bringup
   with the arguments you choose, and terminal 3 for commands. Use this when
   you change launch arguments or restart the bringup often. Unlike
   `docker_stack.sh`, nothing checks that the sim is the robot you launch.

```bash
# --- One command ---------------------------------------------------------
docker/scripts/docker_stack.sh up robocasa --h12            # or --g1; add --headless or --gui
docker/scripts/docker_stack.sh logs robocasa                # follow both containers (Ctrl-C stops following only)
docker/scripts/docker_stack.sh restart robocasa --h12       # replace both containers (after a pull, or a sim change)
docker/scripts/docker_stack.sh stop robocasa                # stop both; build caches are kept

# --- Three terminals -----------------------------------------------------
# 1: the sim; wait for "[golem_sim] ROS bridges up"
docker/scripts/docker_run.sh robocasa --h12 --layout 9 --style 9 --seed 42
# 2: builds core_ws, then a shell in golem_ros
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup h12_sim.launch.py      # x86; on the Mac: h12_mac_sim.launch.py
#    (G1: g1_sim.launch.py, on the Mac g1_mac_sim.launch.py; the ros container serves both robots)
# 3: a second shell in the same container
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash
```

**Container lifecycle:**

- The containers are `golem_sim_robocasa` (or `golem_sim_isaac`) and
  `golem_ros`, whichever robot runs.
- `docker_run.sh` refuses to start a container whose name is taken. Pass
  `--restart` right after the profile to replace it
  (`docker_run.sh ros --restart`), or stop the pair with
  `docker_stack.sh stop robocasa`.
- Ctrl-C in a `docker_run.sh` terminal stops and removes that container.
- Restarting the sim resets sim time to 0, so restart `golem_ros` (or at least
  its bringup) after it.
- Switching robots means stopping the running pair first: both robots share the
  container names and the DDS domain. Check the `robot:` line every wrapper
  prints.
- In the sim's foreground terminal, ENTER presses the H1-2 sim's estop. Restart
  the bringup after an estop.

**Commands (terminal 3, or `docker exec` into the `docker_stack.sh` pair):**

```bash
ros2 topic hz /lowstate                                     # the sim is publishing (about 500 Hz)
ros2 service call /lowerbody/confirm_engage std_srvs/srv/Trigger   # H1-2: start the leg policy (it holds its pre-pose until then)
ros2 topic echo --once /right_grasp_frame_pose            # the right grasp frame's measured pose, pelvis frame
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis}, pose: {position: {x: 0.40, y: -0.25, z: 0.10},
    orientation: {w: 1.0}}}, timeout: {sec: 5}}"          # H1-2: the right grasp frame to a pelvis-frame pose; the
                                                            # action is absolute: a relative move is the echoed pose plus the offset
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"   # walk (Ctrl-C: zero after 0.5 s)
```

More examples, Nav2 goals included, are in `core_ws/src/golem_bringup/common_cmds.md`
and `docs/NAVIGATION_DEMO.md`. The G1's leg node starts HOMIE and releases the
band without a confirm in the sim. Wait for its `elastic band released`. Both
robots need open floor to walk (`GOLEM_SPAWN_BACKOFF=2.0` before the sim's
command).

**Isaac (x86, H1-2 only):** `docker/scripts/docker_stack.sh up isaac`, or
`docker/scripts/docker_run.sh isaac [--headless]` in terminal 1 and
`h12_sim.launch.py` in terminal 2. Its
`/lowstate` tick counts publishes, so the leg policy never starts there (§8).

### The H1-2

```bash
# Terminal 1 — simulator (start FIRST so /clock is publishing)
docker/scripts/docker_run.sh robocasa            # or: isaac; add --headless if no display

# Terminal 2 — ROS workspace (auto colcon-builds core_ws, drops to a shell)
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup h12_sim.launch.py   # manual step — the container does NOT launch it
# variants: use_skills:=false use_rviz:=false
# As on the real robot, the legs hold their pre-pose until the operator's confirm (from
# terminal 3), and ENTER in terminal 1 presses the sim's estop (restart the bringup after):
#   ros2 service call /lowerbody/confirm_engage std_srvs/srv/Trigger

# Terminal 3 — drive skills: attach to the running ROS container
docker exec -it golem_ros /bin/bash
source /opt/ros/humble/setup.bash
source /home/code/core_ws/install/setup.bash
ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'vertical fridge handle', arm: 'right', timeout: {sec: 60, nanosec: 0}}" --feedback
```

The closed-loop check of the whole H1-2 stack in RoboCasa is
`tests/sim/test_sim_stack.sh --h12` (`tests/sim/README.md`): the robot standing
unsupported, a Nav2 goal reached by walking, `/grasp_frame_target` arm moves
while it walks, SLAM healthy throughout and `safety_node` the only `/lowcmd` publisher.
`tests/stack/run.sh` checks the arms and the legs alone.

### The G1

```bash
# Paired: the sim plus g1_sim.launch.py (the arms and HOMIE), gated on the sim's robot
docker/scripts/docker_stack.sh up robocasa --g1 --headless
docker/scripts/docker_stack.sh logs robocasa

# Or three terminals, to choose the bringup's arguments (the wrappers do not
# check the sim's robot here; golem_safety's own check is in §8)
# Terminal 1 — the sim; wait for "[golem_sim] ROS bridges up"
docker/scripts/docker_run.sh robocasa --g1 --layout 9 --style 9 --seed 42
# Terminal 2 — builds core_ws (both robots' packages), drops to a shell; no
# --g1 needed: the ros container runs either robot's bringup
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup g1_sim.launch.py     # wait for the leg node's "elastic band released"
# variants: use_rviz:=false use_hands:=false use_nav:=false use_skills:=true

# Terminal 3
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash
# the right grasp frame 5 cm above its pose at 'home' (the start-up posture), pelvis frame
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis}, pose: {position: {x: 0.3213, y: -0.1116, z: 0.1452},
     orientation: {x: 0.7071, y: 0.0, z: -0.0001, w: -0.7071}}}, timeout: {sec: 10}}"
```

Walking and navigation need the spawn backed into open floor
(`GOLEM_SPAWN_BACKOFF=2.0` before terminal 1's command); `docs/g1/walking.md`,
`navigation.md` and `exploration.md` have those flows. The closed-loop checks
are `tests/sim/test_sim_stack.sh --g1` (the same test as the H1-2's:
`tests/sim/README.md`), `tests/g1/test_sim_bringup.sh [--walk]`,
`tests/g1/test_sim_nav.sh` and `tests/g1/test_sim_explore.sh` (`tests/g1/README.md`).

### Real robot (for awareness — coordinate before touching)

H1-2: onboard PC, native (no docker): build the whole workspace, as
`launch_ros.sh` does (the G1's `dex_3` included: `golem_bringup`
exec_depends on it). The build
includes `golem_ros2_models`, which installs both robots' models from the
checkout's `CL_Assets` (its LFS meshes pulled): the H1-2's launches read the
robot description from `golem_ros2_models`, not from `CL_Assets` directly.
`export ROS_DOMAIN_ID=0`, source
`core_ws/install/setup.bash`, then
`ros2 launch golem_bringup h12_real_robot.launch.py`
(`start_position_verified:=true` only after physically verifying the robot's
pose — it gates leg commands; the policy then holds its pre-pose until
`/lowerbody/confirm_engage`). Companion desktop:
`ros2 launch golem_bringup h12_real_desktop.launch.py`. The arms start only
once `golem_safety` relays `frame_task_server`'s commands, which needs the estop
box connected: a `safety_node` that starts while `estop_node` reports a failed
connection latches until restart, and `frame_task_server` exits after
`controller.startup_timeout` (30 s) when nothing is relayed (§6).
Pre-flight, both before the first real run: measure the leg node's worst
`/lowstate` gap and its tick lag on the onboard PC (the ROS path) in a hoisted
ALMI run, and set `golem_lowerbody_rl`'s `config/h12/real.yaml`
`faults.max_state_gap` (0.25 s until then) and `faults.max_latency` (null, no
latency fault, until then) from them. In that first start, the leg node logs
`the policy may start (/lowstate's tick ran at ... s per s of the node's
clock)` only if the real `/lowstate` tick counts milliseconds of the node's
clock; if it does not, the legs stay in the pre-pose and the node logs why
(`the policy waits: /lowstate's tick is off the node's clock ...`). And replay at least 3 recorded real-robot
bags (`record_slam_bag` recordings) through `navigation.launch.py robot:=h12`
and check FAST-LIO, `level_odom` and the map. Those bags' points were recorded
with the driver's roll 180 and the IMU upright, so rotate both back to the raw
frame (180° about x) first. Keep the MID-360 unsynced (no PTP: the driver then
stamps with the host clock, so lidar and joint-state stamps share one clock),
or check that `level_odom` logs no "waiting for body->pelvis".

G1: in Unitree's debug mode, on a gantry; the procedure for entering debug
mode on our G1 is not written yet, and nobody runs a session until it is
(`docs/g1/first-session.md`). The laptop wired to the robot, in Docker:
`ROS_DOMAIN_ID=0` in `docker/.env`, `docker/scripts/docker_run.sh ros`, then
`ros2 launch golem_bringup g1_real_robot.launch.py use_hands:=false use_rviz:=false`
— the arms; the leg motors stay off. `start_position_verified:=true` adds
the leg node (`golem_lowerbody_rl`, running HOMIE), which pre-poses the legs
and holds them until `/lowerbody/confirm_engage`. Before the legs' first
session, measure the leg node's worst `/lowstate` gap and tick lag on the
laptop (the ROS path) and set `config/g1/real.yaml`'s `faults.max_state_gap`
(0.25 s, the H1-2's value) and `faults.max_latency` (null) from them: the leg
node has no latency check on the DDS source timestamp, which a ROS subscriber
on Humble cannot see, so tick lag is its only latency check. Nothing has run
on the real G1 yet; follow `docs/g1/first-session.md` step by step.

## 10. Getting-started checklist for a new agent

1. `git submodule update --init --recursive && git lfs install` (most of the
   tree is submodules; builds fail cryptically without this).
2. `cp docker/.env.example docker/.env`; set `GEMINI_API_KEY` and
   `ROS_DOMAIN_ID` (any non-zero; 0 is the real robot).
3. Place SAM3 weights at `core_ws/src/model_server/weights/sam3.pt`
   (gated HF download — see `docs/SETUP.md`). Not needed on a Mac, which runs
   no model servers; there `GEMINI_API_KEY` is not needed either.
4. `docker/scripts/docker_build.sh robocasa ros` (add `isaac` if needed; on a
   Mac, `docker/scripts/docker_build.sh` builds the arm64 images: OrbStack or
   Docker Desktop, `docs/MAC.md`).
5. Run the stack as in §9's quick reference; confirm with `ros2 topic hz /lowstate`
   (and, on x86, `ros2 action list | grep skill`) inside `golem_ros`.
6. Trigger `/skill/grasp` or the frontier explorer (§7).
7. Read first: §5's development practice and pull request rules, `docs/RUNNING.md`
   (run flows), `docker/BUILD.md` (build system), your target package's source. `docs/index.md` indexes the rest of `docs/`; the
   G1 starts at `docs/g1/index.md`.

### Common pitfalls

- **Start RoboCasa before bringup** — ROS nodes latch onto sim `/clock`; and if
  you restart the `robocasa` container, restart `golem_ros` too (sim time resets
  to 0 → TF extrapolation errors, frozen SLAM map).
- **Restart the sim containers after pulling.** The sims run the checkout's
  `golem_robocasa` and `CL_isaaclab_sim` from bind mounts, so a running sim keeps
  the code it started with. An H1-2 sim started before the H1-2 sims reported
  `mode_machine` 6 is refused: `wait_for_sim.py` stops `docker_stack.sh`, and
  `golem_safety` never engages (`engage_refused`: `/lowstate mode_machine is 0,
  expected 6`), so `frame_task_server` exits after 30 s. For Isaac, run
  `git submodule update` first: the H1-2 Isaac sim reports 6 from the current
  `CL_isaaclab_sim` pin.
- **Rebuild `custom_ros_messages` clean once after pulling the removal of `LmgSetMode`
  and `LmgSetArmGoals`.** An incremental build keeps their generated sources, and the
  package's type support library then needs symbols that no longer exist: a node that uses
  a `custom_ros_messages` interface dies on it (`marl_deploy_node` in `lmg_sim`: `undefined
  symbol: custom_ros_messages__srv__lmg_set_arm_goals__response__convert_from_py`). From the
  repo root, on every host that built it (`sudo` for files a container left root-owned):
  `rm -rf {core_ws,container_cache/sim_tests,container_cache/g1_tests,container_cache/msgs_ws}/{build,install}/custom_ros_messages core_ws/{build,install}_stack_tests/custom_ros_messages`;
  the next start rebuilds it.
- **Delete the stale installs of removed packages once after pulling.** colcon
  never removes a package that is gone from `core_ws/src`, so a workspace built
  before `golem_bringup` replaced `h12_bringup` and `g1_bringup` (and the four
  unused packages `h12_safety_layer`, `h12_ros2_controller`, `g1_safety_layer`
  and `g1_control` were deleted), or before `golem_ros2_models` replaced
  `h12_ros2_model` and `g1_description`, or before `dex_3` and `g1_homie`
  replaced `g1_dex3` and `g1_locomotion`, or before `golem_lowerbody_rl`
  replaced the leg packages `h12_lowerbody_rl` and `g1_homie`, or before
  `golem_slam`, `deploy_mjpc` and `golem_skills` replaced `h12_slam`,
  `h12_deploy_mjpc` and `h12_skills` (and `g1_navigation` was folded into
  `golem_slam` and `golem_skills`), or before MuJoCo MPC was retired
  (`deploy_mjpc` deleted), keeps their build and install directories.
  From the repo root, on every host that built the workspace (`sudo` for files
  a container left root-owned):
  `rm -rf {core_ws/build,core_ws/install,core_ws/build_stack_tests,core_ws/install_stack_tests,container_cache/g1_tests/build,container_cache/g1_tests/install,container_cache/sim_tests/build,container_cache/sim_tests/install}/{h12_bringup,g1_bringup,h12_safety_layer,h12_ros2_controller,g1_safety_layer,g1_control,h12_ros2_model,g1_description,g1_dex3,g1_locomotion,h12_slam,h12_deploy_mjpc,h12_skills,g1_navigation,h12_lowerbody_rl,g1_homie,deploy_mjpc}`.
  Until then `launch_ros.sh` (`docker_run.sh ros`, `docker_stack.sh`,
  `tests/g1`, `tests/sim`) exits before it builds, with `stale installed package '<pkg>' has
  no discovered source`, and a native workspace (the H1-2's onboard PC) keeps
  answering to the old names. The same goes for what a package that stayed no
  longer ships: an old `golem_slam` install keeps the removed
  `launch/{h12,g1}_navigation.launch.py` and `launch/h12_real_slam.launch.py` (the
  last moved to `golem_bringup`), and the removed console scripts `g1_body_to_pelvis`
  (`golem_slam`) and `livox_imu_upright` (`golem_bringup`), so `ros2 launch
  golem_slam h12_navigation.launch.py` still starts the old graph; delete those
  two packages' `build` and `install` directories and rebuild. A `--symlink-install` workspace also keeps links
  to configs deleted from the source (the G1 configs `golem_bringup` replaced, its
  MJPC configs in `config/h12/`, the H1-2's `golem_upper_ik/config/h12/debug.yaml`); `golem_upper_ik/setup.py` and
  `golem_slam/setup.py` (the filter in its `files()`) skip such dangling links, so the
  build goes on, but the dangling links stay in `build/` and `install/`. Delete the
  `debug.yaml` ones once, from the repo root (`sudo`: the containers left them
  root-owned):
  `rm -f {core_ws/build,core_ws/build_stack_tests,container_cache/g1_tests/build,container_cache/sim_tests/build}/golem_upper_ik/config/h12/debug.yaml {core_ws/install,core_ws/install_stack_tests,container_cache/g1_tests/install,container_cache/sim_tests/install}/golem_upper_ik/share/golem_upper_ik/config/h12/debug.yaml`
  (on the host every link in those trees points into the container's `/home/code`, so
  a search for dangling links there would match them all); the change
  report (`docs/superpowers/specs/2026-10-28-golem-bringup-and-g1-debug-mode/change-report.md`)
  has the G1 cleanup.
  MuJoCo MPC's retirement also leaves two things outside the workspace, both safe
  to delete: `container_cache/mjpc_build` (MJPC's build directory, several GB,
  which the `ros` container used to mount and no compose file mounts now) and
  `.git/modules/mujoco_mpc` (the removed submodule's git directory); after a pull
  an untracked `mujoco_mpc/` checkout may also remain. Nothing reads them.
- **The `ros` container ≠ bringup.** It only builds and gives you a shell.
- **Check the `robot:` line on simulator and stack runs.** `docker_run.sh robocasa|isaac`
  and `docker_stack.sh up` print the robot they selected; a `GOLEM_ROBOT` left
  in the shell or `docker/.env` switches simulator robots silently otherwise.
  Stop one robot's containers before starting the other's.
- Rebuild is incremental across container restarts (build/install are
  host-mounted); `colcon build --symlink-install` inside the container forces
  it; wipe `container_cache/msgs_ws/` for a clean message rebuild.
- 9 of the 15 `/skill/*` actions are stubs (§7) — a goal that immediately
  aborts with "not implemented" is expected, not a regression.
- Talking to the sim from the host bypasses `docker/.env`; run
  `set -a; source docker/.env; set +a` first or topics will be invisible.
- Laggy point clouds/images are usually kernel UDP buffer drops — see
  `docs/DDS_TUNING.md` (sysctls + IRQ pinning).
- Isaac's launcher accepts `--task NAME` and `--headless`; Unitree DDS reads
  `ROS_DOMAIN_ID` directly and rejects domain 0. There is no domain relay.

# Running the stack

Complete [setup](SETUP.md) first. **Domain 0 controls hardware.** Use a
dedicated nonzero `ROS_DOMAIN_ID` for simulation and run one stack per domain.
Shell exports override `docker/.env`. Verify the wrapper’s `robot:` line.
Choose paired startup or the manual flow below.

Always start containers through the provided scripts — they wire up
`docker/.env`, the DDS domain check, bind-mount pre-creation, and stable
container names.

## Paired startup

```bash
docker/scripts/docker_stack.sh up robocasa --h12 --headless
docker/scripts/docker_stack.sh logs robocasa   # Ctrl-C stops following logs
```

For restart or shutdown, choose the corresponding host command.

```bash
docker/scripts/docker_stack.sh restart robocasa --h12 --headless
docker/scripts/docker_stack.sh stop robocasa
```

Use `isaac` instead of `robocasa` for Isaac. For RoboCasa, replace `--h12` with `--g1` to run the G1 instead
of the H1-2 ([The G1](#the-g1)). `--gui` selects desktop mounts;
The G1's RViz follows GUI mode unless `GOLEM_USE_RVIZ` overrides it; the H1-2's starts
with `h12_desktop.launch.py` ([Bringup](#bringup)). The stack wrapper
prepares workspaces, starts both containers, and gates bringup on a fresh DDS
sample. Caches persist across stop/restart. Do not restart only the simulator
while ROS is using its clock. See [Docker testing](DOCKER_TESTING.md).

## The three-terminal flow

```bash
# Terminal 1 — simulator. Start FIRST so /clock is publishing before ROS nodes latch on.
docker/scripts/docker_run.sh robocasa --h12      # or: isaac --h12

# Terminal 2 — ROS workspace. Colcon-builds core_ws if stale, then drops to a shell.
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup h12_sim.launch.py  # bringup is a manual step
# The H1-2 sim runs the real robot's operator gates. The sim serves the estop box
# (ENTER in terminal 1 or in its viewer presses it; golem_safety then latches until
# you restart the bringup), and the legs hold their pre-pose until the confirm:
#   ros2 service call /control/confirm_engage std_srvs/srv/Trigger
# or Confirm engage in the GOLEM panel of RViz (terminal 3).

# Terminal 3 — the model servers, skills and RViz, in the running ROS container; open
# another such shell to drive the robot
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash
source /home/code/core_ws/install/setup.bash
ros2 launch golem_bringup h12_desktop.launch.py
```

## `docker_run.sh`

```bash
docker/scripts/docker_run.sh <isaac|robocasa|ros>          # default launcher
docker/scripts/docker_run.sh robocasa --headless           # leading flags go to the launcher
docker/scripts/docker_run.sh robocasa bash                 # shell instead
docker/scripts/docker_run.sh ros <cmd> <args>              # any command
docker/scripts/docker_run.sh robocasa --g1                 # the G1 sim (--g1/--h12 anywhere)
```

Container names are `golem_sim_robocasa`, `golem_sim_isaac`, and `golem_ros`,
for either robot.
The default launchers are `docker/scripts/launch_{robocasa,isaac,ros}.sh`.

**The single-service `ros` default is a shell.** Paired startup launches
bringup automatically. To run an initialized custom command, invoke
`docker_run.sh ros /home/code/h12_sim_scripts/launch_ros.sh <cmd> <args>`.
Existing containers require an explicit `--restart` immediately after the
service name; otherwise attach with `docker exec`. Stopping or replacing a running
container on domain 0, the real robot's, asks first, whatever domain the shell selects.

### RoboCasa

The [surface tests](https://github.com/correlllab/GOLEM/tree/main/tests/robocasa/surface)
check each robot’s ROS topics against its recorded reference. On Linux the sim
requires an NVIDIA GPU. See [Mac](MAC.md) for CPU rendering.
`GOLEM_SIM_RATE` sets the target real-time factor (default 1, `max` runs unpaced).

Scene flags are passed straight through, e.g.
`docker_run.sh robocasa --h12 --task OpenFridge --layout 1 --style 1 --seed 42`.
`--task Battery` loads the battery workcell instead of a kitchen
(`golem_robocasa/battery_env.py`; scene and objects in
`CL_Assets/mujoco_assets/battery/`); `--layout`/`--style` don't apply to it.
The robot starts hanging from an elastic band, its feet clear of the floor, and
the sim lowers it onto its feet once the leg motors are held, as the training
hoist does; `--no_band_lowering` keeps the band's anchor fixed at the waist with
the feet on the floor (`CLAUDE.md` §8). The leg node, or SPACE in the viewer,
releases it.
`--task Blank` (any case; both robots, with or without `--g1`) puts the robot
alone on a floor under a light, standing at the origin facing +x and held by
the elastic band as in a kitchen (`golem_robocasa/blank_env.py`); it refuses
`--layout` and `--style`.
`--task Blocks` (any case) closes the floor with four plain walls 2.1-3.2 m from
the robot (for the lidar) and adds a table in front of the robot with six
coloured 5 cm blocks on it, in two rows of three, at the same poses every run
(`golem_robocasa/blocks_env.py`); it has no success check and refuses
`--layout` and `--style` too. Its table top is 0.85 m high; `--task Blocks75`,
`Blocks80` and `Blocks90` (any case) are the same scene with the top at 0.75, 0.80 and
0.90 m. Each robot has its own start per table height
(`golem_robocasa/spawns.yaml`); whether its arms reach the blocks depends on it.
In a kitchen the robot always starts at its layout's place in the same file, whatever
the task, style and seed; it may have to walk to the task's fixture.

### Isaac

Uses the same wrappers. The launcher honors
`ROS_DOMAIN_ID` and communicates directly on that simulation domain; zero is
rejected. Select a task with `docker_run.sh isaac --task base --headless`.
Magpie H1-2 is the default asset, with a floating base. Start the ROS lower-body
controller to support it. Select the Inspire fixture with `--hand_type inspire`.
Use `--fix_base` only for a fixed-root bench test. `--elastic_band` (not with `--fix_base`)
hangs the floating robot from an elastic band on its torso, as the RoboCasa sims do with
`--no_band_lowering` (a fixed anchor at the waist), until
`ros2 service call /elastic_band/toggle std_srvs/srv/Trigger` releases it; a second call
enables it again. Logs go to container stdout.
The Magpie ROS gripper process starts inside the Isaac container using an
isolated Humble runtime. Its message interfaces are built into the image.

Isaac’s lidar frame differs from the H1-2 navigation configuration. Its
`/lowstate` tick counts publishes, so the leg readiness check holds the
pre-pose. Use RoboCasa for closed-loop walking and navigation.

## Bringup

Inspect the launch arguments in a sourced ROS shell with
`ros2 launch golem_bringup h12_sim.launch.py --show-args`.
The launch files live under `core_ws/src/golem_bringup/launch/{h12,g1}/`.

For sensors + SLAM/nav on the real robot with no joint commanded (no estop,
safety or IK), use `ros2 launch golem_bringup h12_real_slam.launch.py`.

A native install, such as the robot's onboard PC, does not get the Python packages of the `ros`
image. A node whose package is missing or too old stops as it starts, and the launch goes on
without it. Before a session, and after each update, build what the whole-body policy's arm
planner builds, in a sourced shell there. It starts no node and moves nothing:

```bash
python3 -c "
from golem_ompl.arm_planner import ArmPlanner
from golem_control.lifecycle.ik_config import load_ik_config
from golem_control.model.profile import load_profile
import golem_control.ros.whole_body_node
ArmPlanner(load_profile('h12'), load_ik_config('h12', 'safety_split'))
print('ok')"
```

It prints `ok`, or an error that names the missing package or the call that failed. Compare
`pip list` with [the lock file](https://github.com/correlllab/GOLEM/blob/main/docker/locks/ros-amd64.txt)
then, and install the version pinned there.

The sim bringup starts the state publishers, `estop_node` on the sim's estop box,
`safety_node` and `upper_control_node` (Pink IK) with the real robot's configs and
delays (3 s, 5 s), the RL lower-body controller and nav. `lmg_sim.launch.py` runs the
whole-body policy instead; `nav_format:=pose` runs the one that walks to poses, which has not passed the
deploy gate: on the real robot only with the gantry attached and the estop in hand.
`h12_desktop.launch.py` starts the SAM, YOLO, GraspGen
and embedding model servers, the skills node, the object memory and RViz beside either, on the sim's clock on any domain but
0; on the real robot it runs SLAM and Nav2 as well. Common arguments:

```bash
ros2 launch golem_bringup h12_sim.launch.py policy:=fame
ros2 launch golem_bringup h12_desktop.launch.py use_rviz:=false use_skills:=false
ros2 launch golem_bringup lmg_sim.launch.py load_map:=kitchen
```

Every launch that navigates starts a new map unless `load_map` names a
[saved place](https://github.com/correlllab/GOLEM/blob/main/core_ws/src/golem_slam/README.md#saved-places):
then it starts with that place's obstacles and boundary polygon, and the robot finds itself
in them.

The model servers save no pictures unless started with `model_logging:=true` or
`model_visualization:=true`; YOLO then saves some several times a second. The object memory
does keep pictures, under `~/.ros/golem_object_memory`; `use_memory:=false` turns it off.

## The agent

`h12_sim`, `lmg_sim`, `h12_real` and `lmg_real` start the agent (Claude) and its
[tool server](https://github.com/correlllab/GOLEM/blob/main/core_ws/src/golem_agent/README.md)
beside the controllers. Type to it in the GOLEM panel at the bottom of RViz.

**It moves the robot without asking, the real one too.** Keep the estop in hand. Stop motion in
the panel ends its turn and its motion; it is not an emergency stop. `agent:=none` starts neither
the agent nor the tools.

Log in once on the computer that runs the bringup, as the user that starts it:

```bash
claude          # then /login, and /exit
```

In the simulator that is inside the running `golem_ros`. The login stays in `container_cache/claude`
(under `GOLEM_CACHE_DIR` if set) for every later container; on a shared computer end it with `/logout`.
The image needs Claude and the `mcp` package. `claude --version` says whether it has them; an
older image is rebuilt with `docker/scripts/docker_build.sh ros`.

A robot's onboard PC runs without Docker. Install there, in the versions that
`docker/RosDockerfile` pins, Claude Code and `mcp`:

```bash
curl -fsSL https://claude.ai/install.sh | bash -s 2.1.358
python3 -m pip install --user -c docker/locks/ros-amd64-13.txt mcp==1.19.0   # in the checkout
```

Before the first walk with the agent on the robot, compare the controllers' timing with
`agent:=claude` and `agent:=none` on the supported robot. `agent_cpus:=` keeps the agent on CPUs
the controllers don't need.

## Worked example — grasp a fridge handle

```bash
# Terminal 1
./docker/scripts/docker_run.sh robocasa --h12 --task OpenFridge --layout 1 --style 1 --seed 42

# Terminal 2
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup h12_sim.launch.py

# Terminal 3 (inside golem_ros, workspace sourced)
ros2 launch golem_bringup h12_desktop.launch.py

# Terminal 4 (inside golem_ros, workspace sourced)
ros2 service call /control/confirm_engage std_srvs/srv/Trigger
# Wait for the robot to stand unsupported before sending arm goals.
# optional: both grasp frames to their poses at golem_control's 'home'
# (the grasp skill moves the arms to its own 'prep' posture first anyway)
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{left: {header: {frame_id: pelvis}, pose: {position: {x: 0.466, y: 0.2095, z: 0.0956},
     orientation: {w: 1.0}}},
    right: {header: {frame_id: pelvis}, pose: {position: {x: 0.466, y: -0.2095, z: 0.0956},
     orientation: {w: 1.0}}},
    timeout: {sec: 30}}"

ros2 action send_goal /skill/grasp custom_ros_messages/action/SkillGrasp \
  "{target_object: 'vertical fridge handle', arm: 'right', timeout: {sec: 60, nanosec: 0}}" \
  --feedback
```

The skills exposed by `golem_skills` are `grasp`, `place`,
`step`, `locate`, `navigate` and `frontier_explore`. Inspect endpoints with
`ros2 action list -t` and check the result of each goal before continuing.

## Real robot

**Coordinate with the operator and physically verify the starting pose before
setting `start_position_verified:=true`.** This section covers the H1-2. See
[The G1](#the-g1). Put the robot in Unitree's debug mode first, so that GOLEM is the only
software commanding it. The onboard PC runs natively, without Docker. **Start the
bringup inside `tmux` there**: a lost SSH connection ends it otherwise, and a standing
robot falls ([Stopping the real H1-2](#stopping-the-real-h1-2)). Don't press Ctrl-S in its terminal.

```bash
export ROS_DOMAIN_ID=0
source core_ws/install/setup.bash
ros2 launch golem_bringup h12_real.launch.py start_position_verified:=true
```

Build the whole workspace there, as `launch_ros.sh` does in the container: the
G1's packages included, since `golem_bringup` exec_depends on them. The build includes
`golem_ros2_models`, which installs both robots' models from the checkout's
`CL_Assets` (run `git lfs pull` in it first): the H1-2's launches read the
robot description from that package, not from `CL_Assets` directly.

Leg and arm commands are gated behind `start_position_verified:=true` (default false) —
set it only after physically verifying the robot's pose. **About 5 s after the launch it
swings both arms back and then forward to home, with no confirmation: keep clear of them,
about 0.4 m behind to 0.6 m ahead of the pelvis.** `use_arms:=false` leaves the arms limp;
the legs then hold their crouch and cannot engage. The `policy:=` policy
(default `almi`; `golem_control`'s `config/h12/robot.yaml` lists the H1-2's)
then ramps the legs to its pre-pose crouch and, once `/lowstate` has been steady
for 1 s and the arm controller commands, holds until

```bash
ros2 service call /control/confirm_engage std_srvs/srv/Trigger
```

Both hand cameras start with the onboard launch, 15 s after the head camera
(`use_hand_cameras:=false` leaves them out). The companion desktop runs
`h12_desktop.launch.py` for SLAM and Nav2, the model servers, skills and RViz. Its `start check:` lines name what the robot runs. After an estop restart it too.

**The controllers have processor cores of their own.** The onboard launch gives the leg, arm and
whole-body controllers and `golem_safety` the fast cores, and starts the drivers, the arm planner
and the agent on the slow ones; its first lines name both (`CPUs: controllers 0,1,2,3, ...`).
`controller_cpus:=2,3` picks others, `controller_cpus:=none` shares all. Programs started outside
this launch (a desktop session, NoMachine, a build) can still use the controllers' cores: close
them before a run. In the launch log a controller's process is called `taskset-<n>`; its lines still
name the node.

**SLAM and Nav2 run on the desktop**, to keep their load off the onboard computer. Give
`load_map:=<place>` to the desktop launch; places are saved on the desktop too. The default suits
`lmg_real.launch.py`; for `h12_real.launch.py` add `nav_cmd_vel_topic:=/cmd_vel`, or Nav2's
velocities reach no controller. To run them onboard instead, start the onboard launch with
`use_slam:=true` and the desktop with `use_slam:=false`: never both, as two Nav2s would command
the robot. A second one is refused at the start, unless both start within 2 s.

**Before any Nav2 goal the clocks of the two computers must agree** (no `start check: clock`
warning): the navigation stops the robot by the age of its pose, which a wrong clock hides.
Without the desktop or its cable the robot stops walking and stands.

`bag_name:=<name>` on `h12_desktop.launch.py` also records the robot's state, commands, motion
and log to `core_ws/src/golem_sys_id/bags/<name>` until Ctrl-C, without pictures or point
clouds. Nothing starts if that bag exists: give each start its own name.

### Stopping the real H1-2

**The gantry must carry the robot before you stop any of its software.** No way of stopping it
lowers a standing robot safely:

| What ends | What the robot does |
|---|---|
| The leg or whole-body controller alone (Ctrl-C, kill or crash) | It freezes: the last stiff joint targets stay active and nothing balances it, until the estop latches (the box, or a joint beyond its limits as the robot falls). With `lmg_real` that is the whole body, with `h12_real` the legs. |
| The arm controller of `h12_real` alone | Stopped with Ctrl-C, the arms and the torso joint go limp; killed, they freeze. The legs go on. |
| `golem_safety`, or the whole bringup (Ctrl-C, a closed terminal, a lost SSH connection) | Commands stop, and `golem_safety` sends no zero command. In one recording the motors held for 0.22 s, then the legs folded. Don't rely on that time. **The estop box no longer reaches the motors through GOLEM.** |
| The estop, while the bringup runs | Every motor gets zero gains: the robot goes limp at once. |

1. Stop walking, and end every skill and arm goal.
2. Tighten the gantry until it can carry the robot, the estop in hand and everybody clear. What
   the policy does with the feet off the floor is not measured.
3. Press the estop. Wait until the robot is limp.
4. Only then Ctrl-C the bringup.

If a controller ends while the robot stands, it can tip over at any moment. Keep clear, take its
weight with the gantry, then press the estop. Don't start the controller again under it: it first
drives the joints to its start pose. With the robot on the gantry, Ctrl-C the old bringup, release
the estop, check the start pose again and start the whole bringup and the desktop launch anew.

## The G1

Simulator and stack wrappers run the Unitree G1 instead of the H1-2 with `--g1`
anywhere in their arguments, or with `GOLEM_ROBOT=g1` in the shell or
`docker/.env` (`--h12` overrides that). Each prints the robot it selected
(`robot: g1`) before the DDS domain check. The robot matters where it is
inherent: which robot the sim runs, and which bringup `docker_stack.sh` starts
and which sim it waits for. Every `ros` container mounts and builds both
robots' packages (`dex_3` and `golem_control` included) and uses the default
CycloneDDS configuration (`core_ws/cyclonedds.xml`), so `docker_run.sh ros`
takes no `--g1` flag and runs both `g1_sim.launch.py` / `g1_real_robot.launch.py`
and the H1-2's launches. The G1 runs with RoboCasa only. Both
robots use the same container names and DDS topics: run one at a time.

```bash
docker/scripts/docker_stack.sh up robocasa --g1 --headless   # sim + g1_sim.launch.py
```

Alternatively, use separate terminals for the simulator and ROS.

```bash
docker/scripts/docker_run.sh robocasa --g1 --layout 9 --style 9 --seed 42
docker/scripts/docker_run.sh ros                             # builds both robots' packages
ros2 launch golem_bringup g1_sim.launch.py                   # use_nav:=true use_skills:=true ...
```

The G1 simulator starts HOMIE automatically. The band lowers the robot as
the legs and waist engage. Once startup is ready, the leg node releases the
band before starting its policy.

The paired startup refuses a simulator of the other robot on the domain; the
single-service flow does not check. **Do not start a real G1 session** until the
[debug-mode procedure](g1/first-session.md) is complete.

## Troubleshooting

- **Start RoboCasa before bringup.** If you restart the sim container, restart
  `golem_ros` too: sim time resets to 0, giving TF extrapolation errors and a
  frozen SLAM map.
- **Wrong robot or stale simulator.** Check the domain and robot selection.
  Expect `mode_machine` 6 for H1-2 and 5 for G1. After updating the checkout,
  synchronize the submodules and restart the pair. Never bypass identity checks.
- **Stale installed package.** If `launch_ros.sh` reports no discovered source,
  check that the submodules and mounts are complete first. Stop the affected
  stack. For a confirmed removal or rename, move only that package’s generated
  `build/<package>` and `install/<package>` directories outside the affected
  workspace, then rebuild. Use the same targeted cleanup for stale interfaces
  or launch files. Inspect symlinks inside the container where their paths
  resolve. Keep source files, bags and unrelated caches intact.
- **X11 / GUI:** set `XAUTHORITY` to your session's existing authorization file.
  Use `GOLEM_DISPLAY=headless` or `--headless` when no X server is available.
- **Missing topics.** Check the effective `ROS_DOMAIN_ID` in the ROS container
  and in the client shell. Host clients must use the same simulation domain.
- **Incremental builds.** Run `colcon build --symlink-install` in the workspace
  inside the ROS container, then source `install/setup.bash` in a fresh shell.
- **Laggy point clouds or images** are usually kernel UDP buffer drops — see
  [`DDS_TUNING.md`](DDS_TUNING.md).

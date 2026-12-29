# GOLEM

**G**eneralized **O**pen **L**ayered **E**mbodied **M**odules — the software
stack for the Correll Lab's Unitree humanoids: the H1-2 and, beside it, the G1
(see [The G1](#the-g1)).

Two simulators (MuJoCo/RoboCasa and Isaac Lab) and a ROS 2 Humble workspace run
in separate Docker containers sharing one DDS domain. The workspace holds the
drivers, upper-body IK, lower-body RL locomotion, a safety layer, SLAM and
navigation, perception model servers, and an LLM-callable skills layer. Sim and
real robot speak the same Unitree `rt/lowcmd` / `rt/lowstate` wire format, so
code moves between them unchanged.

## Run the H1-2 in RoboCasa

On x86 Linux with an NVIDIA GPU, complete [setup](docs/SETUP.md) first.
For Apple Silicon use the [Mac instructions](docs/MAC.md).

**Use one stack per DDS domain. Domain 0 controls hardware.** Choose an unused
simulation domain in `docker/.env` (default 1). Check for shell overrides.
From the repository root, start the simulator and ROS together.

```bash
docker/scripts/docker_stack.sh up robocasa --h12 --headless
docker/scripts/docker_stack.sh logs robocasa
```

Check for `robot: h12` and a fresh simulator sample. The legs hold their
pre-pose until confirmed. In another terminal, enter the ROS container and
confirm only when the simulated robot is ready.

```bash
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash
ros2 service call /control/confirm_engage std_srvs/srv/Trigger
```

See [Running the stack](docs/RUNNING.md) for the interactive estop, a grasp
example and troubleshooting. Stop both containers from the host before
switching robots.

```bash
docker/scripts/docker_stack.sh stop robocasa
```

## Packages

The workspace is `core_ws/src`. Both robots run the same `golem_*` packages,
each configured per robot.

| Package | What it does |
|---|---|
| `golem_bringup` | Launch files that start the whole robot, sim or real ([`CLAUDE.md`](CLAUDE.md) §6) |
| `golem_safety` | The only writer of the motor command topic: relays, clips and checks every command, latches the estop |
| `golem_control` | Unified motion control: split lower-body RL policies (ALMI, FAME, walk, HOMIE), split upper-body Pink QP IK, and whole-body MARL policy behind `/control/*` and `/grasp_frame_target` |
| `golem_ompl` | Unified upper-body (torso/waist + arms) collision-free OMPL path planner (`/plan_arm_trajectory`) |
| `golem_slam` | FAST-LIO odometry, slam_toolbox mapping and Nav2 navigation |
| `golem_skills` | The `/skill/*` actions an LLM can call (grasp, place, step, navigate, frontier exploration) |
| `golem_ros2_models` | Both robots' URDFs, meshes and self-collision models for ROS |
| `model_server` | Gemini, SAM3, GraspGenX and YOLO behind ROS services |
| `dex_3` | The G1's Dex3-1 hands |
| `golem_rviz` | The RViz panel to engage the H1-2, confirm its workspace, stop a motion and talk to the agent |
| `golem_agent` | Agent node: the robot's data, its skills, hands and Nav2 as Python calls and as MCP tools for `claude`, `agy` and `codex` |

See the [developer guide](CLAUDE.md) for package boundaries, test requirements
and shared interfaces. The RoboCasa simulator lives in `golem_robocasa/` and
the H1-2 Isaac Lab simulator in `CL_isaaclab_sim/`.

## The G1

GOLEM also runs the Unitree G1 (29 DoF, two Dex3-1 hands): its own package
(`dex_3`, the hands), the packages it shares with the H1-2 above, its models in
`CL_Assets/g1`, and a RoboCasa sim in `golem_robocasa/g1/`. The H1-2 stays the
default; `--g1` on a wrapper, or `GOLEM_ROBOT=g1`, selects the G1 (RoboCasa
only). The images are the same, and every `ros` container builds and runs both
robots' packages.

```bash
docker/scripts/docker_stack.sh up robocasa --g1       # the G1 sim and its bringup (the arms and HOMIE)
docker/scripts/docker_stack.sh logs robocasa
```

Stop the pair with `docker/scripts/docker_stack.sh stop robocasa` before
running the [G1 acceptance tests](tests/g1/README.md).
```
```

**Real G1 sessions are blocked** until the debug-mode procedure in the
[first-session checklist](docs/g1/first-session.md) is complete. Start with
[the G1 guide](docs/g1/index.md).

**Licence note.** HOMIE's walking policy in
`core_ws/src/golem_control/policies/homie/` (from
[OpenHomie](https://github.com/InternRobotics/OpenHomie)) is for
non-commercial use only. Its `LICENSE` is CC BY-NC 4.0, but OpenHomie's README
says CC BY-NC-SA 4.0, which also requires changed versions to be shared under
the same licence: treat it as CC BY-NC-SA 4.0. The packages around it
(`golem_control`, which runs it, and `dex_3`) are MIT. See the policy's
`README.md`.

## Tests

The closed-loop test runs a robot's whole stack in the RoboCasa sim: it stands
unsupported, walks to a Nav2 goal while moving its arms, keeps SLAM healthy, and
`golem_safety` stays the only `/lowcmd` writer with no estop.

```bash
tests/sim/test_sim_stack.sh --h12
tests/sim/test_sim_stack.sh --g1
```

[`tests/README.md`](tests/README.md) covers the rest: the sim unit tests, the
G1 acceptance tests and the Docker script tests. Each package's own tests run
with `colcon test` in the `ros` container.

## Layout and documentation

The repo layout is in [`CLAUDE.md`](CLAUDE.md) §2 (most of the tree is git
submodules, and large assets are Git-LFS). The user pages are in
[`docs/`](docs/index.md), and [`docker/BUILD.md`](docker/BUILD.md) covers how
the images are layered and what is pinned.

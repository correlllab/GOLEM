# GOLEM developer guide

`AGENTS.md` links to this file. Start with the development rules in §5 and the
safety constraints in §8. Check the current launch file, config and tests when
a document disagrees with the code.

## 1. Project overview

GOLEM runs two Unitree humanoids on ROS 2 Humble. The H1-2 is the default.
Both robots use RoboCasa and the same Unitree DDS command interface in
simulation and on hardware. Isaac Lab supports the H1-2 only.
Use [Linux setup](docs/SETUP.md) for x86 with NVIDIA or [Mac setup](docs/MAC.md)
for the reduced Apple Silicon simulator.

## 2. Repo layout

- `core_ws/src/` contains the ROS packages (§4). Check `git submodule status`
  for separately owned repositories. Initialize submodules recursively and
  use Git LFS for large assets.
- `CL_Assets/` supplies both robot models. RoboCasa reads them directly
  through `golem_robocasa/golem_sim.py`. Isaac uses `CL_isaaclab_sim/sim_main.py`.
- `docker/` holds images, Compose files and wrappers. Read
  [the build guide](docker/BUILD.md) before touching a Dockerfile.
- [Operator docs](docs/index.md) cover setup and operation. The
  [test index](tests/README.md) lists suites and prerequisites.
  `tools/read_lowstate.py` inspects G1 state without writing commands.

## 3. Containers and DDS

**Always use the wrappers in `docker/scripts/`. Never start images with
`docker run`.** The wrappers check the domain, prepare mounts and use stable
container names. See [startup and shutdown](docs/RUNNING.md) for commands.

| Wrapper | Use |
|---|---|
| `docker_build.sh` | Build selected profiles or all supported images. |
| `docker_stack.sh` | Start, restart, inspect logs or stop a paired simulator and ROS stack. Startup waits for a fresh sample from the selected robot. |
| `docker_run.sh` | Start one service. The `ros` profile builds both robots and opens a shell. Manual bringup skips the wrapper’s identity check. |

Apply `--g1` or `--h12` to simulator and stack wrappers only. Flags override
exported `GOLEM_ROBOT`, then `docker/.env`, then the H1-2 default. Verify the
printed robot. Stop the pair before switching robots or restarting the sim
clock. Use `--restart` immediately after a service name to replace it.

**Domain 0 controls hardware.** Simulators must refuse it. Linux ROS-only
startup requires confirmation there. Use one stack per domain, even in
simulation. Select an unused `ROS_DOMAIN_ID` (1–232, default 1). Exports
override `docker/.env`. Both robots share command types, safety inputs and
action names. A `mode_machine` check cannot identify an input’s intended robot.

### Runtime settings

- Check `docker/scripts/docker_common.sh` and `docker/.env.example` for CPU
  pinning and mount overrides. Hybrid CPUs use performance cores for RoboCasa
  and efficiency cores for ROS. Keep Isaac and hardware unpinned. Refuse
  `GOLEM_ROS_CPUSET` on domain 0. `GOLEM_CPU_PINNING=0` disables all pinning.
- Check `docker/docker-compose.yml` and its G1 and Mac overlays for the
  simulator environment. Keep the H1-2 drive model and implicit damping on
  by default. `GOLEM_H12_DRIVE_MODEL=0` selects ideal motors and
  `GOLEM_H12_IMPLICIT_KD=0` selects explicit damping, which can destabilize
  wrists. Preserve G1 motor behavior when changing either option.

## 4. Package boundaries

Start in `core_ws/src/`. Use the [package overview](README.md#packages) and
[G1 package guide](docs/g1/packages.md) to find the owning package.

| Task | Where to look |
|---|---|
| Joint slots, identity, torque limits and estop | [golem_safety](core_ws/src/golem_safety/README.md), especially `robots/` and `config/<robot>/` |
| Unified control (split legs, split upper-body Pink IK, whole-body MARL) | [golem_control](core_ws/src/golem_control/README.md) (`lower_control_node`, `upper_control_node`, `whole_body_control_node`, `joint_state_publisher`; one shared Pink QP IK solver and `/control/*` + `/grasp_frame_target` interfaces) |
| Upper-body collision-free path planning | [golem_ompl](core_ws/src/golem_ompl/README.md) (`/plan_arm_trajectory`, one unified torso/waist + arms RRTConnect planner) |
| Task orchestration, grasp synthesis and stepping | `golem_skills` (`/skill/*`, calls `golem_ompl` via `arm_planner.py` and streams poses to `/grasp_frame_target`) |
| Navigation, places, workspace bounds and lidar frames | [golem_slam](core_ws/src/golem_slam/README.md) |
| Model paths and meshes | [golem_ros2_models](core_ws/src/golem_ros2_models/README.md) |
| System identification and calibration bags | [golem_sys_id](core_ws/src/golem_sys_id/README.md) (`joint_excite` covers all 27 joints including wrists; `bags/` holds H1-2 recordings) |
| Perception and memory | [model_server](core_ws/src/model_server/README.md) and [golem_object_memory](core_ws/src/golem_object_memory/README.md) |
| Grippers and hands | `magpie_control` on H1-2 and [dex_3](core_ws/src/dex_3/README.md) on G1 |
| ROS interfaces | `custom_ros_messages` (shared with other Correll Lab robots — preserve non-GOLEM lab messages), `magpie_msgs` and `unitree_ros2` |

### Unified manipulation architecture

Keep the manipulation stack strictly layered with one interface per boundary:

1. **`golem_skills`** owns task flow, perception, grasp synthesis, stepping and
   calling the planner (`golem_skills/arm_planner.py` → `/plan_arm_trajectory`).
   It converts planned joint trajectories to pelvis grasp-frame poses via FK,
   subsamples them to bounded pose waypoints and sends them to `/grasp_frame_target`.
   Keep `golem_skills` decoupled from controller internals (no controller-specific
   planning branches).
2. **`golem_ompl`** is the sole collision-free arm/upper-body planner
   (`/plan_arm_trajectory`), running one unified upper-body (torso/waist + arms)
   direct-then-RRTConnect pipeline. Do not multiply planning modes or embed
   alternate planners inside controllers.
3. **`golem_control`** owns all three motion controllers (`lower_control_node`,
   `upper_control_node`, `whole_body_control_node`) and `joint_state_publisher`
   on one shared Pink QP IK solver (`golem_control.ik.solver.IKSolver`), one
   `ArmPipeline`, and one unified `/control/*` + `/grasp_frame_target` contract
   (`left`, `right`, `timeout`; outcomes `FAILED`, `REACHED`, `NOT_REACHED`,
   `CANCELED`). Neither arm-capable node calls `/plan_arm_trajectory` or embeds
   grasp/path planning, so skills and tools drive split and whole-body stacks
   identically.

Third-party/vendored (do not refactor): `FAST_LIO`, `livox_ros_driver2`,
`unitree_ros2`, plus the top-level `unitree_sdk2_python`,
Unitree's G1 models in `CL_Assets/g1` (kept byte-for-byte upstream; its
`README.md`), MuJoCo-LiDAR's MID-360 scan pattern in
`golem_robocasa/third_party/mujoco_lidar/` (MIT; its `README.md`), and HOMIE's policy in
`core_ws/src/golem_control/policies/homie/` (non-commercial licence, §8).

## 5. Development and review

### Scope and workflow

1. Work in one package. Coordinate before crossing package boundaries or
   expanding scope. Report unrelated findings separately. Announce shared
   interface changes and keep new shared features opt-in by default.
2. Read the package README, tests and relevant code. Run the covering test
   before editing. Start a named branch for each change. Never commit to
   `main`. Commit or push only when asked.
3. Separate mechanical refactors, renames, deletions and behavior changes.
   Update affected docs in the same change. Keep scratch output out of the
   tree. Stage by path.
4. Make submodule changes in their own repo. When authorized, commit and
   push there before advancing the parent pin. Never pin an unpushed commit.
5. Prefer one reliable default pipeline and unified interfaces over multimodal
   flags, controller-specific branches or never-set config parameters. Do not
   ship unimplemented action/service stubs or duplicate entry points; delete
   unused code and dead GOLEM-only interfaces together with their callers.

### Keep Markdown focused

- Keep `AGENTS.md` linked to `CLAUDE.md`. Edit this guide only for durable
  repo-wide rules, safety constraints or pointers. Put operator procedures
  in `docs/`, package usage in its README and test instructions beside the suite.
- Find the existing instructions before writing. Update them in place, remove
  superseded text and link from other pages. Link to configs, schemas or
  `--help` for complete option lists. Repeat a safety warning at the point of risk.
- Keep session notes, changelogs, old experiments, raw logs and benchmark
  tables out of guides. Put change history in Git and PRs. Avoid adding a
  separate Markdown report for routine work. Retain actionable
  limits, unresolved hazards, attribution and the evidence needed to reproduce
  a calibration or justify a safety constraint.
- Before deleting or moving material, check inbound links and code references.
  Review the diff for duplication and verify the affected commands and links.
  For site changes run `mkdocs build --strict` with `docs/requirements-docs.txt`.

### Package README standard

When creating or changing a package README, use these six sections in order.
Keep each answer local to the package. Link to shared setup and launch
procedures. Adapt the headings for command, build and test guides.

1. **Purpose and dependencies** — scope, supported robots and prerequisites.
2. **Build and launch** — shortest verified path, working directory and readiness check.
3. **Public interfaces** — inputs, outputs, units, frames and failure results.
4. **Configuration** — which file to edit and where to find the schema.
5. **Safety and limitations** — prerequisites for motion, fault behavior and known gaps.
6. **Testing and troubleshooting** — commands, pass criteria and recovery steps.

Check examples against code and tests before finishing. Keep algorithm
walkthroughs beside the implementation. Preserve warnings at the commands
they govern. Leave upstream docs, licences and recording provenance intact.

### Verification

Run the applicable checks before editing and again on the final code.
For shared changes run the closed-loop test on **both** robots.

| Area | Minimum checks |
|---|---|
| ROS package | Package tests from its README |
| RoboCasa | `tests/robocasa/run_in_container.sh`, `tests/robocasa/g1/run_in_container.sh`, `tests/robocasa/surface/run.sh` with `h12` and `g1`, both closed-loop tests |
| Isaac | `tests/isaaclab/run_in_container.sh`, `tests/isaaclab/run_smoke.sh` and the relevant GPU check |
| Docker or launchers | `python -m unittest discover -s tests/docker` |
| Bringup or shared robot behavior | `tests/sim/test_sim_stack.sh --h12` and `--g1` |

Report each failure and line, plus skipped checks and reasons. Reproduce
failures on `main` before calling them pre-existing. Never weaken a check to
get a pass. Explain what a changed test protected. Support performance claims
with repeated before and after measurements on the same machine and session.

### Pull requests

- Keep one concern per PR. Aim below 400 changed lines excluding tests and
  generated files. Split larger work into mechanical and behavioral changes.
- Give shared infrastructure its own PR. Name the package in the title and
  explain effects on each robot in simulation and on hardware.
- In order, give a short rationale, test/outcome table, omitted checks and
  reasons, pre-existing failures and reviewer actions.
- Open and link submodule PRs first. Merge them with a merge commit to
  preserve the pinned hash. After squash or rebase, update the pin before
  merging the parent. Never merge your own PR. Push to another author’s
  branch only when explicitly asked.

## 6. Bringup

Use `ros2 launch golem_bringup <file> --show-args` in a sourced workspace.
Read the matching file in `core_ws/src/golem_bringup/launch/{h12,g1}/`
before changing node order, flags or defaults.

| Robot | Simulation | Hardware entry points |
|---|---|---|
| H1-2 robot side | `h12_sim.launch.py` or `lmg_sim.launch.py` | `h12_real.launch.py` or `lmg_real.launch.py` onboard |
| H1-2 desktop side | `h12_desktop.launch.py` | `h12_desktop.launch.py` on the companion computer |
| G1 | `g1_sim.launch.py` | `g1_real_robot.launch.py` on the wired laptop. **Blocked pending the [debug-mode procedure](docs/g1/first-session.md).** |

- Coordinate before touching hardware. Verify the starting pose physically
  before setting `start_position_verified`. Keep the operator confirmation
  separate from that check. A real leg run requires both.
- H1-2 uses the estop box in hardware and a socket emulation in simulation.
  Allow the box to connect before safety startup. A failed connection can
  latch the estop. The sim waits for `/control/confirm_engage`.
- G1 has no estop node. The sim starts HOMIE automatically. On hardware the
  Unitree controller must be released and the robot supported. The hands
  bypass body safety. See [G1 safety](docs/g1/safety.md).
- Use `h12_real_slam.launch.py` for sensors and SLAM without joint commands.
  H1-2 FAST-LIO uses the raw upside-down MID-360 frame. Account for the
  rotation about x before interpreting lateral velocity or yaw.
- Run the whole-body `lmg_*` launches separately. They share the arm action
  and command inputs with the split controllers. Never run both together.
  Both the split stack (`h12_control`, `g1_core`) and the whole-body stack
  (`lmg_sim`, `lmg_real`) start `golem_ompl`'s `planner.launch.py` so
  `golem_skills` calls `/plan_arm_trajectory` identically on either stack.

## 7. Skills

See [commands and timeouts](core_ws/src/golem_bringup/common_cmds.md).
`SKILL_ACTIONS` in `golem_skills/golem_skills/base.py` lists only implemented
skills (`locate`, `navigate`, `frontier_explore`, `step`, `grasp`, `place`,
plus `/golem_skills/reset_memory`); never register unimplemented
stubs. Inspect each goal's result before sending the next. The separate memory
action (`/skill/retrieve_memory`) belongs to `golem_object_memory`. Enable G1
sim skills with `use_skills:=true`.

- Route planned arm moves through `golem_skills/arm_planner.py`
  (`/plan_arm_trajectory`) and send every direct or planned pose waypoint
  through `/grasp_frame_target`. Start from measured grasp frames and keep
  direct moves split into bounded steps. Preserve the live heartbeat check,
  cancellation on heartbeat loss and halt after a false beat.
- Keep the leg balance guard active during arm moves. Planned waypoints never
  count as relieving, and a recovery must never extend a hand outward. Preserve
  obstacle checks, stale-odometry and stance checks for steps, and zero
  velocity on every step exit.
- Read the robot profile in `golem_skills/robots.py` for frames and postures.
  Check the action definitions for timeouts and the relevant mixin for
  prerequisites. Keep navigation and gripper behavior distinct from arm gating.

## 8. Do-not-break rules

### Simulator interfaces

Change shared simulators only when necessary. Preserve their defaults. Keep one RoboCasa physics loop in
`golem_robocasa/golem_sim.py` and match each robot’s actual topics, frames and
DDS identity. Check both [surface references](tests/robocasa/surface/README.md)
before changing a sensor. Keep the H1-2 startup arm stages and G1 equivalents
aligned with their controller profiles. Check spawn clearance through sag and
startup, and lower the band only as the robot takes its weight.

Use [Running the stack](docs/RUNNING.md) for scene options, band behavior and
Isaac limitations. The closed-loop gates run at `GOLEM_SIM_RATE=1`. Keep robot
timers on simulation time and liveness checks on a clock that survives pauses.
Isaac’s tick counts publishes and its lidar is upright. Do not bypass leg
readiness or assume the H1-2 navigation config matches Isaac.

### Ground truth stays off by default

Keep `GOLEM_SIM_ODOM=0` and `GOLEM_SIM_EXPERIMENT=0` for normal operation
and closed-loop acceptance. Use FAST-LIO for navigation. Record test truth
inside the simulator. Only isolated experiments such as the
[Blocks suite](tests/blocks/README.md) may opt into the measurement bridge.
Never depend on simulator-only reward, success, task or truth topics in robot
code. One exception: `golem_agent`'s `get_robocasa_task` tool may read the
task's name and instruction, as words an operator could have said. Do not add
ungated truth publishers or per-step scene serialization.

### Do NOT bump the `livox_ros_driver2` submodule

Keep the driver at `13eb05e` and Livox-SDK2 at `08f523c`. They must agree
across all images. An explicitly coordinated upgrade must update both pins
together, run `tests/docker/test_source_pins.py` and verify the installed
message import in every image. Upstream `build.sh` can exit successfully
after a failed build.

```bash
python3 -c 'from livox_ros_driver2.msg import CustomMsg'
```

### Comments and documentation

- Give each Python module, class, function and method an imperative purpose
  docstring. Use a purpose line above each C++ class or function and shell
  function. State what each test proves. Add caller-relevant units, frames,
  side effects, threading and exceptions as needed.
- Within code explain non-obvious constraints and invariants. Prefix safety
  invariants with `SAFETY:`. Allowed notes are `TODO(<owner>): <what and why>`,
  a reference to a longer explanation, or `unmeasured on the real <robot>`.
- Describe current behavior. Omit change history, dates, attribution,
  status chatter, restatements and duplicated config inventories. Delete
  dead code, unused settings and dependencies. Preserve functional directives,
  licences and docstrings used at runtime.
- Document every config key, unit and allowed value in `example.yaml` or
  `example.<kind>.yaml`. Keep examples aligned with validated schemas.
  In real configs explain only the reason for a chosen value.
- Launch docstrings cover startup order and conditions. Describe every
  argument including units and allowed values. Comment each include and node.
  Give shell scripts usage, arguments, environment, exit codes and comments
  per step. Explain each Docker and Compose stage, layer and pin. Comment
  every CMake target and option.

### Motor control and faults

- **Only `golem_safety` writes `rt/lowcmd`.** Route body controllers through
  `/safety/*`. Dex3 hands write directly to `rt/dex3/<side>/cmd`.
- **Keep `/grasp_frame_target` a pure direct pose-tracking interface** shared
  identically by `golem_control`'s `upper_control_node` and
  `whole_body_control_node`. Do not reintroduce a `plan` flag or embedded
  path/grasp planners into arm controllers; keep collision-free upper-body
  planning in `golem_ompl` (`/plan_arm_trajectory`), called from `golem_skills`.
- Require matching `mode_machine` (H1-2 6, G1 5) before engagement. Preserve
  zero gains until each input’s first valid command. Check joint limits from
  the first state. By default the relay reports quiet inputs and state and
  continues. A frozen leg command cannot balance the robot. Keep the optional
  stale drive fade separate from the immediate estop and require restart
  after a fade. Validate on a supported robot before changing hardware defaults.
- Keep the estop latched until full restart. Preserve non-finite, limit,
  writer-conflict, identity, configured transport-lag and external estop
  checks. H1-2 sends its zero-gain burst then falls silent. G1 keeps writing
  zero commands. Support the robot. Never assume silence turns hardware off.
- Preserve clipping and the total-torque bound on fresh state. It does not
  protect against stale state. Consult the [safety contract](core_ws/src/golem_safety/README.md#behavior)
  before changing startup, timing, limits, writer handover or shutdown.
- Preserve the final zero-gain command of `upper_control_node` on exit and failed
  startup after first publication. The G1 waist keeps its hold.
  `whole_body_control_node` and `lower_control_node` send no last command, on
  purpose: zero gains would drop a standing robot at once. Their last stiff
  targets stay active and nothing balances the robot, so the gantry must carry it
  before any of them is stopped. Do not add a final command there. See
  [golem_control](core_ws/src/golem_control/README.md) and
  [Stopping the real H1-2](docs/RUNNING.md#stopping-the-real-h1-2).
- Keep simulation nodes on `use_sim_time`. Safety requires `sim:=true` for
  this mode. Keep heartbeat, silence watchdogs and exits independent of a
  paused simulation clock.

### Licences and build constraints

- **HOMIE's policy is non-commercial.**
  `core_ws/src/golem_control/policies/homie/` holds OpenHomie's
  pretrained policy and its code (`homie_policy.py`, `mujoco_deploy_g1.py`,
  `g1.yaml`), CC BY-NC 4.0 by its `LICENSE` (its README says CC BY-NC-SA 4.0):
  treat it as CC BY-NC-SA 4.0, unlike the MIT `golem_control` around it,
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

## 9. Run a simulator

Follow [Running the stack](docs/RUNNING.md) for paired startup, manual
bringup, the operator gates and shutdown. Use the [Mac guide](docs/MAC.md)
on Apple Silicon. Start the simulator before ROS. Restart both together
after a clock reset. See [Docker testing](docs/DOCKER_TESTING.md) for a
smoke test and [tests](tests/README.md) for acceptance checks.

## 10. Setup and troubleshooting

1. Follow [setup](docs/SETUP.md) for Git LFS, submodules, the environment
   file, weights and image builds. Preserve an existing `docker/.env` and
   keep credentials out of source control.
2. Check the selected robot and domain. In a sourced ROS shell inspect
   `ros2 topic hz /lowstate` and `ros2 action list -t` before sending goals.
3. For a missing source or an obsolete generated interface, follow
   [targeted cache cleanup](docs/RUNNING.md#troubleshooting). This applies
   to native workspaces and test installations too. Rebuild affected packages
   and source the new install in a fresh shell.
4. For dropped sensor traffic, see [DDS tuning](docs/DDS_TUNING.md).

# The Unitree G1 in GOLEM

GOLEM runs a second robot beside the H1-2: the Correll Lab's Unitree G1
(29 DoF, two Dex3-1 hands). Its own ROS 2 package is `core_ws/src/dex_3`, the Dex3-1 hands; its
legs run HOMIE's walking policy in the shared `golem_lowerbody_rl`, and navigation
and frontier exploration use the shared `golem_slam` and `golem_skills`; its
models (Unitree's URDFs, MJCFs and meshes, and a sphere-packed self-collision
model) are in `CL_Assets/g1`, installed for ROS by `golem_ros2_models` with the
H1-2's, and its RoboCasa kitchen sim is `golem_robocasa/g1/`, started through the same entry point
as the H1-2's (`golem_sim.py --g1`). The same bringup runs against the sim or
the real robot, which speaks the same Unitree DDS interface.

On the real G1 every node runs in Docker on a laptop wired to the robot.
Nothing is installed on, or run from, the robot's own computers.

## Operating limits

**Do not run a real G1 session until the [debug-mode procedure](first-session.md)
is complete.** Gains and limits still need hardware validation.

| Feature | Simulation | Hardware launch |
|---|---|---|
| Arms | Use planned grasp-frame goals. Collision spheres omit the fingers. | Requires debug mode and physical support. |
| Dex3-1 hands | Enabled by default. | Disable for the first session with `use_hands:=false`. |
| HOMIE | Starts automatically after the band releases. | Requires a verified start pose and separate confirmation. |
| Navigation | Uses the simulated MID-360. | `use_nav` defaults to true and starts the driver and navigation. This path remains unverified. |
| Frontier exploration | Opt in with `use_skills:=true`. See [known limitations](navigation.md#validation-status). | The real launch does not start the skills node. |

Perception-driven grasping and pick-and-place remain unverified on G1.
The manipulation tests use a synthetic object.

## Selecting the G1

The H1-2 is the default. The simulator and stack wrappers in `docker/scripts/`
select the G1 with `--g1` anywhere in their arguments, or with `GOLEM_ROBOT=g1`
in the shell or `docker/.env`; `--h12` selects the H1-2 again.
`docker_run.sh robocasa` and `docker_stack.sh up` print the robot they selected
(`robot: g1`) before the DDS domain check and before any container starts. The
selection picks the sim's robot, the bringup `docker_stack.sh` starts and the
sim it waits for. Every `ros` container mounts and builds both robots' packages
and uses `core_ws/cyclonedds.xml` directly, so `docker_run.sh ros` takes no
`--g1` or `--h12` flag. `CLAUDE.md` §3 has the details.

- RoboCasa only: the Isaac simulator refuses the G1.
- Both robots use the same images (`docker/scripts/docker_build.sh robocasa ros`).
- The robots share container names (`golem_ros`, `golem_sim_robocasa`), node
  names and DDS topics. Run one robot at a time on a host, and never two robot
  stacks on one DDS domain.

## Try it in the sim

Run the [G1 acceptance tests](https://github.com/correlllab/GOLEM/tree/main/tests/g1)
for arms, walking, navigation or exploration. For interactive use, choose
paired startup or the manual procedure below. Stop the pair before switching.

The sim and the bringup together, gated on a fresh `rt/lowstate` from a G1
sim:

```bash
docker/scripts/docker_stack.sh up robocasa --g1 --headless
docker/scripts/docker_stack.sh logs robocasa
docker/scripts/docker_stack.sh stop robocasa
```

### Arms by hand

To send your own arm and hand goals, start the stack in three terminals:

```bash
# terminal 1: the sim with its viewer (add --headless for none)
docker/scripts/docker_run.sh robocasa --g1 --layout 9 --style 9 --seed 42
# wait for "[golem_sim] ROS bridges up"

# terminal 2: builds core_ws (both robots' packages) if needed, then opens a shell
docker/scripts/docker_run.sh ros
ros2 launch golem_bringup g1_sim.launch.py    # options: use_rviz:=false use_hands:=false

# terminal 3
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash
# the right grasp frame 5 cm above its pose at 'home' (the start-up posture), pelvis frame
ros2 action send_goal /grasp_frame_target custom_ros_messages/action/GraspFrameTarget \
  "{right: {header: {frame_id: pelvis}, pose: {position: {x: 0.3213, y: -0.1116, z: 0.1452},
     orientation: {x: 0.7071, y: 0.0, z: -0.0001, w: -0.7071}}}, timeout: {sec: 10}}"
ros2 service call /left/hand/close std_srvs/srv/Trigger
ros2 service call /left/hand/open std_srvs/srv/Trigger
```

**What to expect:** the robot starts hanging from the sim's elastic band with
every motor off, as the real G1 starts in Unitree's debug mode. The arms move
to `home` once the stack is up. The leg node (`golem_lowerbody_rl`, running
HOMIE), which the sim bringup always starts, moves the legs to its default pose, starts its policy and
releases the band (`elastic band released` in the bringup's log); from then on
it keeps the robot standing. The goal then raises the right hand 5 cm, and the
left hand closes and opens. The goal's pose is the right grasp frame's at the
named posture `home` of `core_ws/src/golem_upper_ik/config/g1/robot.yaml`
(forward kinematics), 5 cm higher; the grasp frames sit on the Dex3-1 palms,
between thumb and fingers.

- Start the sim first. If you restart the sim, restart the `ros` container
  too, because sim time starts again at 0.
- This flow does not check that the sim on the domain is a G1 before the
  bringup starts; `docker_stack.sh` does (`docker/scripts/wait_for_sim.py`).
  `golem_safety` then engages on no `rt/lowstate` but a G1's (`mode_machine`
  5).
- These containers use host networking on the selected domain (default 1), so their DDS traffic can
  reach other machines on your network. The test scripts keep it on the host.
- The arm controller keeps the arms out of self-collision, and `golem_skills`
  plans collision-free paths with OMPL (`/plan_arm_trajectory`), as on the H1-2. Its spheres cover the Dex3-1 palms but
  not the fingers, and it keeps them 20 mm apart, as on the H1-2. `arms_down`
  rests the hands on the hips, inside the hip spheres, so a goal to it stops
  short and a planned one fails. `/grasp_frame_target` works as on the H1-2:
  its targets are absolute, in the `pelvis` frame (the frame of
  `/left_grasp_frame_pose`) whatever the IMU says, so a move 5 cm forward of the
  pelvis is the measured pose with 0.05 added to `x`, however the robot is
  turned or tilted.

## Pages

| Page | Covers |
|---|---|
| [First real session](first-session.md) | the checklist for the first session on the real G1, in Unitree's debug mode; it waits for the debug-mode procedure |
| [Safety layer](safety.md) | modes, the start-up, estops, stopping, logs |
| [Control in sim and on the robot](control-path.md) | the path of a command, and how the sim plays the robot in debug mode |
| [DDS and networking](dds.md) | domains, the guards against domain 0, the robot's network and topics |
| [Our G1](hardware.md) | our unit's details, `rt/lowstate`'s layout, open hardware questions |
| [Walking](walking.md) | HOMIE's policy on the legs, in the sim |
| [Navigation](navigation.md) | FAST_LIO, slam_toolbox and Nav2, in the sim |
| [Frontier exploration](exploration.md) | `/skill/frontier_explore`, in the sim |
| [Packages](packages.md) | the G1 packages, their READMEs and their tests |

## Licence

The packages the G1 runs (`dex_3`, `golem_lowerbody_rl` and the other shared
`golem_*` packages) are MIT. HOMIE's walking policy in
`core_ws/src/golem_lowerbody_rl/policies/homie/` is for non-commercial use only (CC BY-NC
4.0 by its `LICENSE`; treat it as CC BY-NC-SA 4.0); see its `README.md`.

# golem_ompl

Plans collision-free arm paths for the Unitree H1-2 and G1, for any arm controller: the
`arm_planner_server` node serves `/plan_arm_trajectory`
(`custom_ros_messages/srv/PlanArmTrajectory`). It imports `golem_control`'s robot model,
profile, IK solver and IK configs; every robot-specific value comes from there.

It needs Python packages that ROS does not install: OMPL's (`ompl`, in no `package.xml`) and, through
`golem_control`, Pink (`pin-pink`). The `ros` image has them at the versions of
[its lock file](../../../docker/locks/ros-amd64.txt); a native install, such as the robot's onboard PC,
needs the same: `ompl==2.0.1`, `pin-pink==4.4.0`. With one missing or too old `arm_planner_server` stops as
it starts, and every planned arm goal is refused. [Check it before a session](../../../docs/RUNNING.md#bringup).

## The service

A request carries:

- `measured`: every body joint's measured angle. It places the joints that do not plan (the
  torso or waist, the legs) and is a pose goal's first IK seed (`'current'`).
- `start`: every arm joint — or every upper-body joint (torso/waist + both arms) — at the
  caller's last command, the path's first waypoint. Naming the torso/waist joints in `start`
  includes them in planning for both pose goals and joint goals, and the response lists them
  before the arm joints. Naming only the arm joints pins the torso/waist at `measured` (e.g.
  for G1's stiff waist under HOMIE). A path from the measured angles would step the command
  down to where gravity lets the arm sag.
- `position_lower`, `position_upper`: the position range the path keeps within, one value per
  `measured` joint (the caller's clip range); both empty for the URDF's limits.
- the goal: a grasp-frame pose in the pelvis frame for each arm that moves (`left_pose`,
  `right_pose`; an empty `frame_id` keeps that arm at its start), or `goal_joints`, every joint
  of each arm that moves (plus any torso/waist joints that move when `start` includes them).
- the timing: `dt` (s of robot time between waypoints, the caller's control period),
  `frame_speed` (m/s of the planner frames; 0 for the config's `planner.moving_speed`) and
  `max_acceleration` (rad/s^2; 0 for no bound).
- the budgets, s of steady time: `ik_timeout` (each IK seed's; 0 for the config's
  `controller.timeout`) and `plan_timeout` (OMPL's search; 0 for `planner.timeout`).

The response's `trajectory` holds every arm joint (the robot's `enabled_joints`, slot order),
one point per waypoint at `index * dt`, the first at the start, the arms that do not move held
at their start; `goal` is where it ends and `ik_seed` the pose goal's seed. `outcome` is
`PLANNED`, `PLANNED_APPROXIMATE` (a pose goal out of reach, planned to the closest pose:
`left_error_m`, `left_error_rad`, `right_error_m`, `right_error_rad` and `message` give how far
each grasp frame ends from its target; `success` stays false), `NO_IK_SOLUTION` (no seed
converged and no closest attempt could be planned to: `IK failed to resolve current targets`
and each attempt's reason), `NO_PATH` (the planner's reason) or `ERROR` (a malformed request, a
robot without a self-collision model, or a planner failure), and `message` says why. The
service definition has every field's meaning, units and allowed values.

## How it plans (`golem_ompl/arm_planner.py`)

`ArmPlanner` holds one IK model and one unified upper-body planner model (`upper_joints` =
torso/waist + both arms), built at start in the config's clip range:

- The IK's. For each pose goal its reduced model keeps either `upper_joints` (when `start`
  includes the torso/waist) or `arm_joints` unfrozen, re-locked at the measured angles of the
  other joints, and `golem_control`'s `IKSolver` iterates from its seeds in turn:
  the measured pose (`'current'`), then the named configs `home`, `t_pose`,
  `arms_front_45`, in two passes (`SEED_FIRST_PASS`). A converged seed's solution is taken only
  once the planner finds a path to it; otherwise the next seed to converge is tried, and the
  last one's reason is returned once none is left. When no seed converges (the target is out
  of reach), each seed's last attempt is tried instead, least error first (the solver's
  linear error over 1 mm plus angular error over 0.01 rad), and the first the planner finds a
  path to is returned as `PLANNED_APPROXIMATE` with each arm's remaining error. These go
  through every check below, but the obstacle check keeps no clearance around the targets
  (Obstacles, step 2), so the hand never ends inside something the target's clearance
  excused. OMPL's own approximate paths stay refused: a path either reaches its goal
  configuration or fails.
- The planner's. One `ReducedJointPlanner` over `upper_joints` checks the joint limits,
  self-collision (the robot's sphere model, always following the torso/waist), the observed
  obstacles (below, when the node has obstacle topics) and any workspace bounds at every
  waypoint, and obstacles and workspace bounds between them. It runs one fixed pipeline:
  try the smoothstep-timed straight joint path first, otherwise solve with OMPL `RRTConnect`,
  simplify and shortcut, smooth with a B-spline (falling back to the collision-checked
  shortcut path if B-spline smoothing overshoots), and stretch waypoint count until no joint
  changes its velocity faster than `max_acceleration`.

**For a streamed goal.** Give the pose goal `frame_id: pelvis_stream`, the frame of a streamed
`/grasp_frame_target` goal, to plan a path whose hand poses will be streamed. The arm
controller then follows the hands alone and its solver picks the elbows, so the planned joints
are not where the arms go. `StreamPredictor` (`golem_ompl/stream_path.py`) steps the split arm
controller's own solver and limits along the path, then along the way that gives, until the arms
repeat it within 20 mm. That way passes every check above or the goal is planned again, up to 3
times a seed; when a hand gets stuck the next seed is tried. The trajectory returned is the arms'
way: send its hand poses. After 10 s no further way is looked for and the goal is refused.
It assumes that the joints follow their commands exactly and that the sender repeats
a pose while a hand is more than 10 mm or 0.05 rad behind, and it needs `dt` at the controller's
period and a start without the torso/waist. Its distance from the arms' real way is unmeasured
on the real robots.

Only the joints that move the targeted grasp frames (or the named goal joints) plan; untargeted
arms and, for arms-only requests, the torso/waist stay pinned via `active_mask`. A request in
another position range narrows both models and rebuilds the planner; the next request in the
same range reuses them.

## Obstacles (`golem_ompl/voxel_obstacles.py`)

Every plan keeps the arms clear of the latest cloud on each `obstacle_topics` topic
(`sensor_msgs/PointCloud2`, any frame TF can place in `pelvis`). For each plan the node moves
each cloud into the pelvis frame and `ObstacleChecker`:

1. drops the points on the robot: within any collision sphere's radius plus
   `self_filter_padding` (0.05 m) at the measured pose;
2. drops the points within `endpoint_clearance` (0.12 m) of either grasp frame at the start and
   at the goal, so a hand may start on, and end at, the object it grasps. A pose goal out of
   reach plans its closest attempts against a second checker that clears only the start;
3. voxelises the rest at `voxel_size` (0.04 m) within `obstacle_region` (pelvis frame,
   default x -0.6..1.4, y -1.4..1.4, z -1.2..1.4 m), one grid per topic;
4. refuses any arm pose (a waypoint, a sample between waypoints, an OMPL state) that brings an
   upper-body sphere within `obstacle_padding` (0.03 m) plus the topic's inflation of an
   obstacle point (the voxel grid pre-filters by bounding cube, then exact sphere-to-point
   Euclidean distance decides).

The failure names the link, the topic and where: `goal brings right_elbow_link within 0.030 m
of an obstacle (/octomap_point_cloud_centers) near (x, y, z) in the pelvis frame`.

A topic with no cloud yet, a cloud older than `obstacle_max_age` (2 s of robot time) or stamped
more than 1 s in the future, or one TF cannot place refuses the request (`ERROR`,
`obstacles: ...`), so a plan never runs on less than it was configured with. Nothing sees what
lies behind an obstacle or outside the sensors' view.

`planner.launch.py`'s `obstacles` argument sets the topics and their inflations,
`'<topic>=<m>,...'`, or `none`. Both default to the SLAM OctoMap's centres (inflated by half its
0.10 m resolution) and the head camera's depth points (`voxel_obstacles.DEFAULT_OBSTACLES`).
`golem_bringup`'s H1-2 bringups keep the default (`h12_control.launch.py`'s
`planner_obstacles`), the Mac's pass the OctoMap alone (no cameras), and the G1's the OctoMap
alone with `use_nav` (it has no head-camera cloud) and none without it.

## The node (`arm_planner_server`)

```bash
ros2 run golem_ompl arm_planner_server --ros-args -p robot:=h12 -p config:=safety_split
ros2 launch golem_ompl planner.launch.py robot:=g1 config:=sim_split use_sim_time:=true
```

`robot` and `config` (a `golem_control` IK config by name or path, the arm
controller's own) are required. The node builds its models, then serves the service, so the
service appearing means the planner is ready (`Planner server ready (...)`). The service runs
on a callback group of its own: one plan at a time, later requests waiting their turn, the
node's other callbacks going on. A robot without a self-collision model serves the service and
refuses every request. On SIGINT or SIGTERM the process exits at once, a plan in progress with
it (`golem_control`'s `utility.run`).

`golem_bringup` starts it alongside the arm stack: the H1-2's
`h12_control.launch.py` (with `use_frame_task`), `lmg_sim.launch.py` /
`lmg_real.launch.py`, and the G1's `g1_core.launch.py`. `golem_skills` calls
`/plan_arm_trajectory` for planned arm moves and streams the resulting
grasp-frame pose waypoints to `/grasp_frame_target`.

## Tests

```bash
docker/scripts/docker_run.sh ros --restart /home/code/h12_sim_scripts/launch_ros.sh bash -lc \
  'export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 && cd /home/code/core_ws && source install/setup.bash && colcon test --packages-select golem_ompl --event-handlers console_direct+; colcon test-result --verbose'
```

The ROS tests run on `ROS_DOMAIN_ID` 93 (`test/conftest.py`). `test_arm_planner.py` checks, on
both robots' models, that a pose goal and a joint goal give exactly the path `golem_control`'s
controller planned in process, the seed rule, the request's timing, a new position range and a
robot without a self-collision model; `test_planner_server.py` the request parsing and its
refusals, the node's responses, and the installed console script and launch file;
`test_reduced_joint_planner.py` the planner on a two- or three-joint stand-in for the robot
model: its endpoint checks, the acceleration bound, the pinned arm and the workspace bounds;
`test_voxel_obstacles.py` the voxel grid, the arm spheres, the self and endpoint filters, and
plans on both robots' models around an obstacle on the direct path and into one at the goal.

# Navigation demo — autonomous SLAM + nav2 exploration

This walks the H1-2 through a RoboCasa kitchen **autonomously**: it builds a map
with SLAM, plans collision-free paths around the furniture with nav2, and drives
itself to unexplored frontiers.

Set up the host and build the images first ([`SETUP.md`](SETUP.md)).

## What it demonstrates

- **The shared navigation graph** — `h12_sim.launch.py` runs `golem_slam`'s
  `navigation.launch.py` for the H1-2 (always included; `golem_slam`'s README
  has the details). FAST-LIO turns the Livox lidar and IMU into odometry
  (`/Odometry`) and a deskewed cloud; `self_filter` drops the robot's own body
  from it; `level_odom` publishes the gravity-aligned `odom → base_footprint`;
  OctoMap builds the 3D map and its 2D projection `/projected_map`; the cloud is
  flattened to `/converted_scan` for `slam_toolbox`, which publishes
  `map → odom`. No ground truth is used: the sim's `GOLEM_SIM_ODOM` stays off.
- **nav2** — the MPPI controller and the Smac planner plan a collision-free path
  on `/projected_map` and the live scan, then drive `/cmd_vel`.
- **Locomotion** — the lower-body controller runs ALMI (the bringup's default
  `policy:=almi`) and follows `/cmd_vel` directly (stands at zero, walks
  otherwise).
- **Frontier exploration** — the `/skill/frontier_explore` action (the
  `FrontierExploreSkill` in `golem_skills`, started by `h12_desktop.launch.py`)
  repeatedly sends the nearest unexplored frontier as a nav2 goal until
  the reachable space is mapped.

## Run it

Start the simulator and the bringup together; the stack wrapper builds the
workspace first and starts `h12_sim.launch.py` once the sim publishes:

```bash
# from the repo root; --headless when there is no display
GOLEM_CAMERAS=0 docker/scripts/docker_stack.sh up robocasa --gui
docker/scripts/docker_stack.sh logs robocasa     # wait for the leg node's "holding; the policy may start"
```

The legs hold their pre-pose until the operator's confirm, as on the real
robot (the leg node repeats the confirm call while it holds). Confirm, wait
for the leg node's "elastic band released" in the logs, then send the explorer:

```bash
docker exec -it golem_ros bash
source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash
ros2 service call /control/confirm_engage std_srvs/srv/Trigger
ros2 launch golem_bringup h12_desktop.launch.py use_model_servers:=false   # leave running; the rest in another such shell
# click the corners of the area to explore in RViz with "Publish Point", the robot inside; then
ros2 service call /workspace/confirm std_srvs/srv/Trigger
ros2 action send_goal /skill/frontier_explore custom_ros_messages/action/SkillFrontierExplore \
  "{min_frontier_cells: 6, blacklist_radius: 0.6, min_goal_distance: 0.7, goal_timeout: 120.0, timeout: {sec: 1800, nanosec: 0}}" \
  --feedback
```

The explorer refuses to walk until an operator has confirmed that
[workspace polygon](https://github.com/correlllab/GOLEM/blob/main/core_ws/src/golem_slam/README.md#workspace-polygon),
and explores inside it only.

With a display, the MuJoCo viewer shows the robot in the kitchen and RViz the
map, the costmap and the planned path. You'll see the map fill in, the costmap
mark the counters and appliances, a plan appear to each frontier, and the robot
walk to it. Unreachable frontiers are blacklisted after a timeout and the
explorer moves on; the action succeeds with
`map explored: X of N frontier goal(s) reached (A by Nav2, B seen on the way), F failed`
when no frontiers remain. It aborts with the reason when goals failed and none was reached,
when there was no goal to walk to at all, or when a goal fails or the next is due while the
workspace allows no driving.

## The env knobs

| Variable | For the nav demo | Notes |
|---|---|---|
| `GOLEM_SIM_ODOM` | unset or `0` | Leave it off: FAST-LIO's odometry already parents `pelvis`, and the sim's ground truth would give it a second parent. |
| `GOLEM_CAMERAS` | `0` | Drops the 3 RGBD renders, the heaviest per-step CPU cost; the nav demo doesn't need them. |

## A single goal (without exploration)

Set a goal in RViz with the **2D Nav Goal** tool, or send one to nav2's
`/navigate_to_pose` action, and let nav2 drive.

## How the pipeline fits together

```
MuJoCo (robocasa)                  ROS (golem_ros)
  Livox ─/livox/lidar, /livox/imu─► FAST-LIO ─/Odometry, deskewed cloud─► self_filter ─/cloud_body_filtered─┐
                                      level_odom (odom → base_footprint) ◄─────────────────────────────────┤
                                      OctoMap ─/projected_map─► nav2 costmaps ◄─────────────────────────────┤
                                      level_cloud + pointcloud_to_laserscan ─/converted_scan─► slam_toolbox ┘
                                      nav2 ─ plan ─► controller ─/cmd_vel─► lower_control_node
  rt/lowcmd ◄─────────────────────────────────────────── safety_node ◄──────────────┘  (ALMI policy)
```

## Gotchas specific to the nav demo

- **Change a sim knob with a restart of the pair.** The
  knobs are read when the container is created; `docker restart` keeps the
  old values. Restart both containers through the wrapper:
  ```bash
  GOLEM_CAMERAS=0 docker/scripts/docker_stack.sh restart robocasa --gui
  ```
  The layout is randomized each launch, so a restart also re-rolls the kitchen.
  The robot starts at the layout's place in `golem_robocasa/spawns.yaml`.
- **Restart the two containers coherently.** The sim owns `/clock`; if you restart
  it, its sim time resets to 0 and the still-running ROS side sees the clock jump
  backward (TF extrapolation errors, a frozen `0x0` SLAM map). The stack
  wrapper's `restart` replaces both.
- **Let the stance settle before commanding motion.** Send the explorer once the
  leg node has released the elastic band.
- **Some exploration goals time out.** Walking to a far frontier can exceed the
  goal timeout; the explorer blacklists it and picks another. That's expected,
  not a failure.

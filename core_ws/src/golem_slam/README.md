# golem_slam

SLAM and navigation for the H1-2 and the G1: one node graph, built by
`golem_slam/navigation_launch.py`, with each robot's values in its config
directory.

- `navigation.launch.py robot:=<robot>`: the graph on `config/<robot>/`
  (`robot` is required; `h12` or `g1`). It needs the robot's state
  (robot_state_publisher with the joint states) and the MID-360's
  `/livox/lidar` and `/livox/imu`, stamped `livox_frame`. FAST-LIO is the only
  odometry. The bringups include it: on the real H1-2 `h12_desktop.launch.py` on the
  companion computer (`use_slam`; `use_slam:=true` on the onboard launch moves it there), in
  simulation the sim's own launch, the G1's `g1_core.launch.py` with `use_nav`.
  `nav_cmd_vel_topic` (default `/cmd_vel`) is the topic Nav2's velocity
  smoother publishes on; the `lmg_*` bringups pass `/nav_cmd_vel`.

Arguments: `use_sim_time` (default false), and the files, each defaulting to
the robot's: `fast_lio_config` (`config/<robot>/fastlio.yaml`; the G1 sim
passes `config/g1/fastlio_sim.yaml`), `nav2_params_file` (`nav2.yaml`),
`octomap_params_file` (`octomap.yaml`) and `slam_params_file` (the shared
`config/slam_toolbox.yaml`).

## The graph

The same nodes, executables and remaps on every robot:

- a static identity `<lidar link> → livox_frame` (`livox_frame_tf`): the
  driver and the sims stamp the points and the IMU in the sensor's raw frame,
  which is the URDF's lidar link;
- FAST-LIO (`fast_lio`) on `fast_lio_config`;
- `body_to_pelvis`: FAST-LIO's `body` (its IMU) → `pelvis`, from the config's
  lidar-to-IMU extrinsic and the live TF from `pelvis` to `livox_frame`, so the
  pelvis follows the torso joint (H1-2) or the waist (G1);
- `self_filter`: drops the robot's own body from FAST-LIO's deskewed cloud
  (`/cloud_body_filtered`): every link's padded box, and on the H1-2 the gap
  between the gripper's fingers with a held object of about 5 cm. Whatever is
  inside, a person's fingers too, is no obstacle to Nav2 or `/skill/step`; a
  larger held object still is one. A cloud is dropped while a link lacks a TF.
  A link that has never had a TF (the G1's Dex3 finger links without a hand
  driver) is waited for `unseen_link_grace` (2 s of cloud-stamp time, default)
  after the first cloud with any TF, then skipped and logged once; a link that
  had a TF and loses it always drops the cloud;
- `level_odom`: gravity- and floor-aligned `odom`, and `odom → base_footprint`
  per FAST-LIO odometry, with `body → pelvis` at each odometry stamp; the same pose on
  `/base_pose` (`geometry_msgs/PoseStamped`, best effort) for `/skill/step`. With `load_map`
  it gives `odom` the saved place's origin (below). With `hold_floor` (H1-2; off on the G1, where it
  is untried) it keeps `odom` level and on the floor against FAST-LIO's drift, below;
- OctoMap (`/occupied_cells_vis_array`, and by z `/octomap_projected_map`);
- `floor_map`: the floor's height per 10 cm cell of `map` and the drops below it (`/floor_map`,
  `sensor_msgs/PointCloud2`, latched, 1 Hz; `kind` 0 floor, 1 assumed floor, 2 drop, 3 floor of
  the loaded place, not seen since). It follows a map that FAST-LIO tilts by a degree or two,
  and a ramp. It says how high the floor is, not that it is free. **It is no protection from a
  stair:** a drop shows only where the lidar gets points below the edge, within 3 m, and a cell
  that is not in it is unknown. Within about 1.3 m of the robot's first place nobody has seen the
  floor (`kind` 1): look yourself that nothing lies there.
  It also makes `/projected_map`, the static layer of both costmaps, from OctoMap's voxels: a
  cell is blocked by a voxel over the floor beside it (`floor_map.obstacle_min`), not over z = 0,
  and by a drop of two cells or more that three looks have shown, 1 s after the first. OctoMap
  decides as before what is there and when it is gone. Beyond 2 m from known floor, and before any
  is known, its own judgement by z stays. golem_skills' step measures
  the height of OctoMap's voxels over the same floor, but not over one from a saved place that
  nobody has seen since. Both lose an object 0.15 m high when the floor beside it was seen later
  than the object and 6 cm higher.
  Where the map tilts down, a thing whose voxel lies under OctoMap's `occupancy_min_z` stays unseen;
- `level_cloud`: the filtered cloud in `base_footprint` (`/cloud_base_filtered`),
  with stamp-exact lookups and a bounded queue instead of a TF message filter,
  which can stall while the robot walks;
- `cloud_registered_to_laserscan` (pointcloud_to_laserscan) → `/converted_scan`
  → slam_toolbox (`map → odom`);
- `dynamic_footprint`: the local costmap's footprint (`/local_costmap/footprint`,
  `geometry_msgs/Polygon`), the convex hull on the floor of `nav2.yaml`'s
  local footprint (the body, which it never shrinks below) and the padded collision
  boxes of `pipeline.yaml`'s `footprint.arm_links`, posed by TF, and of a sphere
  round each hand and what it holds (`/hand_extent/left`, `/hand_extent/right`,
  `visualization_msgs/Marker`, from `golem_skills`; until both have come every arm
  box counts 0.15 m wider). The costmap gets a new one only when the arms reach 4 cm past
  the one it has, or have been still for 1 s inside it: Humble's MPPI can compute NaN while
  its costmap takes one. The one it has goes out on `/nav_outline` at 5 Hz; while an arm link
  has no TF within 0.5 s nothing does, and Nav2 does not drive. The global costmap keeps `nav2.yaml`'s fixed
  footprint: planned paths do not change with the arms and can lead through a gap
  they do not fit through, where the robot stops;
- `workspace`: passes Nav2's velocities on while the robot's pose is fresh and the footprint
  is known and reaches no farther than `footprint.reach_max`. A velocity that is no number goes
  on as zero, and a controller that sends only such is reset. A drive that starts with an arm
  over something mapped is refused, but for one that leads away from it without a turn. It also keeps the
  polygon that bounds its driving, once confirmed (below);
- `places`: saves the octree, the floor and the polygon as a named place, when asked (below);
- Nav2's navigation half, with `behavior_server`'s `cmd_vel` remapped so every
  Nav2 command goes through the velocity smoother, which publishes on `/cmd_vel`,
  or on `nav_cmd_vel_topic` when that names another topic (the `lmg_*` bringups
  pass `/nav_cmd_vel`, which `golem_control` arbitrates with the operator's `/cmd_vel`).

## Holding the floor

FAST-LIO's height and tilt wander: by 4 to 16 cm and 0.9 to 2 degrees in seven simulated runs of
7 to 10 minutes. With `hold_floor`, `level_odom` corrects `odom → camera_init` by the floor each
0.1 s of scans shows ([floor_hold.py](golem_slam/floor_hold.py)). Unmeasured on the real robots.

- The robot's x and y in `odom` do not change: `odom` turns about the pelvis, by at most 1 cm/s and
  0.2 deg/s. The heading changes by far less than FAST-LIO's own error.
- The floor must be seen on four of eight sides, on two of them within 1.6 m, with nothing under
  it. Without such a floor nothing is corrected, and the log says so once a minute.
- A floor more than 8 cm or 2 degrees off, or more than 30 cm or 3 degrees since the start, is no
  drift: the log warns `odom is not held to the floor` and `odom` stays as it is. It goes on by
  itself once the floor is within the limits again. If the warning stays, stop driving and restart
  the bringup.
- **A ramp under 2 degrees looks like a drift and is levelled out**, and so is a floor that rises
  slowly. Use it on flat floors.
- What OctoMap and `floor_map` hold already is not moved. While the floor is held, old and new
  heights differ by the correction still open.
- It does not replace the odometry watch below, which still ends a drive when the pose runs away.

## Workspace polygon

A confirmed polygon keeps Nav2's driving inside it, goals clicked in RViz included. Until
one is confirmed Nav2 is unbounded, as it is without this node. A bringup starts with none
unless it loads a place that has one ([Saved places](#saved-places)).

1. In RViz (fixed frame `map`) add the MarkerArray `/workspace/markers`.
2. Make a draft, drawn orange, in one of two ways, or load a place:
   - click its corners in order with RViz's "Publish Point" tool;
   - stand the robot on each corner in turn and call `/workspace/save_corner`.
   `/workspace/undo` drops the last point and `/workspace/clear_draft` all of them.
3. Check it against the room, with the robot inside, and confirm it. It turns green.

```bash
ros2 service call /workspace/save_corner std_srvs/srv/Trigger
ros2 service call /workspace/confirm std_srvs/srv/Trigger   # its message says why if refused
ros2 service call /workspace/clear std_srvs/srv/Trigger     # Nav2 is unbounded again
```

`confirm` is refused while `/projected_map` has been quiet for `map_timeout` (5 s). A
confirmed polygon counts as ready in `/workspace/state` only once the planner's costmap
shows it, and not once no new map has come for 2 s.

**The node also stands between Nav2 and the legs**, with or without a polygon: every velocity
of Nav2 passes through it (`cmd_vel_unchecked` to `cmd_vel_nav`, then the velocity smoother).
Nav2 does not look at how old the robot's pose is. Once `map` -> `base_footprint` is older
than 0.5 s, because the lidar, the odometry or SLAM stopped, the node sends zero and cancels
Nav2's goals. The same drive never goes on by itself: send a new goal once the pose is back.
It does the same when no new `/projected_map` has come for 2 s, because the node that makes it
died or hangs: Nav2 would drive on with the last map.
It does the same when the program that sent the drive dies, hangs or is out of reach: `golem_skills`
and `golem_agent` sign the Nav2 goals they send with the goal's id on `/workspace/drive_sign`
(`unique_identifier_msgs/UUID`, [drive_sign.py](golem_slam/drive_sign.py)) while they run, and the
drive ends 2 s after the last sign. A goal from RViz or by hand is not signed and runs on. **An
agent that dies while a skill of its own drives does not end that skill:** the skill signs.
It stops Nav2 in the same way once the odometry has left the robot with fresh stamps
([odometry_watch.py](golem_slam/odometry_watch.py)): the base jumped or moved faster than the
robot walks, the pelvis changed its height by over 0.2 m in a second, or, while Nav2 drives, the
base went where its orders of the last 3 s cannot have led it, by more than 0.15 m and 0.1 m/s.
The robot may follow an order up to 0.7 s late, and ahead and to the side to a different degree. The
position and the map are then not trusted and **no drive is let through until
`/workspace/confirm`**, with or without a polygon. The reason is in the log and in
`/workspace/state`. Support the robot and restart the bringup, unless the scan still fits the
map in RViz. A slower drift, and a turn that is wrong alone, are not noticed. On a diagonal order
a slide of 0.3 m/s can stay unnoticed when it looks like a robot that follows only a part of it.

Walking the robot faster than 0.5 m/s by any means, Unitree's remote included, looks the same: the
state says that the position is not known. Mapping goes on, but a place saved then has no
polygon, or is refused if it would replace one that has. If the scan still fits the map, call
`/workspace/confirm` and save. Walking slower avoids it.

With the node dead nothing reaches the smoother and the legs stand. Velocities that do not
come from Nav2 are not covered.

The robot needs room: the planner keeps its centre the stop margin, 0.10 m and the
footprint's radius inside the edge (1.06 m on the H1-2 with its 0.40 m margin). When the
footprint comes nearer the edge than the stop margin, or the robot's pose in the map is
lost, the node stops the drive. Nav2 cannot then drive the robot back from the edge:
walk it in by hand, or `/workspace/clear`. Between the planner's limit and that stop Nav2
can still drive it back in: the node opens the planner's mask round the robot, towards the
inside only. Near the edge only the planner's limit and this
stop protect the footprint: the controller's own mask holds little more than the centre.

SLAM corrections move the robot's estimate and not the polygon. When
one moves the robot by more than `jump_distance` (0.3 m) or `jump_angle` (0.17 rad) at
once, the polygon turns red, Nav2's goals are canceled and `/workspace/confirm` is needed
again. A slow drift of the map is not noticed.

When Nav2 clears a costmap to recover, that costmap's mask is gone until it is read again,
a few ms later. A plan made in between can leave the polygon until the next one, a second
later; canceling at the stop margin still applies.

**The polygon does not bound motion that does not go through Nav2**: velocity commands from
a joystick or a script. `/skill/step` checks its target against the polygon before it walks
and refuses one outside, but nothing stops it at the edge on the way. It is not a safety
barrier for people. The stop margin and the jump limits are unmeasured on the real robots.

`/workspace/state` (`std_msgs/String`) carries the state at 10 Hz for other nodes, which
read it with `golem_slam.workspace.WorkspaceState` and treat a silent one as not ready.

## Saved places

A place is one named folder with OctoMap's octree of a room, the floor's heights in it and the
polygon confirmed in it. A place saved before the floor map has no heights and loads as before.
With the bringup running and the polygon green, save it, and start any later bringup in it:

```bash
ros2 run golem_slam place save kitchen               # refuses a name that exists
ros2 run golem_slam place save kitchen --overwrite   # replaces it
ros2 run golem_slam place list
ros2 launch golem_bringup lmg_sim.launch.py load_map:=kitchen   # real H1-2: on h12_desktop.launch.py
```

**Read the save's answer**: it says whether the floor and the polygon were saved too, and why if
not. A save
is refused when it would replace a place that has a polygon by one without. The services behind
the command are `/places/save` (`custom_ros_messages/srv/SavePlace`) and `/places/list`
(`std_srvs/srv/Trigger`).

Without `load_map` every bringup starts a new map. With it:

1. OctoMap starts with the saved octree, so `/projected_map`, which Nav2 plans on, and the arm
   planner's obstacles are there from the start and go on being updated. So does `floor_map` with
   the saved heights; what is seen replaces them. The place's files change only with a save.
2. `level_odom` looks for the robot in the octree with its first second of lidar, from anywhere
   in the room. **Let the robot stand still until it logs `found in the loaded map`.** While it
   logs `not found in the loaded map` there is no `odom` frame and Nav2 does not drive: the room
   is another one, has changed too much, or looks alike from two spots. Start it elsewhere.
3. The polygon comes back as a draft. On the real robot check in RViz that the scan lies on the
   map, then call `/workspace/confirm`: **until then Nav2 is unbounded.** In simulation it is
   confirmed at once.

slam_toolbox's `/map`, which `/skill/frontier_explore` explores by, starts new every time, and
slam_toolbox does not match its scans to the octree. A pose found a little wrong, or a drift
later on, therefore stays: the scan then stands beside the walls in RViz.

Places go to `places_dir`, by default `places/` in the workspace sourced (`core_ws/places`,
which outlives the container; its files belong to root), on the computer that runs the
navigation. Git ignores every place there but `lab`, the H1-2's map of the real lab
(`load_map:=lab`): copy the folder to use another place on the other computer. A save that
fails or is killed never leaves a broken place under a name. The one it was to replace stays
whole; after a kill at the last moment `place list` says that the next bringup or save puts it
back. Stopping the `place save` command does not stop the save. `golem_slam/places.py` describes
the folder's files. `place list` checks each file's checksum. The polygon carries its map's id
and is refused beside any other map.

`place.yaml` records the GOLEM commit from `$GOLEM_COMMIT`, or from the checkout when Git can
read it. The containers mount no Git folder, so without the variable it says `unknown`.

## Configs

`config/<robot>/` holds the robot's FAST-LIO config(s), its MID-360 driver
config (`MID360_config.json`, read by the real robot's driver launch), Nav2
(`nav2.yaml`), OctoMap (`octomap.yaml`) and `pipeline.yaml`, whose keys are all
required: `lidar_link` (the URDF link of the raw sensor frame), `scan`
(`min_height`, `max_height`: the scan band in m above the floor) and
`level_odom` (`min_floor_depth`, `hold_floor`), `workspace` (`stop_margin`; `max_speed`: the m/s Nav2's velocity is scaled down to, ahead and sideways together) and `footprint` (`arm_links`, `padding`: the links
and the m of padding `dynamic_footprint` widens the local footprint by; `reach_max`: the m it may reach). The H1-2's FAST-LIO extrinsic is the URDF's
`livox_link` in `livox_imu_link`; `test/test_navigation_launch.py` checks it
against the URDF. FAST-LIO keeps it fixed on both robots (`extrinsic_est_en: false`), as
`body_to_pelvis` reads the file's value, not an estimate.

## Before the first real H1-2 run

The H1-2's graph has not run on the real robot. Replay at least 3 recorded
real-robot bags through `navigation.launch.py robot:=h12` and check FAST-LIO, `level_odom` and the map. Those bags' points
were recorded with the driver's roll 180 and the IMU upright, so rotate both
back to the raw frame (180° about x) first. Keep the MID-360 unsynced (no PTP:
the driver then stamps with the host clock, so lidar and joint-state stamps
share one clock), or check that `level_odom` logs no "waiting for body->pelvis".

See [G1 navigation](../../../docs/g1/navigation.md) and
[stale installs after a package rename](../../../docs/RUNNING.md#troubleshooting).

From this package directory in a built and sourced ROS container:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest test -q
```

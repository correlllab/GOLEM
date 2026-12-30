"""
Build golem_slam's navigation graph, one for every robot (launch/navigation.launch.py).

The robot argument picks a config directory, config/<robot>/: FAST-LIO (fastlio.yaml),
Nav2 (nav2.yaml), OctoMap (octomap.yaml) and the pipeline profile (pipeline.yaml: the
lidar link, the scan's height band, level_odom's values, the fingers self_filter joins,
the arm links that widen the local costmap's footprint and the workspace's stop margin).
The nodes, their executables and remaps are the same on every robot. Nav2's velocity
smoother publishes on /cmd_vel, or on nav_cmd_vel_topic when that names another topic.

Every node starts at once, with no delays or conditions, except dynamic_footprint, which
needs arm_footprint; each waits for its inputs (TF, clouds, the map) itself. Data flows:
MID-360 -> FAST-LIO -> self_filter -> level_odom, OctoMap and level_cloud ->
pointcloud_to_laserscan -> slam_toolbox, and Nav2 on /projected_map and the
scan. The launch stops before any node starts when the robot has no config directory or
its pipeline.yaml lacks a key.

With load_map the map is not new: OctoMap starts with a saved place's octree and the workspace
node with its polygon, and level_odom finds the robot in the octree, so that odom, and with it
the map, has the place's origin. The place (golem_slam.places) is checked before any node starts.

It needs the robot's state (robot_state_publisher with joint states) from the including bringup.
"""
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from nav2_common.launch import RewrittenYaml

from golem_slam.body_to_pelvis import LIVOX_FRAME, static_transform_arguments, transform
from golem_slam import places

# Where Nav2's velocity smoother publishes unless nav_cmd_vel_topic names another
# topic: the robot's /cmd_vel, which the leg controllers walk on.
DEFAULT_NAV_CMD_VEL_TOPIC = '/cmd_vel'
# pipeline.yaml's keys, every one required.
PIPELINE_KEYS = (('lidar_link',), ('scan', 'min_height'), ('scan', 'max_height'),
                 ('level_odom', 'min_floor_depth'), ('self_filter', 'finger_pairs'),
                 ('floor_map', 'drop_max'), ('floor_map', 'slope_max_deg'),
                 ('floor_map', 'obstacle_min'), ('floor_map', 'obstacle_max'),
                 ('footprint', 'arm_links'), ('footprint', 'padding'),
                 ('workspace', 'stop_margin'), ('workspace', 'hands'))


def loaded_place(places_dir, name, robot):
    """
    Return the paths of a place's octree, polygon and floor, '' for each it has not.

    name: the place, '' for none. RuntimeError, before any node starts: the place cannot be
    used or was saved with another robot.
    """
    if not name:
        return '', '', ''
    try:
        place = places.read_place(os.path.expanduser(places_dir), name)
    except ValueError as error:
        raise RuntimeError(f'golem_slam: load_map: {error}') from None
    if place['robot'] != robot:
        raise RuntimeError(f"golem_slam: load_map: {name!r} is the {place['robot']}'s map, not "
                           f"the {robot}'s: their lidars see other heights")
    return (os.path.join(place['path'], places.OCTREE),
            os.path.join(place['path'], places.POLYGON) if place['polygon'] else '',
            os.path.join(place['path'], places.FLOOR) if place['floor'] else '')


def _config_dir():
    """Return the installed config directory."""
    return os.path.join(get_package_share_directory('golem_slam'), 'config')


def load_pipeline(path):
    """Return the pipeline profile at path, refusing one that lacks a key."""
    with open(path) as source:
        profile = yaml.safe_load(source) or {}
    for key in PIPELINE_KEYS:
        value = profile
        for part in key:
            if not isinstance(value, dict) or part not in value:
                raise RuntimeError(f'golem_slam: {path} has no {".".join(key)}')
            value = value[part]
    return profile


def local_footprint(nav2_path):
    """Return the local costmap's footprint string from a Nav2 params file; raise if absent."""
    with open(nav2_path) as source:
        params = yaml.safe_load(source) or {}
    try:
        return params['local_costmap']['local_costmap']['ros__parameters']['footprint']
    except (KeyError, TypeError):
        raise RuntimeError(f'golem_slam: {nav2_path} has no local_costmap footprint') from None


def _pipeline(context):
    """Return the graph's nodes and the Nav2 include for the robot argument."""
    robot = LaunchConfiguration('robot').perform(context)
    robot_config = os.path.join(_config_dir(), robot)
    if not robot or not os.path.isdir(robot_config):
        robots = sorted(d for d in os.listdir(_config_dir())
                        if os.path.isdir(os.path.join(_config_dir(), d)))
        raise RuntimeError(f'golem_slam: no config directory for robot {robot!r} '
                           f'(config/<robot>/ exists for {", ".join(robots)})')
    profile = load_pipeline(os.path.join(robot_config, 'pipeline.yaml'))
    use_sim_time = LaunchConfiguration('use_sim_time')
    fast_lio_config = LaunchConfiguration('fast_lio_config').perform(context)
    body_footprint = local_footprint(LaunchConfiguration('nav2_params_file').perform(context))
    arm_footprint = LaunchConfiguration('arm_footprint').perform(context).lower() == 'true'

    octree, polygon, floor = loaded_place(LaunchConfiguration('places_dir').perform(context),
                                          LaunchConfiguration('load_map').perform(context), robot)
    # SAFETY: only a simulated robot drives inside a loaded polygon without the operator's look
    # at whether the map fits the room
    confirmed = bool(polygon) and use_sim_time.perform(context).lower() == 'true'

    # The driver and the sims stamp the lidar points and the IMU 'livox_frame', the
    # raw sensor frame, which the URDF's lidar link is; this joins it to the TF tree.
    livox_frame_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='livox_frame_tf',
        arguments=static_transform_arguments(transform(), profile['lidar_link'], LIVOX_FRAME),
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )
    # LiDAR-inertial odometry: camera_init -> body, /Odometry and the deskewed
    # body-frame cloud /cloud_registered_body.
    fast_lio_node = Node(
        package='fast_lio',
        executable='fastlio_mapping',
        name='fast_lio',
        parameters=[fast_lio_config, {'use_sim_time': use_sim_time}],
        output='screen',
    )
    # FAST-LIO publishes camera_init -> body, body being its IMU on the torso; this
    # hangs the pelvis off it at the measured torso joints (golem_slam/body_to_pelvis.py).
    body_to_pelvis_node = Node(
        package='golem_slam',
        executable='body_to_pelvis',
        name='body_to_pelvis',
        parameters=[{'fastlio_config': fast_lio_config, 'lidar_frame': LIVOX_FRAME,
                     'use_sim_time': use_sim_time}],
        output='screen',
    )

    # Gravity-aligned, floor-referenced odom -> camera_init (static, computed
    # once at startup: up from the IMU while the robot stands still, floor
    # height from the floor plane in the self-filtered scan), then
    # odom -> base_footprint (pelvis on the floor, yaw only) per FAST-LIO
    # odometry. Costmap and OctoMap height bands are in odom/map, so they need
    # it; see golem_slam/level_odom.py.
    level_odom_node = Node(
        package='golem_slam',
        executable='level_odom',
        name='level_odom',
        output='screen',
        parameters=[profile['level_odom'], {'octree': octree, 'use_sim_time': use_sim_time}],
        remappings=[('imu', '/livox/imu'), ('cloud', '/cloud_body_filtered'),
                    ('odometry', '/Odometry')],
    )

    # Drops the robot's own body (URDF collision boxes posed by TF) from the
    # deskewed FAST-LIO scan, so the maps never mark the robot. Everything
    # downstream (OctoMap, costmaps, slam_toolbox's scan) reads /cloud_body_filtered.
    self_filter_node = Node(
        package='golem_slam',
        executable='self_filter',
        name='self_filter',
        output='screen',
        # ROS has no empty list of strings: [''] is none
        parameters=[{'finger_pairs': profile['self_filter']['finger_pairs'] or [''],
                     'use_sim_time': use_sim_time}],
        remappings=[
            ('cloud_in', '/cloud_registered_body'),
            ('cloud_out', '/cloud_body_filtered'),
        ],
    )

    # The scan's input in base_footprint (level and on the floor, so body sway
    # does not tilt the slice into the floor), transformed without a TF message
    # filter (golem_slam/level_cloud.py).
    level_cloud_node = Node(
        package='golem_slam',
        executable='level_cloud',
        name='level_cloud',
        parameters=[{'use_sim_time': use_sim_time}],
        remappings=[('cloud_in', '/cloud_body_filtered'),
                    ('cloud_out', '/cloud_base_filtered')],
        output='screen',
    )

    # 3D occupancy (RViz: /occupied_cells_vis_array) and its 2D projection by z, which
    # floor_map judges anew.
    octomap_node = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='screen',
        parameters=[LaunchConfiguration('octomap_params_file'),
                    {'octomap_path': octree, 'use_sim_time': use_sim_time}],
        remappings=[('cloud_in', '/cloud_body_filtered'),
                    ('projected_map', '/octomap_projected_map')],
    )

    # The floor's height per cell and the drops below it (/floor_map), and /projected_map, the
    # static layer of both Nav2 costmaps: what stands on that floor (golem_slam/floor_map.py).
    floor_map_node = Node(
        package='golem_slam',
        executable='floor_map',
        name='floor_map',
        output='screen',
        parameters=[profile['floor_map'], {'floor_file': floor, 'use_sim_time': use_sim_time}],
        remappings=[('cloud', '/cloud_body_filtered'), ('floor_map', '/floor_map'),
                    ('voxels', '/octomap_point_cloud_centers'),
                    ('octomap_projected_map', '/octomap_projected_map'),
                    ('projected_map', '/projected_map')],
    )

    # 2D scan for slam_toolbox and the local costmap obstacle layer.
    pointcloud_to_laserscan_node = Node(
        package='pointcloud_to_laserscan',
        executable='pointcloud_to_laserscan_node',
        name='cloud_registered_to_laserscan',
        output='screen',
        parameters=[
            # No target frame: level_cloud already puts /cloud_base_filtered in base_footprint.
            {'target_frame': ''},
            {'use_sim_time': use_sim_time},
            # m above the floor: clears floor returns and FAST-LIO z drift,
            # and stays below the robot's height.
            {'min_height': profile['scan']['min_height']},
            {'max_height': profile['scan']['max_height']},
            {'angle_min': -3.14159},  # rad: the MID-360's full 360 deg
            {'angle_max': 3.14159},
            {'angle_increment': 0.0087},  # rad, 0.5 deg
            # m. The self filter already removes the body; range_min only drops
            # the MID-360's near-field noise. range_max is nav2.yaml's raytrace range.
            {'range_min': 0.3},
            {'range_max': 3.0},
            {'use_inf': True},  # a beam with no return is inf, which clears the costmap
            {'scan_time': 0.0333},  # s
            {'transform_tolerance': 0.05},  # s
            {'queue_size': 20},
        ],
        remappings=[
            ('cloud_in', '/cloud_base_filtered'),
            ('scan', '/converted_scan'),
        ]
    )

    # The local costmap's footprint, widened by the arms held ahead of the body (the
    # body polygon alone during an arm goal); the global costmap keeps the fixed one
    # (golem_slam/dynamic_footprint.py). SAFETY: not started without the arms, when it would
    # only repeat nav2.yaml's polygon: in Humble every footprint message sets the costmap's
    # inscribed radius to DBL_MAX for a moment, without a lock. If MPPI reads it then, its
    # commands are NaN and the velocity smoother repeats the last one until velocity_timeout.
    # With the arms the node is needed, and so that can still happen.
    dynamic_footprint_node = Node(
        package='golem_slam',
        executable='dynamic_footprint',
        name='dynamic_footprint',
        output='screen',
        parameters=[{'body_footprint': body_footprint,
                     'arm_links': profile['footprint']['arm_links'],
                     'padding': profile['footprint']['padding'],
                     'use_sim_time': use_sim_time}],
        remappings=[('footprint', '/local_costmap/footprint')],
    )

    # Between Nav2 and its velocity smoother: stops the drive when the robot's pose is old.
    # Also the workspace polygon the operator confirms: keepout masks for both costmaps, and
    # the same stop past the stop margin. Nav2 is unbounded until then.
    workspace_node = Node(
        package='golem_slam',
        executable='workspace',
        name='workspace',
        output='screen',
        parameters=[{'polygon_file': polygon,
                     'confirmed': confirmed,
                     'footprint': ParameterValue(body_footprint, value_type=str),
                     'stop_margin': float(profile['workspace']['stop_margin']),
                     'hands': ParameterValue(yaml.safe_dump(profile['workspace']['hands']),
                                             value_type=str),
                     'use_sim_time': use_sim_time}],
    )

    # Saves the map and the confirmed polygon as a named place, on /places/save only.
    places_node = Node(
        package='golem_slam',
        executable='places',
        name='places',
        output='screen',
        parameters=[{'places_dir': LaunchConfiguration('places_dir'),
                     'robot': robot,
                     'use_sim_time': use_sim_time}],
    )

    # 2D SLAM on the scan: the map frame and map -> odom.
    slam_toolbox_node = Node(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[
            LaunchConfiguration('slam_params_file'),
            {
                # Must be level and on the floor: slam_toolbox folds its base
                # frame's height and tilt into map -> odom.
                'base_frame': 'base_footprint',
                'odom_frame': 'odom',
                'scan_topic': '/converted_scan',
                'odom_topic': '/Odometry',
                'use_sim_time': use_sim_time,
            }
        ]
    )

    # Nav2's navigation half only: slam_toolbox provides map -> odom and
    # floor_map the map (/projected_map), so no map_server or AMCL runs.
    # nav2_bringup's navigation_launch.py starts the servers under
    # lifecycle_manager_navigation with autostart.
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')
    # navigation_launch.py takes no BT argument; bt_navigator reads its tree
    # from the params file, so point that key at the installed humanoid tree.
    nav2_params = RewrittenYaml(
        source_file=LaunchConfiguration('nav2_params_file'),
        param_rewrites={'default_nav_to_pose_bt_xml': os.path.join(
            get_package_share_directory('golem_slam'), 'behavior_trees',
            'navigate_to_pose_humanoid.xml')},
        convert_types=True,
    )
    # The topic Nav2's smoothed commands go out on. Humble's navigation_launch
    # remaps the smoother's cmd_vel_smoothed onto cmd_vel; this node-scoped rule,
    # added only for another topic, comes first among the smoother's remaps and
    # rcl applies the first rule that matches.
    nav_cmd_vel_topic = LaunchConfiguration('nav_cmd_vel_topic').perform(context)
    smoother_remap = ([] if nav_cmd_vel_topic == DEFAULT_NAV_CMD_VEL_TOPIC else
                      [SetRemap(src='velocity_smoother:cmd_vel_smoothed', dst=nav_cmd_vel_topic)])
    nav2_launch = GroupAction(actions=[
        # SAFETY: the controller's and the recoveries' velocities go to the workspace node,
        # which passes them to the velocity smoother's input (cmd_vel_nav) only while the
        # robot's pose is fresh. Node-scoped, they come before navigation_launch's own remap.
        SetRemap(src='controller_server:cmd_vel', dst='cmd_vel_unchecked'),
        SetRemap(src='behavior_server:cmd_vel', dst='cmd_vel_unchecked'),
        *smoother_remap,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_bringup_dir, 'launch', 'navigation_launch.py')),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'params_file': nav2_params,
                'autostart': 'true',
                'namespace': '',
            }.items(),
        ),
    ])

    return [livox_frame_tf, fast_lio_node, body_to_pelvis_node, level_odom_node,
            self_filter_node, level_cloud_node, octomap_node, floor_map_node,
            pointcloud_to_laserscan_node,
            slam_toolbox_node, *([dynamic_footprint_node] if arm_footprint else []),
            workspace_node, places_node, nav2_launch]


def _robot_file(name):
    """Return config/<robot>/<name> for the robot argument, as a substitution."""
    return PathJoinSubstitution([_config_dir(), LaunchConfiguration('robot'), name])


def load_map_argument():
    """Return the declaration of the argument that loads a place, for the bringups too."""
    return DeclareLaunchArgument(
        'load_map', default_value='',
        description='the saved place to start in: its octree and boundary polygon (ros2 run '
                    'golem_slam place list); empty: a new map. The robot finds itself in the '
                    'octree while it stands still. The simulator confirms the polygon at once; '
                    'on the real robot confirm it once the scan fits the map')


def generate_launch_description():
    """Declare the arguments and build the graph for the robot argument's config directory."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot', description="Required. The robot, which picks golem_slam's "
                                 'config/<robot>/: a directory name there (h12 or g1)'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true to run every node on /clock (sims, bag '
                                          'replay); false on the real robot'),
        DeclareLaunchArgument('fast_lio_config', default_value=_robot_file('fastlio.yaml'),
                              description='FAST-LIO parameter file, also read by '
                                          "body_to_pelvis for the extrinsic; a sim may "
                                          'need its own (the G1 sim: fastlio_sim.yaml)'),
        DeclareLaunchArgument('nav2_params_file', default_value=_robot_file('nav2.yaml'),
                              description='Nav2 parameter file (path)'),
        DeclareLaunchArgument('octomap_params_file', default_value=_robot_file('octomap.yaml'),
                              description='octomap_server parameter file (path)'),
        DeclareLaunchArgument('slam_params_file', default_value=os.path.join(
            _config_dir(), 'slam_toolbox.yaml'),
            description='slam_toolbox parameter file (path), shared by both robots'),
        DeclareLaunchArgument('nav_cmd_vel_topic', default_value=DEFAULT_NAV_CMD_VEL_TOPIC,
                              description="topic Nav2's velocity smoother publishes on: "
                                          '/cmd_vel (default) drives the legs directly; '
                                          'another (the lmg bringups: /nav_cmd_vel) is for '
                                          'a controller that arbitrates it with /cmd_vel'),
        DeclareLaunchArgument('arm_footprint', default_value='true',
                              description="true: the local costmap's footprint is widened by "
                                          "the arms (pipeline.yaml's footprint.arm_links); "
                                          "false: nav2.yaml's body polygon, with no "
                                          'dynamic_footprint node'),
        DeclareLaunchArgument('places_dir', default_value=places.storage_dir(),
                              description='the folder of the saved places (path), which '
                                          '/places/save writes to and load_map reads'),
        load_map_argument(),
        OpaqueFunction(function=_pipeline),
    ])

"""
Test navigation.launch.py's graph, built without starting processes.

One graph on both robots: the same nodes, executables and remaps, with each
robot's differences in its config directory, config/<robot>/.
"""
import importlib
import os

import numpy as np
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from golem_ros2_models.paths import urdf_path
from launch import LaunchContext
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node, SetRemap
from launch_ros.utilities import evaluate_parameters

from golem_slam.body_to_pelvis import fastlio_extrinsic
from golem_slam import places
from golem_slam.navigation_launch import local_footprint
from urdf_chain import link_transform

ROBOTS = ('h12', 'g1')
SHARE = get_package_share_directory('golem_slam')
CONFIG = os.path.join(SHARE, 'config')
LAUNCH = os.path.join(SHARE, 'launch', 'navigation.launch.py')
# The pipeline profiles' values (config/<robot>/pipeline.yaml).
PROFILES = {
    'h12': {'lidar_link': 'livox_link', 'scan': (0.25, 1.7), 'min_floor_depth': 1.0,
            'hold_floor': True,
            'obstacle_max': 1.9, 'workspace': {'stop_margin': 0.40, 'max_speed': 0.20},
            'finger_pairs': ['lg_left_finger', 'lg_right_finger',
                             'rg_left_finger', 'rg_right_finger']},
    'g1': {'lidar_link': 'mid360_link', 'scan': (0.15, 1.3), 'min_floor_depth': 0.5,
           'hold_floor': False,
           'obstacle_max': 1.4, 'workspace': {'stop_margin': 0.5, 'max_speed': 0.30},
           'finger_pairs': []},
}


def _description():
    """Return the installed navigation.launch.py's launch description."""
    spec = importlib.util.spec_from_file_location('navigation_launch_file', LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def pipeline(robot, **overrides):
    """Return (context, actions) of navigation.launch.py with robot and overrides."""
    description = _description()
    context = LaunchContext()
    context.launch_configurations.update(robot=robot, **overrides)
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument) and \
                action.name not in context.launch_configurations:
            assert action.default_value is not None, f'{action.name} has no default'
            context.launch_configurations[action.name] = perform_substitutions(
                context, action.default_value)
    setup, = [a for a in description.entities if isinstance(a, OpaqueFunction)]
    return context, setup.execute(context)


def nodes(context, actions):
    """Return {node name: (Node, {parameter: value}, [parameter file])}."""
    result = {}
    for action in actions:
        if isinstance(action, Node):
            values, files = {}, []
            for entry in evaluate_parameters(context, action._Node__parameters):
                if isinstance(entry, dict):
                    values.update(entry)
                else:
                    files.append(str(entry))
            result[action._Node__node_name] = (action, values, files)
    return result


def _text(context, value):
    """Return a substitution's text in context."""
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def remaps(context, node):
    """Return a node's remappings as (from, to) text pairs."""
    return tuple((_text(context, a), _text(context, b)) for a, b in node._Node__remappings)


def _include_name(context, include):
    """Return the file name an include loads."""
    include.launch_description_source.get_launch_description(context)  # resolves its location
    return os.path.basename(include.launch_description_source.location)


def graph(context, actions):
    """Return the graph's shape: nodes with their remaps, scoped remaps and includes."""
    shape = set()
    for action in actions:
        if isinstance(action, Node):
            shape.add(('node', action._Node__package, action._Node__node_executable,
                       action._Node__node_name, remaps(context, action)))
        elif isinstance(action, GroupAction):
            for entity in action.get_sub_entities():
                if isinstance(entity, SetRemap):
                    shape.add(('remap', _text(context, entity._SetRemap__src),
                               _text(context, entity._SetRemap__dst)))
                elif isinstance(entity, IncludeLaunchDescription):
                    shape.add(('include', _include_name(context, entity)))
        elif isinstance(action, IncludeLaunchDescription):
            shape.add(('include', _include_name(context, action)))
    return shape


def test_robot_is_required_and_the_files_default_per_robot():
    """The launch declares exactly its arguments, and robot has no default."""
    declared = {a.name: a for a in _description().entities
                if isinstance(a, DeclareLaunchArgument)}
    assert set(declared) == {'robot', 'use_sim_time', 'fast_lio_config', 'nav2_params_file',
                             'octomap_params_file', 'slam_params_file', 'nav_cmd_vel_topic',
                             'places_dir', 'load_map'}
    assert declared['robot'].default_value is None


def test_one_graph():
    """Both robots get the same nodes, remaps and Nav2 include."""
    h12 = graph(*pipeline('h12'))
    g1 = graph(*pipeline('g1'))
    assert h12 == g1
    names = {entry[3] for entry in h12 if entry[0] == 'node'}
    assert names == {'livox_frame_tf', 'fast_lio', 'body_to_pelvis', 'level_odom',
                     'self_filter', 'level_cloud', 'octomap_server', 'floor_map',
                     'cloud_registered_to_laserscan', 'slam_toolbox', 'dynamic_footprint',
                     'workspace', 'places'}
    # Everything Nav2 drives with goes to the workspace node first.
    for server in ('controller_server', 'behavior_server'):
        assert ('remap', f'{server}:cmd_vel', 'cmd_vel_unchecked') in h12
    assert ('include', 'navigation_launch.py') in h12


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_floor_map_has_octomaps_grid_and_cloud(robot):
    """Its cells are those of OctoMap's voxels, from the same points."""
    context, actions = pipeline(robot)
    graph_nodes = nodes(context, actions)
    node, values, _ = graph_nodes['floor_map']
    with open(os.path.join(CONFIG, robot, 'octomap.yaml')) as source:
        octomap = yaml.safe_load(source)['octomap_server']['ros__parameters']
    assert octomap['resolution'] == 0.1   # FloorMapNode's cell
    assert values['obstacle_max'] == octomap['occupancy_max_z']
    assert ('cloud', '/cloud_body_filtered') in remaps(context, node)
    # one publisher of what Nav2 plans on
    assert ('projected_map', '/octomap_projected_map') in remaps(
        context, graph_nodes['octomap_server'][0])
    assert ('projected_map', '/projected_map') in remaps(context, node)


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_workspace_bounds_both_costmaps_and_starts_unconfirmed(robot):
    """The node has the local footprint and the margin, and both costmaps filter on its masks."""
    context, actions = pipeline(robot)
    _, values, _ = nodes(context, actions)['workspace']
    nav2 = os.path.join(CONFIG, robot, 'nav2.yaml')
    assert values['footprint'] == local_footprint(nav2)
    assert values['confirmed'] is False
    assert values['stop_margin'] > 0.0
    assert values['max_speed'] > 0.0
    with open(os.path.join(CONFIG, robot, 'pipeline.yaml')) as source:
        footprint = yaml.safe_load(source)['footprint']
    assert all(values[k] == footprint[k] for k in ('reach_max', 'arms_tucked'))
    with open(nav2) as source:
        params = yaml.safe_load(source)
    for name in ('global', 'local'):
        costmap = params[f'{name}_costmap'][f'{name}_costmap']['ros__parameters']
        assert costmap['filters'] == ['keepout_filter']
        assert costmap['keepout_filter']['filter_info_topic'] == f'/workspace/{name}_keepout_info'


def _place(root, robot='h12', polygon=True):
    """Save an empty place 'kitchen' of `robot` in root, with a square polygon or none."""
    with places.new_place(str(root), 'kitchen') as (folder, map_id):
        with open(os.path.join(folder, places.OCTREE), 'w') as target:
            target.write('x')
        if polygon:
            places.write_polygon(folder, map_id, [(-3, -3), (3, -3), (3, 3), (-3, 3)])
        places.finish_place(folder, map_id, 'kitchen', robot)
    return str(root / 'kitchen')


def test_the_map_starts_empty_by_default():
    """Without load_map nothing is loaded, whatever places there are, and no polygon waits."""
    ns = nodes(*pipeline('h12'))
    assert ns['octomap_server'][1]['octomap_path'] == '' == ns['level_odom'][1]['octree']
    assert ns['workspace'][1]['polygon_file'] == '' and ns['workspace'][1]['confirmed'] is False


@pytest.mark.parametrize('sim, polygon', [('true', True), ('false', True), ('true', False)])
def test_load_map_starts_from_the_places_octree_and_polygon(tmp_path, sim, polygon):
    """
    One octree reaches OctoMap and level_odom; only a simulator confirms the polygon.

    SAFETY: on the real robot nobody has yet seen whether the map fits the room.
    """
    path = _place(tmp_path, polygon=polygon)
    ns = nodes(*pipeline('h12', load_map='kitchen', places_dir=str(tmp_path), use_sim_time=sim))
    assert ns['octomap_server'][1]['octomap_path'] == f'{path}/octree.ot'
    assert ns['level_odom'][1]['octree'] == f'{path}/octree.ot'
    assert ns['workspace'][1]['polygon_file'] == (f'{path}/polygon.yaml' if polygon else '')
    assert ns['workspace'][1]['confirmed'] is (sim == 'true' and polygon)
    assert ns['floor_map'][1]['floor_file'] == '', 'a place saved before the floor map'


def test_load_map_starts_the_floor_map_from_the_places_floor(tmp_path):
    """The heights saved with a place reach floor_map; without load_map none do."""
    with places.new_place(str(tmp_path), 'hall') as (folder, map_id):
        with open(os.path.join(folder, places.OCTREE), 'wb') as octree:
            octree.write(b'tree')
        places.write_floor(folder, [[0.05, 0.05, 0.01]])
        places.finish_place(folder, map_id, 'hall', 'h12')
    ns = nodes(*pipeline('h12', load_map='hall', places_dir=str(tmp_path)))
    assert ns['floor_map'][1]['floor_file'] == f'{tmp_path}/hall/floor.npz'
    ns = nodes(*pipeline('h12', places_dir=str(tmp_path)))
    assert ns['floor_map'][1]['floor_file'] == ''


@pytest.mark.parametrize('robot, name, said', [
    ('h12', 'hall', 'no place'), ('h12', '../x', 'not a place name'), ('g1', 'kitchen', "h12's")])
def test_a_map_that_cannot_be_loaded_starts_nothing(tmp_path, robot, name, said):
    """A missing place and another robot's map stop the launch before any node."""
    _place(tmp_path)
    with pytest.raises(RuntimeError, match=said):
        pipeline(robot, places_dir=str(tmp_path), load_map=name)


def test_the_scan_reads_the_level_cloud():
    """The scan reads level_cloud's base_footprint cloud with no target frame of its own."""
    for robot in ROBOTS:
        context, actions = pipeline(robot)
        ns = nodes(context, actions)
        scan, values, _ = ns['cloud_registered_to_laserscan']
        assert values['target_frame'] == ''
        assert ('cloud_in', '/cloud_base_filtered') in remaps(context, scan)
        level_cloud = remaps(context, ns['level_cloud'][0])
        assert ('cloud_in', '/cloud_body_filtered') in level_cloud
        assert ('cloud_out', '/cloud_base_filtered') in level_cloud
        assert (values['range_min'], values['range_max']) == (0.3, 3.0)


@pytest.mark.parametrize('robot', ROBOTS)
def test_profiles_drive_the_differences(robot):
    """The robot's pipeline profile and config files set what differs between robots."""
    profile = PROFILES[robot]
    with open(os.path.join(CONFIG, robot, 'pipeline.yaml')) as f:
        loaded = yaml.safe_load(f)
    assert {k: v for k, v in loaded.items() if k != 'footprint'} == {
        'lidar_link': profile['lidar_link'],
        'scan': dict(zip(('min_height', 'max_height'), profile['scan'])),
        'level_odom': {'min_floor_depth': profile['min_floor_depth'],
                       'hold_floor': profile['hold_floor']},
        'self_filter': {'finger_pairs': profile['finger_pairs']},
        'floor_map': {'drop_max': 0.08, 'slope_max_deg': 8.0, 'obstacle_min': 0.09,
                      'obstacle_max': profile['obstacle_max']},
        'workspace': profile['workspace'],
    }
    context, actions = pipeline(robot)
    ns = nodes(context, actions)
    scan = ns['cloud_registered_to_laserscan'][1]
    assert (scan['min_height'], scan['max_height']) == profile['scan']
    assert ns['level_odom'][1]['min_floor_depth'] == profile['min_floor_depth']
    assert list(ns['self_filter'][1]['finger_pairs']) == (profile['finger_pairs'] or [''])
    assert 'dynamic_base_transform' not in ns['level_odom'][1]
    # The driver and both sims stamp the lidar and IMU livox_frame, the raw frame of
    # the URDF's lidar link.
    frame_tf = ns['livox_frame_tf'][0]
    assert list(frame_tf._Node__arguments[-4:]) == [
        '--frame-id', profile['lidar_link'], '--child-frame-id', 'livox_frame']
    fast_lio = os.path.join(CONFIG, robot, 'fastlio.yaml')
    assert ns['fast_lio'][2] == [fast_lio]
    assert ns['body_to_pelvis'][1]['fastlio_config'] == fast_lio
    assert ns['body_to_pelvis'][1]['lidar_frame'] == 'livox_frame'
    assert ns['octomap_server'][2] == [os.path.join(CONFIG, robot, 'octomap.yaml')]
    assert ns['slam_toolbox'][2] == [os.path.join(CONFIG, 'slam_toolbox.yaml')]
    assert context.launch_configurations['nav2_params_file'] == os.path.join(
        CONFIG, robot, 'nav2.yaml')
    # The footprint node starts from the local costmap's own footprint and feeds it back.
    footprint, values, _ = ns['dynamic_footprint']
    assert values['body_footprint'] == local_footprint(os.path.join(CONFIG, robot, 'nav2.yaml'))
    assert list(values['arm_links']) == loaded['footprint']['arm_links']
    assert values['padding'] == loaded['footprint']['padding']
    assert ('footprint', '/local_costmap/footprint') in remaps(context, footprint)


@pytest.mark.parametrize('robot', ROBOTS)
def test_a_stale_nav2_command_ends_within_half_a_second(robot):
    """
    The smoother repeats its last command for at most 0.5 s, and rides out slow control cycles.

    The longest gaps between Nav2's commands recorded on the real H1-2 are 0.15 s while it
    walks (coop150k_walk_ankleoffsets_2026-11-24_1433) and 0.29 s while it stands
    (mid360v2_deploy).
    """
    with open(os.path.join(CONFIG, robot, 'nav2.yaml')) as f:
        smoother = yaml.safe_load(f)['velocity_smoother']['ros__parameters']
    assert 0.3 < smoother['velocity_timeout'] <= 0.5


@pytest.mark.parametrize('robot', ROBOTS)
def test_nav2_checks_the_whole_outline_against_obstacles(robot):
    """
    The local costmap's inflation reaches as far as the outline may with the arms.

    MPPI's ObstaclesCritic skips the footprint wherever the robot's centre has no cost, so with
    a smaller radius it drives a corner into an obstacle the costmap holds. The critic reads
    that costmap's cost back as a distance, so its two inflation values must be the costmap's.
    """
    padding = 0.01  # Nav2's default footprint_padding
    with open(os.path.join(CONFIG, robot, 'nav2.yaml')) as f:
        config = yaml.safe_load(f)
    with open(os.path.join(CONFIG, robot, 'pipeline.yaml')) as f:
        reach_max = yaml.safe_load(f)['footprint']['reach_max']
    costmap = config['local_costmap']['local_costmap']['ros__parameters']
    inflation = costmap['inflation_layer']
    body = np.linalg.norm(yaml.safe_load(costmap['footprint']), axis=1).max()
    assert body < reach_max <= inflation['inflation_radius'] - padding
    critic = config['controller_server']['ros__parameters']['FollowPath']['ObstaclesCritic']
    for key in ('inflation_radius', 'cost_scaling_factor'):
        assert critic[key] == inflation[key]


def test_the_h12_outline_covers_the_grippers_at_home():
    """
    Both costmaps' outline holds both grippers while the arms are at home.

    Nav2 keeps only what is inside the outline away from obstacles, and the grippers reach
    furthest, 1.05 to 1.13 m high. Their farthest points ahead and aside, m in base_footprint,
    are h1_2_magpie.xml's with every joint at 0. The margin is for the pelvis' tilt while it
    walks, which took them to 0.486 m ahead and 0.326 m aside (99th percentile in the sim).
    """
    points = [(x, side * y) for x, y in ((0.484, 0.269), (0.402, 0.316)) for side in (1, -1)]
    with open(os.path.join(CONFIG, 'h12', 'nav2.yaml')) as f:
        config = yaml.safe_load(f)
    for costmap in ('global_costmap', 'local_costmap'):
        corners = np.array(yaml.safe_load(
            config[costmap][costmap]['ros__parameters']['footprint']))
        edges = np.roll(corners, -1, axis=0) - corners
        for point in points:
            to = np.array(point) - corners
            # clockwise corners: a point inside lies to the right of every edge
            inside = (edges[:, 1] * to[:, 0] - edges[:, 0] * to[:, 1]) / np.linalg.norm(
                edges, axis=1)
            assert inside.min() >= 0.005


def test_the_h12_local_costmap_is_in_the_static_maps_frame():
    """
    The H1-2's local costmap and its recoveries are in the frame of /projected_map.

    Humble's static layer clears the footprint in the map's grid at the pose it has in the
    costmap's frame. In odom that left a counter under the footprint, and Nav2 stood still.
    """
    with open(os.path.join(CONFIG, 'h12', 'nav2.yaml')) as f:
        config = yaml.safe_load(f)
    assert config['local_costmap']['local_costmap']['ros__parameters']['global_frame'] == 'map'
    assert config['behavior_server']['ros__parameters']['global_frame'] == 'map'


def test_the_h12_local_costmap_has_the_static_maps_cells():
    """
    The H1-2's local costmap has the cells of /projected_map, which floor_map publishes.

    The static layer clears the footprint in the map's cells and MPPI checks it in the costmap's.
    With 0.05 m cells under a 0.10 m map, cells on the footprint's edge stayed solid, and a robot
    touching furniture stood there until its goal failed.
    """
    with open(os.path.join(CONFIG, 'h12', 'nav2.yaml')) as f:
        costmap = yaml.safe_load(f)['local_costmap']['local_costmap']['ros__parameters']
    with open(os.path.join(CONFIG, 'h12', 'octomap.yaml')) as f:
        octomap = yaml.safe_load(f)['octomap_server']['ros__parameters']
    assert costmap['resolution'] == octomap['resolution']


@pytest.mark.parametrize('robot', ROBOTS)
def test_the_controller_waits_when_the_scans_stop(robot):
    """The local costmap counts as old 0.5 s after the last scan; Nav2's default is never."""
    with open(os.path.join(CONFIG, robot, 'nav2.yaml')) as f:
        costmap = yaml.safe_load(f)['local_costmap']['local_costmap']['ros__parameters']
    assert costmap['obstacle_layer']['scan']['expected_update_rate'] == 0.5


def test_nav2_publishes_on_cmd_vel_unless_told_otherwise():
    """
    Nav2 publishes on /cmd_vel by default, and on nav_cmd_vel_topic when given.

    By default the smoother keeps navigation_launch's own remap (no rule of
    ours); nav_cmd_vel_topic adds the one rule that moves it, on both robots.
    """
    for robot in ROBOTS:
        default = graph(*pipeline(robot))
        assert not [entry for entry in default
                    if entry[0] == 'remap' and entry[1].startswith('velocity_smoother')]
        moved = graph(*pipeline(robot, nav_cmd_vel_topic='/nav_cmd_vel'))
        assert ('remap', 'velocity_smoother:cmd_vel_smoothed', '/nav_cmd_vel') in moved
        assert moved - default == {('remap', 'velocity_smoother:cmd_vel_smoothed', '/nav_cmd_vel')}


def test_the_arguments_override_the_profile_files():
    """fast_lio_config reaches every node that reads it, and use_sim_time every node."""
    sim = os.path.join(CONFIG, 'g1', 'fastlio_sim.yaml')
    ns = nodes(*pipeline('g1', fast_lio_config=sim, use_sim_time='true'))
    assert ns['fast_lio'][2] == [sim]
    assert ns['body_to_pelvis'][1]['fastlio_config'] == sim
    for name, (_, values, _) in ns.items():
        assert values['use_sim_time'] is True, name


def test_a_robot_without_a_config_directory_is_refused():
    """A robot with no config directory stops the launch."""
    with pytest.raises(RuntimeError, match="no config directory for robot 'h1'"):
        pipeline('h1')


def test_a_profile_missing_a_key_is_refused(tmp_path):
    """A pipeline profile without one of its keys stops the launch, naming the key."""
    from golem_slam.navigation_launch import load_pipeline
    path = tmp_path / 'pipeline.yaml'
    path.write_text('lidar_link: livox_link\nscan: {min_height: 0.25, max_height: 1.7}\n')
    with pytest.raises(RuntimeError, match='level_odom.min_floor_depth'):
        load_pipeline(str(path))


def test_h12_extrinsic_matches_urdf():
    """The H1-2's FAST-LIO extrinsic is the URDF's livox_link in livox_imu_link."""
    with open(urdf_path('h12', ros=True)) as f:
        lidar_in_imu = link_transform(f.read(), 'livox_imu_link', 'livox_link')
    path = os.path.join(CONFIG, 'h12', 'fastlio.yaml')
    np.testing.assert_allclose(fastlio_extrinsic(path), lidar_in_imu, atol=1e-6)


def test_g1_motion_limits_and_static_map_source_agree():
    """The G1's MPPI and smoother limits agree, with no strafe; both costmaps use OctoMap."""
    with open(os.path.join(CONFIG, 'g1', 'nav2.yaml')) as source:
        config = yaml.safe_load(source)
    controller = config['controller_server']['ros__parameters']['FollowPath']
    smoother = config['velocity_smoother']['ros__parameters']
    assert controller['motion_model'] == 'DiffDrive'
    assert controller['vy_max'] == 0.0
    assert smoother['max_velocity'] == [controller['vx_max'], 0.0, controller['wz_max']]
    assert smoother['min_velocity'] == [controller['vx_min'], 0.0, -controller['wz_max']]
    for name in ('global_costmap', 'local_costmap'):
        params = config[name][name]['ros__parameters']
        assert params['static_layer']['map_topic'] == '/projected_map'


@pytest.mark.parametrize('robot', ROBOTS)
def test_nav2_may_reach_the_speed_the_margin_is_for_on_each_axis(robot):
    """max_speed is the fastest of Nav2's axes: slower would drag, faster would not be checked."""
    with open(os.path.join(CONFIG, robot, 'nav2.yaml')) as source:
        nav2 = yaml.safe_load(source)
    with open(os.path.join(CONFIG, robot, 'pipeline.yaml')) as source:
        workspace = yaml.safe_load(source)['workspace']
    ahead, aside, _ = nav2['velocity_smoother']['ros__parameters']['max_velocity']
    assert workspace['max_speed'] == max(ahead, aside)

"""
Test that both robots' bringups start the shared packages' nodes through their launch files.

golem_bringup depends on golem_safety, golem_upper_ik and golem_lowerbody_rl. For the
H1-2, h12_state.launch.py includes golem_upper_ik's robot_state.launch.py, and
h12_control.launch.py, which needs sim from every top-level file, includes
golem_upper_ik's upper_ik.launch.py first, whose pairing check refuses a
frame_task_config that does not run with its safety_config, then golem_safety's
safety_sim.launch.py or safety_real.launch.py, which always run estop_node (the sims on
their own box). For the G1, g1_core.launch.py includes the same files: safety_node with
robot g1, the safety config, sim as the top-level file says and no hardware estop, and
frame_task_server and joint_state_publisher with robot g1. The H1-2's
h12_lowerbody.launch.py includes golem_lowerbody_rl's lowerbody.launch.py with robot h12
and every argument it takes, behind start_position_verified (g1_core's include, robot g1,
is in test_g1_launch.py). The nodes are read by walking those includes, as ros2 launch runs
them. The launch tests need the workspace built and sourced.
"""

import importlib.util
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ElementTree

from ament_index_python.packages import get_package_share_directory
from golem_bringup import hand_cameras
from golem_bringup.h12_footprint import h12_footprint
from golem_bringup.lmg import NAV_CMD_VEL_TOPIC
from golem_lowerbody_rl import launch_check
from golem_ros2_models.paths import urdf_path
from golem_safety import running_stack
from launch import LaunchContext
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction)
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters
import pytest
import rclpy
from sensor_msgs.msg import CompressedImage, Image
import yaml

from test_g1_launch import (
    _core_nodes, _location, _started, Started, UPPER_IK_LAUNCH)

PACKAGE = Path(__file__).resolve().parents[1]
LOWERBODY_LAUNCH = os.path.join(get_package_share_directory('golem_lowerbody_rl'), 'launch',
                                'lowerbody.launch.py')


def test_package_depends_on_the_shared_packages():
    """package.xml depends on golem_safety, golem_upper_ik and golem_lowerbody_rl."""
    root = ElementTree.parse(PACKAGE / 'package.xml').getroot()
    depends = {element.text for element in root
               if element.tag in ('depend', 'exec_depend', 'build_depend', 'test_depend')}
    assert {'golem_safety', 'golem_upper_ik', 'golem_lowerbody_rl'} <= depends


def _load(launch_file):
    """Import a golem_bringup launch file, found by name, as a module."""
    (path,) = (PACKAGE / 'launch').rglob(launch_file)
    spec = importlib.util.spec_from_file_location(launch_file.split('.')[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_from(package, launch_file):
    """Return the LaunchDescription of another package's launch file."""
    path = Path(get_package_share_directory(package)) / 'launch' / launch_file
    spec = importlib.util.spec_from_file_location(launch_file.split('.')[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_launch_description()


def _text(context, value):
    """Return a substitution's text in context."""
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def _context(description, **args):
    """Return a LaunchContext with args and, as launch sets them, description's defaults."""
    context = LaunchContext()
    # args first: a default may follow another argument
    context.launch_configurations.update(args)
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument) and entity.default_value is not None:
            entity.execute(context)
    return context


def test_control_sim_has_no_default():
    """h12_control's sim argument has no default."""
    description = _load('h12_control.launch.py').generate_launch_description()
    (sim,) = [entity for entity in description.entities
              if isinstance(entity, DeclareLaunchArgument) and entity.name == 'sim']
    assert sim.default_value is None


def _passed_to(launch_file, included, **args):
    """Return the launch arguments launch_file, given args, passes to its include of included."""
    description = _load(launch_file).generate_launch_description()
    context = _context(description, **args)
    (include,) = [entity for entity in description.entities
                  if isinstance(entity, IncludeLaunchDescription)
                  and Path(_location(entity)).name == included]
    return {_text(context, name): _text(context, value)
            for name, value in include.launch_arguments}


def _walk(launch_file, **args):
    """Return {executable: Started} of the nodes launch_file starts with args."""
    description = _load(launch_file).generate_launch_description()
    context = _context(description, **args)
    return _started(description.entities, context)[0]


@pytest.mark.parametrize('launch_file, sim, estop_port', [
    ('h12_sim.launch.py', 'true', 'socket://127.0.0.1:15893'),
    ('lmg_sim.launch.py', 'true', 'socket://127.0.0.1:15893'),
    ('h12_real_robot.launch.py', 'false', ''),
    ('lmg_real.launch.py', 'false', ''),
    ('h12_safety_grippers.launch.py', 'false', ''),
])
def test_top_level_files_always_run_the_estop(launch_file, sim, estop_port, monkeypatch):
    """
    SAFETY: every top-level H1-2 file runs estop_node and a safety_node that obeys it.

    The sims point estop_node at the box the sim serves on 15700 + ROS_DOMAIN_ID; the real
    robot finds its USB box (an empty serial_port). Only the real robot's estop_node opens its
    raw DDS topic, which is always on domain 0, the real robot's bus.
    """
    # lmg_sim refuses an unset or 0 ROS_DOMAIN_ID.
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    arguments = _passed_to(launch_file, 'h12_control.launch.py')
    assert arguments['sim'] == sim
    assert 'use_estop' not in arguments
    nodes = _walk('h12_control.launch.py', **arguments)
    assert nodes['safety_node'].parameters['sim'] == (sim == 'true')
    assert nodes['safety_node'].parameters['use_estop'] is True
    assert nodes['estop_node'].parameters['serial_port'] == estop_port
    assert nodes['estop_node'].parameters['raw_dds_enabled'] is (sim == 'false')


@pytest.mark.parametrize('launch_file', [
    'h12_real_robot.launch.py', 'lmg_real.launch.py', 'h12_safety_grippers.launch.py',
    'g1_real_robot.launch.py'])
def test_a_second_bringup_on_a_driven_robot_starts_nothing(launch_file, monkeypatch):
    """SAFETY: the look for a running stack comes before every node, include and timer."""
    monkeypatch.setattr(running_stack, 'other_writers', lambda: {'/lowcmd': 'safety_node'})
    description = _load(launch_file).generate_launch_description()
    context = _context(description)
    with pytest.raises(RuntimeError, match='already being driven'):
        for entity in description.entities:
            assert isinstance(entity, (DeclareLaunchArgument, OpaqueFunction))
            entity.visit(context)


@pytest.mark.parametrize('sim, use_sim_time, included', [
    ('true', 'true', 'safety_sim.launch.py'), ('true', 'false', 'safety_sim.launch.py'),
    ('false', 'false', 'safety_real.launch.py')])
def test_control_includes_the_safety_layer_of_its_platform(sim, use_sim_time, included):
    """
    SAFETY: sim picks golem_safety's sim or real file, and nothing else does.

    A sim's safety layer runs on /clock whatever use_sim_time says.
    """
    control = _load('h12_control.launch.py')
    context = _context(control.generate_launch_description(), sim=sim,
                       use_sim_time=use_sim_time)
    (layer,) = control._safety(context)
    assert Path(_location(layer)).name == included


def test_a_real_robot_on_simulation_time_gets_no_safety_layer():
    """SAFETY: h12_control stops on sim:=false with use_sim_time:=true: there is no /clock."""
    with pytest.raises(RuntimeError, match='safety_real.launch.py is not starting: use_sim_time'):
        _walk('h12_control.launch.py', sim='false', use_sim_time='true')


def test_lmg_real_starts_the_policy_only_once_verified():
    """SAFETY: lmg_real starts marl_deploy_node only with start_position_verified:=true."""
    passed = _passed_to('lmg_real.launch.py', 'h12_locomanipulationgame.launch.py')
    assert passed['start_position_verified'] == 'false'
    assert passed['engage_wait_for_confirm'] == 'true'
    game = 'h12_locomanipulationgame.launch.py'
    assert 'marl_deploy_node' not in _walk(game, urdf_path='/robot.urdf',
                                           start_position_verified='false')
    assert 'marl_deploy_node' in _walk(game, urdf_path='/robot.urdf',
                                       start_position_verified='true')


def test_lmg_real_starts_the_head_camera_and_grippers_by_default():
    """lmg_real starts the drivers golem_skills' grasp needs: the head camera and the grippers."""
    passed = _passed_to('lmg_real.launch.py', 'h12_real_drivers.launch.py')
    assert passed == {'use_lidar': 'true', 'use_head_camera': 'true', 'use_grippers': 'true'}


@pytest.mark.parametrize('use_hand_cameras', ['false', 'true'])
def test_lmg_real_starts_the_hand_cameras_only_when_asked(use_hand_cameras):
    """lmg_real starts the hand cameras, after the head's, only with use_hand_cameras:=true."""
    lmg_real = _load('lmg_real.launch.py')
    description = lmg_real.generate_launch_description()
    context = _context(description)
    assert context.launch_configurations['use_hand_cameras'] == 'true'
    context.launch_configurations['use_hand_cameras'] = use_hand_cameras
    (timer,) = [entity for entity in description.entities if isinstance(entity, TimerAction)]
    assert timer.period == lmg_real.HAND_CAMERAS_DELAY > 0
    (include,) = timer.actions
    assert Path(_location(include)).name == 'h12_hand_cameras.launch.py'
    assert include.condition.evaluate(context) == (use_hand_cameras == 'true')


@pytest.mark.parametrize('driver_name', ['image_rect_raw', 'image_raw'])
@pytest.mark.parametrize('hand', ['left_hand', 'right_hand'])
def test_the_hand_cameras_publish_the_colour_golem_reads(hand, driver_name):
    """Whichever name the driver version has for a D405's colour, it is image_rect_raw here."""
    path = os.path.join(get_package_share_directory('cl_realsense'), 'launch',
                        'h12_hand_cameras.launch.py')
    spec = importlib.util.spec_from_file_location('h12_hand_cameras', path)
    cameras = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cameras)
    context = LaunchContext()
    (camera,) = [node for node in cameras.generate_launch_description().entities
                 if isinstance(node, Node)
                 and _text(context, node._Node__node_name) == hand]
    args = ['--ros-args']
    for old, new in camera._Node__remappings:
        args += ['-r', f'{_text(context, old)}:={_text(context, new)}']
    ros = rclpy.Context()
    rclpy.init(args=args, context=ros)
    try:
        driver = rclpy.create_node(hand, namespace='/realsense', context=ros)
        # image_transport advertises each transport as a topic of its own
        topics = [driver.create_publisher(CompressedImage, f'~/color/{driver_name}/compressed', 1),
                  driver.create_publisher(Image, f'~/color/{driver_name}', 1)]
        assert [topic.topic_name for topic in topics] == [
            f'/realsense/{hand}/color/image_rect_raw/compressed',
            f'/realsense/{hand}/color/image_rect_raw']
        depth = driver.create_publisher(Image, '~/depth/image_rect_raw', 1)
        assert depth.topic_name == f'/realsense/{hand}/depth/image_rect_raw'
        driver.destroy_node()
    finally:
        rclpy.shutdown(context=ros)


def test_lmg_sim_runs_lmg_reals_operator_gates(monkeypatch):
    """SAFETY: lmg_sim passes the policy lmg_real's gates: verified start off, confirm on."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    game = 'h12_locomanipulationgame.launch.py'
    sim, real = _passed_to('lmg_sim.launch.py', game), _passed_to('lmg_real.launch.py', game)
    for name in ('start_position_verified', 'engage_wait_for_confirm', 'prepose_ramp_s',
                 'prepose_max_vel'):
        assert sim[name] == real[name], name
    assert sim['start_position_verified'] == 'false'
    assert sim['engage_wait_for_confirm'] == 'true'
    # The sim's only own step: release its elastic band once engaged.
    assert (sim['disable_elastic_band'], real['disable_elastic_band']) == ('true', 'false')


def test_lmg_sends_nav2_to_the_policys_second_input(monkeypatch):
    """
    SAFETY: lmg_sim and lmg_real send Nav2 to the policy's input below the operator.

    Nav2's smoother publishes on a topic of its own, not /cmd_vel, and the policy takes
    that topic as its Nav2 input, below the operator's /cmd_vel; the H1-2's other
    bringups keep Nav2 on /cmd_vel.
    """
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    game = 'h12_locomanipulationgame.launch.py'
    for launch_file in ('lmg_sim.launch.py', 'lmg_real.launch.py'):
        topic = _passed_to(launch_file, 'navigation.launch.py')['nav_cmd_vel_topic']
        assert topic not in ('', '/cmd_vel', 'cmd_vel'), launch_file
        passed = _passed_to(launch_file, game)
        assert passed['nav_cmd_vel_topic'] == topic, launch_file
        node = _walk(game, **{**passed, 'start_position_verified': 'true'})['marl_deploy_node']
        assert node.parameters['nav_cmd_vel_topic'] == topic, launch_file
    for launch_file in ('h12_sim.launch.py', 'h12_real_robot.launch.py'):
        passed = _passed_to(launch_file, 'navigation.launch.py')
        assert 'nav_cmd_vel_topic' not in passed, launch_file
    alone = _walk(game, start_position_verified='true', urdf_path='/dev/null')['marl_deploy_node']
    assert alone.parameters['nav_cmd_vel_topic'] == ''


@pytest.mark.parametrize('name', ['base_pose_topic', 'walk_target_topic'])
def test_only_lmg_sim_passes_the_walk_topics(monkeypatch, name):
    """SAFETY: both are for the simulator: off by default, never set by lmg_real."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    game = 'h12_locomanipulationgame.launch.py'
    assert _passed_to('lmg_sim.launch.py', game)[name] == ''
    assert name not in _passed_to('lmg_real.launch.py', game)
    node = _walk(game, start_position_verified='true', urdf_path='/dev/null')['marl_deploy_node']
    assert node.parameters[name] == ''


def test_lmg_reads_the_torso_imu_with_its_platforms_calibration(monkeypatch):
    """lmg_real removes the real H1-2's torso-IMU offset (h12); lmg_sim none (h12_sim)."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    game = 'h12_locomanipulationgame.launch.py'
    for launch_file, robot in (('lmg_real.launch.py', 'h12'), ('lmg_sim.launch.py', 'h12_sim')):
        passed = _passed_to(launch_file, game)
        node = _walk(game, **{**passed, 'start_position_verified': 'true'})['marl_deploy_node']
        assert node.parameters['robot'] == robot, launch_file


def test_lmg_sim_is_not_guarded(monkeypatch):
    """lmg_sim has no refusal of its own on a sim domain."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    description = _load('lmg_sim.launch.py').generate_launch_description()
    assert not any(isinstance(entity, OpaqueFunction) for entity in description.entities)


def test_the_game_runs_the_h12_policy():
    """marl_deploy_node runs lmg_deploy's one H1-2 policy, policies/h12/h12.yaml (no policy:=)."""
    config = os.path.join(get_package_share_directory('lmg_deploy'), 'policies', 'h12', 'h12.yaml')
    assert os.path.isfile(config)
    node = _walk('h12_locomanipulationgame.launch.py', urdf_path='/robot.urdf',
                 start_position_verified='true')['marl_deploy_node']
    assert node.parameters['config'] == config
    for launch_file in ('lmg_sim.launch.py', 'lmg_real.launch.py',
                        'h12_locomanipulationgame.launch.py'):
        assert 'policy' not in _declared_names(launch_file), launch_file


def _declared_names(launch_file):
    """Return the names of the launch arguments launch_file declares."""
    return {entity.name for entity in _load(launch_file).generate_launch_description().entities
            if isinstance(entity, DeclareLaunchArgument)}


def test_lmg_sim_starts_golem_skills_with_the_h12_footprint(monkeypatch):
    """With use_skills, lmg_sim starts golem_skills, no service waits, H1-2 footprint."""
    monkeypatch.setenv('ROS_DOMAIN_ID', '193')
    assert 'skills' not in _walk('lmg_sim.launch.py')
    skills = _walk('lmg_sim.launch.py', use_skills='true')['skills']
    assert skills.package == 'golem_skills'
    assert skills.parameters['wait_for_services'] is False
    assert skills.parameters['use_sim_time'] is True
    assert skills.parameters['step_gait'] == 'lmg_deploy'
    assert skills.parameters['step_nav_cmd_vel_topic'] == '/nav_cmd_vel'
    nav2 = os.path.join(get_package_share_directory('golem_slam'), 'config', 'h12', 'nav2.yaml')
    with open(nav2) as f:
        config = yaml.safe_load(f)
    for costmap in ('global_costmap', 'local_costmap'):
        assert skills.parameters['footprint'] == \
            config[costmap][costmap]['ros__parameters']['footprint']


@pytest.mark.parametrize('args', [
    {}, {'step_gait': 'lmg_deploy', 'step_nav_cmd_vel_topic': '/other'}])
def test_the_desktop_steps_with_the_policys_settings_only_when_asked(args):
    """
    step_gait reaches golem_skills only when set; Nav2's topic is lmg_real's by default.

    A step always waits for /cmd_vel to be quiet, and for that topic too.
    """
    models = 'golem_vision_models.launch.py'
    skills = _walk(models, **_passed_to('h12_real_desktop.launch.py', models, **args))['skills']
    assert skills.parameters['step_gait'] == args.get('step_gait', '')
    assert skills.parameters['step_nav_cmd_vel_topic'] == \
        args.get('step_nav_cmd_vel_topic', NAV_CMD_VEL_TOPIC)


def test_the_desktop_starts_golem_skills_for_the_h12():
    """The desktop starts every model server, and skills that plan with the H1-2's footprint."""
    models = 'golem_vision_models.launch.py'
    nodes = _walk(models, **_passed_to('h12_real_desktop.launch.py', models))
    assert set(nodes) == {'gemini_server', 'sam_server', 'yolo_server', 'graspgen_server',
                          'skills'}
    assert nodes['skills'].parameters['footprint'] == h12_footprint()


@pytest.mark.parametrize('args, sim_time, step_gait', [
    ({}, False, ''), ({'use_sim_time': 'true', 'step_gait': 'lmg_deploy'}, True, 'lmg_deploy')])
def test_the_desktop_says_what_the_robot_does_not_deliver(args, sim_time, step_gait):
    """h12_real_desktop starts start_checks with golem_skills' step_gait, which it judges."""
    checks = _walk('h12_real_desktop.launch.py', **args)['start_checks']
    assert checks.package == 'golem_bringup'
    assert checks.parameters == {'use_sim_time': sim_time, 'step_gait': step_gait}


@pytest.mark.parametrize('choice, here, started', [
    ('auto', {'323622271892'}, True), ('auto', {'250122072330'}, False), ('auto', set(), False),
    ('true', set(), True), ('false', {'323622271892'}, False)])
def test_the_desktop_starts_the_hand_cameras_that_are_plugged_in(choice, here, started,
                                                                 monkeypatch):
    """With auto the hands' serial numbers decide; true and false are the operator's word."""
    module = _load('h12_real_desktop.launch.py')
    monkeypatch.setattr(module, 'start_here', lambda value: hand_cameras.start_here(
        value, find=lambda: here))
    context = _context(module.generate_launch_description(), use_hand_cameras=choice)
    said, *includes = module._hand_cameras(context)
    assert [Path(_location(i)).name for i in includes] == (
        ['h12_hand_cameras.launch.py'] if started else [])
    assert ('not started' in _text(context, said.msg)) is not started


def test_without_librealsense_no_hand_camera_starts():
    """A failed look is said, with the argument that starts them all the same."""
    def fail():
        """Fail as plugged_in does without the library."""
        raise RuntimeError('OSError: librealsense2.so: cannot open')
    start, why = hand_cameras.start_here('auto', find=fail)
    assert start is False
    assert 'librealsense2.so' in why and 'use_hand_cameras:=true' in why
    with pytest.raises(ValueError):
        hand_cameras.start_here('yes')


@pytest.mark.parametrize('code, words', [
    ("raise OSError('librealsense2.so: no such file')", 'no such file'),
    ('import os; os.abort()', 'ended with'),
    ("import sys; print('camera busy', file=sys.stderr)", 'camera busy'),
    ('import time; time.sleep(9)', 'timed out')])
def test_no_failure_of_the_library_stops_the_launch(code, words, monkeypatch):
    """An error, a crash or a hang of librealsense is a RuntimeError here, which auto says."""
    run = subprocess.run
    monkeypatch.setattr(subprocess, 'run', lambda cmd, **kwargs: run(
        [cmd[0], '-c', code], **kwargs))
    with pytest.raises(RuntimeError, match=words):
        hand_cameras.plugged_in(timeout=1.0)


def test_librealsense_answers():
    """The installed library takes the calls and returns serial numbers, none without a camera."""
    assert all(serial.isdigit() for serial in hand_cameras.plugged_in())


def test_the_hand_cameras_serials_are_cl_realsenses():
    """The serial numbers looked for are the ones the drivers are started with."""
    description = _load_from('cl_realsense', 'h12_hand_cameras.launch.py')
    context = LaunchContext()
    asked = set()
    for node in description.entities:
        if isinstance(node, Node) and node.node_package == 'realsense2_camera':
            (params,) = evaluate_parameters(context, node._Node__parameters)
            asked.add(params['serial_no'].strip('_"'))
    assert asked == hand_cameras.HAND_CAMERA_SERIALS


def test_the_desktop_starts_rviz_unless_told_not_to():
    """use_rviz false leaves RViz out."""
    assert 'rviz2' in _walk('h12_real_desktop.launch.py')
    assert 'rviz2' not in _walk('h12_real_desktop.launch.py', use_rviz='false')


def test_without_model_servers_only_golem_skills_starts():
    """use_model_servers false leaves golem_skills alone, YOLO included."""
    nodes = _walk('golem_vision_models.launch.py', use_model_servers='false', use_yolo='true')
    assert set(nodes) == {'skills'}


@pytest.mark.parametrize('key', ['golem_skills', '/**'])
def test_the_skills_params_file_wins_over_the_arguments(tmp_path, key):
    """A node given the launch's parameters reads the file's value and keeps the rest."""
    path = tmp_path / 'skills.yaml'
    path.write_text(yaml.safe_dump({key: {'ros__parameters': {'record_runs': False}}}))
    launch_file = _load('golem_vision_models.launch.py')
    description = launch_file.generate_launch_description()
    context = _context(description, skills_params_file=str(path))
    (skills,) = [e for e in description.entities if isinstance(e, OpaqueFunction)]
    (node,) = skills.visit(context)
    args = ['--ros-args', '-r', '__node:=golem_skills']
    for i, params in enumerate(evaluate_parameters(context, node._Node__parameters)):
        if isinstance(params, dict):
            # as launch_ros passes a node's dictionaries, under the wildcard name
            file = tmp_path / f'{i}.yaml'
            file.write_text(yaml.safe_dump({'/**': {'ros__parameters': params}}))
            params = file
        args += ['--params-file', str(params)]
    ros = rclpy.Context()
    rclpy.init(args=args, context=ros)
    try:
        read = rclpy.create_node('unnamed', context=ros,
                                 automatically_declare_parameters_from_overrides=True)
        assert read.get_parameter('record_runs').value is False
        assert read.get_parameter('footprint').value == h12_footprint()
        read.destroy_node()
    finally:
        rclpy.shutdown(context=ros)


def test_a_missing_skills_params_file_stops_the_launch():
    """A mistyped path is refused, not skipped with a warning."""
    with pytest.raises(FileNotFoundError, match='skills_params_file'):
        _walk('golem_vision_models.launch.py', skills_params_file='/no/such.yaml')


def test_control_checks_the_pair_before_any_node():
    """h12_control includes upper_ik.launch.py, which checks the pairing, before anything else."""
    entities = [entity for entity in _load('h12_control.launch.py')
                .generate_launch_description().entities
                if not isinstance(entity, DeclareLaunchArgument)]
    assert isinstance(entities[0], IncludeLaunchDescription)
    assert _location(entities[0]) == UPPER_IK_LAUNCH


@pytest.mark.parametrize('safety_config, frame_task_config, use_frame_task, refused', [
    ('relax_safety_split.yaml', 'safety_split.yaml', 'true', False),
    ('tight_safety_full', 'safety_full', 'true', False),
    ('relax_safety_split.yaml', 'safety_full.yaml', 'true', True),
    ('tight_safety_full.yaml', 'safety_split.yaml', 'true', True),
    ('tight_safety_full.yaml', 'safety_split.yaml', 'false', False),
])
def test_control_refuses_a_mismatched_pair(safety_config, frame_task_config, use_frame_task,
                                           refused):
    """With frame_task_server, a safety and controller config that do not pair are refused."""
    args = dict(sim='false', safety_config=safety_config, frame_task_config=frame_task_config,
                use_frame_task=use_frame_task)
    if refused:
        with pytest.raises(RuntimeError, match='^upper_ik: not starting: safety config '):
            _walk('h12_control.launch.py', **args)
        return
    nodes = _walk('h12_control.launch.py', **args)
    assert nodes['safety_node'].parameters['config'] == safety_config
    if use_frame_task == 'true':
        assert nodes['frame_task_server'].parameters['config'] == frame_task_config
    else:
        assert 'frame_task_server' not in nodes


# the clouds the H1-2's arm planner keeps its paths off
H12_OBSTACLES = {
    'obstacle_topics': ('/octomap_point_cloud_centers', '/realsense/head/depth/color/points'),
    'obstacle_inflations': (0.05, 0.0)}


def test_control_starts_safety_and_the_controller_after_their_delays(monkeypatch):
    """
    The sim staggers estop_node, safety_node and frame_task_server as the real robot does.

    arm_planner_server starts at once, on frame_task_server's config, keeping its paths off
    the SLAM OctoMap and the head camera's points.
    """
    nodes = _walk('h12_control.launch.py', sim='false')
    assert nodes['estop_node'] == Started('estop', [], 0.0,
                                          {'use_sim_time': False, 'serial_port': '',
                                           'raw_dds_enabled': True})
    assert nodes['safety_node'] == Started('golem_safety', [], 3.0, {
        'robot': 'h12', 'config': 'relax_safety_split.yaml', 'sim': False,
        'use_estop': True, 'use_sim_time': False})
    assert nodes['frame_task_server'] == Started('golem_upper_ik', [], 5.0, {
        'robot': 'h12', 'config': 'safety_split.yaml',
        'safety_config': 'relax_safety_split.yaml', 'use_sim_time': False})
    assert nodes['arm_planner_server'] == Started('golem_ompl', [], 0.0, {
        'robot': 'h12', 'config': 'safety_split.yaml', 'use_sim_time': False,
        **H12_OBSTACLES})
    # The sim bringup: the real configs and delays, the sim's estop box.
    monkeypatch.setenv('ROS_DOMAIN_ID', '7')
    sim = _passed_to('h12_sim.launch.py', 'h12_control.launch.py')
    nodes = _walk('h12_control.launch.py', **sim)
    assert set(nodes) == {'estop_node', 'safety_node', 'frame_task_server', 'arm_planner_server'}
    assert nodes['estop_node'] == Started('estop', [], 0.0, {
        'use_sim_time': True, 'serial_port': 'socket://127.0.0.1:15707',
        'raw_dds_enabled': False})
    assert nodes['safety_node'] == Started('golem_safety', [], 3.0, {
        'robot': 'h12', 'config': 'relax_safety_split.yaml', 'sim': True,
        'use_estop': True, 'use_sim_time': True})
    assert nodes['frame_task_server'] == Started('golem_upper_ik', [], 5.0, {
        'robot': 'h12', 'config': 'safety_split.yaml',
        'safety_config': 'relax_safety_split.yaml', 'use_sim_time': True})
    assert nodes['arm_planner_server'] == Started('golem_ompl', [], 0.0, {
        'robot': 'h12', 'config': 'safety_split.yaml', 'use_sim_time': True,
        **H12_OBSTACLES})
    # The Mac sim renders no cameras: its planner keeps off the OctoMap alone.
    mac = _passed_to('h12_mac_sim.launch.py', 'h12_sim.launch.py')
    assert mac['planner_obstacles'] == '/octomap_point_cloud_centers=0.05'


def test_state_starts_golem_upper_ik_robot_state():
    """h12_state starts golem_upper_ik's two state nodes on urdf_file."""
    sim = _passed_to('h12_sim.launch.py', 'h12_state.launch.py')
    nodes = _walk('h12_state.launch.py', **sim)
    assert set(nodes) == {'robot_state_publisher', 'joint_state_publisher'}
    assert nodes['joint_state_publisher'] == Started(
        'golem_upper_ik', [], 0.0, {'robot': 'h12', 'use_sim_time': True})
    assert nodes['robot_state_publisher'] == Started('robot_state_publisher', [], 0.0, {
        'robot_description': Path(urdf_path('h12', ros=True)).read_text(),
        'use_sim_time': True})
    # urdf_file passes through.
    nodes = _walk('h12_state.launch.py', urdf_file=str(PACKAGE / 'package.xml'))
    assert nodes['robot_state_publisher'].parameters['robot_description'] == (
        PACKAGE / 'package.xml').read_text()


def _passed_to_core(launch_file):
    """Return the launch arguments launch_file passes to g1_core, with its defaults."""
    description = _load(launch_file).generate_launch_description()
    context = _context(description)
    (include,) = [e for e in description.entities if isinstance(e, IncludeLaunchDescription)]
    return {_text(context, key): _text(context, value) for key, value in include.launch_arguments}


@pytest.mark.parametrize('launch_file, sim, safety_config, controller_config', [
    ('g1_real_robot.launch.py', False, 'split', 'g1_split'),
    ('g1_sim.launch.py', True, 'sim_split', 'sim_split'),
])
def test_core_runs_golem_safety_and_golem_upper_ik(launch_file, sim, safety_config,
                                                   controller_config):
    """Both G1 bringups start golem_safety's and golem_upper_ik's nodes with robot g1."""
    nodes = _core_nodes(**_passed_to_core(launch_file))
    sim_time = {'use_sim_time': sim}
    assert nodes['safety_node'] == Started('golem_safety', [], 0.0, {
        'robot': 'g1', 'config': safety_config, 'sim': sim, 'use_estop': False, **sim_time})
    assert nodes['frame_task_server'] == Started('golem_upper_ik', [], 2.0, {
        'robot': 'g1', 'config': controller_config, 'safety_config': safety_config,
        **sim_time})
    assert nodes['joint_state_publisher'] == Started('golem_upper_ik', [], 0.0, {
        'robot': 'g1', **sim_time})


def _legs(**args):
    """Return {executable: Started} of what h12_lowerbody starts with args."""
    description = _load('h12_lowerbody.launch.py').generate_launch_description()
    context = _context(description, **args)
    return _started(description.entities, context, descend={LOWERBODY_LAUNCH})[0]


@pytest.mark.parametrize('launch_file, sim, config', [
    ('h12_sim.launch.py', 'true', 'sim'),
    ('h12_real_robot.launch.py', 'false', 'real'),
])
def test_top_level_files_run_the_leg_node(launch_file, sim, config):
    """The sim and the real robot run ALMI on their run config, through lowerbody.launch.py."""
    arguments = _passed_to(launch_file, 'h12_lowerbody.launch.py')
    assert (arguments['policy'], arguments['sim'], arguments['lowerbody_config']) == (
        'almi', sim, config)
    # SAFETY: the real robot passes the operator's start_position_verified, false by default
    assert arguments['start_position_verified'] == ('true' if sim == 'true' else 'false')
    nodes = _legs(**dict(arguments, start_position_verified='true'))
    assert nodes['lowerbody_controller_node'] == Started('golem_lowerbody_rl', [], 0.0, {
        'robot': 'h12', 'config': config, 'policy': 'almi', 'use_sim_time': sim == 'true'})


@pytest.mark.parametrize('args, arms', [
    ({}, False),
    ({'start_position_verified': 'true'}, True),
    ({'start_position_verified': 'true', 'use_arms': 'false'}, False),
    ({'use_arms': 'true'}, True),
])
def test_the_real_robots_arms_wait_for_the_verified_start_pose(args, arms):
    """
    SAFETY: a bare launch on the real H1-2 starts no arm controller.

    frame_task_server moves both arms to home by itself, so it follows start_position_verified
    unless use_arms says otherwise. The safety layer and the estop start either way.
    """
    passed = _passed_to('h12_real_robot.launch.py', 'h12_control.launch.py', **args)
    nodes = _walk('h12_control.launch.py', **passed)
    assert ('frame_task_server' in nodes, 'arm_planner_server' in nodes) == (arms, arms)
    assert {'estop_node', 'safety_node'} <= set(nodes)


def test_leg_block_passes_every_argument():
    """An earlier include's config and start_delay (Humble leaks them) do not reach the node."""
    nodes = _legs(sim='true', lowerbody_config='sim', start_position_verified='true',
                  policy='fame', config='relax_safety_split.yaml', start_delay='5.0')
    assert nodes['lowerbody_controller_node'] == Started('golem_lowerbody_rl', [], 0.0, {
        'robot': 'h12', 'config': 'sim', 'policy': 'fame', 'use_sim_time': False})


def test_leg_block_interlock_starts_no_leg_node():
    """SAFETY: no leg node without start_position_verified."""
    nodes = _legs(sim='false', lowerbody_config='real', start_position_verified='false')
    assert 'lowerbody_controller_node' not in nodes


@pytest.mark.parametrize('args, reason', [
    (dict(sim='true', lowerbody_config='real'), "run config 'real' is for the real robot"),
    (dict(sim='false', lowerbody_config='sim'), "run config 'sim' is for a simulator"),
    (dict(sim='true', lowerbody_config='sim', policy='homie'), "unknown policy 'homie'"),
    (dict(sim='false', lowerbody_config='real', policy='mjpc'), "unknown policy 'mjpc'"),
])
def test_leg_block_refuses_before_the_leg_node(args, reason):
    """lowerbody.launch.py refuses a run config for the other platform and an unlisted policy."""
    with pytest.raises(RuntimeError, match=f'^lowerbody: not starting: {reason}'):
        _legs(start_position_verified='true', **args)


def _after_the_arguments(description):
    """Return description's entities after its DeclareLaunchArguments."""
    return [entity for entity in description.entities
            if not isinstance(entity, DeclareLaunchArgument)]


# (launch file, arguments, run config, sim) of each top-level H1-2 file that includes the
# leg block, set so that the leg node starts
LEG_BRINGUPS = [
    ('h12_sim.launch.py', {}, 'sim', True),
    ('h12_real_robot.launch.py', {'start_position_verified': 'true'}, 'real', False),
]


@pytest.mark.parametrize('launch_file, args, config, sim', LEG_BRINGUPS,
                         ids=[bringup[0] for bringup in LEG_BRINGUPS])
def test_h12_bringups_check_the_legs_before_any_node(launch_file, args, config, sim,
                                                     monkeypatch):
    """
    SAFETY: each H1-2 bringup with legs runs the leg node's check first.

    The leg block is included last, so its own check would refuse only after the other
    blocks' nodes started; the bringup's copy, first, refuses before any node, checking
    what the leg block is passed.
    """
    description = _load(launch_file).generate_launch_description()
    assert isinstance(_after_the_arguments(description)[0], OpaqueFunction)
    calls = []

    def refuse(*arguments, **keywords):
        """Record the check's arguments and refuse."""
        calls.append((arguments, keywords))
        return 'refused for the test'
    monkeypatch.setattr(launch_check, 'lowerbody_refusal', refuse)
    with pytest.raises(RuntimeError, match='^lowerbody: not starting: refused for the test$'):
        _started(description.entities, _context(description, **args))
    assert calls == [(('h12', config, 'almi'), {'sim': sim, 'domain': 94})]  # conftest's


@pytest.mark.parametrize('launch_file, args', [
    ('h12_sim.launch.py', {'policy': 'homie'}),
    ('h12_sim.launch.py', {'policy': 'mjpc'}),
    ('h12_real_robot.launch.py', {'policy': 'homie', 'start_position_verified': 'true'}),
    ('h12_real_robot.launch.py', {'policy': 'mjpc', 'start_position_verified': 'true'}),
])
def test_h12_bringups_refuse_an_unlisted_policy_first(launch_file, args):
    """A policy the H1-2 does not list (homie, mjpc) is refused by the bringup's first action."""
    description = _load(launch_file).generate_launch_description()
    context = _context(description, **args)
    match = f"^lowerbody: not starting: unknown policy '{args['policy']}'"
    with pytest.raises(RuntimeError, match=match):
        _after_the_arguments(description)[0].execute(context)


def test_h12_bringups_check_no_leg_node_they_do_not_start(monkeypatch):
    """Check no leg node where the leg block starts none: no verified start pose."""
    monkeypatch.setattr(launch_check, 'lowerbody_refusal', lambda *a, **k: 'never asked')
    description = _load('h12_real_robot.launch.py').generate_launch_description()
    context = _context(description, policy='homie')
    check = _after_the_arguments(description)[0]
    assert isinstance(check, OpaqueFunction)
    assert not check.condition.evaluate(context)

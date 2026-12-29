"""
Start the core G1 stack, shared by g1_real_robot.launch.py and g1_sim.launch.py.

Starts robot_state_publisher and golem_control's joint_state_publisher (the
29 body joints; golem_control's robot_state.launch.py), golem_safety's
safety_node, the only writer of /lowcmd (golem_safety's safety_sim.launch.py or
safety_real.launch.py), the
arm controller (golem_control's upper_control_node, through its
upper_control.launch.py) and its planner (golem_ompl's arm_planner_server, through its
planner.launch.py, on the controller config, at once, keeping its paths off the
SLAM OctoMap with use_nav, with no obstacle check without it), the leg node running
HOMIE (golem_control's lower_control_node, through its
lower_control.launch.py; on the real robot only with start_position_verified:=true)
and, optionally, navigation (golem_slam), the Dex3-1 hands and RViz. The golem
nodes get robot g1 as a ROS parameter, safety_node, upper_control_node and
arm_planner_server their configs and the leg node its run config. safety_node also
gets sim (it refuses sim:=true on ROS domain 0) and use_estop false: the G1
stack has no hardware estop node.

safety_node runs split mode (split, or sim_split in the sim): it writes every
motor on /lowcmd, the legs from the leg node's input and the waist and
arms from the controller's. From the robot's first rt/lowstate it streams zero gains on every motor
(every motor off), and engages each input on that input's own first valid
command once rt/lowstate reports the G1's mode_machine (5); until the leg
node commands, the leg motors stay off.

The safety node starts first; the controller follows after `controller_delay`
seconds. It waits for a fresh /lowstate (or stops with an error) and starts
every command at the measured pose. Its follow gate then keeps each waist and
arm command within controller.follow_tolerance (0.05 rad) of the measured
joint until it sees golem_safety relay the commands, reading (never writing)
golem_safety's output, /lowcmd, which carries them from the controller's first
command on, with or without the leg node. Only then does the controller
move the arms to `home` and the waist to its hold angles, and from then on no
command follows the measured pose. The follow gate must open within
controller.startup_timeout (30 s), and the moves to home and the waist hold
must finish within controller.startup_move_timeout (30 s) of the gate opening;
otherwise the controller stops with an error.

The leg node starts `locomotion_delay` seconds after the controller (its
launch file's start_delay), with policy homie and golem_control's run
config for the platform (lowerbody_config, default config/g1/sim.yaml or
real.yaml), and drives the legs through golem_safety's split mode. It sends
nothing until golem_safety beats on /safety/heartbeat and rt/lowstate is
upright. Then it ramps the legs to the policy's default pose and holds it
until 1 s of steady rt/lowstate and the controller's commands, and in the sim
the controller's first /left_grasp_frame_pose (its start-up moves done; or band.max_wait
after the pose was reached). In the sim it then starts the policy and releases
the sim's elastic band; on the real robot it holds the pose until the operator
calls /control/confirm_engage (golem_control's README has the details).
The controller holds the waist as stiffly as golem_safety allows (every G1
controller config in pairing.yaml), as the policy expects.

The sim always starts the leg node. The real robot starts it only with
start_position_verified:=true (default false), as the H1-2's leg node
(h12_lowerbody.launch.py): without it nothing commands the legs, so their
motors stay off on golem_safety's zero-gain stream while the arms run.

use_nav (default true, as the H1-2's bringups start navigation) adds
golem_slam (odometry, slam_toolbox and Nav2, which drives the leg node
through /cmd_vel), with the core: on the sim's FAST-LIO config and clock in
the sim (golem_slam's config/g1/fastlio_sim.yaml), and on the real robot
config/g1/fastlio.yaml, wall time and the MID-360 driver
(g1_real_drivers.launch.py). FAST-LIO is the only odometry: the shared
pipeline needs its deskewed cloud. Leave GOLEM_SIM_ODOM unset to avoid a second
odom -> pelvis publisher.
FAST-LIO starts while the sim's elastic band still holds the robot up: the
leg node releases it once its policy runs and the controller's start-up moves
are done (or band.max_wait after the policy started).
use_skills:=true starts golem_skills on its G1 profile (robot: g1; serving
/skill/*, including /skill/frontier_explore and, with the Dex3-1 driver and the
perception services, /skill/grasp and /skill/place) without waiting for
those services. use_hands starts dex3_hands, the Dex3-1 driver, which writes
rt/dex3/<side>/cmd directly, outside golem_safety. use_rviz starts RViz on
rviz/g1/g1.rviz.

The launch refuses to start, before any node, on these settings: g1_core
includes golem_control's upper_control.launch.py first, whose pairing check
(golem_control.lifecycle.pairing's rules for robot g1) runs before any node starts, and
then, when the legs start, golem_control's lower_control.launch.py, whose
check (golem_control.lifecycle.launch_check) runs before any node starts too:
- The safety config must be one of the G1's pairs, which golem_control's
  config/g1/pairing.yaml lists.
- Each safety config runs with the controller config pairing.yaml pairs it
  with, and no other; controller_config defaults to that one.
- Sim and real configs do not mix: the real robot (sim:=false) refuses every
  sim_* safety or controller config, and the sim refuses the real ones
  (golem_control.lifecycle.pairing). The leg node's run config must be for the
  platform (its sim key), and on the real robot wait for the operator's
  confirm and release no band. A real robot whose legs are not verified starts
  no leg node, so its lowerbody_config is not checked.
golem_safety's safety_real.launch.py, included after other nodes, stops the launch when
use_sim_time is true: a real robot has no /clock.
start_position_verified refuses nothing: it decides whether the real robot's
leg node starts.

Not checked: safety and controller configs are told apart by name only, so a
renamed copy of a sim config passes, and the paired controller config is not
checked for the stiff waist the walking policy expects; start_position_verified
is the operator's word, not a measurement.
"""

import os

from ament_index_python.packages import get_package_share_directory
from golem_bringup.include import include, include_safety
from golem_bringup.maps import load_map_argument, load_map_value
from golem_ompl.voxel_obstacles import OCTOMAP_CLOUD, obstacles_text
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from golem_control.lifecycle.pairing import default_controller_config

ROBOT = 'g1'
# sim -> the default golem_safety config and controller config; the controller
# config defaults to the one the safety config runs with (default_controller_config).
DEFAULT_CONFIGS = {
    False: ('split', 'g1_split'),
    True: ('sim_split', 'sim_split'),
}
# The leg node's policy, one of golem_control's config/g1/robot.yaml.
POLICY = 'homie'


def _as_bool(context, name):
    """Return whether a launch configuration is true, 1 or yes."""
    return LaunchConfiguration(name).perform(context).strip().lower() in ('true', '1', 'yes')


def _config(context, name):
    """Return a launch configuration's text."""
    return LaunchConfiguration(name).perform(context)


def _setup(context):
    """Return the core's actions for the launch configurations; raise RuntimeError to refuse."""
    sim = _as_bool(context, 'sim')
    use_nav = _as_bool(context, 'use_nav')
    use_sim_time = {'use_sim_time': _as_bool(context, 'use_sim_time')}
    # The value passed to included launch files.
    sim_time_arg = str(use_sim_time['use_sim_time']).lower()
    default_safety, default_controller = DEFAULT_CONFIGS[sim]
    safety_config = _config(context, 'safety_config') or default_safety
    # The controller config pairing.yaml pairs the safety config with. A safety
    # config in none of the pairs keeps the default, and upper_control.launch.py
    # refuses it.
    try:
        default_controller = default_controller_config(ROBOT, safety_config)
    except ValueError:
        pass
    controller_config = _config(context, 'controller_config') or default_controller
    # golem_control's run config: config/g1/sim.yaml or real.yaml, or a path
    lowerbody_config = _config(context, 'lowerbody_config') or ('sim' if sim else 'real')
    delay = float(LaunchConfiguration('controller_delay').perform(context))
    locomotion_delay = float(LaunchConfiguration('locomotion_delay').perform(context))

    rviz_config = os.path.join(get_package_share_directory('golem_bringup'), 'rviz', 'g1',
                               'g1.rviz')

    # Every argument of the included launch files is passed, even at its default:
    # Humble includes are not scoped, so an included launch file sees every launch
    # configuration set so far, and an argument left out would take a value set
    # elsewhere (upper_control.launch.py's start_delay would delay safety_node).
    actions = [
        # SAFETY: first, so its pairing check refuses before any node starts; then
        # upper_control_node after controller_delay.
        include('golem_control', 'upper_control.launch.py', {
            'robot': ROBOT,
            'config': controller_config,
            'safety_config': safety_config,
            'sim': str(sim).lower(),
            'use_sim_time': sim_time_arg,
            'start_delay': str(delay),
        }),
    ]
    # SAFETY: the leg-control interlock, as the H1-2's: the sim always starts the leg
    # node, the real robot only once the operator has verified its start pose. Second,
    # so its check refuses before any node starts; the node starts locomotion_delay
    # after the controller.
    if sim or _as_bool(context, 'start_position_verified'):
        actions.append(include('golem_control', 'lower_control.launch.py', {
            'robot': ROBOT,
            'config': lowerbody_config,
            'policy': POLICY,
            'sim': str(sim).lower(),
            'start_position_verified': 'true',
            'use_sim_time': sim_time_arg,
            'start_delay': str(delay + locomotion_delay),
        }))
    actions += [
        # The arm planner for upper_control_node's planned goals, at once (after the two
        # checks): it builds its models, then serves /plan_arm_trajectory.
        # Its obstacles are the SLAM OctoMap's (use_nav): the G1 publishes no head-camera
        # cloud, and a listed cloud that never comes refuses every planned goal.
        include('golem_ompl', 'planner.launch.py', {
            'robot': ROBOT,
            'config': controller_config,
            'use_sim_time': sim_time_arg,
            'obstacles': obstacles_text([OCTOMAP_CLOUD]) if use_nav else 'none',
        }),
        # TF: the 29 body joints from /lowstate; the finger joints come from dex3_hands.
        include('golem_control', 'robot_state.launch.py', {
            'robot': ROBOT,
            'use_sim_time': sim_time_arg,
            'urdf_file': '',
        }),
        # The only writer of rt/lowcmd, at once.
        include_safety(sim, {
            'robot': ROBOT,
            'config': safety_config,
            'estop_serial_port': '',
            'start_delay': '0.0',
        }),
        # The Dex3-1 hands and their finger joint states.
        Node(
            package='dex_3',
            executable='dex3_hands',
            name='dex3_hands',
            parameters=[use_sim_time],
            output='screen',
            condition=IfCondition(LaunchConfiguration('use_hands')),
        ),
        # The operator's view.
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config],
            parameters=[use_sim_time],
            output='screen',
            condition=IfCondition(LaunchConfiguration('use_rviz')),
        ),
    ]
    if _as_bool(context, 'use_skills'):
        # The /skill/* action servers on the G1's profile (the Dex3-1 hands),
        # without waiting for the perception and hand services.
        actions.append(Node(
            package='golem_skills',
            executable='skills',
            name='golem_skills',
            parameters=[use_sim_time, {'robot': ROBOT, 'wait_for_services': False}],
            output='screen',
        ))
    if use_nav and not sim:
        # The real MID-360's driver; the sim publishes the lidar itself.
        actions.append(include('golem_bringup', os.path.join('g1', 'g1_real_drivers.launch.py')))
    if use_nav:
        # SLAM and Nav2, at once with the core: FAST-LIO initialises on its first
        # scans, in the sim while the elastic band still holds the robot up. The
        # arguments golem_slam also declares are passed explicitly, as above.
        # FAST-LIO's config defaults to the real robot's, golem_slam's
        # config/g1/fastlio.yaml; the sim has its own.
        navigation = {'robot': ROBOT, 'use_sim_time': sim_time_arg, **load_map_value()}
        if sim:
            navigation['fast_lio_config'] = os.path.join(
                get_package_share_directory('golem_slam'), 'config', ROBOT, 'fastlio_sim.yaml')
        actions.append(include('golem_slam', 'navigation.launch.py', navigation))
    return actions


def generate_launch_description():
    """Declare the core's arguments; _setup builds its actions from them."""
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false',
                              description='true for the G1 sim, false for the real robot: '
                                          'picks the default configs and the leg interlock'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true: every node runs on the simulator /clock; refused '
                                          'without sim. The safety layer always runs on /clock '
                                          'with sim'),
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='true: start RViz on rviz/g1/g1.rviz'),
        DeclareLaunchArgument('use_hands', default_value='true',
                              description='true: start dex3_hands, the Dex3-1 hand driver'),
        DeclareLaunchArgument(
            'safety_config', default_value='',
            description='golem_safety config, a name under its config/g1/ or a path '
                        '(default: split, or sim_split in sim)'),
        DeclareLaunchArgument(
            'controller_config', default_value='',
            description='golem_control controller config, a name under config/g1/ik/ or '
                        'a path (default: the one its config/g1/pairing.yaml pairs with '
                        'safety_config)'),
        DeclareLaunchArgument('controller_delay', default_value='2.0',
                              description='s (wall clock) between the safety node and the '
                                          'controller; >= 0'),
        DeclareLaunchArgument(
            'lowerbody_config', default_value='',
            description="the leg node's run config, sim or real (golem_control's "
                        'config/g1/<name>.yaml) or a path; its sim must match sim '
                        "(default: the platform's)"),
        DeclareLaunchArgument('locomotion_delay', default_value='2.0',
                              description='s (wall clock) between the controller and the '
                                          'leg node; >= 0'),
        DeclareLaunchArgument(
            'use_nav', default_value='true',
            description='golem_slam: odometry, SLAM and Nav2 on /cmd_vel, and on the real '
                        'robot the MID-360 driver (g1_real_drivers.launch.py)'),
        DeclareLaunchArgument(
            'use_skills', default_value='false',
            description='Start the golem_skills action servers (/skill/*)'),
        # SAFETY: the leg-control interlock; the sim always starts the leg node.
        DeclareLaunchArgument(
            'start_position_verified', default_value='false',
            description="true only after checking the robot is in a safe start pose: "
                        "starts the real robot's leg node"),
        load_map_argument(),
        OpaqueFunction(function=_setup),
    ])

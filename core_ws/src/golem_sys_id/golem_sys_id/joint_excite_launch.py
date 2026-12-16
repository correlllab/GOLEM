"""
Build the H1-2 joint excitation launch that h12_joint_excite.launch.py and its sim twin run.

With the robot hanging, one joint is stepped, chirped or swept about where it hangs
(golem_sys_id joint_excite) and a bag records the response, which analysis/excite.py fits. In
order, on the wall clock:

1. at once, the bag (record_bag): ros2 bag record of zero_motors_launch.BAG_TOPICS into
   <bag_dir>/<bag_name>;
2. at once, estop_node, the hardware estop box;
3. after safety_delay, golem_safety's safety_node on this package's
   config/h12/joint_excite_full.yaml: full-body mode, kp <= 200 and kd <= 5, no feed-forward
   torque, the total-torque bound at 0.15 (legs, torso), 0.30 (shoulder pitch and roll,
   wrists, ankles) or 0.50 (shoulder yaw, elbows) of the effort;
4. after step_delay, joint_excite on the joint and mode arguments (its caps per joint group
   are in golem_sys_id/joint_excite.py), which exits when the schedule ends; with hold_arms
   (default true) it first moves the shoulders and elbows to 0 (upper arms down, forearms
   forward and level), holds all but the joint under test through the run and moves them
   back;
5. when joint_excite exits (done, refused or interrupted), the launch shuts down: the bag
   is closed with its metadata.yaml, and safety_node and estop_node stop.

The real and sim files differ as zero_motors_launch's do: safety_node's sim and every node's
use_sim_time, and the estop box's default port.

SAFETY: the robot must hang from its gantry, feet clear of the ground: every motor but the
joint under test and, with hold_arms, the shoulders and elbows is off for the whole run.
safety_node always reads the hardware estop and latches until restart on a triggered,
unplugged or silent box. The launch shuts itself down once joint_excite has exited; if it
does not, Ctrl-C it.
"""

from datetime import datetime
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_sys_id.zero_motors_launch import BAG_TOPICS, default_bag_dir, ROBOT, sim_estop_port
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.actions import EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.actions import TimerAction
from launch.conditions import evaluate_condition_expression
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# joint_excite's float parameters, each a launch argument of the same name.
FLOAT_ARGUMENTS = ('kp', 'kd', 'amplitude', 'center_offset', 'hold_s', 'f0', 'f1', 'duration_s',
                   'speed', 'arm_kp', 'arm_kd', 'arm_move_s')


def _actions(context: LaunchContext, sim: bool) -> list:
    """Return the bag, estop_node, safety_node and joint_excite, every argument read now."""
    def text(name: str) -> str:
        """Return the launch argument `name` as text."""
        return LaunchConfiguration(name).perform(context)

    def flag(name: str) -> bool:
        """Return the launch argument `name` as a boolean."""
        return evaluate_condition_expression(context, [LaunchConfiguration(name)])

    joint = text('joint')
    if not joint:
        raise RuntimeError('h12_joint_excite: not starting: joint:= is required')
    use_sim_time = sim
    share = get_package_share_directory('golem_sys_id')
    actions = []
    if flag('record_bag'):
        bag_dir = Path(text('bag_dir')) if text('bag_dir') else default_bag_dir()
        bag_name = text('bag_name') or datetime.now().strftime(
            f'h12_joint_excite_{joint.replace("_joint", "")}_{text("mode")}_%Y%m%d-%H%M%S')
        out = bag_dir / bag_name
        if out.exists():
            raise RuntimeError(f'h12_joint_excite: not starting: the bag {out} already exists')
        bag_dir.mkdir(parents=True, exist_ok=True)
        # The bag, first, so it holds the joint hanging before the excitation.
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-o', str(out)] + BAG_TOPICS
            + (['--use-sim-time'] if use_sim_time else []),
            output='screen',
        ))
    actions += [
        # The hardware estop box, published for safety_node.
        Node(
            package='estop',
            executable='estop_node',
            name='estop_node',
            parameters=[{
                'use_sim_time': use_sim_time,
                'serial_port': ParameterValue(text('estop_serial_port'), value_type=str),
            }],
            output='screen',
            emulate_tty=True,
        ),
        # The only writer of /lowcmd, on the excitation config.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('golem_safety'), 'launch', 'safety.launch.py')),
            launch_arguments={
                'robot': ROBOT,
                'config': os.path.join(share, 'config', ROBOT, 'joint_excite_full.yaml'),
                # SAFETY: safety_node refuses sim:=true on ROS domain 0, the real robot's bus.
                'sim': str(sim).lower(),
                # SAFETY: the H1-2 always runs with its estop.
                'use_estop': 'true',
                'use_sim_time': str(use_sim_time).lower(),
                'start_delay': text('safety_delay'),
            }.items(),
        ),
    ]
    # The excitation on golem_safety's full-body input.
    joint_excite = Node(
        package='golem_sys_id',
        executable='joint_excite',
        name='joint_excite',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'robot': ROBOT,
            'joint': ParameterValue(joint, value_type=str),
            'mode': ParameterValue(text('mode'), value_type=str),
            **{k: float(text(k)) for k in FLOAT_ARGUMENTS},
            'cycles': int(text('cycles')),
            'hold_arms': flag('hold_arms'),
            'use_sim_time': use_sim_time,
        }],
    )
    actions += [
        TimerAction(period=float(text('step_delay')), actions=[joint_excite]),
        # When joint_excite exits (done, refused or interrupted), shut the whole launch
        # down: the bag recorder then closes its bag and writes metadata.yaml, and
        # safety_node and estop_node stop.
        # SAFETY: joint_excite has sent its zero command before it exits; golem_safety relays
        # it until its own exit, then /lowcmd falls silent (as at any bringup's exit).
        RegisterEventHandler(OnProcessExit(target_action=joint_excite, on_exit=[
            LogInfo(msg='joint_excite exited: shutting the launch down'),
            EmitEvent(event=Shutdown(reason='joint_excite exited')),
        ])),
    ]
    return actions


def joint_excite_description(sim: bool) -> LaunchDescription:
    """Declare the arguments and return the joint excitation, real (sim False) or sim."""
    estop_port = sim_estop_port() if sim else ''
    return LaunchDescription([
        DeclareLaunchArgument(
            'joint',
            description='Required. The joint to excite: a wrist, shoulder, elbow, torso, hip, '
                        'knee or ankle joint (joint_excite.GROUPS caps each group)'),
        DeclareLaunchArgument(
            'mode', default_value='step',
            description='step (inertia, damping, friction), chirp (frequency response, delay, the '
                        'hip roll drive) or sweep (friction and damping with gravity separated)'),
        DeclareLaunchArgument(
            'kp', default_value='20.0',
            description="N*m/rad, the joint's kp; at most its group's cap"),
        DeclareLaunchArgument(
            'kd', default_value='0.5',
            description="N*m*s/rad, the joint's kd; at most its group's cap"),
        DeclareLaunchArgument(
            'amplitude', default_value='0.1',
            description='rad, the step size, chirp amplitude or sweep half-range; at most '
                        "the group's cap"),
        DeclareLaunchArgument(
            'center_offset', default_value='0.0',
            description='rad, the excitation centre relative to where the joint hangs (e.g. to '
                        'move a knee off its stop)'),
        DeclareLaunchArgument(
            'hold_s', default_value='1.5',
            description='s each step target is held (step)'),
        DeclareLaunchArgument(
            'cycles', default_value='3',
            description='repeats of the step pattern or the sweep triangle'),
        DeclareLaunchArgument(
            'f0', default_value='0.5',
            description='Hz, the chirp start frequency'),
        DeclareLaunchArgument(
            'f1', default_value='5.0',
            description="Hz, the chirp end frequency; at most the group's cap, and "
                        '2 pi f1 amplitude <= 3 rad/s'),
        DeclareLaunchArgument(
            'duration_s', default_value='20.0',
            description='s, the chirp length'),
        DeclareLaunchArgument(
            'speed', default_value='0.2',
            description="rad/s, the sweep speed; at most the group's cap"),
        DeclareLaunchArgument(
            'hold_arms', default_value='true',
            description='true|false: hold the shoulders and elbows at 0 (upper arms down, '
                        'forearms forward and level) through the run, all but the joint under '
                        'test; false leaves them off'),
        DeclareLaunchArgument(
            'arm_kp', default_value='60.0',
            description='N*m/rad, the arm hold\'s kp, (0, 60]'),
        DeclareLaunchArgument(
            'arm_kd', default_value='2.0',
            description='N*m*s/rad, the arm hold\'s kd, [0, 2]'),
        DeclareLaunchArgument(
            'arm_move_s', default_value='4.0',
            description='s each arm move (in and out) takes; no arm joint moves faster than '
                        '0.5 rad/s on average'),
        DeclareLaunchArgument(
            'estop_serial_port', default_value=estop_port,
            description="estop_node's serial_port: empty to find the real box on USB "
                        "serial, or a sim box's socket://127.0.0.1:<port> (default "
                        f"'{estop_port}')"),
        DeclareLaunchArgument(
            'safety_delay', default_value='3.0',
            description='s (wall clock) before safety_node starts, >= 0; must cover the '
                        'time estop_node takes to connect'),
        DeclareLaunchArgument(
            'step_delay', default_value='5.0',
            description='s (wall clock) before joint_excite starts, >= 0'),
        DeclareLaunchArgument(
            'record_bag', default_value='true',
            description='true|false: record the bag'),
        DeclareLaunchArgument(
            'bag_dir', default_value='',
            description='the directory the bag goes in; empty for core_ws/bags'),
        DeclareLaunchArgument(
            'bag_name', default_value='',
            description="the bag's name, a directory <bag_dir>/<bag_name> that must not "
                        'exist yet; empty for h12_joint_excite_<joint>_<mode>_<YYYYmmdd-HHMMSS>'),
        OpaqueFunction(function=_actions, args=[sim]),
    ])

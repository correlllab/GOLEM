"""
Build the H1-2 wrist step-test launch that h12_wrist_step.launch.py and its sim twin run.

With the robot hanging, one wrist joint steps around where it hangs (golem_sys_id
wrist_step) and a bag records the response, from which analysis/wrists.py step fits the
joint's inertia, damping and friction. In order, on the wall clock:

1. at once, the bag (record_bag): ros2 bag record of zero_motors_launch.BAG_TOPICS into
   <bag_dir>/<bag_name>;
2. at once, estop_node, the hardware estop box;
3. after safety_delay, golem_safety's safety_node on this package's
   config/h12/wrist_step_full.yaml: full-body mode, kp <= 60 and kd <= 2, no feed-forward
   torque, the total-torque bound near zero on the legs and torso;
4. after step_delay, wrist_step on the joint argument, which exits when the schedule ends;
   with hold_arms (default true) it first moves the shoulders and elbows to 0 (upper arms
   down, forearms forward and level), holds them through the steps and moves them back;
5. when wrist_step exits (done, refused or interrupted), the launch shuts down: the bag is
   closed with its metadata.yaml, and safety_node and estop_node stop.

The real and sim files differ as zero_motors_launch's do: safety_node's sim and every node's
use_sim_time, and the estop box's default port.

SAFETY: the robot must hang from its gantry: every motor but the wrist under test and, with
hold_arms, the shoulders and elbows is off for the whole run. safety_node always reads the
hardware estop and latches until restart on a triggered, unplugged or silent box. The launch
shuts itself down once wrist_step has exited; if it does not, Ctrl-C it.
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


def _actions(context: LaunchContext, sim: bool) -> list:
    """Return the bag, estop_node, safety_node and wrist_step, every argument read now."""
    def text(name: str) -> str:
        """Return the launch argument `name` as text."""
        return LaunchConfiguration(name).perform(context)

    def flag(name: str) -> bool:
        """Return the launch argument `name` as a boolean."""
        return evaluate_condition_expression(context, [LaunchConfiguration(name)])

    joint = text('joint')
    if not joint:
        raise RuntimeError('h12_wrist_step: not starting: joint:= is required (a wrist joint)')
    use_sim_time = sim
    share = get_package_share_directory('golem_sys_id')
    actions = []
    if flag('record_bag'):
        bag_dir = Path(text('bag_dir')) if text('bag_dir') else default_bag_dir()
        bag_name = text('bag_name') or datetime.now().strftime(
            f'h12_wrist_step_{joint.replace("_joint", "")}_%Y%m%d-%H%M%S')
        out = bag_dir / bag_name
        if out.exists():
            raise RuntimeError(f'h12_wrist_step: not starting: the bag {out} already exists')
        bag_dir.mkdir(parents=True, exist_ok=True)
        # The bag, first, so it holds the wrist hanging before the step.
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
        # The only writer of /lowcmd, on the wrist step config.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('golem_safety'), 'launch', 'safety.launch.py')),
            launch_arguments={
                'robot': ROBOT,
                'config': os.path.join(share, 'config', ROBOT, 'wrist_step_full.yaml'),
                # SAFETY: safety_node refuses sim:=true on ROS domain 0, the real robot's bus.
                'sim': str(sim).lower(),
                # SAFETY: the H1-2 always runs with its estop.
                'use_estop': 'true',
                'use_sim_time': str(use_sim_time).lower(),
                'start_delay': text('safety_delay'),
            }.items(),
        ),
    ]
    # The step schedule on golem_safety's full-body input.
    wrist_step = Node(
        package='golem_sys_id',
        executable='wrist_step',
        name='wrist_step',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'robot': ROBOT,
            'joint': ParameterValue(joint, value_type=str),
            'kp': float(text('kp')),
            'kd': float(text('kd')),
            'step': float(text('step')),
            'hold_s': float(text('hold_s')),
            'cycles': int(text('cycles')),
            'hold_arms': flag('hold_arms'),
            'arm_kp': float(text('arm_kp')),
            'arm_kd': float(text('arm_kd')),
            'arm_move_s': float(text('arm_move_s')),
            'use_sim_time': use_sim_time,
        }],
    )
    actions += [
        TimerAction(period=float(text('step_delay')), actions=[wrist_step]),
        # When wrist_step exits (done, refused or interrupted), shut the whole launch
        # down: the bag recorder then closes its bag and writes metadata.yaml, and
        # safety_node and estop_node stop.
        # SAFETY: wrist_step has sent its zero command before it exits; golem_safety relays
        # it until its own exit, then /lowcmd falls silent (as at any bringup's exit).
        RegisterEventHandler(OnProcessExit(target_action=wrist_step, on_exit=[
            LogInfo(msg='wrist_step exited: shutting the launch down'),
            EmitEvent(event=Shutdown(reason='wrist_step exited')),
        ])),
    ]
    return actions


def wrist_step_description(sim: bool) -> LaunchDescription:
    """Declare the arguments and return the wrist step test, real (sim False) or sim."""
    estop_port = sim_estop_port() if sim else ''
    return LaunchDescription([
        DeclareLaunchArgument(
            'joint',
            description='Required. The wrist joint to step: left_ or right_ + wrist_roll_joint, '
                        'wrist_pitch_joint or wrist_yaw_joint'),
        DeclareLaunchArgument(
            'kp', default_value='20.0',
            description="N*m/rad, the joint's kp during the steps, (0, 30]; the policies run 20"),
        DeclareLaunchArgument(
            'kd', default_value='0.5',
            description="N*m*s/rad, the joint's kd during the steps, [0, 2]; low, so the "
                        'response rings and shows the inertia'),
        DeclareLaunchArgument(
            'step', default_value='0.1',
            description='rad, the step each side of where the joint hangs, (0, 0.2]'),
        DeclareLaunchArgument(
            'hold_s', default_value='1.5',
            description='s each target is held'),
        DeclareLaunchArgument(
            'cycles', default_value='3',
            description='repeats of [+step, 0, -step, 0]'),
        DeclareLaunchArgument(
            'hold_arms', default_value='true',
            description='true|false: hold both shoulders and elbows at 0 (upper arms down, '
                        'forearms forward and level) through the steps; false leaves them off'),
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
            description='s (wall clock) before wrist_step starts, >= 0'),
        DeclareLaunchArgument(
            'record_bag', default_value='true',
            description='true|false: record the bag'),
        DeclareLaunchArgument(
            'bag_dir', default_value='',
            description='the directory the bag goes in; empty for core_ws/bags'),
        DeclareLaunchArgument(
            'bag_name', default_value='',
            description="the bag's name, a directory <bag_dir>/<bag_name> that must not "
                        'exist yet; empty for h12_wrist_step_<joint>_<YYYYmmdd-HHMMSS>'),
        OpaqueFunction(function=_actions, args=[sim]),
    ])

"""
Build the H1-2 zero-torque launch that h12_zero_motors.launch.py and its sim twin run.

The operator moves each joint by hand to its limits; the bag's /lowstate (q, dq, tau_est,
IMU) is then compared with the robot's model. In order, on the wall clock:

1. at once, with record_bag (default false), the bag: ros2 bag record of BAG_TOPICS into
   <bag_dir>/<bag_name>;
2. at once, estop_node, the hardware estop box (golem_safety's safety_real.launch.py or
   safety_sim.launch.py, which every H1-2 bringup includes, starts it and safety_node);
3. after safety_delay, golem_safety's safety_node on this package's
   config/h12/zero_torque_full.yaml: full-body mode, kp, kd and tau clipped to 0 and the
   estop position range widened by 0.5 rad (the config's comments);
4. after zero_torque_delay, set_zero_torque, which publishes the zero-torque command on
   /safety/lowcmd_in.

The real and sim files differ only in safety_node's sim and every node's use_sim_time (both
false on the real robot, true in the sim) and the estop box's default port.

SAFETY: the robot must hang from its gantry before launching: safety_node streams
zero-gain /lowcmd from its start, so every motor, the legs' and torso's included, gives zero
torque for the whole run (with motor_mode 1, the default, on with every gain 0).
Keep motor_mode 1: in mode 0 the motor drivers brake the motors, so a joint moved by hand
resists instead of moving freely and the bag's stops and friction are wrong.
safety_node always reads the hardware estop (use_estop true) and latches until restart on a
triggered, unplugged or silent box; the motors are off either way, and the bag keeps recording
/lowstate after a latch. safety_delay must cover the time estop_node takes to connect
(golem_bringup's h12_control.launch.py).
"""

from datetime import datetime
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from golem_safety.running_stack import one_stack_only
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.actions import OpaqueFunction, TimerAction
from launch.conditions import evaluate_condition_expression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROBOT = 'h12'
# The topics the bag keeps: the measured state the model is compared with, the commands that
# show every motor was at zero torque, and the safety layer's and estop's state and events.
BAG_TOPICS = [
    '/lowstate',
    '/lowcmd',
    '/safety/lowcmd_in',
    '/safety/heartbeat',
    '/estop/triggered',
    '/estop/plugged_in',
    '/rosout',
]


def default_bag_dir() -> Path:
    """Return core_ws/bags, from the core_ws/install/golem_sys_id prefix."""
    return Path(get_package_prefix('golem_sys_id')).parents[1] / 'bags'


def estop_argument(sim: bool) -> DeclareLaunchArgument:
    """Declare estop_serial_port, for the real robot (sim False) or a sim."""
    box = 'the box the sim serves' if sim else 'the real box, found on USB serial'
    return DeclareLaunchArgument(
        'estop_serial_port', default_value='',
        description=f"estop_node's serial_port: empty for {box}, or a port or "
                    'socket://<host>:<port>')


def safety_actions(text, sim: bool, config: str) -> list:
    """Start the estop and the only body command relay before the test publisher."""
    share = get_package_share_directory('golem_sys_id')
    # SAFETY: safety_node refuses safety_sim on ROS domain 0, the real robot's bus.
    launch_file = 'safety_sim.launch.py' if sim else 'safety_real.launch.py'
    return [
        # estop_node, and safety_node, the only writer of /lowcmd, on the selected test config.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('golem_safety'), 'launch', launch_file)),
            launch_arguments={
                'robot': ROBOT,
                'config': os.path.join(share, 'config', ROBOT, config),
                'estop_serial_port': text('estop_serial_port'),
                'start_delay': text('safety_delay'),
            }.items(),
        ),
    ]


def record_bag(out: Path, use_sim_time: bool) -> ExecuteProcess:
    """Record the same topics before any test commands are issued."""
    out.parent.mkdir(parents=True, exist_ok=True)
    return ExecuteProcess(
        cmd=['ros2', 'bag', 'record', '-o', str(out)] + BAG_TOPICS
        + (['--use-sim-time'] if use_sim_time else []),
        output='screen',
    )


def _actions(context: LaunchContext, sim: bool) -> list:
    """Return the bag, estop_node, safety_node and set_zero_torque, every argument read now."""
    def text(name: str) -> str:
        """Return the launch argument `name` as text."""
        return LaunchConfiguration(name).perform(context)

    def flag(name: str) -> bool:
        """Return the launch argument `name` as a boolean."""
        return evaluate_condition_expression(context, [LaunchConfiguration(name)])

    # The sim runs every node on its /clock; the real robot on the wall and boot clocks.
    use_sim_time = sim
    actions = []

    if flag('record_bag'):
        bag_dir = Path(text('bag_dir')) if text('bag_dir') else default_bag_dir()
        bag_name = text('bag_name') or datetime.now().strftime('h12_zero_motors_%Y%m%d-%H%M%S')
        out = bag_dir / bag_name
        if out.exists():
            raise RuntimeError(f'h12_zero_motors: not starting: the bag {out} already exists')
        actions.append(record_bag(out, use_sim_time))
    actions += safety_actions(text, sim, 'zero_torque_full.yaml')
    actions += [
        # The zero-torque command on golem_safety's full-body input.
        TimerAction(period=float(text('zero_torque_delay')), actions=[
            Node(
                package='golem_sys_id',
                executable='set_zero_torque',
                name='set_zero_torque',
                output='screen',
                emulate_tty=True,
                parameters=[{
                    'robot': ROBOT,
                    'motor_mode': int(text('motor_mode')),
                    'use_sim_time': use_sim_time,
                }],
            ),
        ]),
    ]
    return actions


def zero_motors_description(sim: bool) -> LaunchDescription:
    """Declare the arguments and return the zero-torque run, real (sim False) or sim."""
    return LaunchDescription([
        estop_argument(sim),
        DeclareLaunchArgument(
            'safety_delay', default_value='3.0',
            description='s (wall clock) before safety_node starts, >= 0; must cover the '
                        'time estop_node takes to connect'),
        DeclareLaunchArgument(
            'zero_torque_delay', default_value='5.0',
            description='s (wall clock) before set_zero_torque starts, >= 0'),
        DeclareLaunchArgument(
            'motor_mode', default_value='1',
            description='0|1: the mode set_zero_torque commands on every body motor; 1 (use '
                        'it for every run) on with every gain and torque 0, or 0 off, where the '
                        'drivers brake the motors and the joints resist being moved by hand'),
        DeclareLaunchArgument(
            'record_bag', default_value='false',
            description='true|false: record the bag'),
        DeclareLaunchArgument(
            'bag_dir', default_value='',
            description='the directory the bag goes in; empty for core_ws/bags'),
        DeclareLaunchArgument(
            'bag_name', default_value='',
            description='the bag\'s name, a directory <bag_dir>/<bag_name> that must not '
                        'exist yet; empty for h12_zero_motors_<YYYYmmdd-HHMMSS>'),
        # SAFETY: before any process, the bag recorder's too, on a robot that is being driven.
        *([] if sim else [one_stack_only()]),
        OpaqueFunction(function=_actions, args=[sim]),
    ])

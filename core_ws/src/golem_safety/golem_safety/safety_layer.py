"""
Build the whole safety layer of a robot, for safety_sim.launch.py and safety_real.launch.py.

In order, on the wall clock:

1. at once, on a robot with an estop box (ROBOTS), estop_node, which publishes the box for
   safety_node;
2. after start_delay, safety_node, the only writer of /lowcmd.

The two files differ in what they fix, so neither takes sim or use_sim_time as an argument:
safety_sim runs both nodes on the simulator's /clock, safety_node with sim true, on the estop
box the sim serves; safety_real runs them on the wall and boot clocks, with sim false, on the
USB estop box.

safety_node itself refuses a bad combination (a config that does not load for the robot,
sim true on ROS domain 0) by exiting 1 before it publishes.
"""

from typing import NamedTuple

from golem_safety.sim_estop import sim_estop_url
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


class Layer(NamedTuple):
    """Say what the safety layer of one robot runs beside safety_node."""

    estop_box: bool  # estop_node reads a hardware estop box, and safety_node obeys it


# The robots with a profile in robots/.
# SAFETY: the H1-2 always runs with its estop, so no launch argument turns it off.
ROBOTS = {
    'h12': Layer(estop_box=True),
    'g1': Layer(estop_box=False),
}


def _start(context: LaunchContext, sim: bool) -> list:
    """
    Return the robot's safety layer, with every argument read now.

    A TimerAction's actions are evaluated when it fires, and by then a later include of the
    bringup may have set robot or config for itself (Humble includes are not scoped).
    Raises RuntimeError on a robot that is not in ROBOTS.
    """
    def text(name: str) -> str:
        """Return the launch argument `name` as text."""
        return LaunchConfiguration(name).perform(context)

    robot = text('robot')
    if robot not in ROBOTS:
        raise RuntimeError(f'golem_safety: not starting: no robot "{robot}", only '
                           f'{", ".join(ROBOTS)}')
    layer = ROBOTS[robot]
    nodes = []
    if layer.estop_box:
        # The hardware e-stop box, published for safety_node.
        serial_port = text('estop_serial_port') or (sim_estop_url() if sim else '')
        nodes.append(Node(
            package='estop',
            executable='estop_node',
            name='estop_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'use_sim_time': sim,
                'serial_port': ParameterValue(serial_port, value_type=str),
            }],
        ))
    # The only writer of /lowcmd. It streams zero gains from the moment it starts.
    nodes.append(TimerAction(period=float(text('start_delay')), actions=[
        Node(
            package='golem_safety',
            executable='safety_node',
            name='safety_node',
            output='screen',
            emulate_tty=True,
            # Typed strings: launch_ros reads a plain string parameter as YAML, which would
            # make a config named 'on' a bool.
            parameters=[{
                'robot': ParameterValue(robot, value_type=str),
                'config': ParameterValue(text('config'), value_type=str),
                'sim': sim,
                'use_estop': layer.estop_box,
                'use_sim_time': sim,
            }],
        ),
    ]))
    return nodes


def safety_description(sim: bool) -> LaunchDescription:
    """Declare the arguments and return the safety layer, real (sim False) or sim."""
    box = ("the box the sim serves on this shell's ROS_DOMAIN_ID" if sim else
           'the real box, found on USB serial')
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot', description=f'required: the robot, one of {", ".join(ROBOTS)}'),
        DeclareLaunchArgument(
            'config',
            description='required: the safety config, a name under '
                        'share/golem_safety/config/<robot>/ (with or without .yaml), or a path'),
        DeclareLaunchArgument(
            'estop_serial_port', default_value='',
            description="estop_node's serial_port, on a robot with an estop box: a port or "
                        f'socket://<host>:<port>, or empty for {box}'),
        # SAFETY: estop_node publishes nothing until its first attempt to open and probe the
        # box ends, and unplugged from a failed attempt until a retry connects. A safety_node
        # that starts meanwhile latches, so start_delay must cover the time to connect.
        DeclareLaunchArgument(
            'start_delay', default_value='3.0',
            description='s of wall time before safety_node starts, >= 0; on a robot with an '
                        'estop box it must cover the time estop_node takes to connect'),
        OpaqueFunction(function=_start, args=[sim]),
    ])

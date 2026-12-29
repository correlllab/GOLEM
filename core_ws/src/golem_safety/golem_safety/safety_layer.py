"""
Build the whole safety layer of a robot, for safety_sim.launch.py and safety_real.launch.py.

In order, on the wall clock:

1. at once, on a robot with an estop box (layers/<robot>.yaml), estop_node, which publishes
   the box for safety_node;
2. at once too, where layers/<robot>.yaml says so, hand_wrench_node.py, which only reports;
3. after start_delay, safety_node, the only writer of /lowcmd.

The two files differ in what they fix, so neither takes sim or use_sim_time as an argument:
safety_sim runs both nodes on the simulator's /clock, safety_node with sim true, on the estop
box the sim serves; safety_real runs them on the wall and boot clocks, with sim false, on the
USB estop box.

safety_real starts nothing on a robot that another safety layer drives already
(running_stack.py). safety_node itself refuses a bad combination (a config that does not load for the robot,
sim true on ROS domain 0) by exiting 1 before it publishes.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_safety.running_stack import refuse_a_second_stack
from golem_safety.sim_estop import sim_estop_url
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml

LAYER_KEYS = {'estop_box', 'hand_wrench'}
# nice(1)'s number for the node that only reports; safety_node runs at 0
REPORT_NICE = 10


def load_layer(robot: str) -> dict:
    """
    Return the installed layers/<robot>.yaml, whose keys config/example.layer.yaml describes.

    Raises RuntimeError on a robot without one, or on a file with other keys or values.
    """
    layers = Path(get_package_share_directory('golem_safety')) / 'layers'
    known = sorted(path.stem for path in layers.glob('*.yaml'))
    if robot not in known:
        raise RuntimeError(f'golem_safety: not starting: no robot "{robot}", only '
                           f'{", ".join(known)}')
    layer = yaml.safe_load((layers / f'{robot}.yaml').read_text())
    if not isinstance(layer, dict) or set(layer) != LAYER_KEYS or not all(
            isinstance(value, bool) for value in layer.values()):
        raise RuntimeError(f'golem_safety: not starting: layers/{robot}.yaml must give '
                           f'{", ".join(sorted(LAYER_KEYS))} as true or false, not {layer}')
    return layer


def _refuse_contradictions(context: LaunchContext, sim: bool, estop_box: bool) -> None:
    """
    Raise RuntimeError when a launch argument asks for what the file or the robot rules out.

    SAFETY: ros2 launch takes arguments no file declares without a word, so sim:=true given to
    safety_real would start the real robot's layer. use_sim_time false beside safety_sim is a
    bringup whose other nodes run on the wall clock, and passes.
    """
    def given(name: str) -> bool | None:
        """Return the launch configuration `name` as a boolean, None when it is not set."""
        value = context.launch_configurations.get(name)
        return None if value is None else value.strip().lower() in ('true', '1', 'yes')

    if given('sim') not in (None, sim):
        wrong = f'sim is {given("sim")}'
    elif given('use_sim_time') and not sim:
        wrong = 'use_sim_time is True, and a real robot has no /clock'
    elif given('use_estop') not in (None, estop_box):
        wrong = f'use_estop is {given("use_estop")}, and the robot\'s layer decides that'
    else:
        return
    name = 'safety_sim' if sim else 'safety_real'
    raise RuntimeError(f'golem_safety: {name}.launch.py is not starting: {wrong}')


def _start(context: LaunchContext, sim: bool) -> list:
    """
    Return the robot's safety layer, with every argument read now.

    A TimerAction's actions are evaluated when it fires, and by then a later include of the
    bringup may have set robot or config for itself (Humble includes are not scoped).
    Raises RuntimeError as load_layer and _refuse_contradictions do, and on a real robot that
    another safety layer drives already.
    """
    def text(name: str) -> str:
        """Return the launch argument `name` as text."""
        return LaunchConfiguration(name).perform(context)

    robot = text('robot')
    layer = load_layer(robot)
    estop_box = layer['estop_box']
    _refuse_contradictions(context, sim, estop_box)
    if not sim:
        refuse_a_second_stack(context)
    nodes = []
    if estop_box:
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
                # SAFETY: estop_node opens its raw DDS topic on domain 0, the real robot's bus,
                # whatever ROS_DOMAIN_ID says. A sim's estop state must never reach that bus.
                'raw_dds_enabled': not sim,
            }],
        ))
    if layer['hand_wrench']:
        # The wrench on each hand, for the skills and the log. Nothing waits for it or obeys it.
        nodes.append(Node(
            package='golem_safety',
            executable='hand_wrench_node.py',
            name='hand_wrench_node',
            output='screen',
            emulate_tty=True,
            prefix=f'nice -n {REPORT_NICE}',
            parameters=[{'robot': ParameterValue(robot, value_type=str), 'use_sim_time': sim}],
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
                'use_estop': estop_box,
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
            'robot',
            description='required: the robot, one with a profile in '
                        'share/golem_safety/robots/ (the file name without .yaml)'),
        DeclareLaunchArgument(
            'config',
            description='required: the safety config, a name under '
                        'share/golem_safety/config/<robot>/ (with or without .yaml), or a path'),
        DeclareLaunchArgument(
            'estop_serial_port', default_value='',
            description="estop_node's serial_port, on a robot with an estop box: a port or "
                        f'socket://<host>:<port>, or empty for {box}'),
        # SAFETY: estop_node publishes nothing until its first attempt to open and probe the
        # box ends and, once connected, until it has read the button; safety_node waits for
        # that. From a failed attempt until a retry connects it publishes unplugged. A
        # safety_node that starts meanwhile latches, so start_delay must cover the time to
        # connect.
        DeclareLaunchArgument(
            'start_delay', default_value='3.0',
            description='s of wall time before safety_node starts, >= 0; on a robot with an '
                        'estop box it must cover the time estop_node takes to connect'),
        OpaqueFunction(function=_start, args=[sim]),
    ])

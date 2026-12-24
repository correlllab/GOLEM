"""
Start the real robot's whole safety layer, on the wall and boot clocks.

    ros2 launch golem_safety safety_real.launch.py robot:=h12 config:=relax_safety_split

It starts estop_node on the USB estop box (H1-2 only), then safety_node with sim false after
start_delay; golem_safety/safety_layer.py builds it. The real bringups include this file.

SAFETY: safety_node is the only writer of the robot's /lowcmd: never start a second one on
its domain. It streams zero gains until a controller engages, so support the robot.
safety_sim.launch.py is the simulators'.
"""

from golem_safety.safety_layer import safety_description
from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    """Return the real robot's safety layer."""
    return safety_description(sim=False)

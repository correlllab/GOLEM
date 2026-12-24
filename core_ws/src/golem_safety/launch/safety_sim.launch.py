"""
Start a simulated robot's whole safety layer, on the simulator's /clock.

    ros2 launch golem_safety safety_sim.launch.py robot:=h12 config:=relax_safety_split

It starts estop_node on the estop box the sim serves (H1-2 only), then safety_node with sim
true after start_delay; golem_safety/safety_layer.py builds it. The sim bringups include this
file. safety_node refuses ROS domain 0, the real robots' command bus, so export a sim domain
first. safety_real.launch.py is the real robot's.
"""

from golem_safety.safety_layer import safety_description
from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    """Return the simulated robot's safety layer."""
    return safety_description(sim=True)

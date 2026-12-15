"""
Start the H1-2 sim at zero torque on every body motor, recording a bag: h12_zero_motors's dry run.

With the RoboCasa (or Isaac) H1-2 sim up on a sim domain, in golem_ros:

    ros2 launch golem_sys_id h12_zero_motors_sim.launch.py

It starts what h12_zero_motors.launch.py starts (golem_sys_id.zero_motors_launch's
docstring), with safety_node's sim and every node's use_sim_time true, the bag on the sim's
/clock, and estop_node on the sim's estop box, socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>.

SAFETY: safety_node refuses ROS domain 0, the real robot's bus (an unset ROS_DOMAIN_ID
included), before it publishes.
"""

from golem_sys_id.zero_motors_launch import zero_motors_description


def generate_launch_description():
    """Return the zero-torque run in the sim."""
    return zero_motors_description(sim=True)

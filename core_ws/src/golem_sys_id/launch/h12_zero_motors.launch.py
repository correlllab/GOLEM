"""
Start the real H1-2 at zero torque on every body motor, recording a bag, for system identification.

On the onboard PC, on the real robot's bus:

    export ROS_DOMAIN_ID=0
    ros2 launch golem_sys_id h12_zero_motors.launch.py

It starts the bag, estop_node (the USB estop box), golem_safety's safety_node (sim false, on
the boot clock) and set_zero_torque, in the order and with the arguments
golem_sys_id.zero_motors_launch's docstring gives. h12_zero_motors_sim.launch.py runs the
same in the RoboCasa H1-2 sim.

SAFETY: the robot must hang from its gantry before launching: from safety_node's start until
the launch stops, every motor is off, then at zero gains and torque once set_zero_torque
engages, so none carries the robot.
"""

from golem_sys_id.zero_motors_launch import zero_motors_description


def generate_launch_description():
    """Return the zero-torque run on the real robot."""
    return zero_motors_description(sim=False)

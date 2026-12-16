"""
Step one wrist joint of the real, hanging H1-2 and record the response, for its inertia.

On the onboard PC, on the real robot's bus, the robot on its gantry:

    export ROS_DOMAIN_ID=0
    ros2 launch golem_sys_id h12_wrist_step.launch.py joint:=right_wrist_pitch_joint

It starts the bag, estop_node (the USB estop box), golem_safety's safety_node on
config/h12/wrist_step_full.yaml (sim false, on the boot clock) and wrist_step, as
golem_sys_id.wrist_step_launch's docstring gives. h12_wrist_step_sim.launch.py runs the same
in the RoboCasa H1-2 sim.

SAFETY: the robot must hang from its gantry before launching: every motor but the wrist under
test and the held shoulders and elbows (hold_arms, default true) is off from safety_node's
start until the launch stops.
"""

from golem_sys_id.wrist_step_launch import wrist_step_description


def generate_launch_description():
    """Return the wrist step test on the real robot."""
    return wrist_step_description(sim=False)

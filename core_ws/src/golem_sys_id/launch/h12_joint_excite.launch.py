"""
Excite one joint of the real, hanging H1-2 (step, chirp or sweep) and record the response.

On the onboard PC, on the real robot's bus, the robot on its gantry:

    export ROS_DOMAIN_ID=0
    ros2 launch golem_sys_id h12_joint_excite.launch.py joint:=right_elbow_joint mode:=step

It starts the bag, estop_node (the USB estop box), golem_safety's safety_node on
config/h12/joint_excite_full.yaml (sim false, on the boot clock) and joint_excite, as
golem_sys_id.joint_excite_launch's docstring gives. h12_joint_excite_sim.launch.py runs the same
in the RoboCasa H1-2 sim.

SAFETY: the robot must hang from its gantry before launching: every motor but the joint under
test and the held shoulders and elbows (hold_arms, default true) is off from safety_node's
start until the launch stops.
"""

from golem_sys_id.joint_excite_launch import joint_excite_description


def generate_launch_description():
    """Return the joint excitation on the real robot."""
    return joint_excite_description(sim=False)

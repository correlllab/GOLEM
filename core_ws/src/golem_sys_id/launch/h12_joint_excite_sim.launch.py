"""
Excite one joint of the H1-2 sim (step, chirp or sweep) and record it: h12_joint_excite's dry run.

With the RoboCasa H1-2 sim up on a sim domain, in golem_ros:

    ros2 launch golem_sys_id h12_joint_excite_sim.launch.py joint:=right_elbow_joint mode:=step

It starts what h12_joint_excite.launch.py starts (golem_sys_id.joint_excite_launch's docstring),
with safety_node's sim and every node's use_sim_time true, the bag on the sim's /clock, and
estop_node on the sim's estop box, socket://127.0.0.1:<15700 + ROS_DOMAIN_ID>.

SAFETY: safety_node refuses ROS domain 0, the real robot's bus (an unset ROS_DOMAIN_ID
included), before it publishes.
"""

from golem_sys_id.joint_excite_launch import joint_excite_description


def generate_launch_description():
    """Return the joint excitation in the sim."""
    return joint_excite_description(sim=True)

#!/usr/bin/env python3
"""Write torso_joint's position from /joint_states to a CSV (sim time s, rad) until SIGINT."""
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState


def main():
    """Log torso_joint at most every 0.05 s of sim time to argv[1]."""
    rclpy.init()
    node = Node("blocks_torso_log", parameter_overrides=[Parameter("use_sim_time", value=True)])
    f = open(sys.argv[1], "w")
    f.write("t,torso\n")
    last = [-1.0]

    def on_js(msg):
        """Record torso_joint when the message names it."""
        if "torso_joint" not in msg.name:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t - last[0] < 0.05:
            return
        last[0] = t
        f.write(f"{t:.3f},{msg.position[msg.name.index('torso_joint')]:.5f}\n")
        f.flush()

    node.create_subscription(JointState, "/joint_states", on_js, 50)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    f.close()


if __name__ == "__main__":
    main()

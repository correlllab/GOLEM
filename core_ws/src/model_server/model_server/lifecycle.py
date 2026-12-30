"""Run model servers with the same executor and cleanup order."""

from contextlib import ExitStack

import rclpy
from rclpy.executors import MultiThreadedExecutor


def spin_server(factory, args=None):
    """Stop executor workers before destroying the node and closing ROS."""
    rclpy.init(args=args)
    with ExitStack() as cleanup:
        cleanup.callback(rclpy.try_shutdown)
        node = factory()
        cleanup.callback(node.destroy_node)
        executor = MultiThreadedExecutor()
        cleanup.callback(executor.shutdown)
        executor.add_node(node)
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass

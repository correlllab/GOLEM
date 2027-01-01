"""
Test that a silent /lowstate halts the arms through joint_state_publisher, over ROS.

A stand-in robot publishes /lowstate; golem_control's JointStatePublisher and a SkillsBase run
as they do in a bringup, on a loopback-only domain of their own.
"""

import threading
import time

from golem_control.ros.joint_state_publisher import JointStatePublisher, STATE_MAX_AGE_S
from golem_skills.balance_guard import LEG_STATE_MAX_AGE_SEC
import pytest
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool
from test_heartbeat_halt import skills  # noqa: F401 - the fixture
from unitree_hg.msg import LowState


class _Robot(Node):
    """Stand in for the robot: /lowstate at 200 Hz while `talks`, and the safety's beat."""

    def __init__(self):
        """Start with the heartbeat alone."""
        super().__init__('fake_robot')
        self.talks = False
        self._state = self.create_publisher(LowState, '/lowstate', qos_profile_sensor_data)
        self._beat = self.create_publisher(Bool, '/safety/heartbeat', 10)
        self.create_timer(0.005, self._tick)

    def _tick(self):
        """Publish one beat, and one state while the robot talks."""
        self._beat.publish(Bool(data=True))
        if self.talks:
            self._state.publish(LowState())


def _until(met, limit):
    """Return the s until `met()` is true; fail after `limit` s."""
    start = time.monotonic()
    while not met():
        assert time.monotonic() - start < limit
        time.sleep(0.005)
    return time.monotonic() - start


@pytest.fixture
def chain(skills):  # noqa: F811
    """Yield (the robot, the skills node) with joint_state_publisher between them, spinning."""
    skills._monotonic = time.monotonic
    skills._last_leg_reading = None
    skills._joints.clear()
    robot = _Robot()
    joints = JointStatePublisher(parameter_overrides=[Parameter('robot', value='h12')])
    joints.start()
    executor = MultiThreadedExecutor(num_threads=4)
    for node in (robot, joints, skills):
        executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    yield robot, skills
    executor.shutdown()
    spinner.join(timeout=3.0)
    joints.shutdown()
    joints.destroy_node()
    robot.destroy_node()


def test_the_arms_halt_while_lowstate_is_silent(chain):
    """SAFETY: halted before the first /lowstate and soon after the last, free in between."""
    robot, node = chain
    _until(lambda: 'leg reading' in (node.arm_halt_reason() or ''), 5.0)
    time.sleep(0.5)
    assert 'received yet' in node.arm_halt_reason()
    assert node.latest_joint_state() is None
    robot.talks = True
    _until(lambda: node.arm_halt_reason() is None, 5.0)
    time.sleep(0.5)
    assert node.arm_halt_reason() is None
    robot.talks = False
    took = _until(lambda: node.arm_halt_reason() is not None, 5.0)
    assert 'no leg reading on /joint_states for' in node.arm_halt_reason()
    assert LEG_STATE_MAX_AGE_SEC < took < LEG_STATE_MAX_AGE_SEC + STATE_MAX_AGE_S + 0.5
    robot.talks = True
    _until(lambda: node.arm_halt_reason() is None, 5.0)

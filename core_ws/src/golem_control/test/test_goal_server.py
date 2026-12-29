"""
Check that GoalServer delivers every result, of goals longer than it keeps ended ones too.

    python -m pytest test/test_goal_server.py
"""

import threading
import time

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_ros_messages.action import GraspFrameTarget
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from golem_control.ros import goal_server

KEPT_S = 1
GOALS = 8


def goal(seconds):
    """Return a goal that lasts so long."""
    span = Duration(sec=int(seconds), nanosec=int(seconds % 1 * 1e9))
    return GraspFrameTarget.Goal(timeout=span)


def wait(future, timeout=5.0):
    """Return the future's result, or fail the test after timeout s."""
    end = time.monotonic() + timeout
    while not future.done():
        assert time.monotonic() < end, 'no answer from the action server'
        time.sleep(0.01)
    return future.result()


@pytest.fixture
def client(monkeypatch):
    """Yield a client of a server whose goals last their timeout and tell it as their message."""
    monkeypatch.setattr(goal_server, 'RESULT_KEPT_S', KEPT_S)

    def execute(handle):
        """End the goal after its timeout; the pause is a callback's work before it returns."""
        seconds = handle.request.timeout.sec + handle.request.timeout.nanosec * 1e-9
        time.sleep(seconds)
        handle.succeed()
        time.sleep(0.01)
        return GraspFrameTarget.Result(message=f'{seconds:.1f}')

    rclpy.init()
    node = rclpy.create_node('goal_server_test')
    server = goal_server.GoalServer(node, GraspFrameTarget, 'goal_server_test', execute,
                                    callback_group=ReentrantCallbackGroup())
    client = ActionClient(node, GraspFrameTarget, 'goal_server_test')
    executor = MultiThreadedExecutor(num_threads=GOALS + 4)
    executor.add_node(node)
    spinning = threading.Thread(target=executor.spin, daemon=True)
    spinning.start()
    assert client.wait_for_server(timeout_sec=5.0)
    client.server = server
    yield client
    executor.shutdown()
    spinning.join(5.0)
    client.destroy()
    server.destroy()
    node.destroy_node()
    rclpy.shutdown()


@pytest.mark.parametrize('seconds', [0.1, 1.5])
def test_every_goal_delivers_its_result(client, seconds):
    """Goals shorter and longer than KEPT_S all answer a client that asks at once."""
    handles = [wait(client.send_goal_async(goal(seconds)))
               for _ in range(GOALS)]
    for future in [handle.get_result_async() for handle in handles]:
        answer = wait(future)
        assert answer.status == GoalStatus.STATUS_SUCCEEDED
        assert answer.result.message == f'{seconds:.1f}'


def test_a_long_goals_result_can_be_asked_for_after_its_end(client):
    """A client that asks 0.5 s after the end of a goal longer than KEPT_S gets the result."""
    handle = wait(client.send_goal_async(goal(1.5)))
    time.sleep(2.0)
    assert wait(handle.get_result_async()).result.message == '1.5'


def test_old_goals_are_forgotten(client):
    """Once their time is over, the next goal's end lets the server drop what it held."""
    for _ in range(3):
        wait(wait(client.send_goal_async(goal(0.0))).get_result_async())
    time.sleep(2.5 * KEPT_S)
    wait(wait(client.send_goal_async(goal(0.0))).get_result_async())
    end = time.monotonic() + 5.0
    while len(client.server._result_futures) > 1 and time.monotonic() < end:
        time.sleep(0.05)
    assert len(client.server._result_futures) == len(client.server._goal_handles) == 1

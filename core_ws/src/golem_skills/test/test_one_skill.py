"""Test that the skills node runs one skill at a time, over ROS on the whole SkillsNode."""

import os
import threading
import time

from action_msgs.msg import GoalStatus
import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future

from golem_skills.base import SKILL_ACTIONS
from golem_skills.node import SkillsNode
from test_heartbeat_halt import DDS_CONFIG

TEST_DOMAIN = 96
WAIT_SEC = 10.0


class Skills(SkillsNode):
    """The real node with skill bodies that only note that they run and wait to be let go."""

    def __init__(self):
        """Start with nothing running."""
        self.ran, self.running, self.most = [], 0, 0
        self.count = threading.Lock()
        self.go = {name: threading.Event() for name in SKILL_ACTIONS}
        self.end = 'succeed'
        super().__init__()

    def _body(self, name, gh):
        """Run as skill `name` until let go or canceled."""
        with self.count:
            self.ran.append(name)
            self.running += 1
            self.most = max(self.most, self.running)
        end = time.monotonic() + WAIT_SEC
        while (not self.go[name].wait(0.01) and not gh.is_cancel_requested
               and time.monotonic() < end):
            pass
        with self.count:
            self.running -= 1
        result = SKILL_ACTIONS[name][0].Result()
        if gh.is_cancel_requested:
            gh.canceled()
            return result
        if self.end == 'raise':
            raise RuntimeError('broken')
        if self.end == 'abort':
            gh.abort()
            return result
        gh.succeed()
        result.success = True
        return result


for _name in SKILL_ACTIONS:
    setattr(Skills, f'_exec_{_name}', lambda self, gh, name=_name: self._body(name, gh))


@pytest.fixture(scope='module')
def ros(tmp_path_factory):
    """Yield (skills node, a client per skill) spinning on a loopback domain."""
    config = tmp_path_factory.mktemp('dds') / 'cyclonedds.xml'
    config.write_text(DDS_CONFIG)
    os.environ['CYCLONEDDS_URI'] = 'file://' + str(config)
    os.environ['ROS_DOMAIN_ID'] = str(TEST_DOMAIN)
    os.environ['ROS_LOCALHOST_ONLY'] = '0'
    rclpy.init(args=['--ros-args', '-p', 'wait_for_services:=false',
                     '-p', 'record_runs:=false', '-p', 'robot:=h12'])
    node, caller = Skills(), Node('one_skill_caller')
    clients = {name: ActionClient(caller, action, topic)
               for name, (action, topic) in SKILL_ACTIONS.items()}
    executor = MultiThreadedExecutor(num_threads=12)
    executor.add_node(node)
    executor.add_node(caller)
    threading.Thread(target=executor.spin, daemon=True).start()
    assert all(c.wait_for_server(timeout_sec=WAIT_SEC) for c in clients.values())
    yield node, clients
    executor.shutdown()
    caller.destroy_node()
    node.destroy_node()
    rclpy.shutdown()


def _until(done):
    """Wait for `done()`; fail after WAIT_SEC."""
    end = time.monotonic() + WAIT_SEC
    while not done():
        assert time.monotonic() < end, 'timed out'
        time.sleep(0.005)


def _send(clients, name):
    """Send an empty goal of skill `name`; return its accepted handle."""
    future = clients[name].send_goal_async(SKILL_ACTIONS[name][0].Goal())
    _until(future.done)
    assert future.result().accepted
    return future.result()


def _result(handle):
    """Return the ended goal's response."""
    future = handle.get_result_async()
    _until(future.done)
    return future.result()


@pytest.fixture
def skills(ros):
    """Yield the node and clients with the bodies held, and let every body go afterwards."""
    node, clients = ros
    node.ran, node.most, node.end = [], 0, 'succeed'
    for event in node.go.values():
        event.clear()
    yield node, clients
    for event in node.go.values():
        event.set()
    _until(lambda: node.running == 0 and node._skill_slot._owner is None)


@pytest.mark.parametrize('first', SKILL_ACTIONS)
def test_a_running_skill_refuses_every_other(skills, first):
    """SAFETY: while one skill runs, a goal of any skill ends at once and its body never runs."""
    node, clients = skills
    running = _send(clients, first)
    _until(lambda: node.ran == [first])
    for name in SKILL_ACTIONS:
        response = _result(_send(clients, name))
        assert not response.result.success
        assert response.result.message == f'busy: {first} is running'
    assert node.ran == [first]
    node.go[first].set()
    assert _result(running).result.success


def test_a_refused_step_reads_refused(skills):
    """An empty SkillStep result reads REACHED: a busy one must say REFUSED."""
    node, clients = skills
    _send(clients, 'grasp')
    _until(lambda: node.ran == ['grasp'])
    result = _result(_send(clients, 'step')).result
    assert result.outcome == result.REFUSED


def _is_free(node, clients):
    """Check that a new skill runs and succeeds."""
    node.ran, node.end = [], 'succeed'
    node.go['locate'].set()
    assert _result(_send(clients, 'locate')).result.success and node.ran == ['locate']


@pytest.mark.parametrize('end, status', [
    ('succeed', GoalStatus.STATUS_SUCCEEDED), ('abort', GoalStatus.STATUS_ABORTED),
    ('raise', GoalStatus.STATUS_ABORTED), ('cancel', GoalStatus.STATUS_CANCELED)])
def test_every_end_frees_the_slot_before_the_result(skills, end, status):
    """Whoever has a skill's result can send the next goal at once."""
    node, clients = skills
    node.end = end
    handle = _send(clients, 'place')
    _until(lambda: node.ran == ['place'])
    if end == 'cancel':
        handle.cancel_goal_async()
    else:
        node.go['place'].set()
    assert _result(handle).status == status
    _is_free(node, clients)


def test_a_goal_canceled_at_once_leaves_the_slot_free(skills):
    """A cancel that comes before the skill has begun leaves nothing behind."""
    node, clients = skills
    handle = _send(clients, 'grasp')
    handle.cancel_goal_async()
    assert _result(handle).status == GoalStatus.STATUS_CANCELED
    _is_free(node, clients)


def test_of_goals_in_the_same_instant_one_runs(skills):
    """All sent at once: one body runs, the others are told which."""
    node, clients = skills
    sent = [clients[name].send_goal_async(SKILL_ACTIONS[name][0].Goal())
            for name in SKILL_ACTIONS]
    _until(lambda: all(f.done() for f in sent))
    results = [f.result().get_result_async() for f in sent]
    _until(lambda: sum(r.done() for r in results) == len(SKILL_ACTIONS) - 1)
    assert len(node.ran) == 1 and node.most == 1
    assert all(r.result().result.message == f'busy: {node.ran[0]} is running'
               for r in results if r.done())


@pytest.mark.parametrize('moving', ['arms', 'base'])
def test_after_a_cancel_the_slot_is_held_until_the_robot_stands(skills, monkeypatch, moving):
    """SAFETY: a canceled skill's motion ends before the next skill may start."""
    node, clients = skills
    arms, still = Future(), threading.Event()
    walked = [0.0]

    def base_pose(*_):
        """Return a base that walks on until `still` is set."""
        walked[0] += 0.0 if still.is_set() or moving == 'arms' else 0.1
        return ((walked[0], 0.0, 0.0), 0.0), None

    monkeypatch.setattr(node, '_step_base_pose', base_pose)
    handle = _send(clients, 'navigate')
    _until(lambda: node.ran == ['navigate'])
    if moving == 'arms':
        node._open_results.append(arms)
    handle.cancel_goal_async()
    _until(lambda: node.running == 0)
    time.sleep(1.5)
    assert _result(_send(clients, 'step')).result.message == 'busy: navigate is running'
    arms.set_result(None)
    still.set()
    assert _result(handle).status == GoalStatus.STATUS_CANCELED
    _is_free(node, clients)


def test_a_motion_that_never_ends_frees_the_slot_after_the_wait(skills, monkeypatch):
    """A server that died does not lock out the skill that could bring the robot to rest."""
    node, clients = skills
    monkeypatch.setattr('golem_skills.node.STOP_WAIT_SEC', 0.5)
    node._open_results.append(Future())
    node.go['step'].set()
    assert _result(_send(clients, 'step')).result.success
    _is_free(node, clients)

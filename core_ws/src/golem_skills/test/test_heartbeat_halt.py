"""Test that the arms halt on a false or silent /safety/heartbeat and on silent leg readings."""

import os
import threading
import time
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_skills.arm_planner import PlanOutcome, obstacles_unknown
from golem_skills.base import SkillsBase
from golem_skills.robots import robot_profile
from golem_skills.skills.hand_look import posture_pose
import numpy as np
import pytest
import rclpy
from rclpy.task import Future
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

# a DDS domain and a loopback-only CycloneDDS config of its own, so the test
# node meets no other ROS graph
TEST_DOMAIN = 96
DDS_CONFIG = """<CycloneDDS><Domain Id="any">
  <General>
    <Interfaces><NetworkInterface name="lo"/></Interfaces>
    <AllowMulticast>false</AllowMulticast>
  </General>
  <Discovery>
    <ParticipantIndex>auto</ParticipantIndex>
    <MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>
    <Peers><Peer address="127.0.0.1"/></Peers>
  </Discovery>
</Domain></CycloneDDS>
"""
SILENT = 'safety heartbeat silent for '
NOT_YET = 'safety heartbeat not received yet'
LATCHED = ('golem_safety estop latched; once the robot runs again, restart golem_skills '
           '(the desktop launch) too')


class FakeClock:
    """Stand in for time.monotonic with a clock the test advances by hand."""

    def __init__(self):
        """Start the fake clock at 1000 s."""
        self.now = 1000.0

    def __call__(self):
        """Return the current fake time [s]."""
        return self.now

    def advance(self, seconds):
        """Move the fake clock forward by `seconds`."""
        self.now += seconds


class FakeGoalHandle:
    """Stand in for an accepted action goal handle that records a cancel."""

    def __init__(self, result_future):
        """Hold `result_future` as the goal's result."""
        self.accepted = True
        self.canceled = threading.Event()
        self._result = result_future

    def get_result_async(self):
        """Return the result future the test controls."""
        return self._result

    def cancel_goal_async(self):
        """Record the cancel and return a resolved future."""
        self.canceled.set()
        future = Future()
        future.set_result(None)
        return future


# a posture goto_posture sends: the H1-2's prep
POSTURE = robot_profile('h12').prep_posture


class FakeArmClient:
    """Stand in for the /grasp_frame_target action client; its goal never finishes by itself."""

    def __init__(self):
        """Create the client with one goal handle that never resolves."""
        self.goals = []
        self.handle = FakeGoalHandle(Future())

    def send_goal_async(self, goal, feedback_callback=None, goal_uuid=None):
        """Record `goal` and return a future resolved with the goal handle."""
        self.goals.append(goal)
        future = Future()
        future.set_result(self.handle)
        return future


def _joints(node, *names):
    """Deliver one /joint_states message with the joints `names` at 0 rad to `node`."""
    node._on_joint_state(JointState(name=list(names), position=[0.0] * len(names)))


@pytest.fixture
def skills(tmp_path):
    """
    Yield a SkillsBase on the test domain with no service waits, no telemetry, a fake clock.

    One leg reading has just come, none follows by itself.
    """
    config = tmp_path / 'cyclonedds.xml'
    config.write_text(DDS_CONFIG)
    os.environ['CYCLONEDDS_URI'] = 'file://' + str(config)
    os.environ['ROS_DOMAIN_ID'] = str(TEST_DOMAIN)
    os.environ['ROS_LOCALHOST_ONLY'] = '0'
    rclpy.init(args=['--ros-args', '-p', 'wait_for_services:=false',
                     '-p', 'record_runs:=false'])
    node = SkillsBase('heartbeat_halt_test')
    node._monotonic = FakeClock()
    _joints(node, 'left_ankle_roll_joint')
    yield node
    node.destroy_node()
    rclpy.shutdown()


def _beat(node, value):
    """Deliver one /safety/heartbeat message with `value` to `node`."""
    node._on_safety_heartbeat(Bool(data=value))


def test_halted_until_the_first_true_beat(skills):
    """The arms are halted until the first true heartbeat."""
    assert skills.arm_halt_reason() == NOT_YET
    _beat(skills, True)
    assert skills.arm_halt_reason() is None


def test_halted_after_a_silent_heartbeat(skills):
    """The arms halt once the heartbeat is silent past 0.5 s and resume on a beat."""
    _beat(skills, True)
    skills._monotonic.advance(0.4)
    assert skills.arm_halt_reason() is None
    skills._monotonic.advance(0.2)
    assert skills.arm_halt_reason() == SILENT + '0.6 s'
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    assert skills.arm_halt_reason() is None


def test_the_silence_limit_is_a_parameter(skills):
    """The `heartbeat_timeout` parameter sets the silence limit."""
    skills.set_parameters([rclpy.parameter.Parameter(
        'heartbeat_timeout', rclpy.parameter.Parameter.Type.DOUBLE, 2.0)])
    _beat(skills, True)
    skills._monotonic.advance(1.9)
    _joints(skills, 'left_ankle_roll_joint')
    assert skills.arm_halt_reason() is None
    skills._monotonic.advance(0.2)
    assert skills.arm_halt_reason() == SILENT + '2.1 s'


def test_halted_for_good_after_a_false_beat(skills):
    """A false beat halts the arms for good; later true beats do not clear it."""
    _beat(skills, True)
    _beat(skills, False)
    assert skills.arm_halt_reason() == LATCHED
    _beat(skills, True)
    assert skills.arm_halt_reason() == LATCHED


def test_a_false_first_beat_latches(skills):
    """A false first beat latches the halt."""
    _beat(skills, False)
    assert skills.arm_halt_reason() == LATCHED


def test_a_latched_estop_wins_over_a_silent_heartbeat(skills):
    """A latched estop is reported in place of a silent heartbeat."""
    _beat(skills, False)
    skills._monotonic.advance(5.0)
    assert skills.arm_halt_reason() == LATCHED


def test_halted_while_the_leg_readings_are_silent(skills):
    """SAFETY: the balance guard judges nothing without them, so the arms halt until one comes."""
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    skills._monotonic.advance(0.4)
    _beat(skills, True)
    assert skills.arm_halt_reason() is None
    skills._monotonic.advance(0.2)
    _beat(skills, True)
    assert skills.arm_halt_reason().startswith('no leg reading on /joint_states for 0.6 s')
    _joints(skills, 'left_ankle_roll_joint')
    assert skills.arm_halt_reason() is None


def test_other_joints_are_no_leg_reading(skills):
    """A hand driver that still publishes its fingers does not stand in for the legs."""
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    skills._monotonic.advance(0.6)
    _beat(skills, True)
    _joints(skills, 'left_wrist_yaw_joint', 'left_hand_thumb_0_joint')
    assert skills.arm_halt_reason().startswith('no leg reading')


def test_no_arm_goal_goes_out_before_the_first_leg_reading(skills):
    """SAFETY: a bringup without the legs on /joint_states moves no arm, whatever else is there."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    skills._last_leg_reading = None
    _beat(skills, True)
    _joints(skills, 'left_wrist_yaw_joint')
    assert skills.arm_halt_reason().startswith('no leg reading on /joint_states received yet')
    assert not skills.goto_posture('prep', POSTURE) and not client.goals


def test_without_leg_limits_the_guard_is_off(skills):
    """A robot whose leg limits are not known has no guard, so its arms wait for no reading."""
    skills._leg_limits, skills._last_leg_reading = {}, None
    _beat(skills, True)
    skills._monotonic.advance(1.0)
    _beat(skills, True)
    assert skills.arm_halt_reason() is None


def _straight_to_prep(skills):
    """Send the hands to POSTURE as one direct move; return reached."""
    return skills._send_grasp_move(
        {arm: posture_pose(pose) for arm, pose in POSTURE.items()}, 60.0, None, False, 'prep')


def test_silent_leg_readings_cancel_the_arm_goal_in_flight(skills):
    """SAFETY: a move on its way when the leg readings stop is canceled, and nothing retracts."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    skills.measured_frame_pose = lambda _frame: Pose(orientation=Quaternion(w=1.0))
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(_straight_to_prep(skills)))
    caller.start()
    deadline = time.monotonic() + 5.0
    while not client.goals and time.monotonic() < deadline:
        time.sleep(0.01)

    skills._monotonic.advance(0.6)
    _beat(skills, True)

    caller.join(timeout=5.0)
    assert outcome == [False] and client.handle.canceled.is_set()
    assert len(client.goals) == 1 and skills._balance_trip is None


def test_no_arm_goal_is_sent_while_halted(skills):
    """No arm goal is sent while the arms are halted."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    assert skills.goto_posture('prep', POSTURE) is False
    assert client.goals == []


def test_a_silent_heartbeat_cancels_the_arm_goal_in_flight(skills):
    """A silent heartbeat cancels the arm goal in flight and halts the arms for the goal."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    _beat(skills, True)
    skills.measured_frame_pose = lambda _frame: Pose(orientation=Quaternion(w=1.0))
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(_straight_to_prep(skills)))
    caller.start()
    deadline = time.monotonic() + 5.0
    while not client.goals and time.monotonic() < deadline:
        time.sleep(0.01)
    assert isinstance(client.goals[0], GraspFrameTarget.Goal)
    assert caller.is_alive() and not client.handle.canceled.is_set()

    skills._monotonic.advance(1.0)

    caller.join(timeout=5.0)
    assert not caller.is_alive()
    assert outcome == [False]
    assert client.handle.canceled.is_set()
    _beat(skills, True)
    assert skills.arm_halt_reason().startswith(SILENT)


def test_a_goal_is_signed_while_it_runs_and_no_longer(skills):
    """SAFETY: a Nav2 goal is signed by the wait that would cancel it, and no longer than that."""
    client, signed = FakeArmClient(), []
    assert skills._send_action(client, object(), result_timeout=0.55, sign=signed.append,
                               halt_check=lambda: None) is None
    count = len(signed)
    assert count >= 5 and set(map(id, signed)) == {id(client.handle)}
    time.sleep(0.3)
    assert len(signed) == count
    assert skills._send_action(client, object(), sign=signed.append,
                               halt_check=lambda: 'halted') is None


def test_a_false_beat_cancels_the_arm_goal_in_flight(skills):
    """A false beat cancels the arm goal in flight."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    _beat(skills, True)
    skills.measured_frame_pose = lambda _frame: Pose(orientation=Quaternion(w=1.0))
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(_straight_to_prep(skills)))
    caller.start()
    deadline = time.monotonic() + 5.0
    while not client.goals and time.monotonic() < deadline:
        time.sleep(0.01)

    _beat(skills, False)

    caller.join(timeout=5.0)
    assert outcome == [False]
    assert client.handle.canceled.is_set()
    assert skills.arm_halt_reason() == LATCHED


def test_a_sliding_base_cancels_the_arm_goal_in_flight_until_the_next_goal(skills):
    """SAFETY: a watched pelvis 12 cm from its place cancels the move and halts the arms."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    skills.measured_frame_pose = lambda _frame: Pose(orientation=Quaternion(w=1.0))
    base = np.eye(4)
    skills._pelvis_in_world = lambda when=None, wait_sec=0.5: base.copy()
    _beat(skills, True)
    outcome = []

    def move():
        """Move the arms under the watch."""
        with skills.watch_pelvis(np.eye(4)):
            outcome.append(_straight_to_prep(skills))

    caller = threading.Thread(target=move)
    caller.start()
    deadline = time.monotonic() + 5.0
    while not client.goals and time.monotonic() < deadline:
        time.sleep(0.01)
    base[0, 3] = 0.09
    time.sleep(0.2)
    assert not client.handle.canceled.is_set()
    base[0, 3] = 0.12
    caller.join(timeout=5.0)
    assert outcome == [False] and client.handle.canceled.is_set() and len(client.goals) == 1
    # back in its place and the watch over: still halted, for this goal only
    base[0, 3] = 0.0
    assert 'moved 12 cm' in skills.arm_halt_reason() and skills._arm_halt_reason is None
    skills._slid = None
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    assert skills.arm_halt_reason() is None


def test_waits_that_are_not_arm_goals_ignore_the_heartbeat(skills):
    """Waits that are not arm goals ignore the heartbeat."""
    future = Future()
    threading.Timer(0.3, lambda: future.set_result('done')).start()
    assert skills._wait_future(future, 5.0) == 'done'


class FakeResponse:
    """Stand in for a goal's result response: its status and the result's outcome and message."""

    def __init__(self, status, outcome, message):
        """Hold `status` (GoalStatus) and a GraspFrameTarget result's `outcome`, `message`."""
        self.status = status
        self.result = GraspFrameTarget.Result(outcome=outcome, success=False, message=message)


@pytest.mark.parametrize('message', [
    'timed out after 5.0 s; the arms hold where they are (left 0.0 mm 0.0000 rad, right 3.1 '
    'mm 0.0095 rad)',
    'the hold is pinned at a joint position limit: right_wrist_yaw_joint q=-1.268 (limit '
    '-1.269) (...)',
    'any words at all',
])
def test_an_arm_goal_that_ends_short_of_its_target_halts_nothing(skills, message):
    """An abort with NOT_REACHED is no fault, whatever its message says."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.NOT_REACHED, message), 'move')
    assert skills.arm_halt_reason() is None


@pytest.mark.parametrize('message', [
    "the robot's state is stale: no /lowstate for 1.0 s",
    'marl_deploy_node is shutting down',
    'timed out after 5.0 s',
])
def test_an_arm_goal_aborted_for_anything_else_halts_the_arms(skills, message):
    """SAFETY: any FAILED abort from the direct arm controller halts the arms."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED, message), 'move')
    assert skills.arm_halt_reason().endswith(message)


def test_a_planning_failure_in_arm_planner_does_not_halt_the_arms(skills):
    """A planning failure in arm_planner fails only that move and keeps the reason."""
    _beat(skills, True)
    skills.arm_planner = Mock()
    skills.arm_planner.plan.return_value = PlanOutcome(
        ok=False, poses=[], message='goal brings left_grasp_frame within 0.02 m of an obstacle')
    pose = robot_profile('h12').prep_posture['left']
    target = Pose(position=Point(x=pose[0], y=pose[1], z=pose[2]), orientation=Quaternion(w=1.0))
    assert not skills._send_split_or_planned(
        {'left': target}, {'left': None}, 5.0, None, True, 'posture', None, 0.01, 0.05)
    assert skills.arm_halt_reason() is None
    assert skills._last_planning_failed and 'obstacle' in skills._last_plan_message


@pytest.mark.parametrize('travel', [{'left': 0.21}, {}])
def test_a_plan_that_swings_an_arm_too_far_is_not_sent(skills, travel):
    """SAFETY: over travel_max, or with the travel unknown, no goal goes to the arms."""
    _beat(skills, True)
    pose = robot_profile('h12').prep_posture['left']
    target = Pose(position=Point(x=pose[0], y=pose[1], z=pose[2]), orientation=Quaternion(w=1.0))
    skills.arm_planner = Mock()
    skills.arm_planner.plan.return_value = PlanOutcome(
        ok=True, poses=[{'left': target}], travel=travel)
    skills.grasp_target_cli = Mock()
    assert not skills._send_split_or_planned(
        {'left': target}, {'left': None}, 5.0, None, True, 'look', None, 0.01, 0.05,
        travel_max={'left': 0.2})
    assert skills._last_planning_failed
    assert 'swings the left arm' in skills._last_plan_message
    skills.grasp_target_cli.send_goal_async.assert_not_called()


def test_a_goal_that_is_not_sent_leaves_no_word_of_the_one_before(skills):
    """SAFETY: a halted goal must not be read as the last one's planning failure."""
    _beat(skills, True)
    skills.arm_planner = Mock()
    skills.arm_planner.plan.return_value = PlanOutcome(
        ok=False, poses=[], message='goal brings x near an obstacle')
    pose = robot_profile('h12').prep_posture['left']
    target = Pose(position=Point(x=pose[0], y=pose[1], z=pose[2]), orientation=Quaternion(w=1.0))
    assert not skills._send_split_or_planned(
        {'left': target}, {'left': None}, 5.0, None, True, 'move', None, 0.01, 0.05)
    assert skills._last_planning_failed
    _beat(skills, False)
    assert not skills._send_split_or_planned(
        {'left': target}, {'left': None}, 5.0, None, True, 'move', None, 0.01, 0.05)
    assert not skills._last_planning_failed and not skills._last_plan_message


def test_the_planners_own_words_are_known():
    """golem_ompl's refusal without a cloud is one obstacles_unknown recognizes."""
    server = pytest.importorskip('golem_ompl.planner_server')
    node = Mock(clouds={'/octomap_point_cloud_centers': None})
    with pytest.raises(server.PlanRefused) as refusal:
        server.PlannerServer.obstacle_sources(node)
    assert obstacles_unknown(str(refusal.value))


@pytest.mark.parametrize('accepted', [True, False])
def test_late_acceptance(skills, accepted):
    """Cancel a late acceptance once and leave a late rejection alone."""
    pending = Future()
    client = Mock()
    client.send_goal_async.return_value = pending
    handle = Mock(accepted=accepted)
    handle.cancel_goal_async.return_value = Future()
    assert skills._send_action(client, object(), accept_timeout=0.0) is None
    pending.set_result(handle)
    assert handle.cancel_goal_async.call_count == int(accepted)


def test_outer_cancel_while_waiting_for_acceptance(skills):
    """Observe cancellation before timeout and cancel a subsequent acceptance."""
    pending = Future()
    client = Mock()
    client.send_goal_async.return_value = pending
    outer = Mock(is_cancel_requested=True)
    assert skills._send_action(client, object(), outer_gh=outer, accept_timeout=1.0) is None
    handle = FakeGoalHandle(Future())
    pending.set_result(handle)
    assert handle.canceled.is_set()

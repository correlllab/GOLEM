"""Test that the arms halt on a false or silent /safety/heartbeat and on silent leg readings."""

import os
import threading
import time
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_skills.base import (ARM_PLANNER_PREFIX, ARM_PLANNER_RETRY_PREFIX,
                               obstacles_unknown, SkillsBase)
from golem_skills.node import SkillsNode
from golem_skills.robots import robot_profile
import pytest
import rclpy
from rclpy.action import GoalResponse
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

    def send_goal_async(self, goal, feedback_callback=None):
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


def test_silent_leg_readings_cancel_the_arm_goal_in_flight(skills):
    """SAFETY: a move on its way when the leg readings stop is canceled, and nothing retracts."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(skills.goto_posture('prep', POSTURE)))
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
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(skills.goto_posture('prep', POSTURE)))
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


def test_a_false_beat_cancels_the_arm_goal_in_flight(skills):
    """A false beat cancels the arm goal in flight."""
    client = FakeArmClient()
    skills.grasp_target_cli = client
    _beat(skills, True)
    outcome = []
    caller = threading.Thread(
        target=lambda: outcome.append(skills.goto_posture('prep', POSTURE)))
    caller.start()
    deadline = time.monotonic() + 5.0
    while not client.goals and time.monotonic() < deadline:
        time.sleep(0.01)

    _beat(skills, False)

    caller.join(timeout=5.0)
    assert outcome == [False]
    assert client.handle.canceled.is_set()
    assert skills.arm_halt_reason() == LATCHED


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
@pytest.mark.parametrize('outcome', ['NOT_REACHED', 'REACHED_APPROXIMATE'])
def test_an_arm_goal_that_ends_short_of_its_target_halts_nothing(skills, message, outcome):
    """
    An abort short of its target is no fault, whatever its message says.

    NOT_REACHED, or REACHED_APPROXIMATE: a planned goal out of reach, ended at the closest pose.
    """
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, getattr(GraspFrameTarget.Result, outcome), message), 'move')
    assert skills.arm_halt_reason() is None


@pytest.mark.parametrize('message', [
    "the robot's state is stale: no /lowstate for 1.0 s",
    'marl_deploy_node is shutting down',
    'timed out after 5.0 s',
])
def test_an_arm_goal_aborted_for_anything_else_halts_the_arms(skills, message):
    """SAFETY: an abort with outcome FAILED that is not a planning failure halts the arms."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED, message), 'move')
    assert skills.arm_halt_reason().endswith(message)


def test_a_planning_failure_does_not_halt_the_arms(skills):
    """A FAILED abort that is a planning failure fails only that move."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED,
        'planning failed: Planning failed: goal moves left_grasp_frame above y=0.4500'),
        'posture')
    assert skills.arm_halt_reason() is None


def test_another_failed_abort_halts_the_arms(skills):
    """SAFETY: a FAILED abort that is not a planning failure halts the arms for the goal."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED,
        'stale robot state: /lowstate 0.6 s old'), 'posture')
    assert 'stale robot state' in skills.arm_halt_reason()


def test_a_planning_word_later_in_the_message_still_halts(skills):
    """SAFETY: only a message that starts with the planner's prefix is a planning failure."""
    _beat(skills, True)
    skills._note_arm_move_status(FakeResponse(
        GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED,
        'execution failed after planning failed: x'), 'posture')
    assert skills.arm_halt_reason() is not None


def _refused(message):
    """Return the arm controller's response to a goal it refused with `message`."""
    return FakeResponse(GoalStatus.STATUS_ABORTED, GraspFrameTarget.Result.FAILED, message)


def _send_refused(skills, responses):
    """Send one planned arm goal that gets `responses` in turn; return how often it was sent."""
    sent = []

    def fake_send(*_args, **_kwargs):
        """Record the sending and give the next response."""
        sent.append(1)
        return responses[len(sent) - 1]
    skills._send_action = fake_send
    skills._sleep_robot = lambda *_: False
    pose = robot_profile('h12').prep_posture['left']
    target = Pose(position=Point(x=pose[0], y=pose[1], z=pose[2]), orientation=Quaternion(w=1.0))
    assert not skills._send_one_grasp_goal({'left': target}, 5.0, None, True, 'move')
    return len(sent)


def test_a_goal_the_arm_planner_refuses_leaves_the_arms_free(skills):
    """A refusal without 'try again' is not resent, and counts as a planning failure, no halt."""
    _beat(skills, True)
    assert _send_refused(skills, [_refused(ARM_PLANNER_PREFIX + 'out of reach')]) == 1
    assert skills.arm_halt_reason() is None
    assert skills._last_planning_failed and not skills._last_way_unchecked
    # the retry's words elsewhere in the message do not resend it
    assert _send_refused(skills, [_refused(ARM_PLANNER_PREFIX + 'busy; try again: x')]) == 1


def test_a_try_again_is_sent_once_more_and_not_a_third_time(skills):
    """A 'try again' refusal resends the same goal once, and still halts nothing."""
    _beat(skills, True)
    refusal = _refused(ARM_PLANNER_RETRY_PREFIX + 'a planned goal needs the robot standing still')
    assert _send_refused(skills, [refusal, refusal]) == 2
    assert skills.arm_halt_reason() is None and skills._last_planning_failed


@pytest.mark.parametrize('controller', ['planning failed: Planning failed: ', ARM_PLANNER_PREFIX])
def test_a_plan_without_known_obstacles_is_asked_once_more(skills, controller):
    """A goal refused for a missing cloud is sent once more, halts nothing and is remembered."""
    _beat(skills, True)
    refusal = _refused(controller + 'obstacles: no cloud on /octomap_point_cloud_centers yet')
    assert _send_refused(skills, [refusal, refusal]) == 2
    assert skills.arm_halt_reason() is None
    assert skills._last_planning_failed and skills._last_way_unchecked
    # another planning failure is neither resent nor taken for a missing cloud
    other = _refused(controller + 'goal brings the hand within 0.02 m of an obstacle')
    assert _send_refused(skills, [other]) == 1
    assert skills._last_planning_failed and not skills._last_way_unchecked


@pytest.mark.parametrize('message', [
    'planning failed: the planner service plan_arm_trajectory did not appear within 2 s',
    'planning failed: Planning is turned off: the controller config x sets planner.enabled: false',
    "planning failed: the planner failed: ValueError('x')",
    ARM_PLANNER_PREFIX + "golem_ompl's planner is not running (/plan_arm_trajectory); start it",
])
def test_a_goal_no_planner_looked_at_leaves_its_way_unchecked(skills, message):
    """SAFETY: without a planner nobody knows what is on the way (goto_posture moves nothing)."""
    _beat(skills, True)
    assert _send_refused(skills, [_refused(message)]) == 1
    assert skills._last_planning_failed and skills._last_way_unchecked


def test_a_goal_that_is_not_sent_leaves_no_word_of_the_one_before(skills):
    """SAFETY: a halted goal must not be read as the last one's planning failure."""
    _beat(skills, True)
    _send_refused(skills, [_refused(ARM_PLANNER_PREFIX + 'goal brings x near an obstacle')])
    assert skills._last_planning_failed and skills._last_goal_blocked
    _beat(skills, False)
    assert _send_refused(skills, []) == 0
    assert not skills._last_planning_failed and not skills._last_goal_blocked


def test_a_failed_motion_that_names_obstacles_still_halts(skills):
    """SAFETY: only a planning failure is resent; any other FAILED abort halts the arms."""
    _beat(skills, True)
    assert _send_refused(skills, [_refused('execution failed: obstacles: x')]) == 1
    assert skills.arm_halt_reason() is not None and not skills._last_way_unchecked


def test_the_planners_own_words_are_known():
    """golem_ompl's refusal without a cloud is one obstacles_unknown recognizes."""
    server = pytest.importorskip('golem_ompl.planner_server')
    node = Mock(clouds={'/octomap_point_cloud_centers': None})
    with pytest.raises(server.PlanRefused) as refusal:
        server.PlannerServer.obstacle_sources(node)
    assert obstacles_unknown(GraspFrameTarget.Result.FAILED,
                             f'planning failed: Planning failed: {refusal.value}')


def test_a_safety_stop_during_the_wait_ends_the_retry(skills):
    """SAFETY: a heartbeat that turns false after a 'try again' halts the arms, no resend."""
    _beat(skills, True)
    sent = []
    skills._send_action = lambda *_a, **_k: sent.append(1) or _refused(
        ARM_PLANNER_RETRY_PREFIX + 'a planned goal needs the robot standing still')
    skills._sleep_robot = lambda *_: _beat(skills, False)
    target = Pose(position=Point(x=0.25, y=0.28, z=0.18), orientation=Quaternion(w=1.0))
    assert not skills._send_one_grasp_goal({'left': target}, 5.0, None, True, 'move')
    assert len(sent) == 1 and skills.arm_halt_reason() is not None


def test_the_planner_prefixes_are_lmg_deploys():
    """The prefixes matched here are the ones lmg_deploy starts its refusals with."""
    goal_planner = pytest.importorskip('lmg_deploy.goal_planner')
    assert (ARM_PLANNER_PREFIX, ARM_PLANNER_RETRY_PREFIX) == (
        goal_planner.REFUSED, goal_planner.REFUSED_RETRY)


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


def test_step_reservation_survives_overlap_and_releases_on_error():
    """Refuse overlap before execution and allow a new goal after a failed callback."""
    node = Mock()
    node._step_slot = threading.Lock()
    assert SkillsNode._on_step_goal(node, None) == GoalResponse.ACCEPT
    assert SkillsNode._on_step_goal(node, None) == GoalResponse.REJECT
    node.logger.start.side_effect = RuntimeError('log failure')
    execute = SkillsNode._safe_exec(node, 'step', Mock(), Mock())
    with pytest.raises(RuntimeError, match='log failure'):
        execute(Mock())
    assert SkillsNode._on_step_goal(node, None) == GoalResponse.ACCEPT


def test_step_reservation_covers_execution_and_cleanup():
    """A competing request cannot start until callback cleanup has completed."""
    node = Mock()
    node._step_slot = threading.Lock()
    node._active_lock = threading.Lock()
    node._active_goals = 0
    decisions = []

    def check_slot(*args, **kwargs):
        """Try to reserve a second step during motion and telemetry cleanup."""
        decisions.append(SkillsNode._on_step_goal(node, None))
        return Mock(success=True, message='done')

    node._finish_run_telemetry.side_effect = check_slot
    execute = SkillsNode._safe_exec(node, 'step', Mock(), check_slot)
    assert SkillsNode._on_step_goal(node, None) == GoalResponse.ACCEPT
    assert execute(Mock(request=None)).success
    assert decisions == [GoalResponse.REJECT, GoalResponse.REJECT]
    assert SkillsNode._on_step_goal(node, None) == GoalResponse.ACCEPT

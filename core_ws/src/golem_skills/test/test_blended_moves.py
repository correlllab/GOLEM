"""Test that a planned arm move passes through its pose goals with blend_planned_moves."""

import threading
import time
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_skills import base
from golem_skills.arm_planner import PlanOutcome
import pytest
from rclpy.parameter import Parameter
from rclpy.task import Future
from test_heartbeat_halt import _beat, _joints, skills  # noqa: F401

Result = GraspFrameTarget.Result
TIMES = (0.05, 0.1, 0.15)


class Goal:
    """Stand in for one accepted /grasp_frame_target goal and its handle."""

    def __init__(self, request, feedback):
        """Hold the request and the client's feedback callback; the goal runs."""
        self.request, self.feedback, self.accepted = request, feedback, True
        self.sent, self.canceled, self.result = time.monotonic(), False, Future()

    def get_result_async(self):
        """Return the future of the goal's result."""
        return self.result

    def cancel_goal_async(self):
        """End the goal as canceled and return a resolved future."""
        self.canceled = True
        self.end(GoalStatus.STATUS_CANCELED, Result.CANCELED)
        future = Future()
        future.set_result(None)
        return future

    def end(self, status, outcome, message=''):
        """Resolve the goal's result once."""
        if not self.result.done():
            self.result.set_result(Mock(status=status, result=Result(
                outcome=outcome, success=outcome == Result.REACHED, message=message)))

    def report(self, metres):
        """Deliver feedback that has the left hand `metres` from its target."""
        self.feedback(Mock(feedback=GraspFrameTarget.Feedback(
            left_error_m=metres, left_error_rad=0.0, right_error_m=9.0, right_error_rad=9.0)))


class Arm:
    """
    Stand in for an arm controller in which a newer goal replaces the running one.

    `script`: goal number -> what happens to it: 'reach' (the default), 'off' (the hand stays
    50 mm away), 'slow' (it comes from 60 mm in 0.6 s), 'stand' (it stops 23 mm away),
    'gap' (its feedback comes only after 0.25 s), 'refuse' (it ends FAILED and
    replaces nothing) or 'short' (it ends NOT_REACHED 10 mm away).
    """

    def __init__(self, script=None):
        """Hold the script; no goal has come."""
        self.script, self.goals = script or {}, []

    def send_goal_async(self, request, feedback_callback=None):
        """Accept `request` and play its part of the script on a thread."""
        goal, what = Goal(request, feedback_callback), self.script.get(len(self.goals), 'reach')
        running = self.goals[-1] if self.goals else None
        self.goals.append(goal)
        if what == 'refuse':
            goal.end(GoalStatus.STATUS_ABORTED, Result.FAILED, 'refused')
        elif running is not None:
            running.end(GoalStatus.STATUS_ABORTED, Result.NOT_REACHED, 'replaced by a newer goal')
        threading.Thread(target=self._play, args=(goal, what), daemon=True).start()
        future = Future()
        future.set_result(goal)
        return future

    def _play(self, goal, what):
        """Send feedback every 10 ms until the goal ends."""
        if what == 'gap':
            time.sleep(0.25)
        for _ in range(500):
            if goal.result.done():
                return
            since = time.monotonic() - goal.sent
            goal.report({'off': 0.05, 'short': 0.01, 'stand': 0.023,
                         'slow': max(0.001, 0.06 - 0.1 * since)}.get(what, 0.001))
            if what == 'short':
                goal.end(GoalStatus.STATUS_ABORTED, Result.NOT_REACHED, 'held off')
            elif what == 'reach' and time.monotonic() - goal.sent > 0.4:
                goal.end(GoalStatus.STATUS_SUCCEEDED, Result.REACHED)
            time.sleep(0.01)


def _pose(x):
    """Return a pose `x` m ahead of the pelvis."""
    return Pose(position=Point(x=x, y=0.2, z=0.1), orientation=Quaternion(w=1.0))


@pytest.fixture
def move(skills, monkeypatch):  # noqa: F811
    """Yield a function that plays an Arm and returns (reached, the arm) of one planned move."""
    monkeypatch.setattr(base, 'NO_PROGRESS_SEC', 0.3)
    skills.set_parameters([Parameter('blend_planned_moves', value=True)])
    skills._latest_pinch_pose = lambda arm: _pose(0.30)
    path = [{'left': _pose(0.30 + 0.02 * k)} for k in range(1, 4)]
    skills.arm_planner = Mock()
    skills.arm_planner.plan.return_value = PlanOutcome(ok=True, poses=path, times=TIMES)
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')

    def run(script=None, outer_gh=None):
        """Send the move to an arm that plays `script`."""
        arm = skills.grasp_target_cli = Arm(script)
        reached = skills._send_split_or_planned(
            path[-1], {}, 5.0, outer_gh, True, 'reach', None, 0.01, 0.05)
        return reached, arm
    run.skills = skills
    return run


def test_the_next_goal_goes_out_while_the_last_one_runs(move):
    """Every goal but the last is replaced, none canceled, and only the last one is reached."""
    reached, arm = move()
    assert reached
    assert len(arm.goals) == 3 and not any(goal.canceled for goal in arm.goals)
    outcomes = [goal.result.result().result.outcome for goal in arm.goals]
    assert outcomes == [Result.NOT_REACHED, Result.NOT_REACHED, Result.REACHED]
    assert move.skills._arm_halt_reason is None


def test_the_plan_is_asked_for_goals_close_together(move):
    """The plan is sampled at the blended spacing, and at the usual one without the parameter."""
    move()
    move.skills.set_parameters([Parameter('blend_planned_moves', value=False)])
    move()
    steps = [call.args[3:5] for call in move.skills.arm_planner.plan.call_args_list]
    assert steps == [(base.BLEND_STEP_M, base.BLEND_STEP_RAD),
                     (base.DIRECT_GOAL_MAX_M, base.DIRECT_GOAL_MAX_RAD)]


def test_no_goal_goes_out_before_the_one_before_is_due(move):
    """A hand that is near at once still waits for the plan's time, so it never outruns it."""
    began = time.monotonic()
    _, arm = move()
    for goal, due in zip(arm.goals[1:], TIMES):
        assert goal.sent - began >= due - 0.005


@pytest.mark.parametrize('at', [0, 1])
def test_a_hand_that_stays_behind_ends_the_move(move, at):
    """A hand that does not come near a goal in time gets no newer one and its goal is canceled."""
    reached, arm = move({at: 'off'})
    assert not reached
    assert len(arm.goals) == at + 1 and arm.goals[-1].canceled


def test_a_slow_hand_is_waited_for_while_it_comes_nearer(move):
    """A hand that needs longer than NO_PROGRESS_SEC but keeps coming does not end the move."""
    reached, arm = move({1: 'slow'})
    assert reached and len(arm.goals) == 3
    assert arm.goals[2].sent - arm.goals[1].sent > base.NO_PROGRESS_SEC


def test_a_slow_hand_is_not_waited_for_without_end(move, monkeypatch):
    """A move that falls BLEND_LATE_MAX_SEC behind its plan ends, its goal canceled."""
    monkeypatch.setattr(base, 'BLEND_LATE_MAX_SEC', 0.2)
    reached, arm = move({1: 'slow'})
    assert not reached and len(arm.goals) == 2 and arm.goals[1].canceled


def test_a_hand_that_stops_within_the_split_tolerance_goes_on(move):
    """A goal on the way counts as reached 23 mm off, as in a move that stops at each goal."""
    reached, arm = move({1: 'stand'})
    assert reached and len(arm.goals) == 3
    assert arm.goals[2].sent - arm.goals[1].sent >= base.NO_PROGRESS_SEC


@pytest.mark.parametrize('at', [1, 2])
def test_a_refused_goal_leaves_none_running(move, at):
    """SAFETY: the goal a refused one did not replace is canceled, and the arms halt."""
    reached, arm = move({at: 'refuse'})
    assert not reached
    assert len(arm.goals) == at + 1 and arm.goals[at - 1].canceled
    assert 'refused' in move.skills._arm_halt_reason
    # the skill's slot is kept until that goal has ended
    assert move.skills._open_results == [arm.goals[at - 1].result]


def test_a_goal_that_ends_by_itself_near_its_target_is_passed(move):
    """A goal the controller ended 10 mm short does not end the path."""
    reached, arm = move({0: 'short'})
    assert reached and len(arm.goals) == 3


def test_a_cancel_of_the_skill_cancels_the_running_goal(move):
    """SAFETY: a canceled skill leaves no arm goal running."""
    reached, arm = move({1: 'off'}, outer_gh=Mock(is_cancel_requested=False))
    assert not reached
    outer = Mock(is_cancel_requested=False)
    threading.Timer(0.12, lambda: setattr(outer, 'is_cancel_requested', True)).start()
    reached, arm = move({1: 'off'}, outer_gh=outer)
    assert not reached
    assert all(goal.result.done() for goal in arm.goals) and arm.goals[-1].canceled


def test_a_false_heartbeat_cancels_the_running_goal(move):
    """SAFETY: an estop on the way cancels the goal in flight and halts the arms."""
    threading.Timer(0.08, lambda: _beat(move.skills, False)).start()
    reached, arm = move({1: 'off'})
    assert not reached and arm.goals[-1].canceled
    assert move.skills.arm_halt_reason() is not None


def test_a_gap_in_the_feedback_only_makes_the_arms_later(move):
    """
    SAFETY: goals after a late feedback keep the plan's pace, and none is left out.

    With their old times they would all be overdue and go out as fast as the hand allows.
    """
    move.skills.arm_planner.plan.return_value = PlanOutcome(
        ok=True, poses=[{'left': _pose(0.30 + 0.02 * k)} for k in range(1, 9)],
        times=tuple(0.05 * k for k in range(1, 9)))
    reached, arm = move({1: 'gap'})
    assert reached and len(arm.goals) == 8
    after = arm.goals[2].sent
    assert after - arm.goals[1].sent >= 0.25
    for number, goal in enumerate(arm.goals[3:], 1):
        assert goal.sent - after >= 0.05 * number - base.BLEND_CATCH_UP_SEC - 0.005
    assert arm.goals[-1].sent - after >= 0.15


def _alone(skills, script, **kwargs):  # noqa: F811
    """Send one direct 5 cm goal to an arm that plays `script`; return (reached, arm, s)."""
    skills.measured_frame_pose = lambda frame, *args: _pose(0.30)
    skills._retract_after_trip = Mock()
    arm, began = Arm(script), time.monotonic()
    skills.grasp_target_cli = arm
    reached = skills._send_grasp_move({'left': _pose(0.35)}, 10.0, None, False, 'reach', **kwargs)
    return reached, arm, time.monotonic() - began


def test_a_hand_that_comes_no_nearer_ends_a_single_goal(move):
    """SAFETY: a hand held 50 mm off does not press on until the goal's timeout."""
    reached, arm, took = _alone(move.skills, {0: 'off'})
    assert not reached and arm.goals[0].canceled and took < 1.0
    assert move.skills._arm_halt_reason is None


def test_a_hand_that_still_comes_nearer_keeps_its_goal(move):
    """A single goal that takes longer than NO_PROGRESS_SEC is not stopped on its way."""
    reached, _, took = _alone(move.skills, {0: 'slow'}, stable_stop_msgs=5)
    assert reached and took > base.NO_PROGRESS_SEC

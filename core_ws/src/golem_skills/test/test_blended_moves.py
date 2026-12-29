"""Test that an arm move passes through its pose goals and stops only at the last one."""

import threading
import time
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Point, Pose, Quaternion
from golem_skills import base
from golem_skills.arm_planner import PlanOutcome
from golem_skills.skills.grasp import GraspSkill
import numpy as np
import pytest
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
    skills._latest_pinch_pose = lambda arm: _pose(0.30)
    # the last stretch is one goal
    path = [{'left': _pose(x)} for x in (0.32, 0.34, 0.45)]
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
    """The plan is sampled at the spacing the arms pass through."""
    move()
    assert move.skills.arm_planner.plan.call_args.args[3:5] == (
        base.BLEND_STEP_M, base.BLEND_STEP_RAD)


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
        ok=True, poses=[{'left': _pose(0.30 + 0.02 * k)} for k in range(1, 8)]
        + [{'left': _pose(0.55)}],
        times=tuple(0.05 * k for k in range(1, 9)))
    reached, arm = move({1: 'gap'})
    assert reached and len(arm.goals) == 8
    after = arm.goals[2].sent
    assert after - arm.goals[1].sent >= 0.25
    for number, goal in enumerate(arm.goals[3:], 1):
        assert goal.sent - after >= 0.05 * number - base.BLEND_CATCH_UP_SEC - 0.005
    assert arm.goals[-1].sent - after >= 0.15


@pytest.fixture
def row(skills, monkeypatch):  # noqa: F811
    """Yield a function that sends a straight 7.6 cm row and returns (reached, the arm)."""
    monkeypatch.setattr(base, 'NO_PROGRESS_SEC', 0.3)
    skills._latest_pinch_pose = lambda arm: _pose(0.30)
    skills.measured_frame_pose = lambda frame, *args: _pose(0.30)
    skills._pinch_offset = lambda frame: np.eye(4)
    skills._retract_after_trip = Mock()
    _beat(skills, True)
    _joints(skills, 'left_ankle_roll_joint')

    def run(script=None, end=0.376, **kwargs):
        """Send the row to an arm that plays `script`."""
        arm = skills.grasp_target_cli = Arm(script)
        kwargs = {'speed': 0.4, 'duration_sec': 5.0, 'outer_gh': None, 'label': 'transit',
                  'lin_tol': 0.025, 'ang_tol': 0.1, **kwargs}
        frame = skills.robot.pinch_frames['left']
        return skills.move_frame_along(frame, _pose(0.30), _pose(end), **kwargs), arm
    run.skills = skills
    return run


def _direct(skills, end):  # noqa: F811
    """Send an unplanned move of the left hand from 0.30 to `end`; return (reached, arm, s)."""
    arm = skills.grasp_target_cli = Arm()
    began = time.monotonic()
    reached = skills._send_grasp_move({'left': _pose(end)}, 10.0, None, False, 'lift')
    return reached, arm, time.monotonic() - began


def _ahead(arm):
    """Return how far ahead (m) each goal of `arm` was."""
    return [goal.request.left.pose.position.x for goal in arm.goals]


def test_a_straight_row_is_passed_through_to_its_end(row):
    """The goals are at most 2 cm apart, each replaced by the next, and the last one is reached."""
    reached, arm = row()
    assert reached
    assert _ahead(arm) == pytest.approx([0.319, 0.338, 0.357, 0.376])
    assert not any(goal.canceled for goal in arm.goals[:-1])


def test_a_long_unplanned_move_is_passed_through_at_a_bounded_speed(row):
    """SAFETY: goals 2 cm apart lead up to the last short one, no faster than BLEND_ROW_SPEED."""
    reached, arm, _ = _direct(row.skills, 0.59)
    assert reached
    *way, end = _ahead(arm)
    assert end == 0.59 and max(np.diff([0.30] + way)) <= base.BLEND_STEP_M + 1e-6
    assert base.LAST_GOAL_M <= end - way[-1] <= base.LAST_GOAL_M + base.BLEND_STEP_M
    assert not any(goal.canceled for goal in arm.goals)
    assert arm.goals[-1].sent - arm.goals[0].sent > 0.8 * (way[-1] - way[0]) / (
        1.5 * base.BLEND_ROW_SPEED)


@pytest.mark.parametrize('ends, alone', [
    # both hands must be near their ends; one that waits at its end is
    ({'left': 0.51, 'right': 0.30}, False), ({'left': 0.51, 'right': 0.51}, False),
    ({'left': 0.34, 'right': 0.30}, True)])
def test_the_last_short_stretch_is_one_goal(ends, alone):
    """The hands stand clear of an end pose the arm controller refuses, not beside it."""
    starts, step = {arm: _pose(0.30) for arm in ends}, 0.03
    goals = base.split_direct_goal(starts, {a: _pose(x) for a, x in ends.items()}, step, 0.07)
    left, due = base.with_one_last_goal(goals, tuple(range(1, len(goals) + 1)))
    ahead = [goal['left'].position.x for goal in left]
    assert left[:-1] == goals[:len(left) - 1] and left[-1] == goals[-1]
    assert len(due) == len(left) and (len(left) == 1) == alone
    if not alone:
        # the goal before is the nearest one farther than LAST_GOAL_M from the end
        assert base.LAST_GOAL_M < ahead[-1] - ahead[-2] <= base.LAST_GOAL_M + step


def test_a_turn_at_the_end_keeps_its_goals():
    """A stretch short in m but long in rad is not one goal."""
    turned = Pose(position=_pose(0.32).position, orientation=Quaternion(z=0.6, w=0.8))
    goals = base.split_direct_goal({'left': _pose(0.30)}, {'left': turned}, 0.02, 0.07)
    left, _ = base.with_one_last_goal(goals, tuple(range(len(goals))))
    assert len(goals) - 3 <= len(left) < len(goals)


def test_a_short_unplanned_move_is_one_goal(row):
    """A step no longer than DIRECT_GOAL_MAX_M goes out at once, as the last steps of a grasp."""
    reached, arm, _ = _direct(row.skills, 0.39)
    assert reached and len(arm.goals) == 1


def test_a_row_starts_and_ends_slowly():
    """The poses are due along a smoothstep whose mean speed is the one asked for."""
    due = np.array(base.row_times(10, _pose(0.3), _pose(0.5), 0.2))
    assert due[-1] == pytest.approx(1.0)
    share = due * due * (3.0 - 2.0 * due)
    assert share == pytest.approx(np.arange(1, 11) / 10)


def test_a_row_follows_the_pelvis(row):
    """Each goal is stated in the pelvis frame as it is when the goal goes out."""
    drift = [0.0]

    def live(pose):
        """Return `pose` 5 mm farther ahead at every call."""
        drift[0] += 0.005
        return _pose(pose.position.x + drift[0])
    reached, arm = row(live=live)
    assert reached
    assert np.diff(_ahead(arm)) == pytest.approx([0.024, 0.024, 0.024])


@pytest.mark.parametrize('lost_after', [0, 4])
def test_a_row_ends_when_the_world_frame_is_lost(row, lost_after):
    """SAFETY: without the live pose no further goal goes out and none is left running."""
    calls = [0]

    def live(pose):
        """Return `pose` for the first `lost_after` calls, then None."""
        calls[0] += 1
        return pose if calls[0] <= lost_after else None
    reached, arm = row(live=live)
    assert not reached
    assert len(arm.goals) < 4 and all(goal.result.done() for goal in arm.goals)


def test_a_tight_row_does_not_pass_a_hand_that_stands_off(row):
    """SAFETY: a hand held 23 mm off ends a descent, whose tolerance is 12.5 mm."""
    reached, arm = row({1: 'stand'}, lin_tol=0.0125, ang_tol=0.05)
    assert not reached and len(arm.goals) == 2 and arm.goals[1].canceled


@pytest.mark.parametrize('end, reached', [(0.376, False), (0.224, True)])
def test_the_balance_guard_lets_only_a_row_inward_go_on(row, end, reached):
    """SAFETY: while the guard warns, a row away from the body stops and one toward it runs."""
    at = [0.30]
    row.skills._latest_pinch_pose = lambda arm: _pose(at[0])

    def live(pose):
        """Put the hand at the goal before."""
        at[0] = pose.position.x + (0.02 if end < 0.3 else -0.02)
        return pose
    row.skills.balance_halt_reason = lambda: 'the stance leans'
    row.skills._worst_leg_margin = lambda limits=None: ('left_ankle_roll_joint', 0.12)
    got, arm = row(end=end, live=live)
    assert got == reached
    assert row.skills._retract_after_trip.called != reached


class LineNode:
    """Stand in for a skill node that drives a straight line from x 0.30 and records its moves."""

    world_frame = 'odom'

    def __init__(self, row_ok=True):
        """Set whether the row is reached."""
        self.row_ok, self.moves = row_ok, []

    def get_logger(self):
        """Return a logger that keeps nothing."""
        return Mock()

    def _frame_pose_in_pelvis(self, frame):
        """Return the hand's pose at the start."""
        return _pose(0.30)

    def move_frame_along(self, frame, start, target, **kwargs):
        """Record a row by its end and speed."""
        self.moves.append(('row', round(target.position.x, 3), kwargs['speed']))
        return self.row_ok

    def move_frame_to(self, frame, target, **kwargs):
        """Record a step by its target; it is reached."""
        self.moves.append(('step', round(target.position.x, 3)))
        return True

    def line(self, end, last_m):
        """Drive the line to x `end` in 2 cm steps."""
        return GraspSkill._straight_line_move(
            self, 'left_pinch', _pose(end), Mock(remaining=lambda: 60.0),
            Mock(is_cancel_requested=False), 0.02, 0.35, 6.0, 0.0125, 0.05, 'descent',
            speed=0.08, last_m=last_m)


@pytest.mark.parametrize('end, last_m, moves', [
    (0.376, 0.0, [('row', 0.376, 0.08)]),
    # the step that ends 19 mm before the target is one of the last ones too
    (0.376, 0.02, [('row', 0.338, 0.08), ('step', 0.357), ('step', 0.376)]),
    (0.33, 0.02, [('step', 0.315), ('step', 0.33)]),
])
def test_a_line_stops_before_its_last_steps(end, last_m, moves):
    """SAFETY: a descent is passed through only up to `last_m` above the release pose."""
    node = LineNode()
    assert node.line(end, last_m)
    assert node.moves == moves


def test_a_line_ends_where_its_row_was_missed():
    """SAFETY: after a row that was not reached, the last steps to the object are not sent."""
    node = LineNode(row_ok=False)
    assert not node.line(0.376, 0.02)
    assert [move[0] for move in node.moves] == ['row']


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

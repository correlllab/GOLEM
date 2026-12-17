"""Test posture skip, fast gripper open settle, and pass-through intermediate waypoints."""

import types

from action_msgs.msg import GoalStatus
from golem_skills.base import (
    GRIPPER_MAX_WIDTH_MM,
    GRIPPER_OPEN_MIN_SETTLE_SEC,
    GRIPPER_SETTLE_SEC,
    POSTURE_FRESH_POSE_SEC,
    SkillsBase,
)
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.robots import robot_profile

PREP = robot_profile('h12').prep_posture


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


class _Clock:
    """Fake clock recording sleep durations."""

    def __init__(self):
        """Start with no recorded sleeps."""
        self.sleeps = []

    def sleep_for(self, duration):
        """Record the requested sleep duration [s]."""
        self.sleeps.append(duration.nanoseconds * 1e-9)


def _prep_pose(arm):
    """Return the prep posture of `arm` as a Pose."""
    x, y, z, qx, qy, qz, qw = PREP[arm]
    p = pose_at((x, y, z))
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


class _PostureFake:
    """Stand in for SkillsBase.goto_posture without balance warnings."""

    def __init__(self, hands, pose_time=0.0, now=0.1, halt=None):
        """Place hands at `hands` stamped at `pose_time`, at robot time `now`."""
        self.robot = robot_profile('h12')
        self._grasp_poses = {arm: (p, pose_time) for arm, p in hands.items()}
        self.now = now
        self.halt = halt
        self.moves = []
        self._last_planning_failed = False
        for name in ('goto_posture', '_latest_pinch_pose'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return fake robot time [s]."""
        return self.now

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def balance_halt_reason(self):
        """Return no balance warning."""
        return None

    def arm_halt_reason(self):
        """Return the scripted arm halt reason."""
        return self.halt

    def _posture_move(self, targets, timeout_sec, outer_gh, plan, tag):
        """Record a sent posture move."""
        self.moves.append((sorted(targets), plan, tag))
        return self.halt is None


def test_goto_posture_skips_when_freshly_within_tolerance():
    """goto_posture returns True without moving when every targeted arm is already there."""
    s = _PostureFake({arm: _prep_pose(arm) for arm in ('left', 'right')},
                     pose_time=1.0, now=1.2)
    assert s.goto_posture('prep', PREP)
    assert s.moves == []


def test_goto_posture_moves_when_cached_pose_is_stale():
    """goto_posture does not skip when the cached pose is older than POSTURE_FRESH_POSE_SEC."""
    s = _PostureFake({arm: _prep_pose(arm) for arm in ('left', 'right')},
                     pose_time=0.0, now=POSTURE_FRESH_POSE_SEC + 0.1)
    assert s.goto_posture('prep', PREP)
    assert len(s.moves) == 1


def test_goto_posture_does_not_skip_when_arm_is_halted():
    """SAFETY: goto_posture never reports success while an arm halt is active."""
    s = _PostureFake({arm: _prep_pose(arm) for arm in ('left', 'right')},
                     pose_time=1.0, now=1.1, halt='golem_safety estop latched')
    assert not s.goto_posture('prep', PREP)
    assert len(s.moves) == 1


class _GripperFake:
    """Stand in for SkillsBase.open_gripper with scripted aperture readings."""

    def __init__(self, state_mm=None, state_t=None, had_hold=False, now=10.0,
                 readings=()):
        """Initialise gripper state cache and scripted post-command readings [(dt, mm)]."""
        self.robot = robot_profile('h12')
        self._grip_hold = {'left': (None, None)} if had_hold else {}
        self._gripper_state_mm = {} if state_mm is None else {'left': state_mm}
        self._gripper_state_t = {} if state_t is None else {'left': state_t}
        self.now = now
        self._readings = list(readings)
        self._clock = _Clock()
        self.commands = []
        for name in ('open_gripper', '_wait_gripper_open_settle'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))
        self._gripper_at_open_target = SkillsBase._gripper_at_open_target

    def robot_now(self):
        """Return fake robot time [s]."""
        return self.now

    def get_clock(self):
        """Return fake clock."""
        return self._clock

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def set_gripper(self, arm, position_mm, speed=1.0):
        """Record the commanded aperture and clear any grip hold."""
        self._grip_hold.pop(arm, None)
        self.commands.append((arm, position_mm))
        return True

    def gripper_aperture_since(self, arm, since, wait_sec):
        """Advance fake robot time to the next scripted reading within wait_sec."""
        if not self._readings:
            self.now += wait_sec
            return None
        dt, mm = self._readings.pop(0)
        if dt > wait_sec:
            self.now += wait_sec
            return None
        self.now += dt
        return mm


def test_open_gripper_skips_settle_when_already_open():
    """open_gripper sends the command but skips sleeping when already open with no hold."""
    g = _GripperFake(state_mm=108.0, state_t=9.9, had_hold=False, now=10.0)
    assert g.open_gripper('left', 1.0)
    assert g.commands == [('left', GRIPPER_MAX_WIDTH_MM)]
    assert g._clock.sleeps == []
    assert g.now == 10.0


def test_open_gripper_settles_early_once_fingers_reach_target():
    """Opening from closed returns once two readings settle past GRIPPER_OPEN_MIN_SETTLE_SEC."""
    readings = [(0.10, 75.0), (0.10, 106.0), (0.08, 107.0), (0.05, 107.2)]
    g = _GripperFake(state_mm=50.0, state_t=9.9, had_hold=True, now=10.0,
                     readings=readings)
    assert g.open_gripper('left', 1.0)
    elapsed = g.now - 10.0
    assert GRIPPER_OPEN_MIN_SETTLE_SEC <= elapsed < GRIPPER_SETTLE_SEC
    assert g._clock.sleeps == []


def test_open_gripper_does_not_skip_when_hold_was_active():
    """Even if state reads near open, an active grip-hold triggers the settle wait."""
    readings = [(0.15, 106.5), (0.15, 106.5)]
    g = _GripperFake(state_mm=106.0, state_t=9.9, had_hold=True, now=10.0,
                     readings=readings)
    assert g.open_gripper('left', 1.0)
    assert g.now - 10.0 >= GRIPPER_OPEN_MIN_SETTLE_SEC


def test_open_gripper_falls_back_to_full_sleep_without_state_topic():
    """Without gripper state messages, open_gripper sleeps the full GRIPPER_SETTLE_SEC."""
    g = _GripperFake(state_mm=None, state_t=None, had_hold=False, now=10.0)
    assert g.open_gripper('left', 1.0)
    assert g._clock.sleeps == [GRIPPER_SETTLE_SEC]


class _FeedbackMsg:
    """Fake GraspFrameTarget feedback message."""

    def __init__(self, lin, ang):
        """Store errors on both arms."""
        self.feedback = types.SimpleNamespace(
            left_error_m=lin, left_error_rad=ang,
            right_error_m=lin, right_error_rad=ang)


class _ActionFake:
    """Stand in for SkillsBase._send_one_grasp_goal and _send_split_or_planned."""

    def __init__(self, feedbacks):
        """Play `feedbacks` [(lin, ang)] during each action goal."""
        self.feedbacks = list(feedbacks)
        self.grasp_target_cli = object()
        self._grasp_poses = {'right': (pose_at((0.20, -0.25, 0.10)), 0.0)}
        self._arm_halt_reason = None
        self._last_planning_failed = False
        self._last_goal_blocked = False
        self.seen_pass_through = []
        self.stopped_early = []
        for name in ('_send_one_grasp_goal', '_latest_pinch_pose',
                     '_note_arm_move_status'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return fake robot time."""
        return 0.0

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def arm_halt_reason(self):
        """Return no arm halt."""
        return None

    def _arm_move_halt_reason(self, *_a):
        """Return no in-flight halt."""
        return None

    def _send_action(self, _cli, _goal, feedback_cb=None, stop_event=None, **_kw):
        """Deliver scripted feedback; return None if stop_event fires, else SUCCEEDED."""
        for lin, ang in self.feedbacks:
            if feedback_cb is not None:
                feedback_cb(_FeedbackMsg(lin, ang))
            if stop_event is not None and stop_event.is_set():
                self.stopped_early.append(True)
                return None
        self.stopped_early.append(False)
        return types.SimpleNamespace(
            status=GoalStatus.STATUS_SUCCEEDED,
            result=types.SimpleNamespace(success=True, outcome=0, message='reached'))


def test_pass_through_waypoint_advances_immediately_on_tolerance():
    """pass_through=True sets stop_event on the first in-tolerance feedback without waiting."""
    fake = _ActionFake([(0.05, 0.02), (0.015, 0.02), (0.004, 0.01)])
    target = {'right': pose_at((0.30, -0.25, 0.10))}
    ok = fake._send_one_grasp_goal(
        target, 5.0, None, False, 'mid', stable_stop_msgs=12,
        lin_tol=0.02, ang_tol=0.08, pass_through=True)
    assert ok
    assert fake.stopped_early == [True]


def test_final_waypoint_does_not_pass_through():
    """With pass_through=False, a single in-tolerance message does not cancel the goal."""
    fake = _ActionFake([(0.05, 0.02), (0.004, 0.01)])
    target = {'right': pose_at((0.30, -0.25, 0.10))}
    ok = fake._send_one_grasp_goal(
        target, 5.0, None, False, 'final', stable_stop_msgs=12,
        lin_tol=0.01, ang_tol=0.05, pass_through=False)
    assert ok
    assert fake.stopped_early == [False]


def test_split_direct_goal_sets_pass_through_only_on_intermediates():
    """_send_split_or_planned sets pass_through=True on goals[:-1] and False on goals[-1]."""
    calls = []

    class _SplitFake:
        """Fake SkillsBase recording pass_through flags from _send_split_or_planned."""

        def robot_now(self):
            """Return fake robot time."""
            return 0.0

        def get_logger(self):
            """Return a silent logger."""
            return _Log()

        def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag,
                                 stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05,
                                 pass_through=False):
            """Record the goal tag and pass_through flag."""
            calls.append((tag, pass_through))
            return True

    fake = _SplitFake()
    fake._send_split_or_planned = types.MethodType(SkillsBase._send_split_or_planned, fake)
    starts = {'right': pose_at((0.20, -0.25, 0.10))}
    targets = {'right': pose_at((0.55, -0.25, 0.10))}
    assert fake._send_split_or_planned(
        targets, starts, 10.0, None, False, 'slide', None, 0.01, 0.05)
    assert len(calls) > 1
    assert all(pt for _, pt in calls[:-1])
    assert calls[-1][1] is False


def test_straight_line_move_passes_through_intermediate_segments():
    """_straight_line_move sets pass_through=True on all segments except the last."""
    from golem_skills.skills.grasp import GraspSkill
    calls = []

    class _LineFake:
        """Fake GraspSkill recording move_frame_to pass_through flags."""

        world_frame = 'odom'

        def _frame_pose_in_pelvis(self, _frame):
            """Return start pose."""
            return pose_at((0.25, -0.20, 0.10))

        def get_logger(self):
            """Return silent logger."""
            return _Log()

        def move_frame_to(self, _frame, _wp, **kw):
            """Record label and pass_through flag."""
            calls.append((kw['label'], kw.get('pass_through', False)))
            return True

    fake = _LineFake()
    fake._straight_line_move = types.MethodType(GraspSkill._straight_line_move, fake)
    run = types.SimpleNamespace(remaining=lambda: 60.0)
    gh = types.SimpleNamespace(is_cancel_requested=False)
    assert fake._straight_line_move(
        'right_grasp_frame', pose_at((0.25, -0.20, 0.02)), run, gh,
        0.02, 0.35, 6.0, 0.01, 0.05, 'descent')
    assert len(calls) == 4
    assert [pt for _, pt in calls] == [True, True, True, False]


def test_place_carry_to_any_target_falls_back_across_pointed_spots():
    """_carry_to_any_target tries each pointed spot in order and returns the first reached."""
    from builtin_interfaces.msg import Time
    from golem_skills.skills.place import PlaceSkill
    import numpy as np

    tried = []

    class _PlaceFake:
        """Fake PlaceSkill testing multi-point fallback."""

        world_frame = 'odom'

        def get_logger(self):
            """Return silent logger."""
            return _Log()

        def get_clock(self):
            """Return fake clock with zero timestamp."""
            return types.SimpleNamespace(
                now=lambda: types.SimpleNamespace(to_msg=lambda: Time()))

        def publish_tf(self, _tf):
            """Ignore TF broadcast."""

        def arm_halt_reason(self):
            """Return no halt."""
            return None

        def _tower_aim(self, _place, top_p, top_w):
            """Keep the pointed spot unchanged."""
            return top_p, top_w

        def _carry_to_release(self, _run, _gh, _arm, _place, aim_p, _aim_w, _h, _m):
            """Fail on the first spot and succeed on the second."""
            tried.append(tuple(aim_p))
            if len(tried) == 1:
                return None, None, 'unreachable'
            return 'left_grasp_frame', 'set down', None

    fake = _PlaceFake()
    fake._carry_to_any_target = types.MethodType(PlaceSkill._carry_to_any_target, fake)
    run = types.SimpleNamespace(remaining=lambda: 60.0)
    gh = types.SimpleNamespace(is_cancel_requested=False)
    p1 = np.array([0.45, 0.0, -0.10])
    p2 = np.array([0.35, 0.08, -0.10])
    frame, label, top_p, _top_w, err = fake._carry_to_any_target(
        run, gh, 'left', 'middle of table',
        [(p1, None, 'spot 1'), (p2, None, 'spot 2')], 0.0, None)
    assert err is None
    assert frame == 'left_grasp_frame'
    assert label == 'spot 2: set down'
    assert np.allclose(top_p, p2)
    assert len(tried) == 2

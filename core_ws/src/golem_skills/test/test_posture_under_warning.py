"""Test posture moves while the balance guard warns."""

import re
import types

from golem_skills.balance_guard import stance_advice
from golem_skills.base import SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.robots import robot_profile

PREP = robot_profile('h12').prep_posture
REASON = stance_advice('left_ankle_roll_joint', 0.12, 'warn margin 0.13 rad')
STEP = re.compile(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)')


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


def _prep_pose(arm):
    """Return the prep posture of `arm` as a Pose."""
    x, y, z, qx, qy, qz, qw = PREP[arm]
    p = pose_at((x, y, z))
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


class FakeSkills:
    """Stand in for SkillsBase around goto_posture while the guard warns (or not)."""

    def __init__(self, hands, warning=True):
        """Place the hands at `hands` (arm -> Pose); the guard warns with REASON if `warning`."""
        self.robot = robot_profile('h12')
        self._grasp_poses = {arm: (p, 0.0) for arm, p in hands.items()}
        self.warning = warning
        self.moves = []
        self._stance_halt = None
        self._last_planning_failed = False
        for name in ('goto_posture', '_posture_under_warning', '_latest_pinch_pose'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return robot time [s]."""
        return 0.0

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def balance_halt_reason(self):
        """Return the scripted warning."""
        return REASON if self.warning else None

    def _posture_move(self, targets, timeout_sec, outer_gh, plan, tag, travel_max=None):
        """Record the posture move and report it reached."""
        self.moves.append((sorted(targets), plan))
        return True


def test_an_inward_posture_goes_unplanned_while_the_guard_warns():
    """SAFETY: under a warning a posture bringing the hands in is sent unplanned, never planned."""
    s = FakeSkills({'left': _prep_pose('left'), 'right': pose_at((0.42, -0.22, 0.05))})
    assert s.goto_posture('prep', PREP)
    assert s.moves == [(['right'], False)]


def test_a_posture_already_reached_does_not_move():
    """A posture the hands are already at succeeds without a move."""
    s = FakeSkills({arm: _prep_pose(arm) for arm in ('left', 'right')})
    assert s.goto_posture('prep', PREP)
    assert s.moves == []


def test_an_outward_posture_is_refused_with_the_step():
    """SAFETY: a posture taking a hand outward is refused under a warning, with the step."""
    s = FakeSkills({'left': _prep_pose('left'), 'right': pose_at((0.10, -0.15, 0.10))})
    assert not s.goto_posture('prep', PREP)
    assert s.moves == []
    assert STEP.search(s._stance_halt)


def test_without_a_warning_the_posture_is_planned():
    """Without a warning the posture is the usual planned move."""
    s = FakeSkills({'left': _prep_pose('left'), 'right': pose_at((0.42, -0.22, 0.05))},
                   warning=False)
    assert s.goto_posture('prep', PREP)
    assert s.moves == [(['left', 'right'], True)]

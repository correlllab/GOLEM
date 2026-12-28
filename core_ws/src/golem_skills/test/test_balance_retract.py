"""Test an arm move under the balance guard: relieving moves run, nothing moves out."""

import math
import types

from golem_skills.arm_planner import PlanOutcome
from golem_skills.balance_guard import (LEG_FLOOR_MARGIN_RAD, LEG_RECOVERED_MARGIN_RAD,
                                        PULL_IN_MAX_M, arm_extension, relieves)
from golem_skills.base import SkillsBase
from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import pose_xyz
from golem_skills.robots import robot_profile
import numpy as np


class _Log:
    """Swallow log lines."""

    def info(self, *_a, **_k):
        """Drop an info line."""

    def warn(self, *_a, **_k):
        """Drop a warning."""

    def error(self, *_a, **_k):
        """Drop an error."""


class FakeSkills:
    """Stand in for SkillsBase around its arm moves; the right hand goes where each goal says."""

    def __init__(self, hand, margin, trip_on_goal=None, relief_per_goal=0.0):
        """Start the right hand at `hand` (x, y, z) with the least leg margin `margin` [rad]."""
        self.robot = robot_profile('h12')
        self._grasp_poses = {'right': (pose_at(hand), 0.0)}
        self.margin = margin
        self.relief = relief_per_goal
        self.trip_on_goal = trip_on_goal
        self.sent = []
        self._balance_trip = None
        self.arm_planner = types.SimpleNamespace(
            plan=lambda targets, *_a, **_k: PlanOutcome(ok=True, poses=[targets]))
        for name in ('_send_grasp_move', '_send_split_or_planned', '_retract_after_trip',
                     '_send_relieving', '_latest_pinch_pose', '_arm_move_halt_reason'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def latest_joint_state(self):
        """Return no joint state for the stub arm planner."""
        return None

    def hand(self):
        """Return the right hand's position now."""
        return pose_xyz(self._grasp_poses['right'][0])

    def robot_now(self):
        """Return robot time [s]."""
        return 0.0

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def arm_halt_reason(self):
        """Return no arm halt."""
        return None

    def balance_halt_reason(self):
        """Warn while the margin is under the recovered margin."""
        return 'off balance: test' if self.margin < LEG_RECOVERED_MARGIN_RAD else None

    def _worst_leg_margin(self):
        """Return the scripted least margin."""
        return ('left_ankle_roll_joint', self.margin, 0.0, -0.26, 0.26)

    def measured_frame_pose(self, frame):
        """Return the hand's pose now."""
        return self._grasp_poses['right'][0]

    def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag,
                             stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05):
        """Record the goal; consult the guard as the real halt check does; move the hand."""
        starts = {'right': self._grasp_poses['right'][0]}
        self.sent.append((tag, pose_xyz(targets['right'])))
        if (self.trip_on_goal is None or len(self.sent) == self.trip_on_goal) \
                and self._arm_move_halt_reason(targets, do_plan, starts) is not None:
            return False
        self._grasp_poses['right'] = (targets['right'], 0.0)
        self.margin += self.relief
        return True


def _ext(xyz):
    """Return the right arm's extension at hand position `xyz`."""
    return arm_extension('right', pose_at(xyz))


def test_an_inward_move_runs_while_the_guard_warns():
    """SAFETY: an unplanned move that brings the hand in is not stopped by a low margin."""
    s = FakeSkills((0.42, -0.22, 0.05), margin=0.12)
    assert s._send_grasp_move({'right': pose_at((0.40, -0.21, 0.05))}, 10, None, False, 'in')
    assert [t for t, _ in s.sent] == ['in']


def test_an_outward_move_is_stopped_and_pulled_in():
    """SAFETY: a move out is stopped, and the hand is pulled in, never past where it stopped."""
    s = FakeSkills((0.40, -0.20, 0.05), margin=0.12, relief_per_goal=0.02)
    stop = s.hand()
    assert not s._send_grasp_move({'right': pose_at((0.48, -0.20, 0.05))}, 10, None, False,
                                  'out')
    pulls = [p for t, p in s.sent if 'pull-in' in t]
    assert pulls
    assert all(_ext(p) <= _ext(stop) + 1e-9 for p in pulls)
    assert all(abs(p[2] - 0.05) < 1e-9 for p in pulls)
    assert _ext(stop) - _ext(s.hand()) <= PULL_IN_MAX_M + 1e-9


def test_a_planned_move_is_never_relieving():
    """SAFETY: a planned goal stops while the guard warns, even toward the body."""
    s = FakeSkills((0.40, -0.20, 0.05), margin=0.12, relief_per_goal=0.05)
    assert not s._send_grasp_move({'right': pose_at((0.25, -0.28, 0.18))}, 10, None, True,
                                  'prep')
    assert s.sent[0][0] == 'prep'


def test_a_trip_returns_to_a_start_nearer_the_body():
    """A tripped reach out goes back to its start, which is nearer the body."""
    s = FakeSkills((0.30, -0.20, 0.10), margin=0.20, trip_on_goal=2)
    start = s.hand()
    s.margin = 0.12
    assert not s._send_grasp_move({'right': pose_at((0.50, -0.20, 0.10))}, 10, None, False,
                                  'reach')
    assert np.allclose(s.hand(), start)
    assert all(_ext(p) <= _ext((0.40, -0.20, 0.10)) + 1e-9
               for t, p in s.sent if 'retract' in t)


def test_inside_the_floor_nothing_moves_after_the_stop():
    """SAFETY: inside the floor margin even an inward goal stops, and no recovery move runs."""
    s = FakeSkills((0.42, -0.22, 0.05), margin=LEG_FLOOR_MARGIN_RAD - 0.01)
    assert not s._send_grasp_move({'right': pose_at((0.40, -0.21, 0.05))}, 10, None, False,
                                  'in')
    assert len(s.sent) <= 2
    assert np.allclose(s.hand(), (0.42, -0.22, 0.05))


def test_place_retreat_steps_relieve():
    """Place's retreat (climb 4 cm, then 8 cm in toward the body's axis) counts as relieving."""
    start = pose_at((0.40, -0.20, 0.00))
    up = pose_at((0.40, -0.20, 0.04))
    assert relieves('right', start, up, 0.0)
    d = math.hypot(0.40, -0.20)
    inward = pose_at((0.40 - 0.08 * 0.40 / d, -0.20 + 0.08 * 0.20 / d, 0.04))
    assert relieves('right', up, inward, 0.0)

"""Test that an arm move the balance guard stops retracts to where it started."""

import types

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
    """Stand in for SkillsBase around _send_grasp_move; the hand moves to each goal sent."""

    def __init__(self, trip_on_goal=None, halt=None):
        """Trip the guard on goal number `trip_on_goal` (1-based); `halt` is the arm halt."""
        self.robot = robot_profile('h12')
        self.hand = {'left': pose_at((0.33, 0.25, 0.18))}
        self.sent = []
        self.trip_on_goal = trip_on_goal
        self.halt = halt
        self._balance_trip = None
        self._grasp_poses = {'left': (self.hand['left'], 0.0)}
        for name in ('_send_grasp_move', '_send_split_or_planned', '_retract_after_trip',
                     '_latest_pinch_pose'):
            setattr(self, name, types.MethodType(getattr(SkillsBase, name), self))

    def robot_now(self):
        """Return robot time [s]."""
        return 0.0

    def get_logger(self):
        """Return a silent logger."""
        return _Log()

    def arm_halt_reason(self):
        """Return the scripted arm halt."""
        return self.halt

    def measured_frame_pose(self, frame):
        """Return the hand's pose now."""
        return self.hand['left']

    def _send_one_grasp_goal(self, targets, duration_sec, outer_gh, do_plan, tag,
                             stable_stop_msgs=None, lin_tol=0.01, ang_tol=0.05, balance=True):
        """Record the goal; move the hand there, or halfway and trip the guard."""
        self.sent.append((tag, balance, pose_xyz(targets['left'])))
        if balance and len(self.sent) == self.trip_on_goal:
            a, b = pose_xyz(self.hand['left']), pose_xyz(targets['left'])
            self.hand['left'] = pose_at((a + b) / 2.0)
            self._grasp_poses['left'] = (self.hand['left'], 0.0)
            self._balance_trip = 'off balance: test'
            return False
        self.hand['left'] = targets['left']
        self._grasp_poses['left'] = (self.hand['left'], 0.0)
        return True


def test_a_move_without_a_trip_does_not_retract():
    """A move the guard leaves alone ends where it was sent."""
    s = FakeSkills()
    assert s._send_grasp_move({'left': pose_at((0.30, 0.25, 0.20))}, 10, None, True, 'move')
    assert [t for t, _, _ in s.sent] == ['move']


def test_a_tripped_move_retracts_to_its_start_without_the_guard():
    """SAFETY: a move the guard stops goes back to its start, its goals free of the guard."""
    s = FakeSkills(trip_on_goal=1)
    start = pose_xyz(s.hand['left'])
    assert not s._send_grasp_move({'left': pose_at((0.30, 0.45, 0.10))}, 10, None, True, 'look')
    tags = [t for t, _, _ in s.sent]
    assert tags[0] == 'look' and all('retract' in t for t in tags[1:])
    assert all(not b for _, b, _ in s.sent[1:])
    assert np.allclose(pose_xyz(s.hand['left']), start)
    assert s._balance_trip is None


def test_a_long_retraction_is_split():
    """SAFETY: a retraction longer than one direct step goes in short goals."""
    s = FakeSkills(trip_on_goal=3)
    start = pose_xyz(s.hand['left'])
    assert not s._send_grasp_move({'left': pose_at((0.33, 0.25, -0.30))}, 30, None, False, 'down')
    retract = [p for t, _, p in s.sent if 'retract' in t]
    assert len(retract) >= 2
    steps = np.linalg.norm(np.diff(np.vstack([retract]), axis=0), axis=1)
    assert np.all(steps <= 0.10 + 1e-6)
    assert np.allclose(retract[-1], start)

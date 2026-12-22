"""Test the choice of remembered views and the walk to them, without ROS communication."""

import math
from types import SimpleNamespace
import threading

import pytest

from golem_skills.skills.navigate import NavigateSkill, viewpoints

HERE = (0.0, 0.0, 0.0)


def test_viewpoints_drop_weak_near_and_repeated_views():
    """Weak hits, the view from here and repeats of a better hit are dropped, in rank order."""
    hits = [((0.1, 0.0, 0.1), 0.30), ((2.0, 0.0, 0.0), 0.29), ((2.1, 0.1, 0.1), 0.28),
            ((2.0, 0.0, math.pi), 0.27), ((5.0, 0.0, 0.0), 0.10)]
    assert viewpoints(hits, [HERE], 0.2, 5) == [hits[1], hits[3]]


def test_viewpoints_yaw_wraps_and_limit_holds():
    """Yaws either side of pi are one view, and at most `limit` poses are returned."""
    hits = [((2.0, 0.0, 3.1), 0.3), ((2.0, 0.0, -3.1), 0.3), ((4.0, 0.0, 0.0), 0.3)]
    assert viewpoints(hits, [HERE], 0.0, 5) == [hits[0], hits[2]]
    assert viewpoints(hits, [HERE], 0.0, 1) == [hits[0]]


class Skill(NavigateSkill):
    """Stand in for SkillsNode: scripted retrieval, walks and looks."""

    def __init__(self, hits, seen_at=(), walk_errors=(), enabled=True, hint=None):
        """`seen_at`: the x of the poses the object is in view from."""
        self.hits, self.seen_at, self.walk_errors = hits, seen_at, dict(walk_errors)
        self.at, self.walked, self.halt = 0.0, [], None
        self.clock, self.settled_at, self.looks = 0.0, None, []
        self._step_slot = threading.Lock()
        self.params = {'memory_navigate': enabled, 'memory_min_score': 0.2,
                       'memory_max_views': 3}
        self.robot = SimpleNamespace(prep_posture={})
        self.object_memory = SimpleNamespace(hint=lambda *a: (hint, 'none'))

    def get_parameter(self, name):
        """Return a scripted parameter."""
        return SimpleNamespace(value=self.params[name])

    def get_logger(self):
        """Return a silent logger."""
        return SimpleNamespace(info=lambda *_: None)

    def _step_base_pose(self, _frame=None):
        """Coast forward until `settled_at`, then stand."""
        moving = self.settled_at is not None and self.clock < self.settled_at
        return ((self.clock if moving else self.settled_at or 0.0, 0.0, 0.0), 0.0), None

    def _step_config(self):
        return SimpleNamespace(still_sec=1.0, still_max_wait=6.0, still_lin=0.03, still_ang=0.02)

    def _sleep_robot(self, seconds, _stop):
        self.clock += seconds

    def goto_posture(self, *_a, **_k):
        """Reach every posture."""
        return True

    def arm_halt_reason(self):
        """Return the scripted halt."""
        return self.halt

    def robot_now(self):
        """Return the scripted time."""
        return self.clock

    def pelvis_in_world(self):
        """Return no pose."""
        return None

    def _retrieve(self, *_a):
        return self.hits, None

    def _walk_to(self, x, y, yaw, run, gh):
        assert self._step_slot.locked()
        self.walked.append(x)
        if x in self.walk_errors:
            return self.walk_errors[x]
        self.at = x
        return None

    def _head_sees(self, *_a):
        self.looks.append(self.clock)
        return self.at in self.seen_at


def test_viewpoints_aim_at_the_middle_of_a_view():
    """A best-scored frame taken in a turn gives way to the poses its view was mostly seen from."""
    turning = ((-0.02, -0.14, -2.69), 0.068)
    standing = [((0.16, -0.04, -3.12), 0.049), ((0.15, -0.04, -3.12), 0.043),
                ((0.16, -0.04, 3.14), 0.043)]
    (pose, score), = viewpoints([turning, *standing], [(1.6, -0.1, -0.1)], 0.025, 3)
    assert abs(pose[2]) > 3.1 and score == 0.068


HITS = [((2.0, 0.0, 0.0), 0.3), ((4.0, 0.0, 0.0), 0.3), ((6.0, 0.0, 0.0), 0.3)]
GH = SimpleNamespace(is_cancel_requested=False)
RUN = SimpleNamespace(remaining=lambda: 100.0)


def test_walks_on_until_the_object_is_seen():
    """A view without the object leads to the next; the walk stops where it is seen."""
    s = Skill(HITS, seen_at=(4.0,))
    where, err = s.walk_to_remembered('mug', RUN, GH)
    assert err is None and where.startswith('(4.00') and s.walked == [2.0, 4.0]
    assert not s._step_slot.locked()


def test_looks_only_once_the_base_has_settled():
    """The look on arrival waits out the coast after Nav2's success, but not for ever."""
    s = Skill(HITS, seen_at=(2.0,))
    s.settled_at = 2.0
    assert s.walk_to_remembered('mug', RUN, GH)[1] is None
    assert 2.9 <= s.looks[0] <= 3.5
    s = Skill(HITS, seen_at=(2.0,))
    s.settled_at = 100.0
    assert s.walk_to_remembered('mug', RUN, GH)[1] is None
    assert 5.9 <= s.looks[0] <= 6.3


def test_a_retrieval_hit_alone_is_not_found():
    """Every view visited without a detection is a failure that names each of them."""
    s = Skill(HITS, walk_errors={4.0: 'blocked'})
    where, err = s.walk_to_remembered('mug', RUN, GH)
    assert where is None and s.walked == [2.0, 4.0, 6.0]
    assert 'blocked' in err and 'not in view there' in err


def test_no_walk_without_a_view_worth_it():
    """Scores under memory_min_score move nothing."""
    s = Skill([((2.0, 0.0, 0.0), 0.1)])
    assert 'no other view' in s.walk_to_remembered('mug', RUN, GH)[1]
    assert s.walked == []


def test_a_running_step_or_a_halt_stops_the_walk():
    """The base has one driver, and a lost heartbeat ends the search."""
    s = Skill(HITS)
    s._step_slot.acquire()
    assert '/skill/step' in s.walk_to_remembered('mug', RUN, GH)[1]
    s._step_slot.release()
    s.halt = 'no heartbeat'
    assert s.walk_to_remembered('mug', RUN, GH) == (None, 'no heartbeat')
    assert s.walked == [2.0]


@pytest.mark.parametrize('kwargs', [{'enabled': False}, {'hint': object()}, {'seen_at': (0.0,)}])
def test_bring_into_view_stays_when_off_or_at_hand(kwargs):
    """With the parameter off, a usable hint or the object in view, the robot stays."""
    s = Skill(HITS, **kwargs)
    assert s.bring_into_view('mug', RUN, GH) is None and s.walked == []


def test_bring_into_view_walks():
    """An object out of view is walked to."""
    s = Skill(HITS, seen_at=(2.0,))
    assert s.bring_into_view('mug', RUN, GH) is None and s.walked == [2.0]

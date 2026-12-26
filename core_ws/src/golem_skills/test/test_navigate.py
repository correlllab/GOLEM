"""Test the choice of remembered views, without ROS communication."""

import math
from types import SimpleNamespace

import pytest

from golem_skills.robots import robot_profile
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


def test_viewpoints_aim_at_the_middle_of_a_view():
    """A best-scored frame taken in a turn gives way to the poses its view was mostly seen from."""
    turning = ((-0.02, -0.14, -2.69), 0.068)
    standing = [((0.16, -0.04, -3.12), 0.049), ((0.15, -0.04, -3.12), 0.043),
                ((0.16, -0.04, 3.14), 0.043)]
    (pose, score), = viewpoints([turning, *standing], [(1.6, -0.1, -0.1)], 0.025, 3)
    assert abs(pose[2]) > 3.1 and score == 0.068


class Arms:
    """Stand in for SkillsNode's arms: what the hands hold and where they are."""

    arms_ready_to_walk = NavigateSkill.arms_ready_to_walk
    _walk_to = NavigateSkill._walk_to

    def __init__(self, robot='h12', at_home=False, moves=True, held=None, empty=True,
                 halt=None):
        """Set where the arms are, whether they can move, and what each hand reads."""
        self.robot, self.at_home, self.moves, self.sent = robot_profile(robot), at_home, moves, []
        self.object_memory = SimpleNamespace(held_by=lambda arm: held if arm == 'right' else None)
        self.arm_halt_reason = lambda: halt
        self._hand_empty = lambda arm: empty or arm == 'left'
        self._navigate_cli = SimpleNamespace(wait_for_server=lambda timeout_sec: True)

    def arms_at(self, posture):
        """Return whether the arms are at home, the only posture asked for."""
        assert posture is self.robot.walk_posture
        return self.at_home

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the move and return whether it reached."""
        self.sent.append((name, posture))
        return self.moves


def test_the_h12_walks_with_its_arms_at_home():
    """The arms go home before a walk, are left alone once there, and the G1's always are."""
    arms = Arms()
    assert arms.arms_ready_to_walk(None) is None
    assert arms.sent == [('home', robot_profile('h12').walk_posture)]
    for arms in (Arms(at_home=True), Arms(robot='g1', held='a cup')):
        assert arms.arms_ready_to_walk(None) is None and arms.sent == []


@pytest.mark.parametrize('state, reason', [
    ({'held': 'a cup'}, "the right hand holds 'a cup'"),
    ({'empty': False}, 'the right hand may hold something'),
    ({'moves': False}, "did not reach 'home'"),
    ({'at_home': True, 'halt': 'safety heartbeat silent'}, 'heartbeat silent'),
])
def test_no_walk_with_hands_outside_nav2s_outline(state, reason):
    """
    SAFETY: no goal goes to Nav2 while a hand holds something or the arms are not home.

    Arms has no clock and no _send_action, so a walk past the refusal would raise.
    """
    arms = Arms(**state)
    assert reason in arms._walk_to(1.0, 0.0, 0.0, None, None)
    if 'moves' not in state:
        assert arms.sent == []

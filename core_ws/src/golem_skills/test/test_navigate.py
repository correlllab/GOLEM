"""Test the choice of remembered views, without ROS communication."""

import math
from types import SimpleNamespace

from golem_control.model.profile import load_profile
import pytest

from golem_skills.robots import robot_profile
from golem_skills.skills.navigate import (
    HOME_JOINT_TOL,
    NavigateSkill,
    UNWIND_MAX,
    viewpoints,
)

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
    """Stand in for SkillsNode's arms: what the hands hold, where they and the joints are."""

    arms_ready_to_walk = NavigateSkill.arms_ready_to_walk
    _joints_off_home = NavigateSkill._joints_off_home
    _walk_to = NavigateSkill._walk_to

    def __init__(self, robot='h12', at_home=False, fails='', held=None, empty=True,
                 halt=None, joints=(), silent=False):
        """
        Set where the arms are, which posture fails, and what the hands and the joints read.

        `joints`: how far left_shoulder_roll_joint is from home [rad] at each reading, the
        last one for good; none: home.
        """
        self.robot, self.at_home, self.fails, self.sent = robot_profile(robot), at_home, fails, []
        self.object_memory = SimpleNamespace(held_by=lambda arm: held if arm == 'right' else None)
        self.arm_halt_reason = lambda: halt
        self._hand_empty = lambda arm: empty or arm == 'left'
        self._navigate_cli = SimpleNamespace(wait_for_server=lambda timeout_sec: True)
        self.joints, self.silent = list(joints) or [0.0], silent
        self.robot_now = lambda: 7.0
        self.get_logger = lambda: SimpleNamespace(warn=lambda text: None)

    def arms_at(self, posture):
        """Return whether the hands are at home, the only posture asked for."""
        assert posture is self.robot.walk_posture
        return self.at_home

    def goto_posture(self, name, posture, outer_gh=None):
        """Record the move and return whether it reached."""
        self.sent.append((name, posture))
        return name != self.fails

    def joint_positions_since(self, names, since, wait_sec):
        """Return every arm joint at home but the left shoulder roll; only new readings count."""
        assert since == self.robot_now() and wait_sec > 0.0
        profile = load_profile('h12')
        assert tuple(names) == tuple(profile.enabled_joints)
        q = dict(zip(names, profile.named_configs['home']))
        q['left_shoulder_roll_joint'] += self.joints.pop(0) if self.joints[1:] else self.joints[0]
        return None if self.silent else q


HOME, UNWIND = (('home', robot_profile('h12').walk_posture),
                ('unwind', robot_profile('h12').walk_unwind))


def test_the_h12_walks_with_its_arms_at_home():
    """The arms go home before a walk, are left alone once there, and the G1's always are."""
    arms = Arms()
    assert arms.arms_ready_to_walk(None) is None
    assert arms.sent == [HOME]
    for arms in (Arms(at_home=True), Arms(robot='g1', held='a cup')):
        assert arms.arms_ready_to_walk(None) is None and arms.sent == []


@pytest.mark.parametrize('at_home', [True, False])
def test_an_elbow_out_is_brought_in_before_a_walk(at_home):
    """With the hands home and an elbow out, the arms go by the unwinding posture once."""
    arms = Arms(at_home=at_home, joints=[0.55, 0.03])
    assert arms.arms_ready_to_walk(None) is None
    assert arms.sent == ([] if at_home else [HOME]) + [UNWIND, HOME]


@pytest.mark.parametrize('off', [UNWIND_MAX + 0.1, math.nan])
def test_an_elbow_bent_the_other_way_is_not_unwound(off):
    """SAFETY: a joint too far off home, or without a number, refuses the walk at once."""
    arms = Arms(at_home=True, joints=[off])
    assert f'left_shoulder_roll_joint by {off:+.2f} rad' in arms.arms_ready_to_walk(None)
    assert arms.sent == []


@pytest.mark.parametrize('sag', [-0.9, 0.9])
def test_a_good_home_may_sag(sag):
    """A joint inside the tolerance, to either side, is home: the arms do not move again."""
    arms = Arms(at_home=True, joints=[sag * HOME_JOINT_TOL])
    assert arms.arms_ready_to_walk(None) is None and arms.sent == []


@pytest.mark.parametrize('state, reason', [
    ({'held': 'a cup'}, "the right hand holds 'a cup'"),
    ({'empty': False}, 'the right hand may hold something'),
    ({'fails': 'home'}, "did not reach 'home'"),
    ({'at_home': True, 'halt': 'safety heartbeat silent'}, 'heartbeat silent'),
    ({'joints': [0.55]}, 'left_shoulder_roll_joint by +0.55 rad'),
    ({'joints': [-0.13]}, 'left_shoulder_roll_joint by -0.13 rad'),
    ({'at_home': True, 'joints': [math.nan]}, 'left_shoulder_roll_joint by +nan rad'),
    ({'joints': [0.55, 0.0], 'fails': 'unwind'}, 'unwinding the arms failed'),
    ({'at_home': True, 'silent': True}, 'the arm joints are not measured'),
])
def test_no_walk_with_the_arms_outside_nav2s_outline(state, reason):
    """
    SAFETY: no goal goes to Nav2 while a hand holds something or an arm is not home.

    Arms has no clock and no _send_action, so a walk past the refusal would raise.
    """
    arms = Arms(**state)
    assert reason in arms._walk_to(1.0, 0.0, 0.0, None, None)
    if state.keys() & {'held', 'empty', 'halt', 'silent'}:
        assert arms.sent == []


def test_a_find_says_where_and_how_large():
    """The text has the detection's middle and size, which tell a wrong object from the right."""
    import numpy as np
    from golem_skills.skills.navigate import place_text
    cloud = np.random.default_rng(0).uniform((1.0, 0.0, 0.0), (1.1, 0.4, 0.2), (4000, 3))
    text = place_text(cloud)
    assert 'pelvis (1.05, 0.20, 0.10) m' in text and '10 x 38 x 19 cm' in text

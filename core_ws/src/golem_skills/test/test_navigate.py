"""Test the choice of remembered views, without ROS communication."""

import math
from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time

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


def test_the_arms_stay_as_they_are_for_a_walk():
    """Nothing asks where the arms are; a guard's stop is told in the guard's own words."""
    skill = SimpleNamespace(
        drive_sign=SimpleNamespace(sign=None),
        arm_halt_reason=lambda: None, workspace_bounds=SimpleNamespace(stopped=lambda: why),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time)),
        _navigate_cli=SimpleNamespace(wait_for_server=lambda timeout_sec: True),
        _send_action=lambda *_a, **_k: SimpleNamespace(status=status))
    run, why = SimpleNamespace(remaining=lambda: 60.0), 'an arm is over something'
    status = GoalStatus.STATUS_SUCCEEDED
    assert NavigateSkill._walk_to(skill, 1.0, 0.0, 0.0, run, None) is None
    status = GoalStatus.STATUS_CANCELED
    assert NavigateSkill._walk_to(skill, 1.0, 0.0, 0.0, run, None) == why
    why = ''
    assert 'status 5' in NavigateSkill._walk_to(skill, 1.0, 0.0, 0.0, run, None)


def test_no_walk_without_the_heartbeat():
    """SAFETY: no goal goes to Nav2 while the arms' halt says no; the stand-in has no sender."""
    skill = SimpleNamespace(
        arm_halt_reason=lambda: 'safety heartbeat silent',
        _navigate_cli=SimpleNamespace(wait_for_server=lambda timeout_sec: True))
    assert NavigateSkill._walk_to(skill, 1.0, 0.0, 0.0, None, None) == 'safety heartbeat silent'


def test_a_find_says_where_and_how_large():
    """The text has the detection's middle and size, which tell a wrong object from the right."""
    import numpy as np
    from golem_skills.skills.navigate import place_text
    cloud = np.random.default_rng(0).uniform((1.0, 0.0, 0.0), (1.1, 0.4, 0.2), (4000, 3))
    text = place_text(cloud)
    assert 'pelvis (1.05, 0.20, 0.10) m' in text and '10 x 38 x 19 cm' in text

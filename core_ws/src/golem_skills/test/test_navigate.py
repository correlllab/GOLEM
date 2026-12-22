"""Test the choice of remembered views, without ROS communication."""

import math

from golem_skills.skills.navigate import viewpoints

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

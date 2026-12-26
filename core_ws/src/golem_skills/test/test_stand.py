"""Test where carry_stand has the robot stand to pick an object up and set it on another."""

from dataclasses import replace
import math

import pytest

from golem_skills.robots import ROBOTS
from golem_skills.stand import carry_stand, IN_LINE_M, Stand

H12 = replace(ROBOTS['h12'], carry_stand=(0.30, 0.12, 0.25))


def side(stand, point):
    """Return how far (m) `point` is out to the working arm's side of the pelvis."""
    return (point[1] - stand.y) * (1.0 if stand.arm == 'left' else -1.0)


@pytest.mark.parametrize('beside, arm', [(0.20, 'left'), (-0.20, 'right'),
                                         (IN_LINE_M, 'left'), (-IN_LINE_M, 'right')])
@pytest.mark.parametrize('pelvis_y', [-1.0, 0.0, 1.0])
def test_the_arm_on_the_targets_side_works_wherever_the_robot_is(beside, arm, pelvis_y):
    """The arm follows the target, not the robot; neither point is across the body."""
    block, target = (0.07, 0.10), (0.17, 0.10 + beside)
    stand = carry_stand(block, target, pelvis_y, H12)
    assert stand.arm == arm and (stand.x, stand.yaw) == (-0.30, 0.0)
    assert side(stand, block) == pytest.approx(0.12)
    assert side(stand, target) == pytest.approx(0.12 + abs(beside))


@pytest.mark.parametrize('beside', [0.0, 0.09, -0.09])
@pytest.mark.parametrize('pelvis_y, arm', [(0.05, 'left'), (0.35, 'right')])
def test_with_the_target_in_line_the_nearer_stand_is_taken(beside, pelvis_y, arm):
    """Either arm will do, so the robot walks the shorter way."""
    stand = carry_stand((0.07, 0.20), (0.17, 0.20 + beside), pelvis_y, H12)
    assert stand.arm == arm and side(stand, (0.07, 0.20)) == pytest.approx(0.12)


@pytest.mark.parametrize('off', [0.0, 1e-9, -1e-9])
def test_equally_near_stands_give_the_left_arm(off):
    """The choice does not hang on a rounding error of the robot's position."""
    assert carry_stand((0.07, 0.20), (0.17, 0.20), 0.20 + off, H12).arm == 'left'


def test_the_mirrored_scene_gives_the_mirrored_stand():
    """Left and right are treated alike."""
    a = carry_stand((0.07, 0.20), (0.17, 0.0), 0.05, H12)
    b = carry_stand((0.07, -0.20), (0.17, 0.0), -0.05, H12)
    assert (a.arm, b.arm) == ('right', 'left')
    assert (a.x, a.y, a.yaw) == pytest.approx((b.x, -b.y, b.yaw))


def test_a_height_after_x_and_y_is_ignored():
    """Object positions may be given with their height."""
    assert carry_stand((0.07, 0.2, 0.85), (0.17, 0.0, 0.9), 0.0, H12) == \
        carry_stand((0.07, 0.2), (0.17, 0.0), 0.0, H12)


@pytest.mark.parametrize('bad', [math.nan, math.inf])
@pytest.mark.parametrize('where', range(5))
def test_a_position_that_is_not_finite_is_refused(bad, where):
    """SAFETY: a lost position gives no stand to walk to."""
    v = [0.07, 0.2, 0.17, 0.0, 0.0]
    v[where] = bad
    with pytest.raises(ValueError, match='finite'):
        carry_stand(v[:2], v[2:4], v[4], H12)


@pytest.mark.parametrize('beside, served', [(0.249, True), (0.251, False), (-0.249, True),
                                            (-0.251, False), (0.40, False), (-0.40, False)])
def test_a_target_too_far_to_the_side_has_no_stand(beside, served):
    """One stand cannot serve both, so the caller is told instead of sent to a bad place."""
    stand = carry_stand((0.07, 0.10), (0.17, 0.10 + beside), 0.0, H12)
    assert (stand is not None) == served


def test_a_robot_without_the_distances_has_no_stand():
    """The G1's have not been worked out."""
    assert ROBOTS['g1'].carry_stand == ()
    assert carry_stand((0.07, 0.2), (0.17, 0.0), 0.0, ROBOTS['g1']) is None


def test_the_h12_stands_clear_of_the_edge_with_the_object_to_the_side():
    """The profile's distances are used as they are, in metres."""
    assert ROBOTS['h12'].carry_stand == (0.28, 0.15, 0.30)
    assert carry_stand((0.07, 0.0), (0.17, 0.2), 0.0, ROBOTS['h12']) == \
        Stand(-0.28, -0.15, 0.0, 'left')

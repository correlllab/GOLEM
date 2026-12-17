import math
"""Test search_step on a fake assessment: the smallest helpful step, the edge, and no step."""

import re

import numpy as np

from golem_skills.step_search import STEP_CANDIDATES_M, STEP_MIN_EDGE_M, search_step


def reach_within(radius, target=(0.50, 0.0)):
    """Return an assessment that passes when the target lies within `radius` m of (0, 0)."""
    def assess(D):
        """Pass with margin 0.2 when the moved target is near enough, else say how far."""
        p = np.linalg.inv(D) @ [target[0], target[1], 0.0, 1.0]
        d = float(np.hypot(p[0], p[1]))
        if d <= radius:
            return True, 0.2, None
        return False, None, f'the IK stops {(d - radius) * 1000:.0f} mm short'
    return assess


def test_the_forward_step_that_survives_its_landing_is_chosen():
    """A target 0.45 m ahead, reach 0.40 m: 12 cm forward, which holds from 7 to 17 cm."""
    v = search_step(reach_within(0.40, (0.45, 0.0)), 0.05)
    assert (v.dx, v.dy) == (0.12, 0.0) and v.reason is None
    m = re.search(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)', v.phrase)
    assert (float(m.group(1)), float(m.group(2))) == (0.12, 0.0)


def test_a_forward_step_past_the_edge_limit_is_not_offered():
    """At 0.25 m from the edge only 4 cm of forward room is left: no forward step."""
    v = search_step(reach_within(0.40), 0.05, edge_distance=STEP_MIN_EDGE_M + 0.04)
    assert v.phrase is None or v.dx <= 0.0
    assert v.phrase is None and 'short' in v.reason


def test_a_sideways_target_gets_a_sideways_step():
    """A target 0.42 m to the left, reach 0.40 m: a step to the left that survives its landing."""
    v = search_step(reach_within(0.40, (0.0, 0.42)), 0.05)
    assert v.phrase is not None and v.dy > 0.0


def test_no_step_helps_says_why_without_a_phrase():
    """Out of reach from every step: no phrase, the reason, eight assessments at most."""
    v = search_step(lambda D: (False, None, 'left_shoulder_roll_joint at its limit'), 0.05)
    assert v.phrase is None and 'shoulder' in v.reason and v.assessed == len(STEP_CANDIDATES_M)


def test_a_pass_under_the_margin_floor_does_not_count():
    """A step that reaches with 0.01 rad of margin is not the answer."""
    v = search_step(lambda D: (True, 0.01, None), 0.05)
    assert v.phrase is None and 'margin' in v.reason


def test_a_step_that_reaches_only_if_it_lands_exactly_is_not_offered():
    """A 6 cm step that passes only between 4.5 and 7.5 cm: no phrase, the reason says why."""
    def assess(D):
        """Pass only when the pelvis moved 4.5-7.5 cm forward and stayed within 1 cm sideways."""
        dx, dy = D[0, 3], D[1, 3]
        good = 0.045 <= dx <= 0.075 and abs(dy) <= 0.01
        return good, (0.2 if good else None), None if good else 'the IK stops 20 mm short'
    v = search_step(assess, 0.05)
    assert v.phrase is None and 'only if it lands within' in v.reason
    assert 'dx=+0.06' in v.reason and v.assessed <= 8 + 4 * 6


def test_of_two_robust_steps_the_widest_wins():
    """Forward 6 and 12 cm both survive; 12 cm also passes 8 cm either side, so it wins."""
    def assess(D):
        """Pass for 0.01 <= dx <= 0.30 within 4 cm sideways."""
        dx, dy = D[0, 3], D[1, 3]
        good = 0.01 <= dx <= 0.30 and abs(dy) <= 0.04
        return good, (0.2 if good else None), None
    v = search_step(assess, 0.05)
    assert (v.dx, v.dy) == (0.12, 0.0)


def test_sideways_14cm_step_is_offered_when_8cm_is_not_robust():
    """When y <= -0.07 m is needed, -0.08 fails landing robustness (-0.03) but -0.14 passes."""
    def assess(D):
        ok = D[1, 3] <= -0.07
        return ok, (0.12 if ok else None), (None if ok else 'across the body')
    v = search_step(assess, 0.05)
    assert v.phrase == 'step dx=+0.00 dy=-0.14'


def test_in_place_turn_is_offered_when_rotation_makes_target_reachable():
    """An in-place turn (dyaw=-0.30) is offered when rotation puts the target in reach."""
    def assess(D):
        yaw = math.atan2(D[1, 0], D[0, 0])
        ok = yaw <= -0.20
        return ok, (0.12 if ok else None), (None if ok else 'across the body')
    v = search_step(assess, 0.05)
    assert v.phrase == 'step dx=+0.00 dy=+0.00 dyaw=-0.30' and v.dyaw == -0.30


def test_a_target_far_ahead_gets_a_long_forward_step():
    """
    A target 0.58 m ahead, reach 0.40 m: no step up to 12 cm helps.

    A long forward step that survives its landing does.
    """
    v = search_step(reach_within(0.40, (0.58, 0.0)), 0.05)
    assert v.phrase is not None and v.dx >= 0.18 and abs(v.dy) <= 0.08

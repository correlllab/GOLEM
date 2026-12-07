"""Test search_step on a fake assessment: the smallest helpful step, the edge, and no step."""

import re

import numpy as np

from golem_skills.step_search import STEP_MIN_EDGE_M, search_step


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


def test_the_smallest_forward_step_that_reaches_is_chosen():
    """A target 0.50 m ahead, reach 0.45 m: 6 cm forward, as a parsable phrase."""
    v = search_step(reach_within(0.45), 0.05)
    assert (v.dx, v.dy) == (0.06, 0.0) and v.reason is None
    m = re.search(r'step dx=([-+0-9.]+) dy=([-+0-9.]+)', v.phrase)
    assert (float(m.group(1)), float(m.group(2))) == (0.06, 0.0)


def test_a_forward_step_past_the_edge_limit_is_not_offered():
    """At 0.25 m from the edge only 4 cm of forward room is left: no forward step."""
    v = search_step(reach_within(0.45), 0.05, edge_distance=STEP_MIN_EDGE_M + 0.04)
    assert v.phrase is None or v.dx <= 0.0
    assert v.phrase is None and 'short' in v.reason


def test_a_sideways_target_gets_a_sideways_step():
    """A target 0.40 m ahead and 0.25 m left, reach 0.40 m: a left or diagonal step."""
    v = search_step(reach_within(0.40, (0.40, 0.25)), 0.05)
    assert v.dy > 0.0


def test_no_step_helps_says_why_without_a_phrase():
    """Out of reach from every step: no phrase, the reason, eight assessments at most."""
    v = search_step(lambda D: (False, None, 'left_shoulder_roll_joint at its limit'), 0.05)
    assert v.phrase is None and 'shoulder' in v.reason and v.assessed == 8


def test_a_pass_under_the_margin_floor_does_not_count():
    """A step that reaches with 0.01 rad of margin is not the answer."""
    v = search_step(lambda D: (True, 0.01, None), 0.05)
    assert v.phrase is None and 'margin' in v.reason

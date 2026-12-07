"""
Find the base step that makes an unreachable target reachable, for a refusal's hint.

When no candidate of a grasp or a place is reachable from here, the caller hands
search_step() a function that assesses its candidate set with the target moved as one
base step would move it (the pelvis displaced by the step, so the target seen from the
new pelvis is inv(step) @ target). The steps tried are those /skill/step executes
reliably (STEP_CANDIDATES_M): it moves dependably only from about 6 cm, lands within
about 5 cm, and keeps the pelvis STEP_MIN_EDGE_M from a table's near edge. The answer is
the smallest step after which a candidate passes with at least the margin floor, as the
phrase 'step dx=+0.06 dy=+0.00' callers parse, or the reason no step helps.

This module imports no ROS package; the caller supplies the assessment.
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np

# (dx, dy) m in the pelvis frame (x forward, y left): forward and back 6 and 12 cm, left
# and right 8 cm, and the two forward diagonals; tried smallest first
STEP_CANDIDATES_M = ((0.06, 0.0), (-0.06, 0.0), (0.0, 0.08), (0.0, -0.08),
                     (0.06, 0.08), (0.06, -0.08), (0.12, 0.0), (-0.12, 0.0))
# m: the nearest the step skill brings the pelvis to a table's near edge
STEP_MIN_EDGE_M = 0.21


@dataclass
class StepVerdict:
    """Carry search_step's answer: a step and its phrase, or why none helps."""

    # m, pelvis frame; None when no step helps
    dx: Optional[float] = None
    dy: Optional[float] = None
    # 'step dx=+0.06 dy=+0.00', or None when no step helps
    phrase: Optional[str] = None
    # why no step helps (the best assessment's reason), or None with a step
    reason: Optional[str] = None
    # assessments made (each one candidate set at one step)
    assessed: int = 0


def step_matrix(dx, dy):
    """Return the 4x4 pelvis displacement of a base step (dx, dy) m without a turn."""
    T = np.eye(4)
    T[0, 3], T[1, 3] = dx, dy
    return T


def phrase(dx, dy):
    """Return the fixed phrase a caller parses: 'step dx=+0.06 dy=+0.00' (m, two decimals)."""
    return f'step dx={dx + 0.0:+.2f} dy={dy + 0.0:+.2f}'


def search_step(assess: Callable, margin_floor: float, edge_distance: Optional[float] = None,
                steps=STEP_CANDIDATES_M, min_edge: float = STEP_MIN_EDGE_M) -> StepVerdict:
    """
    Return the smallest base step after which `assess` finds a candidate reachable.

    `assess(D)`: the caller's assessment of its candidate set with the pelvis displaced
    by the 4x4 `D` (pelvis frame); it returns (passed, margin rad or None, reason str or
    None): passed with its best margin, or not with why (the closest miss, a joint, the
    scene). A step passes with margin >= `margin_floor`. `edge_distance`: m from the
    pelvis back to the support's near edge, when known; a forward step that would bring
    it under `min_edge` is not tried. Steps are tried shortest first, so the first that
    passes is the answer and at most len(steps) assessments are made.
    """
    reasons = []
    made = 0
    for dx, dy in sorted(steps, key=lambda s: math.hypot(*s)):
        if edge_distance is not None and dx > 0.0 and edge_distance - dx < min_edge:
            continue
        passed, margin, why = assess(step_matrix(dx, dy))
        made += 1
        if passed and margin is not None and margin >= margin_floor:
            return StepVerdict(dx, dy, phrase(dx, dy), None, made)
        reasons.append(why or (f'{margin:.2f} rad of joint margin' if margin is not None
                               else 'not reachable'))
    reason = max(set(reasons), key=reasons.count) if reasons else 'no step could be tried'
    return StepVerdict(reason=reason, assessed=made)

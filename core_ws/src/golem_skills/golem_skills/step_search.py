"""
Find the base step that makes an unreachable target reachable, for a refusal's hint.

When no candidate of a grasp or a place is reachable from here, the caller hands
search_step() a function that assesses its candidate set with the target moved as one
base step would move it (the pelvis displaced by the step, so the target seen from the
new pelvis is inv(step) @ target). The steps tried are those /skill/step executes
reliably (STEP_CANDIDATES_M): it moves dependably only from about 6 cm, lands within
about 5 cm, and keeps the pelvis STEP_MIN_EDGE_M from a table's near edge. The answer is
the step after which a candidate passes with at least the margin floor however the step
lands (LAND_ALONG_M, LAND_ACROSS_M), as the phrase 'step dx=+0.06 dy=+0.00' callers
parse, or the reason no step helps.

This module imports no ROS package; the caller supplies the assessment.
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np

# (dx, dy) m in the pelvis frame (x forward, y left): forward and back 6 and 12 cm, left
# and right 8 cm, and the two forward diagonals; tried smallest first
STEP_CANDIDATES_M = ((0.06, 0.0), (-0.06, 0.0), (0.0, 0.08), (0.0, -0.08),
                     (0.06, 0.08), (0.06, -0.08), (0.12, 0.0), (-0.12, 0.0),
                     (0.0, 0.14), (0.0, -0.14))
# m: the nearest the step skill brings the pelvis to a table's near edge
STEP_MIN_EDGE_M = 0.21
# m: the step skill's landing error a step must survive, along its direction and across it
# (about +-5 cm at the 80th percentile in the Blocks sim)
LAND_ALONG_M = 0.05
LAND_ACROSS_M = 0.03
# m along a robust step's direction tested to rank robust steps by how wide they pass
WIDE_ALONG_M = 0.08
# steps that pass as asked whose landings are tried, shortest first
ROBUST_MAX = 4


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
                steps=STEP_CANDIDATES_M, min_edge: float = STEP_MIN_EDGE_M,
                robust_max: int = ROBUST_MAX) -> StepVerdict:
    """
    Return the base step that keeps a candidate reachable however the step lands.

    `assess(D)`: the caller's assessment of its candidate set with the pelvis displaced
    by the 4x4 `D` (pelvis frame); it returns (passed, margin rad or None, reason str or
    None). A displacement passes with margin >= `margin_floor`. `edge_distance`: m from
    the pelvis back to the support's near edge, when known; a forward step that would
    bring it under `min_edge` is not tried.

    Each step is assessed as asked; of those that pass (the first `robust_max`, shortest
    first), the step skill's landing error is tried too: the step LAND_ALONG_M shorter
    and longer along its own direction and LAND_ACROSS_M to each side. A step is offered
    only when all of those pass; of such steps, the one that also passes the widest
    WIDE_ALONG_M along its direction wins, then the shortest. When steps pass only as
    asked, no step is offered and the reason says how precisely one would have to land.
    At most len(steps) + robust_max * 6 assessments.
    """
    reasons = []
    made = 0

    def ok(D):
        """Assess D; return whether it passes the margin floor, keeping a miss's reason."""
        nonlocal made
        passed, margin, why = assess(D)
        made += 1
        if passed and margin is not None and margin >= margin_floor:
            return True
        reasons.append(why or (f'{margin:.2f} rad of joint margin' if margin is not None
                               else 'not reachable'))
        return False

    exact = []
    for dx, dy in sorted(steps, key=lambda s: math.hypot(*s)):
        if edge_distance is not None and dx > 0.0 and edge_distance - dx < min_edge:
            continue
        if ok(step_matrix(dx, dy)):
            exact.append((dx, dy))
    robust = []
    for dx, dy in exact[:robust_max]:
        n = math.hypot(dx, dy)
        u = (dx / n, dy / n)
        v = (-u[1], u[0])
        landings = [(dx + a * u[0] + b * v[0], dy + a * u[1] + b * v[1])
                    for a, b in ((-LAND_ALONG_M, 0.0), (LAND_ALONG_M, 0.0),
                                 (0.0, -LAND_ACROSS_M), (0.0, LAND_ACROSS_M))]
        if all(ok(step_matrix(x, y)) for x, y in landings):
            wide = sum(ok(step_matrix(dx + a * u[0], dy + a * u[1]))
                       for a in (-WIDE_ALONG_M, WIDE_ALONG_M))
            robust.append((-wide, n, dx, dy))
    if robust:
        _, _, dx, dy = min(robust)
        return StepVerdict(dx, dy, phrase(dx, dy), None, made)
    if exact:
        dx, dy = exact[0]
        return StepVerdict(reason=(
            f'a step of dx={dx + 0.0:+.2f} dy={dy + 0.0:+.2f} would make it reachable only if '
            f'it lands within {LAND_ACROSS_M * 100:.0f}-{LAND_ALONG_M * 100:.0f} cm of that, '
            'and the step skill lands within about 5 cm'), assessed=made)
    reason = max(set(reasons), key=reasons.count) if reasons else 'no step could be tried'
    return StepVerdict(reason=reason, assessed=made)

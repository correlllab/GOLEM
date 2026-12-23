"""
Find the base step that makes an unreachable target reachable, for a refusal's hint.

When no candidate of a grasp or a place is reachable from here, the caller hands
search_step() a function that assesses its candidate set with the target moved as one
base step would move it (the pelvis displaced by the step, so the target seen from the
new pelvis is inv(step) @ target). The steps tried are those /skill/step executes
reliably (STEP_CANDIDATES_M, less the ones StepSkill.walkable_steps rules out): it moves
dependably only from about 6 cm, lands within about 5 cm, and keeps the pelvis
STEP_MIN_EDGE_M from a table's near edge. The answer is
the step after which a candidate passes with at least the margin floor however the step
lands (LAND_ALONG_M, LAND_ACROSS_M), as the phrase 'step dx=+0.06 dy=+0.00' callers
parse, or the reason no step helps.

This module imports no ROS package; the caller supplies the assessment.
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np

# (dx, dy[, dyaw]) m (rad) in the pelvis frame (x forward, y left): forward 6-24 cm, back
# 6-18 cm, left and right 8, 14 and 20 cm, the forward diagonals 8 cm out, and in-place
# turns of 0.30 rad; tried smallest first. The long steps cover a target 0.15-0.25 m past
# the arm's reach, as a tower base in the Blocks task's far row is from the opening stance.
STEP_CANDIDATES_M = ((0.06, 0.0), (-0.06, 0.0), (0.0, 0.08), (0.0, -0.08),
                     (0.06, 0.08), (0.06, -0.08), (0.12, 0.0), (-0.12, 0.0),
                     (0.0, 0.14), (0.0, -0.14), (0.12, 0.08), (0.12, -0.08),
                     (0.18, 0.0), (-0.18, 0.0), (0.0, 0.20), (0.0, -0.20),
                     (0.18, 0.08), (0.18, -0.08), (0.24, 0.0),
                     (0.0, 0.0, 0.30), (0.0, 0.0, -0.30))
# rad: landing error an in-place turn must survive (turns2_now median ang err ~0.07 rad)
LAND_YAW_RAD = 0.08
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

    # m (and rad for in-place turns), pelvis frame; None when no step helps
    dx: Optional[float] = None
    dy: Optional[float] = None
    dyaw: Optional[float] = None
    # 'step dx=+0.06 dy=+0.00', or None when no step helps
    phrase: Optional[str] = None
    # why no step helps (the best assessment's reason), or None with a step
    reason: Optional[str] = None
    # assessments made (each one candidate set at one step)
    assessed: int = 0


def step_matrix(dx, dy, dyaw=0.0):
    """Return the 4x4 pelvis displacement of a base step (dx, dy) m and turn `dyaw` rad."""
    T = np.eye(4)
    if dyaw:
        c, s = math.cos(dyaw), math.sin(dyaw)
        T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, -s, s, c
    T[0, 3], T[1, 3] = dx, dy
    return T


def phrase(dx, dy, dyaw=0.0):
    """Return the fixed phrase a caller parses: 'step dx=+0.06 dy=+0.00' (and dyaw)."""
    base = f'step dx={dx + 0.0:+.2f} dy={dy + 0.0:+.2f}'
    return f'{base} dyaw={dyaw + 0.0:+.2f}' if dyaw else base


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

    norm = [(s[0], s[1], s[2] if len(s) > 2 else 0.0) for s in steps]
    exact = []
    for dx, dy, dyaw in sorted(norm, key=lambda s: math.hypot(s[0], s[1]) + 0.35 * abs(s[2])):
        if edge_distance is not None and dx > 0.0 and edge_distance - dx < min_edge:
            continue
        if ok(step_matrix(dx, dy, dyaw)):
            exact.append((dx, dy, dyaw))
    robust = []
    for dx, dy, dyaw in exact[:robust_max]:
        n = math.hypot(dx, dy)
        if n > 1e-9:
            u = (dx / n, dy / n)
            v = (-u[1], u[0])
            landings = [(dx + a * u[0] + b * v[0], dy + a * u[1] + b * v[1], dyaw)
                        for a, b in ((-LAND_ALONG_M, 0.0), (LAND_ALONG_M, 0.0),
                                     (0.0, -LAND_ACROSS_M), (0.0, LAND_ACROSS_M))]
            if all(ok(step_matrix(x, y, w)) for x, y, w in landings):
                wide = sum(ok(step_matrix(dx + a * u[0], dy + a * u[1], dyaw))
                           for a in (-WIDE_ALONG_M, WIDE_ALONG_M))
                robust.append((-wide, n, dx, dy, dyaw))
        elif abs(dyaw) > 1e-9:
            landings = [(0.0, 0.0, dyaw - LAND_YAW_RAD), (0.0, 0.0, dyaw + LAND_YAW_RAD)]
            if all(ok(step_matrix(x, y, w)) for x, y, w in landings):
                robust.append((-1, 0.35 * abs(dyaw), 0.0, 0.0, dyaw))
    if robust:
        _, _, dx, dy, dyaw = min(robust)
        return StepVerdict(dx, dy, dyaw if dyaw else None, phrase(dx, dy, dyaw), None, made)
    if exact:
        dx, dy, dyaw = exact[0]
        return StepVerdict(reason=(
            f'a step of {phrase(dx, dy, dyaw)} would make it reachable only if '
            f'it lands within {LAND_ACROSS_M * 100:.0f}-{LAND_ALONG_M * 100:.0f} cm of that, '
            'and the step skill lands within about 5 cm'), assessed=made)
    reason = max(set(reasons), key=reasons.count) if reasons else 'no step could be tried'
    return StepVerdict(reason=reason, assessed=made)

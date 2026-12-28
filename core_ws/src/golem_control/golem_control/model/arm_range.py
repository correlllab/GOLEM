"""Work out how far the arms' joint solutions may go: the export's ranges and its arm_range."""

import numpy as np

__all__ = ['solution_ranges']

WIDENED = ('elbow', 'wrist')   # only joints with one of these in their name may be named


def solution_ranges(names, bounds, solve, limit_margin: float, arm_range: dict | None):
    """
    Return ((low, high) of the joint solve, (low, high) the posture is cut to): (n,) arrays, rad.

    names: the upper body's joints. bounds, solve: (low, high) arrays (n,), the target bounds and
    arm_ik.solve's range. limit_margin: how far inside the bounds the posture is cut. arm_range:
    joint -> [low, high], how far (rad) inside its bounds that end lies instead; null keeps it.
    The solve never goes past the posture: a hand would then rest off a goal that counts as solved.
    SAFETY: what is left to the bounds is all the gravity offset and the integral can hold the arm
    up with.

    ValueError for a joint that is no elbow or wrist, a malformed entry, a margin past the bounds,
    or one that would leave a solution less room than without it.
    """
    posture = [
        np.asarray(bounds[0], dtype=np.float64) + limit_margin,
        np.asarray(bounds[1], dtype=np.float64) - limit_margin,
    ]
    solve = [
        np.maximum(np.asarray(solve[0], dtype=np.float64), posture[0]),
        np.minimum(np.asarray(solve[1], dtype=np.float64), posture[1]),
    ]
    for name, margins in (arm_range or {}).items():
        if name not in names or not any(key in name for key in WIDENED):
            raise ValueError(f'arm_range names {name!r}: only elbow and wrist joints may be')
        if not isinstance(margins, (list, tuple)) or len(margins) != 2:
            raise ValueError(f'arm_range {name}: {margins!r} is not [low, high]')
        i = list(names).index(name)
        for side, (margin, inward) in enumerate(zip(margins, (1.0, -1.0))):
            if margin is None:
                continue
            room = inward * (solve[side][i] - bounds[side][i])
            if not 0.0 <= float(margin) <= room + 1e-9:
                raise ValueError(
                    f'arm_range {name}: margin {margin} is not within 0 to {room:.4f} rad'
                )
            solve[side][i] = posture[side][i] = bounds[side][i] + inward * float(margin)
    return tuple(solve), tuple(posture)

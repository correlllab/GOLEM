"""Work out how far the arms' joint solutions may go, without ROS: the export's ranges, widened by the deploy config's
arm_range. The controller and golem_skills' reach check share it."""

import numpy as np

WIDENED = ("elbow", "wrist")   # only joints with one of these in their name may go further than trained


def solution_ranges(names, bounds, solve, limit_margin: float, arm_range: dict | None):
    """Return ((low, high) of the joint solve, (low, high) of the posture it is cut to): arrays (n,), rad.

    names: the upper body's joints; bounds, solve: (low, high) arrays (n,), the target bounds (export.yaml's
    target_limits inside the hard limits) and arm_ik.solve's range; limit_margin: arm_ik.limit_margin, how far inside
    the bounds the posture is cut. arm_range: joint -> [low, high], how far (rad) inside its bounds that end lies, for
    the solve and the posture alike; null: that end stays. A joint not named stays.

    ValueError for a joint that is no elbow or wrist, a malformed entry, a margin past the bounds, or one that would
    leave a solution less room than without it.
    """
    solve = [np.array(end, dtype=np.float64) for end in solve]
    posture = [np.asarray(bounds[0], dtype=np.float64) + limit_margin,
               np.asarray(bounds[1], dtype=np.float64) - limit_margin]
    for name, margins in (arm_range or {}).items():
        if name not in names or not any(key in name for key in WIDENED):
            raise ValueError(f"arm_range names {name!r}: only the policy's elbow and wrist joints may go further")
        if not isinstance(margins, (list, tuple)) or len(margins) != 2:
            raise ValueError(f"arm_range {name}: {margins!r} is not [low, high]")
        i = list(names).index(name)
        for side, (margin, inward) in enumerate(zip(margins, (1.0, -1.0))):
            if margin is None:
                continue
            # what a solution can use now: the solve's end or the posture's, whichever is further inside
            today = max(inward * (end[side][i] - bounds[side][i]) for end in (solve, posture))
            if not 0.0 <= float(margin) <= today + 1e-9:
                raise ValueError(f"arm_range {name}: margin {margin} is not within 0 to {today:.4f} rad, what the "
                                 "export leaves there")
            solve[side][i] = posture[side][i] = bounds[side][i] + inward * float(margin)
    return tuple(solve), tuple(posture)

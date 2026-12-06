"""
Stop an arm move when a leg joint nears its estop limit: the robot is losing its balance.

The arm moves of the skills shift the robot's centre of mass, and the leg policy
answers by leaning: in the RoboCasa Blocks sim (H1-2, ALMI standing at the table)
a settled reach moves the pelvis up to 8 cm and 8 deg and the ankle rolls up to
0.083 rad, 0.18 rad inside their 0.262 rad limit. When the policy stumbles (a fast
direct move out of a stretched arm) an ankle roll reached 0.242 rad, and in a stacking
run one reached 0.262 rad, where golem_safety latches its estop and the robot falls.
The guard cancels the arm goal in flight once any leg joint is within
LEG_MARGIN_RAD of its limit, so the skill aborts before the estop does.

The limits are golem_safety's robot profile (robots/<robot>.yaml): the joints of
slots 0-11 are the legs on both robots.
"""

import os

import yaml

# rad: the margin to a leg joint's position limit inside which an arm move stops.
# Settled reaches and every arm speed tried keep the ankle rolls 0.178 rad or more
# inside their limit, a stumble came within 0.020 rad (RoboCasa Blocks sim, H1-2);
# 0.10 rad trips 0.08 rad past the deepest settled lean and 0.08 rad before the
# deepest stumble seen. Unmeasured on the real H1-2.
LEG_MARGIN_RAD = 0.10
# the profile slots of the 12 leg joints
LEG_SLOTS = range(12)
# s of robot time: a leg reading older than this is not judged (its publisher is
# down; the safety heartbeat covers that)
LEG_STATE_MAX_AGE_SEC = 0.5


def load_leg_limits(robot):
    """
    Return {leg joint name: (lower, upper)} [rad] from golem_safety's profile of `robot`.

    Returns {} when golem_safety is not installed, so the guard is off rather than
    the skills down.
    """
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('golem_safety'),
                            'robots', f'{robot}.yaml')
        with open(path) as f:
            profile = yaml.safe_load(f)
    except (LookupError, OSError, ImportError):
        return {}
    return {j['name']: (float(j['position'][0]), float(j['position'][1]))
            for j in profile['joints'] if j['slot'] in LEG_SLOTS}


def leg_limit_reason(positions, limits, margin=LEG_MARGIN_RAD):
    """
    Return why the legs are too close to a limit, or None.

    `positions`: {joint name: q [rad]}; joints without a limit are ignored.
    Names the joint with the least margin among those within `margin`.
    """
    worst = None
    for name, q in positions.items():
        if name not in limits:
            continue
        lo, hi = limits[name]
        left = min(q - lo, hi - q)
        if left < margin and (worst is None or left < worst[1]):
            worst = (name, left, q, lo, hi)
    if worst is None:
        return None
    name, left, q, lo, hi = worst
    return (f'off balance: {name} at {q:.3f} rad, {left:.3f} rad from its limit '
            f'[{lo:.3f}, {hi:.3f}] (stop margin {margin:.2f} rad); the reach leans '
            'the robot too far: step closer to the target or sideways toward it')

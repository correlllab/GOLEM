"""
Stop an arm move when a leg joint nears its estop limit: the robot is losing its balance.

The arm moves of the skills shift the robot's centre of mass, and the leg policy
answers by leaning: in the RoboCasa Blocks sim (H1-2, ALMI standing at the table)
a settled reach moves the pelvis up to 8 cm and 8 deg and the ankle rolls up to
0.083 rad. In stumbles and two falls an ankle roll ran on to 0.262 rad; golem_safety
latches its estop at 0.251 to 0.287 rad, by foot and side, and the robot falls. The
guard stops the arm move in flight inside LEG_WARN_MARGIN_RAD of the estop, or inside
LEG_TREND_MARGIN_RAD while the margin shrinks fast (lean_warning), and the skills
node then retracts the arm (base.SkillsBase._retract_after_trip).

SAFETY: every LEG_*_MARGIN_RAD is a distance to the angle where the estop latches
(load_estop_limits), which lies inside the joint's end stop (load_leg_limits). Both come
from golem_safety: the robot profile (robots/<robot>.yaml), whose slots 0-11 are the legs
on both robots, and the estop's position_offset (config/<robot>/).
"""

import collections
import math
import os

import yaml

# rad: the margin to a leg joint's estop inside which an arm move stops. In
# two falls (RoboCasa Blocks sim) a move stopped at 0.10 rad and the ankle roll still
# ran on to the estop, 0.7 s and 1.3 s later, with the arm held where it stopped:
# 0.10 rad is past the point where stopping alone helps. Clean reaches keep 0.155
# rad or more (the 16 over-stretched out-and-backs after the direct-move split, 0.178-
# 0.155; an 11.5 min trace of looks and reaches on the 0.85 m table, 0.205 or more).
# Unmeasured on the real H1-2.
LEG_WARN_MARGIN_RAD = 0.13
# rad, rad/s, s: inside LEG_TREND_MARGIN_RAD an arm move also stops when the least
# margin has shrunk faster than LEG_TREND_RATE_RAD_S over the last LEG_TREND_WINDOW_SEC.
# In the falls the margin went from 0.10 to 0 at 0.08-0.14 rad/s; the clean 11.5 min
# trace never shrank faster than 0.021 rad/s over 0.5 s. Unmeasured on the real H1-2.
LEG_TREND_MARGIN_RAD = 0.16
LEG_TREND_RATE_RAD_S = 0.05
LEG_TREND_WINDOW_SEC = 0.5
# rad: inside this margin the guard stops every arm move, relieving or not, and starts
# none (the estop is 0.04 rad away: a move cannot take effect in time)
LEG_FLOOR_MARGIN_RAD = 0.04
# rad: a pull-in after a trip stops once the margin is back at this
LEG_RECOVERED_MARGIN_RAD = 0.15
# m: the shoulders' lateral offset from the pelvis, H1-2 (golem_ros2_models' URDF,
# <arm>_shoulder_pitch_joint at y = +-0.148 with the torso at its hold, 0 rad); an
# arm's extension is its hand's horizontal distance from that point (arm_extension)
SHOULDER_Y_M = 0.148
# m, rad: a direct goal relieves the lean when its hand ends no more than
# RELIEVE_SLACK_M farther out than it starts and turns at most RELIEVE_MAX_TURN_RAD
# (one split goal's rotation, base.DIRECT_GOAL_MAX_RAD)
RELIEVE_SLACK_M = 0.01
RELIEVE_MAX_TURN_RAD = 0.35
# m: the pull-in after a trip: steps of PULL_IN_STEP_M toward the shoulder, at most
# PULL_IN_MAX_M in all, never nearer than PULL_IN_MIN_EXTENSION_M (the H1-2's 'prep'
# is 0.26 m out)
PULL_IN_STEP_M = 0.05
PULL_IN_MAX_M = 0.15
PULL_IN_MIN_EXTENSION_M = 0.20
# robot -> the golem_safety config, a name under its config/<robot>/, whose estop the guard
# measures to: the default of its bringup. All of a robot's installed configs put the legs'
# estop at the same angles (test_balance_guard.py); one started from another path with
# other offsets is not followed.
ESTOP_CONFIG = {'h12': 'relax_safety_split', 'g1': 'split'}
# rad: golem_safety's position_offset for a config that names none (its config.cpp)
ESTOP_DEFAULT_OFFSET_RAD = 0.01
# the profile slots of the 12 leg joints
LEG_SLOTS = range(12)
# s: a leg reading older than this [robot time] is not judged, and once none has come for this
# long [steady time] the arms and the steps halt (base.SkillsBase.arm_halt_reason): the safety
# heartbeat does not stop with /joint_states. They come at 100 Hz, in the RoboCasa sim with
# pauses of 0.05 s at most. Unmeasured on the real H1-2.
LEG_STATE_MAX_AGE_SEC = 0.5


def _load_safety_yaml(*path):
    """Return golem_safety's installed share file `path`, parsed; raise when it is not there."""
    from ament_index_python.packages import get_package_share_directory
    with open(os.path.join(get_package_share_directory('golem_safety'), *path)) as f:
        return yaml.safe_load(f)


def load_leg_limits(robot):
    """
    Return {leg joint name: (lower, upper)} [rad], the end stops of golem_safety's profile.

    Returns {} when golem_safety is not installed, so the guard is off rather than
    the skills down.
    """
    try:
        profile = _load_safety_yaml('robots', f'{robot}.yaml')
    except (LookupError, OSError, ImportError):
        return {}
    return {j['name']: (float(j['position'][0]), float(j['position'][1]))
            for j in profile['joints'] if j['slot'] in LEG_SLOTS}


def estop_offsets(config, count):
    """
    Return how far inside each of `count` joints' end stops the estop latches [rad].

    `config`: a golem_safety config, parsed. Its limits.estop.position_offset is read as
    golem_safety reads it: one number for every joint, a list in the profile's order, or
    ESTOP_DEFAULT_OFFSET_RAD without the key. ValueError or TypeError for anything else.

    SAFETY: an offset under 0, an estop past the end stops, counts as 0: the guard never
    measures to an angle the joint cannot reach.
    """
    value = config['limits']['estop'].get('position_offset', ESTOP_DEFAULT_OFFSET_RAD)
    values = [float(v) for v in (value if isinstance(value, list) else [value] * count)]
    if len(values) != count or not all(math.isfinite(v) for v in values):
        raise ValueError(f'position_offset is not {count} finite numbers')
    return [max(0.0, v) for v in values]


def load_estop_limits(robot):
    """
    Return ({leg joint name: (lower, upper)} [rad] where the estop latches, problem).

    SAFETY: when the estop's offsets cannot be read these are the end stops
    (load_leg_limits), so the guard is late rather than off, and `problem` says why;
    None otherwise. ({}, None) when golem_safety is not installed.
    """
    stops = load_leg_limits(robot)
    if not stops:
        return {}, None
    try:
        joints = _load_safety_yaml('robots', f'{robot}.yaml')['joints']
        config = _load_safety_yaml('config', robot, f'{ESTOP_CONFIG[robot]}.yaml')
        offsets = estop_offsets(config, len(joints))
    except (LookupError, OSError, TypeError, ValueError, AttributeError, yaml.YAMLError) as e:
        return stops, f'{type(e).__name__}: {e}'
    inside = {j['name']: offset for j, offset in zip(joints, offsets)}
    return {name: (lo + inside[name], hi - inside[name])
            for name, (lo, hi) in stops.items()}, None


def worst_margin(positions, limits):
    """Return (joint, margin [rad], q, lower, upper) of the leg nearest its limit, or None."""
    worst = None
    for name, q in positions.items():
        if name not in limits:
            continue
        lo, hi = limits[name]
        left = min(q - lo, hi - q)
        if worst is None or left < worst[1]:
            worst = (name, left, q, lo, hi)
    return worst


class LeanTrend:
    """Keep the least leg margin over the last few seconds of robot time; not thread-safe."""

    def __init__(self, keep_sec=2.0):
        """Keep samples for `keep_sec` s."""
        self.keep_sec = keep_sec
        self.samples = collections.deque()

    def add(self, t, margin):
        """Record the least margin [rad] at robot time `t` [s]."""
        if self.samples and t < self.samples[-1][0]:
            self.samples.clear()
        self.samples.append((t, margin))
        while self.samples and t - self.samples[0][0] > self.keep_sec:
            self.samples.popleft()

    def shrink_rate(self, window=LEG_TREND_WINDOW_SEC):
        """Return how fast the margin shrank over the last `window` s [rad/s], or None."""
        if not self.samples:
            return None
        t, m = self.samples[-1]
        old = [s for s in self.samples if t - s[0] >= window]
        if not old:
            return None
        t0, m0 = old[-1]
        return (m0 - m) / (t - t0)


def lean_warning(worst, rate, warn=LEG_WARN_MARGIN_RAD, trend_margin=LEG_TREND_MARGIN_RAD,
                 trend_rate=LEG_TREND_RATE_RAD_S):
    """
    Return why an arm move must stop early for the lean, or None.

    `worst`: worst_margin()'s tuple or None; `rate`: LeanTrend.shrink_rate() or None.
    Stops inside `warn`, or inside `trend_margin` while the margin shrinks faster than
    `trend_rate`.
    """
    if worst is None:
        return None
    name, left, q, lo, hi = worst
    if left < warn:
        why = f'warn margin {warn:.2f} rad'
    elif left < trend_margin and rate is not None and rate > trend_rate:
        why = (f'closing at {rate:.3f} rad/s, more than {trend_rate:.2f} inside '
               f'{trend_margin:.2f} rad')
    else:
        return None
    return stance_advice(name, left, why)


# m: the step a skill asks its caller for when the stance is marginal: one continuous
# walk straight back, away from the table, to re-place both feet (not to change the
# reach). It is the goal /skill/step accepts on a marginal stance to recover it (the
# step skill's marginal-stance rule, skills/step.py): in its measurements a 12 cm
# walk back took every start below 0.19 rad to 0.211-0.217 rad (9 trials), where a
# 6 cm step runs as a single pulse and re-places one foot only.
STANCE_STEP_M = (-0.12, 0.0)


def stance_advice(joint, margin, why=''):
    """
    Return the marginal-stance reason with the step a caller can chain.

    Ends with 'step dx=<m> dy=<m>' (robot frame), the phrase the Blocks harness parses
    from a failed skill's message.
    """
    dx, dy = STANCE_STEP_M
    detail = f'; {why}' if why else ''
    return (f'the stance is marginal ({joint} {margin:.3f} rad from its estop{detail}): '
            f'step to re-place the feet (step dx={dx:+.2f} dy={dy:+.2f})')


def _side(arm):
    """Return +1 for the left arm, -1 for the right."""
    return 1.0 if arm == 'left' else -1.0


def arm_extension(arm, pose):
    """Return `arm`'s extension [m]: its hand's horizontal distance from its shoulder."""
    return math.hypot(pose.position.x, pose.position.y - _side(arm) * SHOULDER_Y_M)


def relieves(arm, start, target, turn):
    """
    Return whether a direct goal from Pose `start` to Pose `target` relieves `arm`'s lean.

    `turn`: the rotation between them [rad]. It does when the hand ends at most
    RELIEVE_SLACK_M farther from the shoulder and turns at most RELIEVE_MAX_TURN_RAD.
    """
    return (arm_extension(arm, target) <= arm_extension(arm, start) + RELIEVE_SLACK_M
            and turn <= RELIEVE_MAX_TURN_RAD)


def pull_in(arm, pose, step=PULL_IN_STEP_M, min_extension=PULL_IN_MIN_EXTENSION_M):
    """
    Return (x, y) of `pose`'s hand moved `step` m horizontally toward `arm`'s shoulder, or None.

    Height and orientation are the caller's to keep. None when the hand is already at
    `min_extension` or nearer.
    """
    sy = _side(arm) * SHOULDER_Y_M
    dx, dy = pose.position.x, pose.position.y - sy
    e = math.hypot(dx, dy)
    if e <= min_extension + 1e-6:
        return None
    k = max(min_extension, e - step) / e
    return dx * k, sy + dy * k

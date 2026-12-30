"""
Hold the H1-2's shoulders and elbows at 0 while joint_excite runs (hold_arms).

With hold_arms a run has three stages: arms in (the
eight ARM_JOINTS ramp their gains in at the angles they hang at, move to 0 on a smooth path
and settle), the node's own test with the arms held at 0, and arms out (back to the hanging
angles, then the gains ramp out). At 0 the upper arms hang down and the forearms point
forward, level, clear of the thighs that the hanging wrists otherwise touch.

SAFETY: check_arms and check_targets refuse a hold before the node publishes anything:
gains over ARM_KP_MAX or ARM_KD_MAX, a non-finite hanging angle, a move faster than
ARM_SPEED_MAX on average, or a target, 0, less than the node's margin inside a joint's table.
The arms fall to hanging when the hold ends early: at an estop, or when a node stops.
"""

import math

ARM_JOINTS = ('left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
              'left_shoulder_yaw_joint', 'left_elbow_joint',
              'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
              'right_shoulder_yaw_joint', 'right_elbow_joint')
# SAFETY: the hold's gains at most (~4.6 N*m of gravity on the shoulder pitch and elbow at a
# level forearm sags them ~0.08 rad at kp 60, the URDF's) and the fastest average move, rad/s.
ARM_KP_MAX = 60.0
ARM_KD_MAX = 2.0
ARM_SPEED_MAX = 0.5


def check_arms(kp: float, kd: float, move_s: float, start: list) -> str:
    """Return why the arms must not be held, or '' when they may; start in rad."""
    if not (0.0 < kp <= ARM_KP_MAX) or not (0.0 <= kd <= ARM_KD_MAX):
        return (f'arm_kp {kp} must be in (0, {ARM_KP_MAX}] and arm_kd {kd} in '
                f'[0, {ARM_KD_MAX}]')
    if not all(math.isfinite(q) for q in start):
        return f'an arm angle is not finite: {start}'
    if move_s <= 0.0 or max(abs(q) for q in start) / move_s > ARM_SPEED_MAX:
        return (f'arm_move_s {move_s} moves an arm joint {max(abs(q) for q in start):.2f} rad '
                f'faster than {ARM_SPEED_MAX} rad/s')
    return ''


def check_targets(by_name: dict, margin: float) -> str:
    """Return why 0 is not a safe hold target, or ''; by_name is golem_safety's joint table."""
    for name in ARM_JOINTS:
        low, high = by_name[name]['position']
        if not low + margin <= 0.0 <= high - margin:
            return f'{name}: 0 is not {margin} rad inside its table {low, high}'
    return ''


def arm_phases(start: list, ramp_s: float, move_s: float, settle_s: float, out: bool,
               begin=None) -> list:
    """Return arms-in (ramp, move to 0, settle) or arms-out (begin to start, ramp) phases."""
    zero = [0.0] * len(start)
    if out:
        begin = zero if begin is None else begin
        return [(move_s, 1.0, 1.0, begin, start), (ramp_s, 1.0, 0.0, start, start)]
    return [(ramp_s, 0.0, 1.0, start, start), (move_s, 1.0, 1.0, start, zero),
            (settle_s, 1.0, 1.0, zero, zero)]


def blend(begin: list, end: list, fraction: float) -> list:
    """Return the point fraction (0..1) along a smooth (cubic, rest to rest) path."""
    s = fraction * fraction * (3.0 - 2.0 * fraction)
    return [a + (b - a) * s for a, b in zip(begin, end)]


def phase_at(phases: list, t: float):
    """Return (scale, targets) at t s into phases, or None once they are over."""
    for duration, scale0, scale1, begin, end in phases:
        if t < duration:
            fraction = t / duration
            return scale0 + (scale1 - scale0) * fraction, blend(begin, end, fraction)
        t -= duration
    return None

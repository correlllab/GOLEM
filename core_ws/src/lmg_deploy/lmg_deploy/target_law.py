"""Walking to a target (x, y, heading) on the floor: what the legs' policy sees of it, and the speed it is asked for.

One file for everyone who needs it: training (JAX), the tests in MuJoCo and Isaac, and the robot's controller. Plain
functions of arrays, without Isaac, torch or JAX; `xp` is the array module (numpy, or jax.numpy in training).

The STANCE FRAME is the hand goals': at the pelvis's x, y, turned by its heading only (upright). The target stays where it is
on the floor; its place in the stance frame, `way` (N, 3: x forward, y left, heading left to turn), is worked out anew at every
policy step. The position comes from the last odometry reading. The heading follows the IMU from that reading's time stamp on.

`left` (N,): the length of the route after this point, 0 for a single target. `limits` (N, 2): m/s and rad/s.
`on` (N, 2): whether the position and the heading are still being worked on. Both off: arrived, the command is 0."""
import numpy as np

GAIN, TURN_GAIN = 1.0, 1.5              # 1/s
SLOWEST, SLOWEST_TURN = 0.1, 0.15       # m/s, rad/s: below 0.03 the gait clock stands
STOP, START = 0.03, 0.06                # m: a position is reached under STOP, worked on again over START
STOP_TURN, START_TURN = 0.03, 0.09      # rad
FAR = (0.8, 1.2)                        # m left: up to here it takes the target's own heading, from there on it faces the way
FASTER, SLOWER, TURN_CHANGE = 1.0, 0.75, 2.0  # m/s^2, m/s^2, rad/s^2
CUT, FINE = 1.5, 0.2                    # m: where the policy's two copies of the position are cut, the direction kept
LAG = 0.42                              # s: how old a reading is, plus the robot's own lag: where a stop from a walk ends
INPUTS = 8
# The settings picked for a policy trained on velocity commands (24 Dec 2026, MuJoCo): gain, slowest and near for wanted(); tries: how often it
# corrects after arriving; final: s, arrived this long without a break the move is over: the command stays 0 until the next target, wherever
# the robot drifts to, while the inputs go on showing the true way. reopen: m, rad, s: only a robot that the readings show further off than this for
# this long (a push) walks again, with fresh tries. train.py --waypoint, the tests (get_targets.py --picked) and a controller that runs such a policy read them here.
PICKED = dict(gain=1.5, slowest=2.0, near=(0.04, 0.08, 0.05, 0.12), tries=2, final=2.0, reopen=(0.20, 0.30, 0.5))


def least(slowest=1.0):
    """(m/s, rad/s) the law's slowest speeds: it would not keep a limit under them."""
    return slowest * SLOWEST, slowest * SLOWEST_TURN


def wrap(a, xp=np):
    return xp.arctan2(xp.sin(a), xp.cos(a))


def way(pose, target, turned=0.0, xp=np):
    """target (N, 3: x, y, heading; in the odometry's frame) seen from the stance frame. pose (N, 3): the last reading;
    turned (N,): how far the IMU's heading has turned since that reading was taken."""
    yaw, d = pose[:, 2] + turned, target[:, :2] - pose[:, :2]
    c, s = xp.cos(yaw), xp.sin(yaw)
    return xp.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(target[:, 2] - yaw, xp)], 1)


def place(pose, rel, xp=np):
    """The floor pose (N, 3) of rel (N, 3), given in the stance frame of pose (N, 3)."""
    c, s = xp.cos(pose[:, 2]), xp.sin(pose[:, 2])
    return pose + xp.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], 1)


def _length(v, xp):
    return xp.sqrt((v * v).sum(1) + 1e-18)


def turn_wanted(way, left, xp=np):
    """(N,) the turn the law wants: to the target's own heading when near, to the way ahead when far."""
    far = xp.clip((_length(way[:, :2], xp) + left - FAR[0]) / (FAR[1] - FAR[0]), 0.0, 1.0)
    return wrap(way[:, 2] + far * wrap(xp.arctan2(way[:, 1], way[:, 0]) - way[:, 2], xp), xp), far


def wanted(way, left, on, limits, xp=np, band=1.0, gain=1.0, slowest=1.0, near=None):
    """band: training's (N, 2), how many times wider "arrived" is taken early on, position and heading; 1 everywhere else.
    gain, slowest: factors on GAINs and SLOWESTs, for driving a policy trained on velocity commands. near: other values of
    (STOP, START, STOP_TURN, START_TURN). -> the speed wanted (N, 3: forward, left, turning) before the limits on its change, and the new `on`."""
    d, (b, b_turn) = _length(way[:, :2], xp), (band, band) if isinstance(band, float) else (band[:, 0], band[:, 1])
    stop, start, stop_turn, start_turn = near or (STOP, START, STOP_TURN, START_TURN)
    turn, far = turn_wanted(way, left, xp)
    b_turn = 1.0 + (b_turn - 1.0) * (1.0 - far)  # on the way there it faces the way as always
    go = xp.where(on[:, 0], d > b * stop, d > b * start) | (left > 0.0)
    rot = xp.where(on[:, 1], xp.abs(turn) > b_turn * stop_turn, xp.abs(turn) > b_turn * start_turn)
    ahead = way[:, 0] / d
    lo, lo_turn = slowest * SLOWEST, slowest * SLOWEST_TURN
    speed = xp.clip(gain * GAIN * (d + left), lo, xp.maximum(limits[:, 0], lo)) * ((1.0 - far) + far * xp.maximum(ahead, 0.0)) * go
    spin = xp.sign(turn) * xp.clip(gain * TURN_GAIN * xp.abs(turn), lo_turn, xp.maximum(limits[:, 1], lo_turn)) * rot
    return xp.stack([way[:, 0] / d * speed, way[:, 1] / d * speed, spin], 1), xp.stack([go, rot], 1)


def follow(command, want, dt, xp=np):
    """The command one step on: towards `want`, its change limited."""
    dv, dw = want[:, :2] - command[:, :2], want[:, 2] - command[:, 2]
    rate = xp.where(_length(want[:, :2], xp) > _length(command[:, :2], xp) + 1e-3, FASTER, SLOWER) * dt  # the margin: else rounding decides at a steady speed
    v = command[:, :2] + dv * xp.minimum(1.0, rate / _length(dv, xp))[:, None]
    return xp.concatenate([v, (command[:, 2] + xp.clip(dw, -TURN_CHANGE * dt, TURN_CHANGE * dt))[:, None]], 1)


def inputs(way, limits, xp=np):
    """(N, 8) what the policy sees: x, y cut at CUT; x, y cut at FINE; sin and cos of the heading left to turn; the limits."""
    d = _length(way[:, :2], xp)
    cut = lambda far: way[:, :2] * xp.minimum(1.0, far / d)[:, None]  # noqa: E731
    return xp.concatenate([cut(CUT), cut(FINE), xp.stack([xp.sin(way[:, 2]), xp.cos(way[:, 2])], 1), limits], 1)


def stay(command, xp=np):
    """(N, 3) where, in the stance frame, a robot at this command comes to rest: the target that means "stop here"."""
    v = _length(command[:, :2], xp)
    turn = command[:, 2] * (LAG + xp.abs(command[:, 2]) / (2.0 * TURN_CHANGE))
    return xp.concatenate([command[:, :2] * (LAG + v / (2.0 * SLOWER))[:, None], turn[:, None]], 1)


def nominal(rel, limits, left=0.0, xp=np, gain=1.0, slowest=1.0, near=None):
    """(N,) s: a generous time for the law to get to rel (N, 3; stance frame), its turns, speeding up and settling included. gain, slowest, near: wanted()'s."""
    (lo, lo_turn), done = least(slowest), (near or (STOP, START, STOP_TURN, START_TURN))[2]
    d, far = _length(rel[:, :2], xp), _length(rel[:, :2], xp) + left > 0.5 * sum(FAR)
    turn = lambda a: xp.abs(a) / xp.maximum(limits[:, 1], lo_turn) + (xp.abs(a) > done)  # noqa: E731
    bearing, v = xp.arctan2(rel[:, 1], rel[:, 0]), xp.maximum(limits[:, 0], lo)
    turns = xp.where(far, turn(bearing) + turn(wrap(rel[:, 2] - bearing, xp)), turn(rel[:, 2]))
    return 1.5 + (d + left) / v + xp.log(xp.maximum(xp.minimum(v, d + left) / lo, 1.0)) / gain + turns

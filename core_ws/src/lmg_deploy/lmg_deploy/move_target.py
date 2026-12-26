"""The legs' input `target_odometry`, without ROS: the way from the pelvis to where the current move should end, from an
odometry's poses, and the gait clock's rule after a move.

A move starts at a velocity command that is not 0, or at a change to another one. Its target is the pose read last and runs
ahead with the low-passed command, through the stop too, until the next move. Before a move, and once the reading is lost,
the input is 0; a lost reading stays lost until the next move starts.

SAFETY: the policy walks to the target, so a pose that jumps by less than LOSS notices, or runs away more slowly, moves the
robot. Only an odometry whose poses never jump may be read.

Locomanipulation_game's evals/common/target_odometry.py is the same rule for its simulations (get_steps --ends clock).
"""

import math
from collections.abc import Iterable

import numpy as np

# When a reading counts as lost, unless the export's target_odometry.odometry.faults says otherwise (training's rule):
# lost_s s without a new one, or one further from the last than lost_speed (m/s) x the time between them + lost_step (m),
# or than window_speed (m/s) x time + lost_step from one up to window_s old
LOSS = {"lost_s": 0.3, "lost_speed": 1.5, "lost_step": 0.05, "window_s": 0.5, "window_speed": 1.0}


def floor_pose(position, quat) -> tuple[float, float, float]:
    """Return a pose's x, y (m) and yaw (rad) from its position (x, y, z) and orientation (qw, qx, qy, qz); all nan, which
    MoveTarget takes as a lost reading, for one that is not finite or whose quaternion is not of length 1."""
    x, y, _ = position
    qw, qx, qy, qz = quat
    if not np.isfinite([x, y]).all() or not abs(np.linalg.norm(quat) - 1.0) < 1e-3:
        return math.nan, math.nan, math.nan
    return float(x), float(y), math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _way(pose: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return target (x, y, yaw) as seen from pose: forward, left (m), counter-clockwise (rad)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy, yaw = target[0] - pose[0], target[1] - pose[1], target[2] - pose[2]
    return np.array([c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(yaw), math.cos(yaw))])


class Readings:
    """The odometry's poses as they come: the newest one, and whether they can still be believed (LOSS)."""

    def __init__(self, faults: dict, dt: float):
        """faults: values to use instead of LOSS's; dt: s, the control period."""
        self.loss = {key: float(faults.get(key, value)) for key, value in LOSS.items()}
        self.dt = dt
        self.forget()

    def forget(self) -> None:
        """Forget every reading, at an episode's start."""
        self.read = self.ref = None                 # (x m, y m, yaw rad); ref: a reading up to window_s old
        self.stamp = self.ref_stamp = 0.0           # s, theirs
        self.quiet = 0.0                            # s since the last new reading came
        self.delay = math.inf                       # s, the shortest age a new reading had: how long one is on its way
        self.lost = False

    def take(self, readings: Iterable[tuple], now: float, dt: float, starts: bool = False) -> None:
        """Take the new readings in order, and judge whether the odometry is lost (LOSS). dt: s since the last call; starts: a
        move starts with this step, which forgives what was lost before.

        Each counts from when it came, not from this step: a late step finds several, or one that came long before it. Taking
        only the newest, or timing the silence from the step, judges other steps and gaps than the odometry made.
        """
        f, half = self.loss, 0.5 * self.dt
        self.quiet += dt
        self.lost = self.lost and not starts
        for reading in readings:
            stamp, new = float(reading[0]), np.array(reading[1:4], float)
            if not np.isfinite([stamp, *new]).all():
                self.lost = True
                continue
            # a stamp far ahead of the clock counts as none too: it would allow the next pose any jump
            if (self.read is not None and stamp <= self.stamp) or abs(now - stamp) > f["lost_s"]:
                continue
            self.delay = min(self.delay, now - stamp)
            since = min(now - stamp - self.delay, max(dt - self.dt, 0.0))   # s since it came; before that, the last step had seen it
            if self.read is None:
                self.ref, self.ref_stamp = new, stamp
            else:
                def far(pose):
                    """Return how far the new reading is from pose (m)."""
                    return math.hypot(new[0] - pose[0], new[1] - pose[1])
                bad = (self.quiet - since - self.dt > f["lost_s"] + half and not starts
                       or far(self.read) > f["lost_speed"] * (stamp - self.stamp) + f["lost_step"]
                       or far(self.ref) > f["window_speed"] * (stamp - self.ref_stamp) + f["lost_step"])
                self.lost |= bad and not (starts and since > half)   # what came before the move's first step is the last move's
                if stamp - self.ref_stamp > f["window_s"] + half:
                    self.ref, self.ref_stamp = new, stamp
            self.read, self.stamp, self.quiet = new, stamp, since
        self.lost |= self.quiet > f["lost_s"] + half


class MoveTarget(Readings):
    """Keep the current move's target and the newest reading; say how far it still is and whether the gait clock runs on."""

    def __init__(self, spec: dict, dt: float, zero_cmd_eps: float):
        """spec: export.yaml's target_odometry: distance {pos_cap m, yaw_cap rad}, the input's bounds; correct {inside,
        outside: [m, rad], most_s: s}, the gait clock's rule, absent for a policy trained without it. dt: s, the control
        period. zero_cmd_eps: the gait clock's threshold on the low-passed command's norm."""
        self.cap, self.correct = spec["distance"], spec.get("correct")
        self.eps = zero_cmd_eps
        super().__init__((spec.get("odometry") or {}).get("faults") or {}, dt)
        self.reset()

    def reset(self) -> None:
        """Forget the reading and the move, at an episode's start."""
        self.forget()
        self.target = None                          # (x m, y m, yaw rad)
        self.asked = np.zeros(3)
        self.walking = False                        # the gait clock runs on though the command is 0
        self.over = False                           # it has stopped, until the next move
        self.budget = 0.0                           # s it may still run on

    def step(self, command: np.ndarray, asked: np.ndarray, periods: float = 1.0,
             readings: Iterable[tuple[float, float, float, float]] = (), now: float = 0.0) -> np.ndarray:
        """Move on by one control step and return the policy's input (3,): forward, left (m), counter-clockwise (rad).

        command: the low-passed velocity command the policy sees; asked: the one before the low-pass; periods: control
        periods since the last step; readings: every (stamp s, x, y, yaw) that came since the last step, oldest first (one
        given again counts once); now: s, the stamps' clock. self.walking is then the gait clock's.
        """
        command, asked, dt = np.asarray(command, float), np.asarray(asked, float), periods * self.dt
        moving, was = bool(np.any(asked != 0)), bool(np.any(self.asked != 0))
        starts, stops = moving and bool(np.any(asked != self.asked)), was and not moving
        self.asked = asked.copy()
        self.take(readings, now, dt, starts)
        if starts:
            self.target = None if self.read is None or self.lost else self.read.copy()
        if self.target is not None:   # the time before the move's first step does not belong to it
            self.target = self._ahead(command, min(periods, 1.0) if starts else periods)
        seen = self.target is not None and not self.lost
        if self.correct:
            self._clock(command, moving, stops, seen, dt)
        if not seen:
            return np.zeros(3)
        way = _way(self.read, self.target)
        way[:2] *= min(self.cap["pos_cap"] / max(math.hypot(way[0], way[1]), 1e-9), 1.0)
        way[2] = min(max(way[2], -self.cap["yaw_cap"]), self.cap["yaw_cap"])
        return way

    def _ahead(self, command: np.ndarray, periods: float) -> np.ndarray:
        """Return the target after so many control periods of command in its own frame, which turns once a period, as in
        training, also when one step covers several."""
        k = np.arange(math.ceil(periods - 1e-9))
        spans, yaw = self.dt * np.minimum(1.0, periods - k), self.target[2] + self.dt * command[2] * k
        c, s = np.cos(yaw) @ spans, np.sin(yaw) @ spans
        return self.target + [c * command[0] - s * command[1], s * command[0] + c * command[1], command[2] * spans.sum()]

    def _clock(self, command: np.ndarray, moving: bool, stops: bool, seen: bool, dt: float) -> None:
        """Let the gait clock run on after a move until the read way is inside correct.inside or most_s is used up. Once
        that has happened and the low-passed command has faded, it does not start again before the next move; while the
        command still fades the robot may only be passing its target, so there it may (from correct.outside)."""
        c = self.correct
        if stops:
            self.walking, self.budget = True, c["most_s"]
        self.budget -= dt * self.walking
        on = seen and not moving and self.budget > 0.5 * self.dt
        if on:
            way = _way(self.read, self.target)
            d, yaw = math.hypot(way[0], way[1]), abs(way[2])
            on = (not (d < c["inside"][0] and yaw < c["inside"][1]) if self.walking
                  else d > c["outside"][0] or yaw > c["outside"][1])
        self.over = not moving and (self.over or (not on and float(np.linalg.norm(command)) < self.eps))
        self.walking = on and not self.over

"""Walk to a target (x, y, heading) on the floor, without ROS: the speed asked for at each policy step, and what a policy
trained on targets sees of the way (its legs' input `target`), from an odometry's poses and the IMU's heading.

The rule is target_law.py, a copy of the training's own file (its sha256 is in test_walk_target.py): never edit it here. Its
PICKED are the settings the policy is trained with, and a velocity policy may be driven by the same rule. Checked against
the training's own steps, number by number.

The target stays where it is on the floor, in the odometry's frame. The robot's place is the newest pose's; its heading is
that pose's, turned on by what the IMU has turned since the pose's own time stamp.

A policy that sees its target always has one, as in training: at the first reading the place it stands at, after stop() the
place where a robot at this speed comes to rest ("stay here"). For a velocity policy (stays False) the speed just goes to 0.

A policy that always comes to stand beside its target gets each given target put that much beside (aim, the export's
target.aim: m forward and left in the target's own heading). All that follows, arriving too, is by the shifted target.

A lost reading (move_target.LOSS) ends the walk: the robot brakes to a stand and stays until the next target.

SAFETY: a robot that walks away from its target (STRAY_M) is given no target at all: a way of 0 and no speed, until the
next one. Not "stay here": in simulation (PhysX) a target policy that walked away against the rule went on for
6 m with that, and fell in 21 of 32 tries; with no target it stood in all 32 and fell in 1, but only after another 0.6 to
1.2 m (median; at most 3.8). So this limits the damage and says so; it does not keep the robot off a table.
SAFETY: a frame that turns slowly, or runs away more slowly than LOSS notices, moves the target and the robot with it. Only
an odometry whose poses never jump may be read. Simulation only so far.
"""

import math
from collections import deque
from collections.abc import Iterable

import numpy as np

from lmg_deploy import target_law as law
from lmg_deploy.move_target import Readings

INPUTS = law.INPUTS
LIMITS = (0.5, 1.0)     # m/s, rad/s: what training's "stay here" at an episode's start has
STOPPED_S = 0.5         # s at speed 0 after a stop() until the last step has ended too: a swing lasts .35 s
STRAY_M = 0.30          # m: a walk ends once the way to the target grew by this over its smallest since the robot set off
MOST_AIM = 0.10         # m, each way: the largest aim that is taken
HEADINGS = 128          # policy steps whose IMU heading is kept: over 1 s at 100 Hz, and a reading is at most LOSS's lost_s old


def check_settings(settings: dict) -> dict:
    """Return the export's target.law with tuples for lists. Raises ValueError unless it is all of PICKED with its values:
    the rule in target_law.py is then the one the policy was trained with."""
    got = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in (settings or {}).items()}
    wrong = [f"{k}: {got.get(k, 'missing')}, not {law.PICKED.get(k, 'known here')}" for k in sorted({*got, *law.PICKED})
             if got.get(k) != law.PICKED.get(k)]
    if wrong:
        raise ValueError("the export's target.law is not target_law.PICKED: " + "; ".join(wrong))
    return got


def check_aim(aim) -> tuple[float, float]:
    """Return the export's target.aim (m forward, m left); (0, 0) if it has none. Raises ValueError unless it is two numbers
    within MOST_AIM: a wrong unit would send the robot elsewhere."""
    got = np.asarray((0.0, 0.0) if aim is None else aim, float)
    if got.shape != (2,) or not (np.abs(got) <= MOST_AIM).all():
        raise ValueError(f"the export's target.aim is not two numbers (m) within {MOST_AIM}: {aim}")
    return float(got[0]), float(got[1])


def check_limits(limits) -> None:
    """Raise ValueError unless limits (m/s, rad/s) are finite and the rule can keep them: not under its slowest speeds."""
    least = law.least(law.PICKED["slowest"])
    if not np.isfinite(limits).all() or (np.asarray(limits, float) < np.array(least) - 1e-9).any():
        raise ValueError(f"limits {tuple(limits)} under the rule's slowest speeds {least} (m/s, rad/s), or not finite")


class WalkTarget(Readings):
    """Walk to one target at a time: `command` (m/s, m/s, rad/s) and `seen` (INPUTS,) after each step()."""

    def __init__(self, dt: float, stays: bool = True, aim: tuple[float, float] = (0.0, 0.0)):
        """dt: s, the control period; stays: whether the policy sees its target and so needs one while it stands; aim: check_aim()'s."""
        self.stays, self.aim = stays, np.array([[*aim, 0.0]])
        super().__init__({}, dt)
        self.reset()

    def reset(self) -> None:
        """Forget the readings and the target, at an episode's start: the robot stays where it is."""
        self.forget()
        self.headings: deque[tuple[float, float]] = deque(maxlen=HEADINGS)   # (s, rad unwrapped), one per step
        self.turned_at = 0.0                        # rad, the IMU's heading at the reading's time stamp
        self.target = None                          # (1, 3): x, y m, heading rad; None: none yet, or given up
        self.limits = np.array([LIMITS])
        self.command = np.zeros(3)
        self.fresh = False                          # a target came since the last step
        self._begin()
        self.staying, self.why = "none", ""         # why: what was wrong with the lost readings, or how far it strayed
        self.rest_s = 0.0                           # s at speed 0
        self.seen = law.inputs(np.zeros((1, 3)), self.limits)[0]

    def _begin(self) -> None:
        self.on, self.arrived = np.ones((1, 2), bool), False
        self.quiet_s = self.off_s = 0.0             # s arrived without a break; s far off after the end
        self.nearest = math.inf                     # m, the smallest way to the target since the robot last set off
        self.restarts = self.used = 0               # corrections since the target was given; those before it was opened again
        self.staying = ""                           # why the target is "stay here", or why there is none; "": one was given

    @property
    def state(self) -> str:
        """none (yet), walking, there (it may still correct), done (it takes no more steps), lost (the reading), strayed
        (it walked away from the target), stopping or stopped (it takes no more steps)."""
        if self.staying == "stopped" and self.rest_s < STOPPED_S - 1e-9:
            return "stopping"
        if self.staying:
            return self.staying
        return "walking" if not self.arrived else "done" if self.quiet_s >= law.PICKED["final"] - 1e-9 else "there"

    def give(self, target, limits=LIMITS) -> None:
        """Walk to target (x, y m, heading rad; in the odometry's frame) from the next step on, at most as fast as limits
        (m/s, rad/s). Raises ValueError for a target that isn't finite or a limit the rule would not keep."""
        target, limits = np.asarray(target, float).reshape(3), np.asarray(limits, float).reshape(2)
        if not np.isfinite(target).all():
            raise ValueError(f"a target that is not finite: {target}")
        check_limits(limits)
        self.target, self.limits, self.fresh = law.place(target[None], self.aim), limits[None].copy(), True
        self._begin()

    def stop(self, why: str = "stopped") -> None:
        """Give the target up and brake to a stand; with stays, the new target is where that ends."""
        self.target = None
        if self.stays and self.read is not None and not self.lost:
            self.target = law.place(self._here(), law.stay(self.command[None]))
        self._begin()
        self.staying = why

    def _here(self) -> np.ndarray:
        """Return the stance frame (1, 3): the newest reading's place, its heading turned on by the IMU since."""
        return self.read[None] + np.array([[0.0, 0.0, law.wrap(self.headings[-1][1] - self.turned_at)]])

    def _heading_at(self, stamp: float) -> float:
        t, yaw = np.array(self.headings).T
        return float(np.interp(stamp, t, yaw))

    def step(self, heading: float, readings: Iterable[tuple[float, float, float, float]] = (), now: float = 0.0,
             periods: float = 1.0) -> None:
        """Move on by one control step. heading: the pelvis's by the IMU now (rad, any zero); readings: every (stamp s, x, y,
        yaw) that came since the last step, oldest first; now: s, the stamps' clock; periods: control periods since the last
        step."""
        dt = periods * self.dt
        last = self.headings[-1][1] if self.headings else heading
        self.headings.append((now, last + float(law.wrap(heading - last))))
        before = self.stamp if self.read is not None else None
        starts, self.fresh = self.fresh, False
        self.take(readings, now, dt, starts)
        if self.read is not None and self.stamp != before:
            self.turned_at = self._heading_at(self.stamp)
        if self.target is not None and (self.lost or self.read is None):
            why = {"done": "done", "none": "none", "stopped": "stopped", "stopping": "stopped"}.get(self.state, "lost")  # it isn't walking: nothing is lost
            self.why = (f"no pose for {self.quiet:.2f} s" if self.quiet > self.loss["lost_s"] else "the pose jumped, or is not finite")
            self.target = None
            self._begin()
            self.staying = why
        if self.stays and self.target is None and self.staying == "none" and self.read is not None and not self.lost:
            self.stop("none")                       # the first readings: stay here
        if self.target is None:
            self.command = law.follow(self.command[None], np.zeros((1, 3)), dt)[0]
            self.seen = law.inputs(np.zeros((1, 3)), self.limits)[0]
            self._rest(dt)
            return
        way = law.way(self._here(), self.target)
        stood, want = self.arrived, self._wanted(way, dt)
        if self._strays(float(np.linalg.norm(way[0, :2])), stood):
            self.target, way, want = None, np.zeros((1, 3)), np.zeros((1, 3))
            self._begin()
            self.staying = "strayed"
        self.command = law.follow(self.command[None], want, dt)[0]
        self.seen = law.inputs(way, self.limits)[0]
        self._rest(dt)

    def _strays(self, far: float, stood: bool) -> bool:
        """Return whether the robot walks away from its target, now far (m) away. A push while it stands (stood: it had
        arrived the step before) is none: the way counts anew from where it sets off again."""
        self.nearest = far if stood or self.arrived else min(self.nearest, far)
        if self.arrived or far <= self.nearest + STRAY_M:
            return False
        self.why = f"it was {self.nearest:.2f} m from the target and is {far:.2f} m away"
        return True

    def _rest(self, dt: float) -> None:
        self.rest_s = 0.0 if self.command.any() else self.rest_s + dt

    def _wanted(self, way: np.ndarray, dt: float) -> np.ndarray:
        """Return the speed (1, 3) the rule asks for, and keep account of arriving, correcting and the walk's end."""
        k = law.PICKED
        want, on = law.wanted(way, np.zeros(1), self.on, self.limits, gain=k["gain"], slowest=k["slowest"], near=k["near"])
        final, again = self.arrived and self.quiet_s >= k["final"] - 1e-9, False
        far, turned, seconds = k["reopen"]
        away = final and (np.linalg.norm(way[0, :2]) > far or abs(way[0, 2]) > turned)
        self.off_s = self.off_s + dt if away else 0.0
        if self.off_s >= seconds - 1e-9:            # pushed away: it walks again, with fresh tries
            again, final, self.off_s, self.used = True, False, 0.0, self.restarts + 1
        tries = 0 if self.staying == "stopped" else k["tries"]      # after a stop() it doesn't correct where it stands
        if final or (self.arrived and not again and self.restarts - self.used >= tries):
            want, on = np.zeros((1, 3)), np.zeros((1, 2), bool)
        now = not on.any()
        self.restarts += int(self.arrived and not now)
        self.quiet_s = self.quiet_s + dt if now else 0.0
        self.on, self.arrived = on, now
        return want

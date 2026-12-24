"""Watch the measured joints for an arm about to touch the head, the body or the other arm.

The policy moves the arms without a collision check of its own, and it may stray from a path that was checked.
ArmGuard reads nothing but the measured joint angles and velocities. The arms' forearms and grippers are checked against
the torso with the head, the pelvis, the hips and the thighs, which move with the measured legs, the other arm, and what
they fold back onto of their own. Every link is a set of spheres that holds its whole mesh, the standard fingers from
open to closed (config/arm_guard_spheres.yaml), so the real gap of a pair is never smaller than the spheres'.

A pair breaches when it is closing too fast to stop with margin_m left between the spheres: closing at speed v it needs
v x react_s to respond and v^2 / (2 x brake_mps2) to stop. An arm that slows down as it nears its goal may so come
close, one that sweeps past may not. A pair that is near but opening does not breach, so an arm can always be moved
away.

SAFETY: react_s 0.06 and brake_mps2 5 are a middle value, not a bound. The one stop on the real H1-2 (0.8 m/s) used 62 of
the 116 mm they allow; of 125 stops in the full-stack sim 7 used up to 16 mm more, which the spheres' own overestimate
(LEAST_MARGIN_M) mostly holds. Late control ticks add to the way: four took 0.24 s once on the robot.
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin
import yaml
from scipy.spatial.distance import cdist

SIDES = ("left", "right")
FOREARM = ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")   # an arm's watched links; the gripper is the wrist's
UPPER_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw")  # what the other arm's may touch besides its forearm
# a forearm link -> the links of its own arm that it can touch when the elbow or the wrist folds
OWN_ARM = {"wrist_roll": UPPER_ARM, "wrist_pitch": UPPER_ARM, "wrist_yaw": (*UPPER_ARM, "elbow")}
TORSO, HEAD = "torso_link", "head"   # the head is a part of the torso's mesh: its spheres above NECK_Z_M
BODY = (TORSO, "pelvis", *(f"{side}_hip_{axis}_link" for side in SIDES for axis in ("yaw", "pitch", "roll")))
NECK_Z_M = 0.57                # m over the torso link's origin
# control ticks in a row a breach must last: on 0218, 0219 and 1221's bags the arms' swing in a walk breached for one
# to three at a time (30 mm margin), the real collision and the crossing hands for 20 or more
CONFIRM_TICKS = 4
ABORT_PREFIX = "arm guard: "   # starts the message of every arm goal the guard aborts; callers match on it
# m: the least margin between spheres. On 48,000 recorded and random poses of a pair the real gap was wider than the
# spheres' by 1 to 38 mm (median 23 to 26); with the spheres 5 mm into each other it was 1.3 mm or more, typically
# 16 to 22
LEAST_MARGIN_M = -0.005
HEAD_EXTRA_M = 0.010           # m of room the head gets beyond the others' margin
PART_SPHERES = 40              # the most spheres checked as one part of a link
FLAT_PAIRS = 5000              # pairs of spheres: more are faster in cdist, a part at a time
FAR_M = 0.10                   # m: over this distances() need not be exact, no goal or path is judged by it
PROBE_S = 0.05                 # s the joints are carried on at their measured velocities to read the closing speeds
CLOSING_MPS = 0.01             # m/s: a slower approach is measurement noise, not motion


@dataclass(frozen=True)
class Breach:
    """Describe the worst pair of links: their names, their distance (m) and their closing speed (m/s)."""

    links: tuple[str, str]
    distance: float
    speed: float

    def __str__(self) -> str:
        """Return the breach as the log and an aborted goal's message give it."""
        return (f"{self.links[0]} is closing on {self.links[1]}: {1e3 * self.distance:.0f} mm apart "
                f"at {self.speed:.2f} m/s")


def _middle(points: np.ndarray) -> np.ndarray:
    """Return the middle of the box around points (n, 3)."""
    return 0.5 * (points.min(0) + points.max(0))


def _expand(starts: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return, for ranges of sizes items from starts on, each item's range and its index, one range after the other."""
    group = np.repeat(np.arange(len(sizes)), sizes)
    return group, np.arange(len(group)) + (starts - np.cumsum(sizes) + sizes)[group]


def _split(spheres: np.ndarray) -> list[np.ndarray]:
    """Return spheres (n, 4) in parts of at most PART_SPHERES, halved across the longest side of their box."""
    if len(spheres) <= PART_SPHERES:
        return [spheres]
    order = np.argsort(spheres[:, int(np.argmax(np.ptp(spheres[:, :3], axis=0)))], kind="stable")
    half = len(order) // 2
    return _split(spheres[order[:half]]) + _split(spheres[order[half:]])


class ArmGuard:
    """Hold the links' spheres and tell when an arm is about to touch the body or the other arm."""

    def __init__(self, urdf: str, joint_names: list[str], margin_m: float, react_s: float, brake_mps2: float,
                 spheres_file: str):
        """Load the model; joint_names is the order of every q and dq (rad, rad/s). spheres_file: every link's spheres.

        margin_m: the room kept between the spheres, which overestimate the links: a little under 0 leaves real room
        still (LEAST_MARGIN_M). Raises ValueError on a margin under that, a negative reaction time, a braking that is not
        positive, a joint or link the model lacks, or a file without a link the guard watches.
        """
        if not (margin_m >= LEAST_MARGIN_M and react_s >= 0.0 and brake_mps2 > 0.0):
            raise ValueError(f"arm guard: margin_m {margin_m} must be >= {LEAST_MARGIN_M}, react_s {react_s} >= 0 and "
                             f"brake_mps2 {brake_mps2} > 0")
        self.margin_m, self.react_s, self.brake_mps2 = float(margin_m), float(react_s), float(brake_mps2)
        self._model = pin.buildModelFromUrdf(urdf)
        self._data = self._model.createData()
        missing = [name for name in joint_names if not self._model.existJointName(name)]
        if missing:
            raise ValueError(f"arm guard: {urdf} lacks the joints {missing}")
        self._q_idx = np.array([self._model.joints[self._model.getJointId(name)].idx_q for name in joint_names])
        self._load_spheres(spheres_file)
        self._pair_parts()

    def _load_spheres(self, spheres_file: str) -> None:
        """Read each link's spheres and a ball around them; the torso's above the neck become the link HEAD."""
        with open(spheres_file) as f:
            spheres = {link: np.array(rows, dtype=np.float64) for link, rows in yaml.safe_load(f).items()}
        needed = [f"{side}_{part}_link" for side in SIDES for part in FOREARM + UPPER_ARM] + list(BODY)
        missing = [link for link in needed if link not in spheres or not self._model.existFrame(link)]
        if missing:
            raise ValueError(f"arm guard: no spheres in {spheres_file}, or no link in the model, for {missing}")
        above = spheres[TORSO][:, 2] > NECK_Z_M
        spheres[HEAD], spheres[TORSO] = spheres[TORSO][above], spheres[TORSO][~above]
        # a large link is looked at in parts, each in a ball of its own: most of a pair's spheres are never near
        parts = [(link, rows) for link in needed + [HEAD] for rows in _split(spheres[link])]
        self._names = [link for link, _ in parts]
        self._frames = [self._model.getFrameId(TORSO if link == HEAD else link) for link in self._names]
        # every part's spheres behind each other: their centres (link frame), radii and part; a part's start and size
        self._centre = np.concatenate([rows[:, :3] for _, rows in parts])
        self._radius = np.concatenate([rows[:, 3] for _, rows in parts])
        self._size = np.array([len(rows) for _, rows in parts])
        self._start = np.cumsum(self._size) - self._size
        self._part = np.repeat(np.arange(len(parts)), self._size)
        self._ball = np.array([_middle(rows[:, :3]) for _, rows in parts])
        self._ball_radius = np.array([(np.linalg.norm(rows[:, :3] - ball, axis=1) + rows[:, 3]).max()
                                      for (_, rows), ball in zip(parts, self._ball)])

    def _pair_parts(self) -> None:
        """List the watched pairs of parts and each pair's margin (m): every forearm link with the body, the head, every
        link of the other arm and, of its own, those it can fold back onto (OWN_ARM)."""
        def arms(link: str) -> set[str]:
            """Return the arms' links that a forearm link is watched against."""
            side, part = link.removesuffix("_link").split("_", 1)
            other = SIDES[side == SIDES[0]]
            own = OWN_ARM.get(part, ())
            return {f"{other}_{p}_link" for p in UPPER_ARM + FOREARM} | {f"{side}_{p}_link" for p in own}

        forearm = [f"{side}_{part}_link" for side in SIDES for part in FOREARM]
        pairs, margins = [], []
        for a, link in enumerate(self._names):
            for b, to in enumerate(self._names):
                # two forearms once, not both ways round
                if (link not in forearm or not (to in (*BODY, HEAD) or to in arms(link))
                        or (to in forearm and link in arms(to) and b < a)):
                    continue
                pairs.append((a, b))
                margins.append(self.margin_m + (HEAD_EXTRA_M if to == HEAD else 0.0))
        self._first, self._second = np.array(pairs).T
        self._margins = np.array(margins)

    def _place(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the parts' link rotations (n, 3, 3) and origins (n, 3; m) at q."""
        full = pin.neutral(self._model)
        full[self._q_idx] = q
        pin.forwardKinematics(self._model, self._data, full)
        placed = {frame: pin.updateFramePlacement(self._model, self._data, frame) for frame in set(self._frames)}
        placed = {frame: (pose.rotation, pose.translation) for frame, pose in placed.items()}
        return (np.array([placed[frame][0] for frame in self._frames]),
                np.array([placed[frame][1] for frame in self._frames]))

    def _between(self, balls: np.ndarray) -> np.ndarray:
        """Return the pairs' distances (m) judged by the parts' balls at balls (n, 3): never over the spheres'."""
        apart = balls[self._first] - balls[self._second]
        reach = self._ball_radius[self._first] + self._ball_radius[self._second]
        return np.sqrt(np.einsum("ij,ij->i", apart, apart)) - reach

    def _measure(self, poses: tuple[np.ndarray, np.ndarray], balls: np.ndarray, near: np.ndarray, out: np.ndarray,
                 limit: np.ndarray) -> np.ndarray:
        """Write the spheres' distances (m) of the pairs near (indices) at poses into out, and return it.

        balls: the parts' balls at poses. limit: per pair in near, a distance over it need not be exact: it is a lower
        bound over the limit. All in a few array operations: a loop over the pairs took longer than the distances.
        """
        if not len(near):
            return out
        rotations, origins = poses
        centres = np.einsum("nij,nj->ni", rotations[self._part], self._centre) + origins[self._part]
        first, second = self._first[near], self._second[near]
        # the second part's spheres, those that the first one's ball leaves within the limit: the most are not
        pair, sphere = _expand(self._start[second], self._size[second])
        apart = centres[sphere] - balls[first[pair]]
        nearest = np.sqrt(np.einsum("ij,ij->i", apart, apart)) - self._radius[sphere] - self._ball_radius[first[pair]]
        starts = np.cumsum(self._size[second]) - self._size[second]
        out[near] = np.minimum.reduceat(nearest, starts)
        kept = np.flatnonzero(nearest <= limit[pair])
        if not len(kept):
            return out
        # each of them with every sphere of the first part: many are left at high speeds only, and go to cdist by part
        a, sphere = first[pair[kept]], sphere[kept]
        sizes = self._size[a]
        if sizes.sum() <= FLAT_PAIRS:
            row, mate = _expand(self._start[a], sizes)
            apart = centres[mate] - centres[sphere][row]
            gaps = np.sqrt(np.einsum("ij,ij->i", apart, apart)) - self._radius[mate] - self._radius[sphere][row]
            nearest[kept] = np.minimum.reduceat(gaps, np.cumsum(sizes) - sizes)
        else:
            for part in set(a.tolist()):
                rows, own = np.flatnonzero(a == part), slice(self._start[part], self._start[part] + self._size[part])
                gaps = cdist(centres[sphere[rows]], centres[own])
                gaps -= self._radius[own]
                nearest[kept[rows]] = gaps.min(1) - self._radius[sphere[rows]]
        out[near] = np.minimum.reduceat(nearest, starts)
        return out

    def _distances(self, q: np.ndarray, far: float) -> np.ndarray:
        """Return every pair's distance (m) at q; of a pair over far (m) apart a lower bound over far."""
        poses = self._place(q)
        balls = np.einsum("nij,nj->ni", poses[0], self._ball) + poses[1]
        out = self._between(balls)
        near = np.flatnonzero(out <= far)
        return self._measure(poses, balls, near, out, np.full(len(near), far))

    def distances(self, q: np.ndarray) -> np.ndarray:
        """Return every watched pair's distance (m; negative: the spheres overlap) at the joint angles q; of a pair
        farther apart than FAR_M a lower bound over FAR_M."""
        return self._distances(q, FAR_M)

    def room(self, q: np.ndarray) -> np.ndarray:
        """Return every pair's distance less the least the guard lets it come to rest at (m), in distances()'s order."""
        return self.distances(q) - self._margins

    def links(self, pair: int) -> tuple[str, str]:
        """Return the link names of a pair, by its index in distances()."""
        return self._names[self._first[pair]], self._names[self._second[pair]]

    def check(self, q: np.ndarray, dq: np.ndarray) -> Breach | None:
        """Return the worst breach at the measured q and dq (rad, rad/s), or None when the arms are clear."""
        here, ahead = self._place(q), self._place(q + PROBE_S * dq)
        balls = [np.einsum("nij,nj->ni", turn, self._ball) + origin for turn, origin in (here, ahead)]
        now = self._between(balls[0])
        # a pair cannot close faster than its balls' centres approach plus what each part's turn moves its rim by: one
        # with the room to stop from that speed is clear
        first, second = self._first, self._second
        cosine = 0.5 * (np.einsum("nij,nij->n", *(turn for turn, _ in (here, ahead))) - 1.0)
        rim = np.sqrt(np.maximum(2.0 - 2.0 * cosine, 0.0)) * self._ball_radius
        moved = (balls[1] - balls[0])
        moved = moved[first] - moved[second]
        fastest = (np.sqrt(np.einsum("ij,ij->i", moved, moved)) + rim[first] + rim[second]) / PROBE_S
        needed = self._margins + fastest * self.react_s + fastest ** 2 / (2.0 * self.brake_mps2)
        near = np.flatnonzero(now < needed)
        now = self._measure(here, balls[0], near, now, needed[near])
        near = np.flatnonzero(now < needed)
        if not len(near):
            return None
        now = now[near]
        # no pair can part faster than it can close, so its distance ahead is within that of the one now
        within = now + fastest[near] * PROBE_S + 1e-6
        speed = (now - self._measure(ahead, balls[1], near, np.empty(len(first)), within)[near]) / PROBE_S
        room = now - self._margins[near] - speed * self.react_s - speed ** 2 / (2.0 * self.brake_mps2)
        breached = (speed > CLOSING_MPS) & (room < 0.0)
        if not breached.any():
            return None
        worst = int(np.argmin(np.where(breached, room, np.inf)))
        return Breach(self.links(near[worst]), float(now[worst]), float(speed[worst]))


class GuardedArms:
    """Hold the torso and both arms where they are when the guard sees a breach."""

    def __init__(self, guard: ArmGuard, settle_s: float):
        """settle_s: the time a hold is given to stop the arms before a new goal may move them (s)."""
        self.guard = guard
        self.settle_s = float(settle_s)
        self._held_at: float | None = None
        self._breached_ticks = 0

    def step(self, controller, state, now: float) -> Breach | None:
        """Check the measured state (controller.RobotState) before controller.step(), at robot time now (s).

        On a breach for CONFIRM_TICKS in a row the upper body is held at its measured joints (MarlController.hold_joints) and the breach is
        returned. SAFETY: the first held pose, which was clear, stays until a new goal: holding the measured joints
        again while the arms coast or sag would let them creep on toward the body.
        """
        if controller.joint_hold:
            return None
        breach = self.guard.check(state.q, state.dq)
        self._breached_ticks = 0 if breach is None else self._breached_ticks + 1
        if self._breached_ticks < CONFIRM_TICKS:
            return None
        self._breached_ticks = 0
        controller.hold_joints(state.q)
        self._held_at = now
        return breach

    def settled(self, now: float) -> bool:
        """Return whether no hold is still stopping the arms at robot time now (s)."""
        return self._held_at is None or not 0.0 <= now - self._held_at < self.settle_s

"""Watch the measured joints for an arm about to touch the head, the body or the other arm.

The policy moves the arms without a collision check of its own, and it may stray from a path that was checked. ArmGuard
reads nothing but the measured joint angles and velocities. The arms' forearms and grippers are checked against the torso with
the head, the pelvis, the hips and the thighs, which move with the measured legs, and the other arm; the shoulders' own
distances to the torso are set by their joint limits. Every link is a set of spheres that holds its whole mesh
(config/arm_guard_spheres.yaml), so the real gap of a pair is never smaller than the spheres'.

A pair breaches when it is closing too fast to stop margin_m short of contact: closing at speed v it needs v x react_s
to respond and v^2 / (2 x brake_mps2) to stop. An arm that slows down as it nears its goal may so come close, one that
sweeps past may not. A pair that is near but opening does not breach, so an arm can always be moved away.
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
# m: the finer spheres overestimate the links by at least 16 mm (arm_guard_spheres.yaml), so a pair of theirs may overlap
# by this much and still leave about 6 mm of real room
LOWER_MARGIN_M = -0.010
HEAD_MARGIN_M = 0.010          # m: at least this much real room to the head
PART_SPHERES = 40              # the most spheres checked as one part of a link
FAR_M = 0.10                   # m: over this distances() need not be exact, no goal or path is judged by it
PROBE_S = 0.05                 # s the joints are carried on at their measured velocities to read each pair's closing speed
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

        Raises ValueError on a negative margin or reaction time, a braking that is not positive, a joint or link the model
        lacks, or a file without a link the guard watches.
        """
        if not (margin_m >= 0.0 and react_s >= 0.0 and brake_mps2 > 0.0):
            raise ValueError(f"arm guard: margin_m {margin_m} and react_s {react_s} must be >= 0 and brake_mps2 "
                             f"{brake_mps2} > 0")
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
        self._offsets = [rows[:, :3] for _, rows in parts]
        self._radii = [rows[:, 3] for _, rows in parts]
        self._ball = np.array([_middle(o) for o in self._offsets])
        self._ball_radius = np.array([(np.linalg.norm(o - c, axis=1) + r).max()
                                      for o, c, r in zip(self._offsets, self._ball, self._radii)])

    def _pair_parts(self) -> None:
        """List the watched pairs of parts and each pair's margin (m): every forearm link with the body, the head, every link
        of the other arm and, of its own, those it can fold back onto (OWN_ARM)."""
        def arms(link: str) -> set[str]:
            """Return the arms' links that a forearm link is watched against."""
            side, part = link.removesuffix("_link").split("_", 1)
            other = SIDES[side == SIDES[0]]
            return {f"{other}_{p}_link" for p in UPPER_ARM + FOREARM} | {f"{side}_{p}_link" for p in OWN_ARM.get(part, ())}

        forearm = [f"{side}_{part}_link" for side in SIDES for part in FOREARM]
        pairs, margins = [], []
        for a, link in enumerate(self._names):
            for b, to in enumerate(self._names):
                # two forearms once, not both ways round
                if (link not in forearm or not (to in (*BODY, HEAD) or to in arms(link))
                        or (to in forearm and link in arms(to) and b < a)):
                    continue
                pairs.append((a, b))
                margins.append(HEAD_MARGIN_M if to == HEAD else LOWER_MARGIN_M if to in BODY and to != TORSO
                               else self.margin_m)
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
        return np.sqrt(np.einsum("ij,ij->i", apart, apart)) - self._ball_radius[self._first] - self._ball_radius[self._second]

    def _measure(self, poses: tuple[np.ndarray, np.ndarray], out: np.ndarray, near: np.ndarray) -> np.ndarray:
        """Write the spheres' distances (m) of the pairs near (indices) at poses into out, and return it."""
        if not len(near):
            return out
        rotations, origins = poses
        first, second = self._first[near], self._second[near]
        used = np.unique(np.concatenate([first, second]))
        centres = {part: self._offsets[part] @ rotations[part].T + origins[part] for part in used.tolist()}
        # one call per forearm part, against all it may be near: the calls cost more than the distances
        for a in np.unique(first).tolist():
            rows = np.flatnonzero(first == a)
            others = second[rows].tolist()
            gaps = cdist(centres[a], np.concatenate([centres[b] for b in others]))
            gaps -= self._radii[a][:, None]
            nearest = gaps.min(0) - np.concatenate([self._radii[b] for b in others])
            starts = np.cumsum([0] + [len(self._radii[b]) for b in others[:-1]])
            out[near[rows]] = np.minimum.reduceat(nearest, starts)
        return out

    def distances(self, q: np.ndarray) -> np.ndarray:
        """Return every watched pair's distance (m; negative: the spheres overlap) at the joint angles q; of a pair farther
        apart than FAR_M a lower bound over FAR_M."""
        poses = self._place(q)
        out = self._between(np.einsum("nij,nj->ni", poses[0], self._ball) + poses[1])
        return self._measure(poses, out, np.flatnonzero(out <= FAR_M))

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
        # a pair cannot close faster than its balls' centres approach plus what each part's turn moves its rim by: one with
        # the room to stop from that speed is clear
        first, second = self._first, self._second
        cosine = 0.5 * (np.einsum("nij,nij->n", *(turn for turn, _ in (here, ahead))) - 1.0)
        rim = np.sqrt(np.maximum(2.0 - 2.0 * cosine, 0.0)) * self._ball_radius
        moved = (balls[1] - balls[0])
        moved = moved[first] - moved[second]
        fastest = (np.sqrt(np.einsum("ij,ij->i", moved, moved)) + rim[first] + rim[second]) / PROBE_S
        needed = self._margins + fastest * self.react_s + fastest ** 2 / (2.0 * self.brake_mps2)
        now = self._measure(here, now, np.flatnonzero(now < needed))
        near = np.flatnonzero(now < needed)
        if not len(near):
            return None
        now = now[near]
        speed = (now - self._measure(ahead, np.empty(len(first)), near)[near]) / PROBE_S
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

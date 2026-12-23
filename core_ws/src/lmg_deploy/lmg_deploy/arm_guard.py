"""Watch the measured joints for an arm about to touch the head, the body or the other arm.

The policy moves the arms without a collision check of its own, and it may stray from a path that was checked. ArmGuard
reads nothing but the measured joint angles and velocities. The body is the sphere model golem_upper_ik and golem_ompl
check (CL_Assets' h1_2_magpie_sphere.urdf, with its SRDF's excluded pairs). Of its pairs the guard watches the ones
with an elbow, a wrist or a gripper; the shoulders' own distances to the torso are set by their joint limits. That model
has no pair between the arms and the pelvis and no hips, so against the pelvis, the hips and the thighs, which move with
the measured legs, the forearms and grippers are checked with finer spheres of the guard's own
(config/arm_guard_spheres.yaml).

A pair breaches when it is closing too fast to stop margin_m short of contact: closing at speed v it needs v x react_s
to respond and v^2 / (2 x brake_mps2) to stop. An arm that slows down as it nears its goal may so come close, one that
sweeps past may not. A pair that is near but opening does not breach, so an arm can always be moved away.
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin
import yaml
from scipy.spatial.distance import cdist

WATCHED = ("elbow", "wrist")   # a pair is watched when either link's name has one; the grippers' spheres are the wrists'
# control ticks in a row a breach must last: on 0218, 0219 and 1221's bags the arms' swing in a walk breached for one
# to three at a time (30 mm margin), the real collision and the crossing hands for 20 or more
CONFIRM_TICKS = 4
ABORT_PREFIX = "arm guard: "   # starts the message of every arm goal the guard aborts; callers match on it
# m: the finer spheres overestimate the links by at least 16 mm (arm_guard_spheres.yaml), so a pair of theirs may overlap
# by this much and still leave about 6 mm of real room
LOWER_MARGIN_M = -0.010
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


class ArmGuard:
    """Hold the sphere model and tell when an arm is about to touch the body or the other arm."""

    def __init__(self, sphere_urdf: str, srdf: str, joint_names: list[str], margin_m: float, react_s: float,
                 brake_mps2: float, spheres_file: str):
        """Load the model; joint_names is the order of every q and dq (rad, rad/s). spheres_file: the finer spheres.

        Raises ValueError on a negative margin or reaction time, a braking that is not positive, a joint the model
        lacks, or a model with no pair to watch.
        """
        if not (margin_m >= 0.0 and react_s >= 0.0 and brake_mps2 > 0.0):
            raise ValueError(f"arm guard: margin_m {margin_m} and react_s {react_s} must be >= 0 and brake_mps2 "
                             f"{brake_mps2} > 0")
        self.margin_m, self.react_s, self.brake_mps2 = float(margin_m), float(react_s), float(brake_mps2)
        self._model = pin.buildModelFromUrdf(sphere_urdf)
        self._data = self._model.createData()
        missing = [name for name in joint_names if not self._model.existJointName(name)]
        if missing:
            raise ValueError(f"arm guard: {sphere_urdf} lacks the joints {missing}")
        self._q_idx = np.array([self._model.joints[self._model.getJointId(name)].idx_q for name in joint_names])
        geometry = pin.buildGeomFromUrdf(self._model, sphere_urdf, pin.GeometryType.COLLISION)
        geometry.addAllCollisionPairs()
        pin.removeCollisionPairs(self._model, geometry, srdf)
        spheres = geometry.geometryObjects
        self._links = [s.name.rsplit("_sphere", 1)[0] for s in spheres]
        self._joint = np.array([s.parentJoint for s in spheres])
        self._offset = np.array([s.placement.translation for s in spheres])
        radius = np.array([s.geometry.radius for s in spheres])
        pairs = [(p.first, p.second) for p in geometry.collisionPairs
                 if any(key in self._links[i] for key in WATCHED for i in (p.first, p.second))]
        if not pairs:
            raise ValueError(f"arm guard: no arm pair to watch in {sphere_urdf}")
        self._first, self._second = np.array(pairs).T
        self._reach = radius[self._first] + radius[self._second]
        self._load_lower_body(spheres_file)

    def _load_lower_body(self, spheres_file: str) -> None:
        """Read the finer spheres; ValueError for a link the model lacks or a file without either side."""
        with open(spheres_file) as f:
            spheres = {link: np.array(rows, dtype=np.float64) for link, rows in yaml.safe_load(f).items()}
        missing = [link for link in spheres if not self._model.existFrame(link)]
        if missing:
            raise ValueError(f"arm guard: the model lacks the links {missing} of {spheres_file}")
        self._sides = []   # the forearms, then the lower body: (frame ids, sphere index -> link, centres, radii)
        for forearm in (True, False):
            links = [link for link in spheres if any(key in link for key in WATCHED) == forearm]
            if not links:
                raise ValueError(f"arm guard: {spheres_file} has no {'forearm' if forearm else 'lower-body'} link")
            self._sides.append((links, [self._model.getFrameId(link) for link in links],
                                np.repeat(np.arange(len(links)), [len(spheres[link]) for link in links]),
                                [spheres[link][:, :3] for link in links],
                                np.concatenate([spheres[link][:, 3] for link in links])))
        (*_, forearm_radius), (*_, body_radius) = self._sides
        self._lower_reach = forearm_radius[:, None] + body_radius[None, :]
        self._margins = np.concatenate([np.full(len(self._first), self.margin_m),
                                        np.full(len(self._sides[0][0]) * len(self._sides[1][0]), LOWER_MARGIN_M)])
        # each link's spheres inside one ball: (centres in the links' frames, radii)
        self._balls = [(np.array([o.mean(0) for o in offsets]),
                        np.array([(np.linalg.norm(o - o.mean(0), axis=1) + radii[index == link]).max()
                                  for link, o in enumerate(offsets)]))
                       for _, _, index, offsets, radii in self._sides]
        self._starts = [np.unique(index, return_index=True)[1] for _, _, index, _, _ in self._sides]
        self._lever = self._levers()
        self._lower_links = [(a, b) for a in self._sides[0][0] for b in self._sides[1][0]]

    def _levers(self) -> np.ndarray:
        """Return per pair and joint (joint_names' order) how far (m) a sphere of the pair can be from the joint's axis at
        most, over the joints that move one of its links and not the other: |dq| x that bounds the pair's closing speed."""
        model = self._model

        def chain(joint: int, reach: float) -> dict[int, float]:
            """Return, for each joint that moves a point reach (m) from joint's origin, its longest distance to it."""
            out = {}
            while joint > 0:
                out[joint] = reach
                reach += float(np.linalg.norm(model.jointPlacements[joint].translation))
                joint = model.parents[joint]
            return out
        shared = [chain(int(joint), float(np.linalg.norm(offset))) for joint, offset in zip(self._joint, self._offset)]
        sides = []
        for _, frames, _, offsets, _ in self._sides:
            sides.append([chain(model.frames[frame].parentJoint, float(
                np.linalg.norm(o @ model.frames[frame].placement.rotation.T + model.frames[frame].placement.translation,
                               axis=1).max())) for frame, o in zip(frames, offsets)])
        pairs = [(shared[a], shared[b]) for a, b in zip(self._first, self._second)]
        pairs += [(a, b) for a in sides[0] for b in sides[1]]
        column = {next(j for j in range(1, model.njoints) if model.joints[j].idx_q == index): k
                  for k, index in enumerate(self._q_idx)}
        levers = np.zeros((len(pairs), len(self._q_idx)))
        for row, (a, b) in enumerate(pairs):
            for joint in set(a) ^ set(b):
                if joint in column:
                    levers[row, column[joint]] = a.get(joint, b.get(joint))
        return levers

    def _place(self, q: np.ndarray) -> np.ndarray:
        """Run the kinematics at q and return the shared model's pairs' distances (m)."""
        full = pin.neutral(self._model)
        full[self._q_idx] = q
        pin.forwardKinematics(self._model, self._data, full)
        poses = {j: self._data.oMi[int(j)] for j in set(self._joint.tolist())}
        rotations = np.array([poses[j].rotation for j in self._joint.tolist()])
        origins = np.array([poses[j].translation for j in self._joint.tolist()])
        centres = np.einsum("nij,nj->ni", rotations, self._offset) + origins
        return np.linalg.norm(centres[self._first] - centres[self._second], axis=1) - self._reach

    def _lower_distances(self, within: np.ndarray | None = None) -> np.ndarray:
        """Return each forearm link's distance (m) to each lower-body link, at _place()'s last kinematics.

        within: per link pair (m); when every pair is farther apart than its own, all are inf and no sphere is placed.
        """
        placed = [[pin.updateFramePlacement(self._model, self._data, frame) for frame in frames]
                  for _, frames, *_ in self._sides]
        if within is not None:
            balls = [np.array([pose.act(centre) for pose, centre in zip(poses, centres)])
                     for poses, (centres, _) in zip(placed, self._balls)]
            gaps = cdist(*balls) - self._balls[0][1][:, None] - self._balls[1][1][None, :]
            if (gaps.ravel() > within).all():
                return np.full(gaps.size, np.inf)
        centres = [np.vstack([o @ pose.rotation.T + pose.translation for o, pose in zip(offsets, poses)])
                   for poses, (_, _, _, offsets, _) in zip(placed, self._sides)]
        gaps = cdist(*centres) - self._lower_reach
        rows = np.minimum.reduceat(gaps, self._starts[0], axis=0)
        return np.minimum.reduceat(rows, self._starts[1], axis=1).ravel()

    def distances(self, q: np.ndarray) -> np.ndarray:
        """Return every watched pair's distance (m; negative: the spheres overlap) at the joint angles q: the shared
        model's pairs, then each forearm link with each lower-body link.
        """
        return np.concatenate([self._place(q), self._lower_distances()])

    def room(self, q: np.ndarray) -> np.ndarray:
        """Return every pair's distance less the least the guard lets it come to rest at (m), in distances()'s order."""
        return self.distances(q) - self._margins

    def links(self, pair: int) -> tuple[str, str]:
        """Return the link names of a pair, by its index in distances()."""
        shared = len(self._first)
        return ((self._links[self._first[pair]], self._links[self._second[pair]]) if pair < shared
                else self._lower_links[pair - shared])

    def check(self, q: np.ndarray, dq: np.ndarray) -> Breach | None:
        """Return the worst breach at the measured q and dq (rad, rad/s), or None when the arms are clear."""
        # a pair cannot close faster than its joints' speeds times their levers: one with the room to stop from that speed
        # is clear, and when all are, the usual case, the second pass is left out
        fastest = self._lever @ np.abs(dq)
        needed = self._margins + fastest * self.react_s + fastest ** 2 / (2.0 * self.brake_mps2)
        shared = len(self._first)
        now = np.concatenate([self._place(q), self._lower_distances(needed[shared:])])
        if (now >= needed).all():
            return None
        if np.isinf(now[shared:]).all():
            ahead = np.concatenate([self._place(q + PROBE_S * dq), now[shared:]])
            speed = np.concatenate([(now[:shared] - ahead[:shared]) / PROBE_S, np.zeros(len(now) - shared)])
        else:
            speed = (now - self.distances(q + PROBE_S * dq)) / PROBE_S
        room = now - self._margins - speed * self.react_s - speed ** 2 / (2.0 * self.brake_mps2)
        breached = (speed > CLOSING_MPS) & (room < 0.0)
        if not breached.any():
            return None
        pair = int(np.argmin(np.where(breached, room, np.inf)))
        return Breach(self.links(pair), float(now[pair]), float(speed[pair]))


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

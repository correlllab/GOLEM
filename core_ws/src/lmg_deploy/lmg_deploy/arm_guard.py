"""Watch the measured joints for an arm about to touch the head, the body or the other arm.

The policy moves the arms without a collision check of its own, and it may stray from a path that was checked. ArmGuard
reads nothing but the measured joint angles and velocities. The body is the sphere model golem_upper_ik and golem_ompl
check (CL_Assets' h1_2_magpie_sphere.urdf, with its SRDF's excluded pairs). Of its pairs the guard watches the ones
with an elbow, a wrist or a gripper; the shoulders' own distances to the torso are set by their joint limits.

A pair breaches when, carried on at the measured joint velocities for lookahead_s, it would come within margin_m and
is closing. A pair that is near but opening does not, so an arm can always be moved away.
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

WATCHED = ("elbow", "wrist")   # a pair is watched when either link's name has one; the grippers' spheres are the wrists'
CLOSING_M = 0.002              # m over the lookahead: a smaller approach is measurement noise, not motion


@dataclass(frozen=True)
class Breach:
    """Describe the pair of links that comes closest: their names, and their distance now and ahead (m)."""

    links: tuple[str, str]
    distance: float
    ahead: float

    def __str__(self) -> str:
        """Return the breach as the log and an aborted goal's message give it."""
        return (f"{self.links[0]} is closing on {self.links[1]}: {1e3 * self.distance:.0f} mm apart, "
                f"{1e3 * self.ahead:.0f} mm at this speed")


class ArmGuard:
    """Hold the sphere model and tell when an arm is about to touch the body or the other arm."""

    def __init__(self, sphere_urdf: str, srdf: str, joint_names: list[str], margin_m: float, lookahead_s: float):
        """Load the model; joint_names is the order of every q and dq (rad, rad/s).

        Raises ValueError on a negative margin, a lookahead that is not positive, a joint the model lacks, or a model
        with no pair to watch.
        """
        if not margin_m >= 0.0 or not lookahead_s > 0.0:
            raise ValueError(f"arm guard: margin_m {margin_m} must be >= 0 and lookahead_s {lookahead_s} > 0")
        self.margin_m, self.lookahead_s = float(margin_m), float(lookahead_s)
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

    def distances(self, q: np.ndarray) -> np.ndarray:
        """Return every watched pair's distance (m; negative: the spheres overlap) at the joint angles q."""
        full = pin.neutral(self._model)
        full[self._q_idx] = q
        pin.forwardKinematics(self._model, self._data, full)
        poses = [self._data.oMi[int(j)] for j in self._joint]
        centres = np.array([pose.act(offset) for pose, offset in zip(poses, self._offset)])
        return np.linalg.norm(centres[self._first] - centres[self._second], axis=1) - self._reach

    def links(self, pair: int) -> tuple[str, str]:
        """Return the link names of a pair, by its index in distances()."""
        return self._links[self._first[pair]], self._links[self._second[pair]]

    def check(self, q: np.ndarray, dq: np.ndarray) -> Breach | None:
        """Return the worst breach at the measured q and dq (rad, rad/s), or None when the arms are clear."""
        now = self.distances(q)
        # the midpoint too: a fast arm must not pass through a sphere unseen between now and the lookahead
        ahead = np.minimum(self.distances(q + 0.5 * self.lookahead_s * dq), self.distances(q + self.lookahead_s * dq))
        breached = (ahead < self.margin_m) & (ahead < now - CLOSING_M)
        if not breached.any():
            return None
        pair = int(np.argmin(np.where(breached, ahead, np.inf)))
        return Breach(self.links(pair), float(now[pair]), float(ahead[pair]))


class GuardedArms:
    """Hold the torso and both arms where they are when the guard sees a breach."""

    def __init__(self, guard: ArmGuard, settle_s: float):
        """settle_s: the time a hold is given to stop the arms before a new goal may move them (s)."""
        self.guard = guard
        self.settle_s = float(settle_s)
        self._held_at: float | None = None

    def step(self, controller, state, now: float) -> Breach | None:
        """Check the measured state (controller.RobotState) before controller.step(), at robot time now (s).

        On a breach the upper body is held at its measured joints (MarlController.hold_joints) and the breach is
        returned. SAFETY: the first held pose, which was clear, stays until a new goal: holding the measured joints
        again while the arms coast or sag would let them creep on toward the body.
        """
        if controller.joint_hold:
            return None
        breach = self.guard.check(state.q, state.dq)
        if breach is not None:
            controller.hold_joints(state.q)
            self._held_at = now
        return breach

    def settled(self, now: float) -> bool:
        """Return whether no hold is still stopping the arms at robot time now (s)."""
        return self._held_at is None or not 0.0 <= now - self._held_at < self.settle_s

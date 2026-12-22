"""Watch the measured joints for an arm about to touch the head, the body or the other arm.

The policy moves the arms without a collision check of its own, and it may stray from a path that was checked. ArmGuard
reads nothing but the measured joint angles and velocities. The body is the sphere model golem_upper_ik and golem_ompl
check (CL_Assets' h1_2_magpie_sphere.urdf, with its SRDF's excluded pairs). Of its pairs the guard watches the ones
with an elbow, a wrist or a gripper; the shoulders' own distances to the torso are set by their joint limits.

A pair breaches when it is closing too fast to stop margin_m short of contact: closing at speed v it needs v x react_s
to respond and v^2 / (2 x brake_mps2) to stop. An arm that slows down as it nears its goal may so come close, one that
sweeps past may not. A pair that is near but opening does not breach, so an arm can always be moved away.
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

WATCHED = ("elbow", "wrist")   # a pair is watched when either link's name has one; the grippers' spheres are the wrists'
# control ticks in a row a breach must last: on 0218, 0219 and 1221's bags the arms' swing in a walk breached for one
# to three at a time (30 mm margin), the real collision and the crossing hands for 20 or more
CONFIRM_TICKS = 4
ABORT_PREFIX = "arm guard: "   # starts the message of every arm goal the guard aborts; callers match on it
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
                 brake_mps2: float):
        """Load the model; joint_names is the order of every q and dq (rad, rad/s).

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
        speed = (now - self.distances(q + PROBE_S * dq)) / PROBE_S
        room = now - self.margin_m - speed * self.react_s - speed ** 2 / (2.0 * self.brake_mps2)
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

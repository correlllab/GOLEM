"""Build one robot's Pinocchio models from its profile and read its measured state.

RobotModel holds:

- model, data: the free-flyer model, for dynamics and the pelvis orientation;
- model_body, data_body: the body joints only, without the free-flyer, for the IK;
- model_body_reduced, data_body_reduced: model_body with every joint but the IK joints
  frozen, for the IK and the planner;
- collision_model_body_reduced, collision_data_body_reduced: the reduced model's
  self-collision model, when the profile names a sphere URDF and SRDF (has_collision);
  without one, every configuration counts as collision-free.

Each arm's grasp frame (profile.grasp_frames) is a frame of every model: one the URDF lacks is
added to the free-flyer and body models as a fixed frame on its parent link, and the reduced
model keeps it. Every URDF joint that is not a body joint (the grippers', the hands') is
frozen out of every model, so the joints left are the profile's body joints in /lowcmd slot order and /lowstate
values feed the models directly. Joint arrays (q, dq, tau) hold one value per body joint in
slot order; the _reduced ones one per IK joint, in the profile's enabled_joints order. The
measured state comes from a StateSource (state_subscriber).

The body model's position limits, which every reduced model takes, are the URDF's, or a
narrower range given as q_limits (set_position_limits): the controller gives its config's
clip range, so the IK, the planner and the limit checks all keep inside what it commands.
"""
from collections.abc import Mapping
import os
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pinocchio as pin
from pyquaternion import Quaternion

from golem_upper_ik.core.robot_dynamics import (
    FREEFLYER_NQ,
    FREEFLYER_NV,
    FREEFLYER_QUAT,
    RobotDynamics,
)
from golem_upper_ik.profile import RobotProfile

# the measured-state arrays every StateSource gives, one value per body joint in slot order
STATE_KEYS = ('q', 'dq')


@runtime_checkable
class StateSource(Protocol):
    """Give RobotModel the measured state: ros_io.StateSubscriber, or FixedState.

    state: one consistent sample per read, every value from the same /lowstate message. A
        mapping with 'q' (rad) and 'dq' (rad/s), each an np.ndarray with one value per body
        joint in /lowcmd slot order, and optionally 'imu_state', an object whose `quaternion`
        is the IMU orientation (w, x, y, z). update_kinematics and state_reduced each take
        everything they use from one read; nothing modifies what a read returns.
    staleness_ms: how stale the newest sample is, ms; inf before the first sample.
    shutdown(): stops the source; RobotModel.shutdown() calls it.
    """

    @property
    def state(self) -> Mapping[str, Any]:
        """Return one sample of the measured state."""

    @property
    def staleness_ms(self) -> float:
        """Return how stale the newest sample is, ms."""

    def shutdown(self) -> None:
        """Stop the source."""


class FixedState:
    """Report the same state on every read: q, dq (default 0) and optionally an IMU.

    Never stale (staleness_ms 0). golem_ompl's planner holds the request's measured q in one.
    """

    def __init__(self, q, dq=None, imu_quaternion=None):
        """Hold q and dq (rad, rad/s, per body joint) and an IMU quaternion (w, x, y, z)."""
        self._q = np.array(q, dtype=float)
        self._dq = np.zeros_like(self._q) if dq is None else np.array(dq, dtype=float)
        self._imu_state = None
        if imu_quaternion is not None:
            self._imu_state = SimpleNamespace(quaternion=np.array(imu_quaternion, dtype=float))
        self.staleness_ms = 0.0

    @property
    def state(self) -> Mapping[str, Any]:
        """Return copies of q and dq, and the IMU state when there is one."""
        state = {'q': self._q.copy(), 'dq': self._dq.copy()}
        if self._imu_state is not None:
            state['imu_state'] = self._imu_state
        return state

    def shutdown(self) -> None:
        """Do nothing: there is nothing to stop."""


class RobotModel:
    """Hold one robot's free-flyer, body, reduced and self-collision models (module doc)."""

    def __init__(self, profile: RobotProfile, imu_frame: str | None = None, q_limits=None):
        """Build the models from profile, at rest at q = 0 with no state source.

        profile: the robot's URDF, body joints, IK joints and self-collision files.
        imu_frame: the URDF frame the /lowstate IMU is mounted on, from which full_q recovers
            the pelvis orientation; default the profile's. ValueError if the URDF lacks it.
        q_limits: the body joints' position range, as set_position_limits takes it; default
            the URDF's limits.
        """
        filename = profile.urdf_path
        if os.path.splitext(filename)[1] != '.urdf':
            raise ValueError(f'robot {profile.robot}: the robot model must be a .urdf file, '
                             f'not {filename}')
        self.profile = profile
        self.body_joints = tuple(profile.body_joints)
        self.num_motor = len(self.body_joints)
        # body-joint indices of each arm's IK joints, and of shared IK joints (e.g. torso_joint)
        self.left_arm_index = [self.body_joints.index(joint) for joint in profile.enabled_joints
                               if joint.startswith('left_')]
        self.right_arm_index = [self.body_joints.index(joint)
                                for joint in profile.enabled_joints if joint.startswith('right_')]
        self.shared_ik_index = [self.body_joints.index(joint) for joint in profile.enabled_joints
                                if not joint.startswith(('left_', 'right_'))]

        self.model = self._load_urdf_kinematics(filename, free_flyer=True)
        self._add_grasp_frames(self.model, filename)
        self.data = self.model.createData()
        imu_frame = profile.imu_frame if imu_frame is None else imu_frame
        if not self.model.existFrame(imu_frame):
            raise ValueError(f'robot {profile.robot}: IMU frame {imu_frame} is not in '
                             f'{filename}')
        self.imu_frame = imu_frame

        self.model_body = self._load_urdf_kinematics(filename, free_flyer=False)
        self._add_grasp_frames(self.model_body, filename)
        self.data_body = self.model_body.createData()
        self._urdf_position_limits = (self.model_body.lowerPositionLimit.copy(),
                                      self.model_body.upperPositionLimit.copy())
        self._apply_position_limits(q_limits)

        # the measured state; without a source the model is at rest at q = 0
        self.state_subscriber: StateSource | None = None

        self.dynamics = RobotDynamics(self)

        pin.forwardKinematics(self.model, self.data, self.zero_q)
        pin.updateFramePlacements(self.model, self.data)
        pin.forwardKinematics(self.model_body, self.data_body, self.zero_q_body)
        pin.updateFramePlacements(self.model_body, self.data_body)

        self._init_reduced_model(profile.enabled_joints)
        self.has_collision = profile.collision is not None
        if self.has_collision:
            self._init_collision_model(*profile.collision)

    def _add_grasp_frames(self, model, urdf_path):
        """Add the grasp frames the URDF lacks to model, and check every grasp frame's arm.

        ValueError, naming the frame, for a URDF grasp frame model does not have, an added one
        it already has or whose parent it lacks, and a grasp frame no joint of its arm moves
        or a joint of the other arm does.
        """
        robot = self.profile.robot
        for arm, frame in zip(('left', 'right'), self.profile.grasp_frames):
            if frame.parent is None:
                if not model.existFrame(frame.name):
                    raise ValueError(f'robot {robot}: the {arm} grasp frame {frame.name} is not '
                                     f'a frame of {urdf_path}')
            else:
                if model.existFrame(frame.name):
                    raise ValueError(f'robot {robot}: the {arm} grasp frame {frame.name} is a '
                                     f'frame of {urdf_path} already: give its frame alone')
                if not model.existFrame(frame.parent):
                    raise ValueError(f'robot {robot}: the {arm} grasp frame\'s parent '
                                     f'{frame.parent} is not a frame of {urdf_path}')
                parent_id = model.getFrameId(frame.parent)
                parent = model.frames[parent_id]
                model.addFrame(pin.Frame(frame.name, parent.parentJoint, parent_id,
                                         parent.placement * pin.SE3(frame.offset),
                                         pin.FrameType.OP_FRAME))
            joint_id = model.frames[model.getFrameId(frame.name)].parentJoint
            chain = set()
            while joint_id > 0:
                chain.add(model.names[joint_id])
                joint_id = model.parents[joint_id]
            other = 'right' if arm == 'left' else 'left'
            arm_joints = {joint for joint in self.profile.enabled_joints
                          if joint.startswith(f'{arm}_')}
            other_joints = {joint for joint in self.profile.enabled_joints
                            if joint.startswith(f'{other}_')}
            if not chain & arm_joints or chain & other_joints:
                raise ValueError(f'robot {robot}: the {arm} grasp frame {frame.name} must be '
                                 f'moved by the {arm} arm\'s joints alone')

    def _init_reduced_model(self, enabled_joints):
        """Build the reduced model with every joint but enabled_joints frozen at 0.

        Sets reduced_mask, which picks the IK joints out of a per-body-joint array.
        """
        frozen_joints = [joint for joint in self.body_joints if joint not in enabled_joints]
        # model_body has no free-flyer, so its joint q indices are the body slots
        frozen_ids_body = [self.model_body.getJointId(joint_name) for joint_name in frozen_joints]
        frozen_motor_ids = [self.model_body.joints[joint_id].idx_q for joint_id in frozen_ids_body]
        self.frozen_ids_body = frozen_ids_body
        self.reduced_mask = np.ones(self.num_motor, dtype=bool)
        self.reduced_mask[frozen_motor_ids] = False
        self._build_reduced_model(self.zero_q_body)

    def _build_reduced_model(self, reference_q):
        """Rebuild the reduced model with the frozen joints locked at reference_q."""
        self.model_body_reduced = pin.buildReducedModel(
            self.model_body, self.frozen_ids_body, reference_q
        )
        self.data_body_reduced = self.model_body_reduced.createData()
        self._reduced_reference_q = np.array(reference_q, dtype=float)

    def _apply_position_limits(self, q_limits):
        """Set the body model's position limits to q_limits within the URDF's (None: the URDF's)."""
        lower, upper = (limit.copy() for limit in self._urdf_position_limits)
        if q_limits is not None:
            q_limits = np.asarray(q_limits, dtype=float)
            if q_limits.shape != (self.num_motor, 2):
                raise ValueError(f'robot {self.profile.robot}: q_limits must have shape '
                                 f'({self.num_motor}, 2), not {q_limits.shape}')
            if not np.all(np.isfinite(q_limits)):
                raise ValueError(f'robot {self.profile.robot}: q_limits must be finite')
            lower = np.maximum(lower, q_limits[:, 0])
            upper = np.minimum(upper, q_limits[:, 1])
            empty = np.nonzero(lower >= upper)[0]
            if len(empty):
                raise ValueError(f'robot {self.profile.robot}: q_limits leave joint '
                                 f'{self.body_joints[empty[0]]} no range '
                                 f'([{lower[empty[0]]}, {upper[empty[0]]}])')
        self.model_body.lowerPositionLimit = lower
        self.model_body.upperPositionLimit = upper

    def set_position_limits(self, q_limits=None):
        """Narrow the body joints' position range to q_limits, within the URDF's limits.

        q_limits: (body joints, 2) [low, high] in rad, in slot order; None restores the URDF's
        limits. The reduced model is rebuilt with the frozen joints where they were locked,
        so it, the IK and the planner built on it take the new range; callers must rebind
        anything holding the old reduced model (IKSolver.rebuild_reduced). ValueError for a
        mis-shaped or non-finite q_limits, or one that leaves a joint no range.
        """
        self._apply_position_limits(q_limits)
        self.rebuild_reduced_model(self._reduced_reference_q)

    def rebuild_reduced_model(self, reference_q=None):
        """Re-lock the frozen joints at reference_q (default: the measured state).

        Freezing bakes the frozen joints (torso or waist, legs) into fixed transforms, so a
        frozen joint that sits away from its frozen angle makes reduced-model FK disagree
        with the robot (and TF) by a constant end-effector offset no IK iteration can
        remove. The self-collision model is re-locked with it. Callers must rebind anything
        holding the old reduced model (IKSolver.rebuild_reduced).
        """
        if reference_q is None:
            reference_q = self.state['q']
        reference_q = np.asarray(reference_q, dtype=float).copy()
        self._build_reduced_model(reference_q)
        if self.has_collision:
            self._build_reduced_collision_model(reference_q)

    def _init_collision_model(self, urdf_path, srdf_path):
        """Build the reduced self-collision model from the sphere URDF and the SRDF.

        The SRDF lists the sphere pairs the model leaves out. The unreduced sphere model is
        kept, to re-lock the reduced one.
        """
        self._collision_model_full, self._collision_geom_full, _ = self._load_urdf_body(urdf_path)
        self._collision_srdf_path = srdf_path
        self._build_reduced_collision_model(self.zero_q_body)

    def _build_reduced_collision_model(self, reference_q):
        """Rebuild the reduced self-collision model, the frozen joints at reference_q."""
        model_collision_reduced, collision_model_reduced = pin.buildReducedModel(
            self._collision_model_full, self._collision_geom_full,
            self.frozen_ids_body, reference_q
        )
        (self.collision_model_body_reduced,
         self.collision_data_body_reduced) = RobotModel._process_srdf(
            model_collision_reduced, collision_model_reduced, self._collision_srdf_path
        )

    def _keep_body_joints(self, urdf_path, model, geometry_models=()):
        """Return model, and its geometry_models, with every non-body joint frozen at neutral.

        Returns (model, [geometry models]). The non-body joints are the grippers' and the
        hands'; neutral is Pinocchio's, angle 0, also for a continuous joint. ValueError if a
        body joint is missing or the joints left are not in /lowcmd slot order.
        """
        robot = self.profile.robot
        missing = [name for name in self.body_joints if not model.existJointName(name)]
        if missing:
            raise ValueError(f'robot {robot}: {urdf_path} is missing body joints {missing}')
        frozen_ids = [
            model.getJointId(name) for name in model.names[1:]
            if name not in self.body_joints and name != 'root_joint'
        ]
        if geometry_models:
            reduced, geometry_models = pin.buildReducedModel(
                model, list(geometry_models), frozen_ids, pin.neutral(model))
        else:
            reduced = pin.buildReducedModel(model, frozen_ids, pin.neutral(model))
        # the controller feeds /lowstate q straight into these models, so the order must match
        order = tuple(name for name in reduced.names[1:] if name != 'root_joint')
        if order != self.body_joints:
            raise ValueError(f'robot {robot}: the joints of {urdf_path} are in the order '
                             f'{order}, not the /lowcmd slot order {self.body_joints}')
        return reduced, list(geometry_models)

    def _load_urdf_kinematics(self, urdf_path, free_flyer):
        """Return a URDF's kinematic model, body joints only, without its geometry.

        With free_flyer, nq = 7 + num_motor and nv = 6 + num_motor; without, nq = nv =
        num_motor. No mesh is read: nothing uses the robot URDF's collision or visual
        geometry (the self-collision model is the sphere URDF's, _load_urdf_body), and
        reading its meshes took 6.7 s (H1-2) and 4.0 s (G1) a model in the ros container.
        """
        if free_flyer:
            model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        else:
            model = pin.buildModelFromUrdf(urdf_path)
        return self._keep_body_joints(urdf_path, model)[0]

    def _load_urdf_body(self, urdf_path):
        """Return the fixed-base models of a URDF with its geometry: nq = nv = num_motor.

        Returns (model, collision model, visual model).
        """
        model, collision_model, visual_model = pin.buildModelsFromUrdf(
            filename=urdf_path,
            package_dirs=os.path.dirname(urdf_path),
        )
        reduced, (collision_model, visual_model) = self._keep_body_joints(
            urdf_path, model, (collision_model, visual_model))
        return reduced, collision_model, visual_model

    @staticmethod
    def _process_srdf(model, collision_model, srdf_path):
        """Return the collision model with every pair but the SRDF's, and its data."""
        collision_model.addAllCollisionPairs()
        pin.removeCollisionPairs(model, collision_model, srdf_path)
        collision_data = pin.GeometryData(collision_model)
        collision_data.enable_contact = True
        return collision_model, collision_data

    @property
    def state(self) -> Mapping[str, Any]:
        """Return one sample of the measured state; without a source, at rest at q = 0."""
        if self.state_subscriber is not None:
            return self.state_subscriber.state
        return {key: np.zeros(self.num_motor) for key in STATE_KEYS}

    @property
    def state_reduced(self):
        """Return q and dq of the IK joints, from one sample of the measured state."""
        return self._reduce(self.state)

    def _reduce(self, state):
        """Return q and dq of state's IK joints; ValueError unless one value per body joint."""
        reduced = {}
        for key in STATE_KEYS:
            values = np.asarray(state[key])
            if values.shape != (self.num_motor,):
                raise ValueError(f'measured {key} has shape {values.shape}: it must hold one '
                                 f'value per body joint ({self.num_motor})')
            reduced[key] = np.copy(values[self.reduced_mask])
        return reduced

    @staticmethod
    def _imu_quaternion(state):
        """Return the IMU orientation (w, x, y, z) of a state sample, or None without one."""
        imu_state = state.get('imu_state')
        return None if imu_state is None else imu_state.quaternion

    def full_q(self, q: np.ndarray, imu_quat=None) -> np.ndarray:
        """Return the free-flyer q (7 + num_motor) for body q, the pelvis oriented by the IMU.

        imu_quat is the IMU orientation (w, x, y, z); default the measured state's IMU when a
        source is set and its sample has one, else the identity. The base position is 0.
        """
        if imu_quat is None and self.state_subscriber is not None:
            imu_quat = self._imu_quaternion(self.state)
        return self._full_q(q, imu_quat)

    def _full_q(self, q, imu_quat):
        """Return full_q's result for an explicit imu_quat (None: identity orientation)."""
        full_q = np.zeros(self.model.nq)
        if imu_quat is not None:
            imu_quat = np.asarray(imu_quat, dtype=float).reshape(4)
            # a non-finite or zero-norm IMU quaternion counts as level (w, x, y, z identity),
            # so no NaN reaches the dynamics
            if not np.isfinite(imu_quat).all():
                imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            else:
                imu_norm = np.linalg.norm(imu_quat)
                if (imu_norm < 1e-8) or (not np.isfinite(imu_norm)):
                    imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                else:
                    imu_quat = imu_quat / imu_norm

            imu_frame_quat = Quaternion(imu_quat[0], imu_quat[1], imu_quat[2], imu_quat[3])
            # the pelvis-to-IMU rotation at q, through the torso or waist joints when the IMU
            # sits above them
            pin.forwardKinematics(self.model_body, self.data_body, q)
            pin.updateFramePlacements(self.model_body, self.data_body)
            pelvis_to_imu = self.data_body.oMf[self.model_body.getFrameId(self.imu_frame)]
            pelvis_to_imu_quat = Quaternion(matrix=pelvis_to_imu.rotation)
            pelvis_quat = (imu_frame_quat * pelvis_to_imu_quat.inverse).normalised
            # Pinocchio orders the quaternion x, y, z, w
            full_q[FREEFLYER_QUAT] = [pelvis_quat.x, pelvis_quat.y, pelvis_quat.z, pelvis_quat.w]
        else:
            full_q[FREEFLYER_QUAT] = [0, 0, 0, 1]
        full_q[FREEFLYER_NQ:] = q
        return full_q

    def full_v(self, v: np.ndarray) -> np.ndarray:
        """Return the free-flyer v (6 + num_motor) for body v, the base at rest."""
        full_v = np.zeros(self.model.nv)
        full_v[FREEFLYER_NV:] = v
        return full_v

    @property
    def zero_q(self):
        """Return the free-flyer model's zero configuration, the base level at the origin."""
        zero = np.zeros(self.model.nq)
        zero[FREEFLYER_QUAT] = [0, 0, 0, 1]
        return zero

    @property
    def zero_q_body(self):
        """Return model_body's zero configuration, one 0 per body joint."""
        return np.zeros(self.model_body.nq)

    def shutdown(self):
        """Stop and detach the state source; the model is at rest at q = 0 from then on."""
        if self.state_subscriber is not None:
            self.state_subscriber.shutdown()
            self.state_subscriber = None

    @property
    def state_staleness_ms(self):
        """Return how stale the measured state is, ms; 0 without a state source."""
        if self.state_subscriber is None:
            return 0.0
        return self.state_subscriber.staleness_ms

    def update_kinematics(self):
        """Update every model's frame placements from one sample of the measured state."""
        state = self.state
        q_full = self._full_q(state['q'], self._imu_quaternion(state))
        dq_full = self.full_v(state['dq'])
        pin.forwardKinematics(self.model, self.data, q_full, dq_full)
        pin.updateFramePlacements(self.model, self.data)
        pin.forwardKinematics(self.model_body, self.data_body, state['q'], state['dq'])
        pin.updateFramePlacements(self.model_body, self.data_body)
        reduced = self._reduce(state)
        pin.forwardKinematics(self.model_body_reduced, self.data_body_reduced,
                              reduced['q'], reduced['dq'])
        pin.updateFramePlacements(self.model_body_reduced, self.data_body_reduced)

    def _get_frame_transformation(self, frame_name, q: np.ndarray):
        """Return a frame's free-flyer SE3 at body q, on data of its own."""
        data = self.model.createData()
        pin.forwardKinematics(self.model, data, self.full_q(q))
        pin.updateFramePlacements(self.model, data)
        return data.oMf[self.model.getFrameId(frame_name)]

    def get_frame_position(self, frame_name: str, q: np.ndarray):
        """Return a frame's position at body q in the free-flyer model's world frame, m."""
        return self._get_frame_transformation(frame_name, q).translation

    def get_frame_rotation(self, frame_name: str, q: np.ndarray):
        """Return a frame's 3x3 rotation at body q in the free-flyer model's world frame."""
        return self._get_frame_transformation(frame_name, q).rotation

    def get_frame_transformation_body(self, frame_name: str, q: np.ndarray):
        """Return a frame's 4x4 placement in the pelvis frame at body q, on data of its own.

        model_body has no free-flyer, so the IMU orientation plays no part.
        """
        data = self.model_body.createData()
        pin.forwardKinematics(self.model_body, data, np.asarray(q, dtype=float))
        pin.updateFramePlacements(self.model_body, data)
        return data.oMf[self.model_body.getFrameId(frame_name)].np

    def get_frame_transformation_reduced(self, frame_name: str, q_reduced: np.ndarray):
        """Return a frame's 4x4 placement in the pelvis frame at q_reduced on the reduced model.

        Computed on data of its own.
        """
        data = self.model_body_reduced.createData()
        pin.forwardKinematics(self.model_body_reduced, data, q_reduced)
        pin.updateFramePlacements(self.model_body_reduced, data)
        return data.oMf[self.model_body_reduced.getFrameId(frame_name)].np

    def check_within_limits_reduced(self, q_reduced):
        """Return whether every IK joint of q_reduced is within its position limits."""
        return (
            np.all(q_reduced <= self.model_body_reduced.upperPositionLimit) and
            np.all(q_reduced >= self.model_body_reduced.lowerPositionLimit)
        )

    def _reduced_idx_to_name(self):
        """Return {reduced-model q index: joint name}."""
        model = self.model_body_reduced
        idx_to_name = {}
        for jid in range(1, model.njoints):
            joint = model.joints[jid]
            for k in range(joint.nq):
                idx_to_name[joint.idx_q + k] = model.names[jid]
        return idx_to_name

    def reduced_limit_violations(self, q_reduced, tol=0.0):
        """Return the IK joints of q_reduced past a position limit by more than tol (rad).

        Each is a dict: name, index, value, lower, upper, bound (the one passed) and
        overshoot (>= 0, rad).
        """
        lower = self.model_body_reduced.lowerPositionLimit
        upper = self.model_body_reduced.upperPositionLimit
        idx_to_name = self._reduced_idx_to_name()
        violations = []
        for i in range(len(q_reduced)):
            if q_reduced[i] < lower[i] - tol:
                bound, overshoot = float(lower[i]), float(lower[i] - q_reduced[i])
            elif q_reduced[i] > upper[i] + tol:
                bound, overshoot = float(upper[i]), float(q_reduced[i] - upper[i])
            else:
                continue
            violations.append({
                'name': idx_to_name.get(i, f'q[{i}]'),
                'index': i,
                'value': float(q_reduced[i]),
                'lower': float(lower[i]),
                'upper': float(upper[i]),
                'bound': bound,
                'overshoot': overshoot,
            })
        return violations

    def closest_collision_pairs(self, q_reduced, count=3):
        """Return the count self-collision pairs closest at q_reduced, closest first.

        Each is (sphere, sphere, distance in m; negative: they overlap); empty without a
        self-collision model.
        """
        if not self.has_collision:
            return []
        geometry = self.collision_model_body_reduced
        data = self.collision_data_body_reduced
        pin.computeDistances(self.model_body_reduced, self.data_body_reduced, geometry, data,
                             np.asarray(q_reduced, dtype=np.float64))
        objects = geometry.geometryObjects
        pairs = sorted(
            ((objects[pair.first].name, objects[pair.second].name, float(result.min_distance))
             for pair, result in zip(geometry.collisionPairs, data.distanceResults)),
            key=lambda pair: pair[2])
        return pairs[:count]

    def check_collision_free_reduced(self, q_reduced):
        """Return whether q_reduced is free of self-collision; True without a model."""
        if not self.has_collision:
            return True
        return not pin.computeCollisions(
            self.model_body_reduced, self.data_body_reduced,
            self.collision_model_body_reduced, self.collision_data_body_reduced, q_reduced,
            stop_at_first_collision=True
        )

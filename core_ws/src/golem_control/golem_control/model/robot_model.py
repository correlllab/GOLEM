"""
Build one robot's Pinocchio kinematic, dynamic and self-collision models from its profile.

RobotModel holds:
- model, data: free-flyer model for gravity compensation and world-aligned frame Jacobians;
- model_body, data_body: fixed-base body joints in /lowcmd slot order for FK and IK;
- model_body_reduced, data_body_reduced: model_body with frozen joints locked at reference_q;
- collision_model_body_reduced, collision_data_body_reduced: self-collision sphere model
  when profile.collision is set.

Every URDF joint outside profile.body_joints (grippers, hands) is frozen out, so /lowstate q
and dq vectors feed the models directly in /lowcmd slot order.
"""

from collections.abc import Mapping
import os
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable
from xml.etree import ElementTree

import numpy as np
import pinocchio as pin

from golem_control.model.profile import RobotProfile
from golem_control.sensors.rotations import (
    projected_gravity,
    quat_apply,
    quat_conjugate,
    quat_from_matrix,
    quat_mul,
    quat_unique,
    wxyz_to_xyzw,
)

__all__ = [
    'FREEFLYER_NQ',
    'FREEFLYER_NV',
    'FREEFLYER_QUAT',
    'FixedState',
    'RobotDynamics',
    'RobotModel',
    'STATE_KEYS',
    'StateSource',
    'compute_stance_frame',
]

# Pinocchio free-flyer layout: q = [x, y, z, qx, qy, qz, qw, joints...],
# v = [vx, vy, vz, wx, wy, wz, joints...]
FREEFLYER_NQ = 7
FREEFLYER_NV = 6
FREEFLYER_QUAT = slice(3, 7)
STATE_KEYS = ('q', 'dq')


@runtime_checkable
class StateSource(Protocol):
    """Give RobotModel the measured state: a ROS state subscriber or FixedState."""

    @property
    def state(self) -> Mapping[str, Any]:
        """Return one consistent sample with 'q', 'dq' and optional 'imu_state'."""

    @property
    def staleness_ms(self) -> float:
        """Return how stale the newest sample is, ms."""

    def shutdown(self) -> None:
        """Stop the source."""


class FixedState:
    """Report the same state on every read: q, dq (default 0) and optional IMU quaternion."""

    def __init__(self, q, dq=None, imu_quaternion=None):
        """Hold q and dq (rad, rad/s, per body joint) and IMU quaternion (w, x, y, z)."""
        self._q = np.array(q, dtype=float)
        self._dq = np.zeros_like(self._q) if dq is None else np.array(dq, dtype=float)
        self._imu_state = None
        if imu_quaternion is not None:
            self._imu_state = SimpleNamespace(quaternion=np.array(imu_quaternion, dtype=float))
        self.staleness_ms = 0.0

    @property
    def state(self) -> Mapping[str, Any]:
        """Return copies of q and dq, and the IMU state when present."""
        state = {'q': self._q.copy(), 'dq': self._dq.copy()}
        if self._imu_state is not None:
            state['imu_state'] = self._imu_state
        return state

    def shutdown(self) -> None:
        """Do nothing: there is nothing to stop."""


class RobotDynamics:
    """Compute gravity torques, frame Jacobians and frame twists on a RobotModel."""

    def __init__(self, robot_model: 'RobotModel'):
        """Compute on robot_model's free-flyer model and measured state."""
        self.robot_model = robot_model

    def get_gravity_compensation(self, q: np.ndarray, imu_quat=None) -> np.ndarray:
        """Return the body joints' gravity torques at body q (N*m, /lowcmd slot order)."""
        robot = self.robot_model
        q_full = robot.full_q(q, imu_quat=imu_quat)
        tau_full = pin.rnea(
            robot.model,
            robot.data,
            q_full,
            np.zeros(robot.model.nv),
            np.zeros(robot.model.nv),
        )
        return tau_full[FREEFLYER_NV:]

    def get_frame_jacobian(self, frame_name: str) -> np.ndarray:
        """Return a frame's 6 x body-joint Jacobian, world-aligned at the frame."""
        robot = self.robot_model
        q_full = robot.full_q(robot.state['q'])
        data = robot.data
        pin.forwardKinematics(robot.model, data, q_full)
        pin.updateFramePlacements(robot.model, data)
        frame_id = robot.model.getFrameId(frame_name)
        jacobian_full = pin.computeFrameJacobian(
            robot.model,
            data,
            q_full,
            frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        return jacobian_full[:, FREEFLYER_NV:]

    def compute_frame_twist(self, frame_name: str, dq: np.ndarray) -> np.ndarray:
        """Return a frame's twist (m/s, then rad/s) for body joint velocities dq."""
        return self.get_frame_jacobian(frame_name) @ dq


class RobotModel:
    """Hold one robot's free-flyer, body, reduced and self-collision Pinocchio models."""

    def __init__(self, profile: RobotProfile, imu_frame: str | None = None, q_limits=None,
                 enabled_joints: tuple[str, ...] | None = None):
        """
        Build the models from profile, at rest at q = 0 with no state source.

        enabled_joints overrides profile.enabled_joints when building the reduced model
        (for example, unlocking the torso/waist in whole-body mode or OMPL planning).
        """
        filename = profile.urdf_path
        if os.path.splitext(filename)[1] != '.urdf':
            raise ValueError(
                f'robot {profile.robot}: the robot model must be a .urdf file, not {filename}'
            )
        self.profile = profile
        self.body_joints = tuple(profile.body_joints)
        self.num_motor = len(self.body_joints)
        active = tuple(profile.enabled_joints if enabled_joints is None else enabled_joints)
        self.enabled_joints = active
        self.left_arm_index = [
            self.body_joints.index(joint) for joint in active if joint.startswith('left_')
        ]
        self.right_arm_index = [
            self.body_joints.index(joint) for joint in active if joint.startswith('right_')
        ]

        self.model = self._load_urdf_kinematics(filename, free_flyer=True)
        self._add_grasp_frames(self.model, filename)
        self.data = self.model.createData()
        imu_frame = profile.imu_frame if imu_frame is None else imu_frame
        if not self.model.existFrame(imu_frame):
            raise ValueError(
                f'robot {profile.robot}: IMU frame {imu_frame} is not in {filename}'
            )
        self.imu_frame = imu_frame
        self._link_coms: dict[str, np.ndarray] = {}   # m, link frame, by link

        self.model_body = self._load_urdf_kinematics(filename, free_flyer=False)
        self._add_grasp_frames(self.model_body, filename)
        self.data_body = self.model_body.createData()
        self._urdf_position_limits = (
            self.model_body.lowerPositionLimit.copy(),
            self.model_body.upperPositionLimit.copy(),
        )
        self._apply_position_limits(q_limits)

        self.state_subscriber: StateSource | None = None
        self.dynamics = RobotDynamics(self)

        pin.forwardKinematics(self.model, self.data, self.zero_q)
        pin.updateFramePlacements(self.model, self.data)
        pin.forwardKinematics(self.model_body, self.data_body, self.zero_q_body)
        pin.updateFramePlacements(self.model_body, self.data_body)

        self._init_reduced_model(active)
        self.has_collision = profile.collision is not None
        if self.has_collision:
            self._init_collision_model(*profile.collision)

    def _add_grasp_frames(self, model, urdf_path: str) -> None:
        """Add missing grasp frames to model and check that each arm moves its own frame."""
        robot = self.profile.robot
        for arm, frame in zip(('left', 'right'), self.profile.grasp_frames):
            if frame.parent is None:
                if not model.existFrame(frame.name):
                    raise ValueError(
                        f'robot {robot}: the {arm} grasp frame {frame.name} is not '
                        f'a frame of {urdf_path}'
                    )
            else:
                if model.existFrame(frame.name):
                    raise ValueError(
                        f'robot {robot}: the {arm} grasp frame {frame.name} is a '
                        f'frame of {urdf_path} already: give its frame alone'
                    )
                if not model.existFrame(frame.parent):
                    raise ValueError(
                        f"robot {robot}: the {arm} grasp frame's parent "
                        f'{frame.parent} is not a frame of {urdf_path}'
                    )
                parent_id = model.getFrameId(frame.parent)
                parent = model.frames[parent_id]
                model.addFrame(pin.Frame(
                    frame.name, parent.parentJoint, parent_id,
                    parent.placement * pin.SE3(frame.offset),
                    pin.FrameType.OP_FRAME,
                ))
            joint_id = model.frames[model.getFrameId(frame.name)].parentJoint
            chain = set()
            while joint_id > 0:
                chain.add(model.names[joint_id])
                joint_id = model.parents[joint_id]
            other = 'right' if arm == 'left' else 'left'
            arm_joints = {
                j for j in self.profile.enabled_joints if j.startswith(f'{arm}_')
            }
            other_joints = {
                j for j in self.profile.enabled_joints if j.startswith(f'{other}_')
            }
            if not chain & arm_joints or chain & other_joints:
                raise ValueError(
                    f'robot {robot}: the {arm} grasp frame {frame.name} must be '
                    f"moved by the {arm} arm's joints alone"
                )

    def _init_reduced_model(self, enabled_joints) -> None:
        """Build the reduced model with every joint outside enabled_joints frozen at 0."""
        frozen_joints = [joint for joint in self.body_joints if joint not in enabled_joints]
        frozen_ids_body = [self.model_body.getJointId(name) for name in frozen_joints]
        frozen_motor_ids = [self.model_body.joints[jid].idx_q for jid in frozen_ids_body]
        self.frozen_ids_body = frozen_ids_body
        self.reduced_mask = np.ones(self.num_motor, dtype=bool)
        self.reduced_mask[frozen_motor_ids] = False
        self._build_reduced_model(self.zero_q_body)

    def _build_reduced_model(self, reference_q) -> None:
        """Rebuild the reduced model with frozen joints locked at reference_q."""
        self.model_body_reduced = pin.buildReducedModel(
            self.model_body, self.frozen_ids_body, reference_q
        )
        self.data_body_reduced = self.model_body_reduced.createData()
        self._reduced_reference_q = np.array(reference_q, dtype=float)

    def _apply_position_limits(self, q_limits) -> None:
        """Narrow model_body's position limits to q_limits within the URDF limits."""
        lower, upper = (limit.copy() for limit in self._urdf_position_limits)
        if q_limits is not None:
            q_limits = np.asarray(q_limits, dtype=float)
            if q_limits.shape != (self.num_motor, 2):
                raise ValueError(
                    f'robot {self.profile.robot}: q_limits must have shape '
                    f'({self.num_motor}, 2), not {q_limits.shape}'
                )
            if not np.all(np.isfinite(q_limits)):
                raise ValueError(f'robot {self.profile.robot}: q_limits must be finite')
            lower = np.maximum(lower, q_limits[:, 0])
            upper = np.minimum(upper, q_limits[:, 1])
            empty = np.nonzero(lower >= upper)[0]
            if len(empty):
                raise ValueError(
                    f'robot {self.profile.robot}: q_limits leave joint '
                    f'{self.body_joints[empty[0]]} no range '
                    f'([{lower[empty[0]]}, {upper[empty[0]]}])'
                )
        self.model_body.lowerPositionLimit = lower
        self.model_body.upperPositionLimit = upper

    def set_position_limits(self, q_limits=None) -> None:
        """Narrow body position limits to q_limits (None restores URDF limits) and rebuild."""
        self._apply_position_limits(q_limits)
        self.rebuild_reduced_model(self._reduced_reference_q)

    def rebuild_reduced_model(self, reference_q=None) -> None:
        """Re-lock frozen joints at reference_q (default: measured state) and rebuild collision."""
        if reference_q is None:
            reference_q = self.state['q']
        reference_q = np.asarray(reference_q, dtype=float).copy()
        self._build_reduced_model(reference_q)
        if self.has_collision:
            self._build_reduced_collision_model(reference_q)

    def _init_collision_model(self, urdf_path: str, srdf_path: str) -> None:
        """Build the reduced self-collision sphere model from sphere URDF and SRDF."""
        self._collision_model_full, self._collision_geom_full, _ = self._load_urdf_body(urdf_path)
        self._collision_srdf_path = srdf_path
        self._build_reduced_collision_model(self.zero_q_body)

    def _build_reduced_collision_model(self, reference_q) -> None:
        """Rebuild the reduced self-collision model with frozen joints at reference_q."""
        model_col_red, geom_col_red = pin.buildReducedModel(
            self._collision_model_full,
            self._collision_geom_full,
            self.frozen_ids_body,
            reference_q,
        )
        (
            self.collision_model_body_reduced,
            self.collision_data_body_reduced,
        ) = RobotModel._process_srdf(model_col_red, geom_col_red, self._collision_srdf_path)

    def _keep_body_joints(self, urdf_path: str, model, geometry_models=()):
        """Return model and geometry_models with non-body joints frozen at neutral."""
        robot = self.profile.robot
        missing = [joint for joint in self.body_joints if not model.existJointName(joint)]
        if missing:
            raise ValueError(f'robot {robot}: {urdf_path} is missing body joints {missing}')
        frozen_ids = [
            model.getJointId(joint) for joint in model.names[1:]
            if joint not in self.body_joints and joint != 'root_joint'
        ]
        if geometry_models:
            reduced, geometry_models = pin.buildReducedModel(
                model, list(geometry_models), frozen_ids, pin.neutral(model)
            )
        else:
            reduced = pin.buildReducedModel(model, frozen_ids, pin.neutral(model))
        order = tuple(joint for joint in reduced.names[1:] if joint != 'root_joint')
        if order != self.body_joints:
            raise ValueError(
                f'robot {robot}: the joints of {urdf_path} are in the order '
                f'{order}, not the /lowcmd slot order {self.body_joints}'
            )
        return reduced, list(geometry_models)

    def _load_urdf_kinematics(self, urdf_path: str, free_flyer: bool):
        """Return a URDF kinematic model (body joints only, no visual/collision meshes)."""
        if free_flyer:
            model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        else:
            model = pin.buildModelFromUrdf(urdf_path)
        return self._keep_body_joints(urdf_path, model)[0]

    def _load_urdf_body(self, urdf_path: str):
        """Return fixed-base (model, collision_model, visual_model) for sphere URDF."""
        model, collision_model, visual_model = pin.buildModelsFromUrdf(
            filename=urdf_path,
            package_dirs=os.path.dirname(urdf_path),
        )
        reduced, (collision_model, visual_model) = self._keep_body_joints(
            urdf_path, model, (collision_model, visual_model)
        )
        return reduced, collision_model, visual_model

    @staticmethod
    def _process_srdf(model, collision_model, srdf_path: str):
        """Return collision_model with SRDF disabled pairs removed, and its GeometryData."""
        collision_model.addAllCollisionPairs()
        pin.removeCollisionPairs(model, collision_model, srdf_path)
        collision_data = pin.GeometryData(collision_model)
        collision_data.enable_contact = True
        return collision_model, collision_data

    @property
    def state(self) -> Mapping[str, Any]:
        """Return one sample of the measured state, or zeros without a state source."""
        if self.state_subscriber is not None:
            return self.state_subscriber.state
        return {key: np.zeros(self.num_motor) for key in STATE_KEYS}

    @property
    def state_reduced(self) -> dict[str, np.ndarray]:
        """Return q and dq of the active reduced-model joints from the measured state."""
        return self._reduce(self.state)

    def _reduce(self, state: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Extract reduced-model q and dq from state."""
        reduced = {}
        for key in STATE_KEYS:
            values = np.asarray(state[key])
            if values.shape != (self.num_motor,):
                raise ValueError(
                    f'measured {key} has shape {values.shape}: it must hold one '
                    f'value per body joint ({self.num_motor})'
                )
            reduced[key] = np.copy(values[self.reduced_mask])
        return reduced

    @staticmethod
    def _imu_quaternion(state: Mapping[str, Any]):
        """Return the IMU orientation (w, x, y, z) of state, or None."""
        imu_state = state.get('imu_state')
        return None if imu_state is None else imu_state.quaternion

    def full_q(self, q: np.ndarray, imu_quat=None) -> np.ndarray:
        """Return free-flyer q (7 + num_motor) for body q with pelvis oriented by imu_quat."""
        if imu_quat is None and self.state_subscriber is not None:
            imu_quat = self._imu_quaternion(self.state)
        return self._full_q(q, imu_quat)

    def _full_q(self, q: np.ndarray, imu_quat) -> np.ndarray:
        """Return free-flyer q using pure-NumPy quaternion math (no pyquaternion)."""
        full_q = np.zeros(self.model.nq)
        if imu_quat is not None:
            imu_quat = np.asarray(imu_quat, dtype=float).reshape(4)
            if not np.isfinite(imu_quat).all():
                imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            else:
                imu_norm = float(np.linalg.norm(imu_quat))
                if imu_norm < 1e-8 or not np.isfinite(imu_norm):
                    imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                else:
                    imu_quat = imu_quat / imu_norm
            pin.forwardKinematics(self.model_body, self.data_body, np.asarray(q, dtype=float))
            pin.updateFramePlacements(self.model_body, self.data_body)
            pelvis_to_imu = self.data_body.oMf[self.model_body.getFrameId(self.imu_frame)]
            q_pelvis_imu = quat_from_matrix(pelvis_to_imu.rotation)
            q_pelvis = quat_mul(imu_quat, quat_conjugate(q_pelvis_imu))
            q_pelvis = q_pelvis / np.linalg.norm(q_pelvis)
            full_q[FREEFLYER_QUAT] = wxyz_to_xyzw(q_pelvis)
        else:
            full_q[FREEFLYER_QUAT] = [0.0, 0.0, 0.0, 1.0]
        full_q[FREEFLYER_NQ:] = q
        return full_q

    def full_v(self, v: np.ndarray) -> np.ndarray:
        """Return free-flyer v (6 + num_motor) for body v, base at rest."""
        full_v = np.zeros(self.model.nv)
        full_v[FREEFLYER_NV:] = v
        return full_v

    @property
    def zero_q(self) -> np.ndarray:
        """Return the free-flyer model's zero configuration."""
        zero = np.zeros(self.model.nq)
        zero[FREEFLYER_QUAT] = [0.0, 0.0, 0.0, 1.0]
        return zero

    @property
    def zero_q_body(self) -> np.ndarray:
        """Return model_body's zero configuration."""
        return np.zeros(self.model_body.nq)

    def shutdown(self) -> None:
        """Stop and detach the state source."""
        if self.state_subscriber is not None:
            self.state_subscriber.shutdown()
            self.state_subscriber = None

    @property
    def state_staleness_ms(self) -> float:
        """Return how stale the measured state is, ms; 0 without a state source."""
        if self.state_subscriber is None:
            return 0.0
        return self.state_subscriber.staleness_ms

    def update_kinematics(self) -> None:
        """Update every model's frame placements from one sample of the measured state."""
        state = self.state
        q_full = self._full_q(state['q'], self._imu_quaternion(state))
        dq_full = self.full_v(state['dq'])
        pin.forwardKinematics(self.model, self.data, q_full, dq_full)
        pin.updateFramePlacements(self.model, self.data)
        pin.forwardKinematics(self.model_body, self.data_body, state['q'], state['dq'])
        pin.updateFramePlacements(self.model_body, self.data_body)
        reduced = self._reduce(state)
        pin.forwardKinematics(
            self.model_body_reduced, self.data_body_reduced, reduced['q'], reduced['dq']
        )
        pin.updateFramePlacements(self.model_body_reduced, self.data_body_reduced)

    def _get_frame_transformation(self, frame_name: str, q: np.ndarray):
        """Return a frame's free-flyer SE3 at body q, on fresh Pinocchio data."""
        data = self.model.createData()
        pin.forwardKinematics(self.model, data, self.full_q(q))
        pin.updateFramePlacements(self.model, data)
        return data.oMf[self.model.getFrameId(frame_name)]

    def get_frame_position(self, frame_name: str, q: np.ndarray) -> np.ndarray:
        """Return a frame's position at body q in the free-flyer world frame (m)."""
        return self._get_frame_transformation(frame_name, q).translation

    def get_frame_rotation(self, frame_name: str, q: np.ndarray) -> np.ndarray:
        """Return a frame's 3x3 rotation at body q in the free-flyer world frame."""
        return self._get_frame_transformation(frame_name, q).rotation

    def get_frame_transformation_body(self, frame_name: str, q: np.ndarray) -> np.ndarray:
        """Return a frame's 4x4 placement in the pelvis frame at body q."""
        data = self.model_body.createData()
        pin.forwardKinematics(self.model_body, data, np.asarray(q, dtype=float))
        pin.updateFramePlacements(self.model_body, data)
        return data.oMf[self.model_body.getFrameId(frame_name)].np

    def get_frame_pose_body(self, frame_name: str,
                            q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos m, quat wxyz qw >= 0) of frame_name in pelvis frame at body q."""
        tf = self.get_frame_transformation_body(frame_name, q)
        return tf[:3, 3].copy(), quat_unique(quat_from_matrix(tf[:3, :3]))

    def get_link_com_jacobian_body(self, link: str, q: np.ndarray) -> np.ndarray:
        """
        Return the 6 x body-joint Jacobian of link at body q, in the pelvis frame.

        The linear rows are those of the link's own centre of mass (without links fixed to it),
        the point PhysX takes them at in training.
        """
        if link not in self._link_coms:
            self._link_coms[link] = _link_com(self.profile.urdf_path, link)
        jac = pin.computeFrameJacobian(
            self.model_body,
            self.data_body,
            np.asarray(q, dtype=float),
            self.model_body.getFrameId(link),
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        offset = self.get_frame_transformation_body(link, q)[:3, :3] @ self._link_coms[link]
        return np.vstack([jac[:3] - pin.skew(offset) @ jac[3:], jac[3:]])

    def get_frame_transformation_reduced(self, frame_name: str,
                                         q_reduced: np.ndarray) -> np.ndarray:
        """Return a frame's 4x4 placement in the pelvis frame at q_reduced."""
        data = self.model_body_reduced.createData()
        pin.forwardKinematics(self.model_body_reduced, data, q_reduced)
        pin.updateFramePlacements(self.model_body_reduced, data)
        return data.oMf[self.model_body_reduced.getFrameId(frame_name)].np

    def check_within_limits_reduced(self, q_reduced: np.ndarray) -> bool:
        """Return whether every reduced-model joint lies within its position limits."""
        return bool(
            np.all(q_reduced <= self.model_body_reduced.upperPositionLimit)
            and np.all(q_reduced >= self.model_body_reduced.lowerPositionLimit)
        )

    def _reduced_idx_to_name(self) -> dict[int, str]:
        """Return {reduced-model q index: joint name}."""
        model = self.model_body_reduced
        idx_to_name = {}
        for jid in range(1, model.njoints):
            joint = model.joints[jid]
            for k in range(joint.nq):
                idx_to_name[joint.idx_q + k] = model.names[jid]
        return idx_to_name

    def reduced_limit_violations(self, q_reduced: np.ndarray, tol: float = 0.0) -> list[dict]:
        """Return joints of q_reduced past a position limit by more than tol (rad)."""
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

    def closest_collision_pairs(self, q_reduced: np.ndarray, count: int = 3) -> list[tuple]:
        """Return the count closest self-collision pairs at q_reduced: (a, b, dist_m)."""
        if not self.has_collision:
            return []
        geometry = self.collision_model_body_reduced
        data = self.collision_data_body_reduced
        pin.computeDistances(
            self.model_body_reduced,
            self.data_body_reduced,
            geometry,
            data,
            np.asarray(q_reduced, dtype=np.float64),
        )
        objects = geometry.geometryObjects
        pairs = sorted(
            (
                (objects[pair.first].name, objects[pair.second].name, float(result.min_distance))
                for pair, result in zip(geometry.collisionPairs, data.distanceResults)
            ),
            key=lambda pair: pair[2],
        )
        return pairs[:count]

    def check_collision_free_reduced(self, q_reduced: np.ndarray) -> bool:
        """Return whether q_reduced is free of self-collision; True without a model."""
        if not self.has_collision:
            return True
        return not pin.computeCollisions(
            self.model_body_reduced,
            self.data_body_reduced,
            self.collision_model_body_reduced,
            self.collision_data_body_reduced,
            q_reduced,
            stop_at_first_collision=True,
        )


def _link_com(urdf_path: str, link: str) -> np.ndarray:
    """Return link's centre of mass (m, link frame) as the URDF's <inertial> gives it."""
    for element in ElementTree.parse(urdf_path).getroot().iter('link'):
        if element.get('name') == link:
            origin = element.find('inertial/origin')
            return np.array([
                float(v) for v in ('0 0 0' if origin is None else origin.get('xyz')).split()
            ])
    raise ValueError(f'link {link!r} is not in {urdf_path}')


def compute_stance_frame(
    robot_model: RobotModel,
    q: np.ndarray,
    imu_quat_wxyz: np.ndarray,
    stance_height: float,
    foot_frames: tuple[str, str] = ('left_ankle_roll_link', 'right_ankle_roll_link'),
    sole_z: float = -0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the upright foot-referenced stance frame (pos m, quat wxyz) in the pelvis frame.

    Its origin sits at stance_height above the lower sole along IMU up, and its orientation
    matches pelvis heading alone (zero roll and pitch).
    """
    _, q_pelvis_imu = robot_model.get_frame_pose_body(robot_model.imu_frame, q)
    up = -quat_apply(q_pelvis_imu, projected_gravity(imu_quat_wxyz))
    up = up / np.linalg.norm(up)
    soles = []
    for foot in foot_frames:
        pos, quat = robot_model.get_frame_pose_body(foot, q)
        soles.append(float((pos + quat_apply(quat, np.array([0.0, 0.0, sole_z]))) @ up))
    pitch = float(np.arctan2(-up[0], np.hypot(up[1], up[2])))
    roll = float(np.arctan2(up[1], up[2]))
    tilt = quat_mul(
        np.array([np.cos(pitch / 2.0), 0.0, np.sin(pitch / 2.0), 0.0]),
        np.array([np.cos(roll / 2.0), np.sin(roll / 2.0), 0.0, 0.0]),
    )
    return (stance_height + min(soles)) * up, quat_conjugate(tilt)

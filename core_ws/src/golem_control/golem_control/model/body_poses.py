"""Give frame poses and Jacobians of a RobotModel, computing each posture once."""

from collections import OrderedDict

import numpy as np
import pinocchio as pin

from golem_control.sensors.rotations import quat_from_matrix, quat_unique

__all__ = ['BodyPoses']

KEPT = 4   # postures: a control tick asks for the measured, the solved and the commanded one


class BodyPoses:
    """
    Keep the kinematics of the last postures asked for (pelvis frame).

    Not for use by two threads at once; RobotModel's own functions compute everything anew.
    """

    def __init__(self, robot_model) -> None:
        """Compute on robot_model's body model, with data of its own."""
        self.robot_model = robot_model
        self.imu_frame = robot_model.imu_frame
        self._model = robot_model.model_body
        self._ids: dict[str, int] = {}
        self._kept: OrderedDict[bytes, tuple] = OrderedDict()

    def _at(self, q: np.ndarray) -> tuple:
        """Return (q, data, {frame: pose}) of body q (rad), the kinematics computed."""
        q = np.asarray(q, dtype=np.float64)
        key = q.tobytes()
        entry = self._kept.get(key)
        if entry is None:
            full = len(self._kept) >= KEPT
            data = self._kept.popitem(last=False)[1][1] if full else self._model.createData()
            pin.forwardKinematics(self._model, data, q)
            pin.updateFramePlacements(self._model, data)
            entry = self._kept[key] = (q.copy(), data, {})
        else:
            self._kept.move_to_end(key)
        return entry

    def _id(self, frame: str) -> int:
        """Return frame's index in the model."""
        if frame not in self._ids:
            self._ids[frame] = self._model.getFrameId(frame)
        return self._ids[frame]

    def get_frame_pose_body(self, frame: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos m, quat wxyz qw >= 0) of frame at body q (rad); do not change them."""
        _, data, poses = self._at(q)
        if frame not in poses:
            placement = data.oMf[self._id(frame)]
            poses[frame] = (
                placement.translation.copy(),
                quat_unique(quat_from_matrix(placement.rotation)),
            )
        return poses[frame]

    def jacobian(self, frame: str, q: np.ndarray, point=None) -> np.ndarray:
        """Return frame's 6 x body-joint Jacobian at body q, of point (m, in frame; its origin)."""
        q, data, _ = self._at(q)
        pin.computeJointJacobians(self._model, data, q)
        frame_id = self._id(frame)
        jac = pin.getFrameJacobian(
            self._model, data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        if point is None:
            return jac
        offset = data.oMf[frame_id].rotation @ np.asarray(point, dtype=np.float64)
        return np.vstack([jac[:3] - pin.skew(offset) @ jac[3:], jac[3:]])

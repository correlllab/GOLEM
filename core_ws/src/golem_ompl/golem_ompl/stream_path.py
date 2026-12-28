"""Say which joint path the arms take while they follow streamed hand poses: StreamPredictor.

A streamed /grasp_frame_target goal (golem_control's ros/pose_stream.py) carries hand poses
only, so the arms' redundant joints go where upper_control_node's solver takes them, which can
be far from the plan the poses came from. StreamPredictor runs that solver, its step limits and
the sender's waiting rule along a planned path. It takes the joints as following their commands
exactly and starts from the planned start, so the arms' sag, contact and any other sender rule
are not in it.
"""
import numpy as np
import pinocchio as pin

from golem_control.ik.arm_step import arm_solver
from golem_control.model.robot_model import FixedState, RobotModel
from golem_control.ros.grasp_server import pose_error
from golem_control.ros.pose_stream import STREAM_BEHIND, STREAM_STALL_S
from golem_control.sensors.rotations import quat_from_matrix

__all__ = ['StreamPredictor', 'farthest_apart']


def _behind(hands, poses):
    """Return the largest (m, rad) between two {arm: 4x4}."""
    errors = [pose_error(hands[arm][:3, 3], quat_from_matrix(hands[arm][:3, :3]),
                         pose[:3, 3], quat_from_matrix(pose[:3, :3]))
              for arm, pose in poses.items()]
    return max(m for m, _ in errors), max(rad for _, rad in errors)


def farthest_apart(points, along):
    """Return the largest distance (m) of the poses points from the way along.

    Both: (N, P, 3) m, the same P points of the arms in N poses. Each pose is held against the
    nearest place on the way, whenever the arms are there; every third pose is looked at.
    """
    parts = np.linspace(0.0, 1.0, 4, endpoint=False)[:, None, None, None]
    between = (1.0 - parts) * along[:-1] + parts * along[1:]
    along = np.concatenate([between.reshape(-1, *along.shape[1:]), along[-1:]])
    looked_at = np.concatenate([points[:-1:3], points[-1:]])
    return float(max(np.sqrt(((along - pose) ** 2).sum(axis=2).max(axis=1).min())
                     for pose in looked_at))


class StreamPredictor:
    """Step upper_control_node's arm solver along planned paths, one at a time."""

    def __init__(self, profile, config):
        """Build the solver of config (an IK config) on a model of its own, in its clip range."""
        controller = config['controller']
        self.model = RobotModel(profile, imu_frame=controller['imu_frame'])
        self.model.set_position_limits(config['limits']['q_clip_limits'])
        self.model.state_subscriber = FixedState(self.model.zero_q_body)
        self.solver, self.limits = arm_solver(self.model, profile, config)
        self.dt = self.solver.dt
        self.at_rest = float(controller['threshold_ik'])
        self.frames = {arm: frame.name
                       for arm, frame in zip(('left', 'right'), profile.grasp_frames)}

    def _hands(self, arms, body_q):
        """Return {arm: 4x4} of the arms' grasp frames at body_q, pelvis frame."""
        return {arm: self.model.get_frame_transformation_body(self.frames[arm], body_q)
                for arm in arms}

    def _step(self, poses):
        """Step the arms once toward poses; return the largest joint speed asked, rad/s."""
        for arm, pose in poses.items():
            self.solver.add_frame_task(arm, self.frames[arm], target=pin.SE3(pose))
        wanted = self.solver.ik_step_reduced()
        vel = self.limits.limited(wanted, wanted)
        before = self.solver.q
        self.solver.integrate(vel)
        self.limits.last_step = self.solver.q - before
        self.model.state_subscriber = FixedState(self.solver.q)
        self.model.update_kinematics()
        return float(np.max(np.maximum(np.abs(wanted), np.abs(vel))))

    def follow(self, body_path, arms):
        """Return (path, reason): the arms' way along the hand poses of body_path.

        body_path: (N, body joints) rad, a pose sent every dt. path: (M, body joints) rad, one
        row per control period; it ends with the arms at rest at the last pose, or
        STREAM_STALL_S after it was sent. reason: '' or which pose a hand stays STREAM_BEHIND
        for STREAM_STALL_S, which ends the goal; path then ends there too.
        """
        body_path = np.asarray(body_path, dtype=float)
        self.model.state_subscriber = FixedState(body_path[0])
        self.model.update_kinematics()
        self.model.rebuild_reduced_model()
        self.solver.rebuild_reduced()
        self.solver.update_configurations(body_path[0])
        self.solver.clear_frame_tasks()
        self.limits.rest()
        patience = int(round(STREAM_STALL_S / self.dt))
        rows = [self.solver.q]
        for index in range(1, len(body_path)):
            poses = self._hands(arms, body_path[index])
            last = index == len(body_path) - 1
            for _ in range(patience):
                speed = self._step(poses)
                rows.append(self.solver.q)
                behind = _behind(self._hands(arms, rows[-1]), poses)
                there = behind[0] <= STREAM_BEHIND[0] and behind[1] <= STREAM_BEHIND[1]
                if there and (not last or speed < self.at_rest):
                    break
            if not there:
                return np.array(rows), (
                    f'a hand stays {behind[0]:.3f} m, {behind[1]:.2f} rad behind the streamed '
                    f'pose {index} of {len(body_path) - 1}')
        return np.array(rows), ''

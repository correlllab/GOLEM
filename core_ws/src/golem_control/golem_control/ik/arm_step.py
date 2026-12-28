"""
Bound one IK step to the arms' speed and acceleration limits: ArmStepLimits.

UpperController commands the arms with the solver and limits arm_solver() builds, so whoever
steps those too gets the joint steps the arms will be sent.
"""

import numpy as np

from golem_control.ik.solver import IKSolver
from golem_control.model.profile import RobotProfile
from golem_control.model.robot_model import RobotModel

__all__ = [
    'ACCEL_LIMIT',
    'ArmStepLimits',
    'accel_scale',
    'arm_solver',
    'step_bounds',
    'stop_step',
]

ACCEL_LIMIT = 5.0  # rad/s^2 of each arm joint's command


def stop_step(remaining, change: float) -> np.ndarray:
    """Return largest step (rad) from which a joint can still brake within remaining."""
    remaining = np.maximum(np.asarray(remaining, dtype=np.float64), 0.0)
    m = np.floor(np.sqrt(0.25 + 2.0 * remaining / change) - 0.5)
    m = np.where(change * m * (m + 1.0) / 2.0 > remaining, m - 1.0, m)
    return m * change + (remaining - change * m * (m + 1.0) / 2.0) / (m + 1.0)


def step_bounds(remaining, last, change: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (low, high) step bounds (rad) enforcing acceleration and braking limits."""
    remaining = np.asarray(remaining, dtype=np.float64)
    low, high = last - change, last + change
    stop = stop_step(np.abs(remaining), change)
    high = np.where(remaining > 0.0, np.minimum(high, np.maximum(stop, low)), high)
    low = np.where(remaining < 0.0, np.maximum(low, np.minimum(-stop, high)), low)
    return low, high


def accel_scale(step, remaining, last, change: float) -> float:
    """Return scalar factor in [0, 1] scaling one arm's IK step to the acceleration limit."""
    step = np.asarray(step, dtype=np.float64)
    moving = step != 0.0
    if not moving.any():
        return 1.0
    step, last = step[moving], np.asarray(last, dtype=np.float64)[moving]
    most = min(
        1.0,
        float(
            np.min(
                stop_step(np.abs(np.asarray(remaining, dtype=np.float64)[moving]), change)
                / np.abs(step)
            )
        ),
    )
    ends = np.stack([(last - change) / step, (last + change) / step])
    low, high = float(np.max(np.min(ends, axis=0))), float(np.min(np.max(ends, axis=0)))
    if max(low, 0.0) <= min(high, most):
        return min(high, most)
    with np.errstate(divide='ignore', invalid='ignore'):
        crossings = np.concatenate(
            [
                (last[:, None] - last[None, :]) / (step[:, None] - step[None, :]),
                (last[:, None] + last[None, :]) / (step[:, None] + step[None, :]),
            ],
            axis=None,
        )
    candidates = np.clip(
        np.concatenate([[0.0, most], last / step, crossings[np.isfinite(crossings)]]),
        0.0,
        most,
    )
    worst = np.max(np.abs(candidates[:, None] * step[None, :] - last[None, :]), axis=1)
    best = candidates[worst <= worst.min() + 1e-12]
    return float(best.max())


class ArmStepLimits:
    """Bound both arms' joint velocities, remembering the last step they made."""

    def __init__(
        self,
        robot_model: RobotModel,
        solver: IKSolver,
        ee_frames: tuple[str, str],
        dq_lim: float,
        v_lim: float,
        w_lim: float,
    ):
        """
        Bound solver's steps on robot_model, from rest.

        ee_frames: the (left, right) frames whose speeds v_lim (m/s) and w_lim (rad/s) bound;
        dq_lim (rad/s) bounds each arm joint.
        """
        self.robot_model = robot_model
        self.solver = solver
        self.ee_frames = ee_frames
        self.dq_lim, self.v_lim, self.w_lim = dq_lim, v_lim, w_lim
        self.last_step = np.zeros(robot_model.num_motor)  # rad per body joint

    def rest(self) -> None:
        """Take the arms as standing still."""
        self.last_step = np.zeros(self.robot_model.num_motor)

    def limited(self, vel_ik, vel_free, capped: bool = False) -> np.ndarray:
        """
        Return vel_ik (rad/s per body joint) within the speed and acceleration limits.

        vel_free is the same step without its speed cap: the way left to brake in. capped: keep
        the solver's capped joint speeds too.
        """
        return self._within_speeds(
            self._within_acceleration(self._within_speeds(vel_ik), vel_free, capped)
        )

    def _within_speeds(self, vel: np.ndarray) -> np.ndarray:
        """Scale each arm's velocity to satisfy dq_lim, v_lim and w_lim."""
        dynamics = self.robot_model.dynamics
        vel_scaled = np.array(vel, dtype=np.float64)
        for frame, arm in (
            (self.ee_frames[0], self.robot_model.left_arm_index),
            (self.ee_frames[1], self.robot_model.right_arm_index),
        ):
            twist = dynamics.compute_frame_twist(frame, vel)
            scaler = min([
                1.0,
                float(np.min(self.dq_lim / (np.abs(vel[arm]) + 1e-6))),
                float(self.v_lim / (np.linalg.norm(twist[:3]) + 1e-6)),
                float(self.w_lim / (np.linalg.norm(twist[3:]) + 1e-6)),
            ])
            vel_scaled[arm] = scaler * vel[arm]
        return vel_scaled

    def _within_acceleration(
        self, vel: np.ndarray, vel_ik: np.ndarray, capped: bool = False
    ) -> np.ndarray:
        """Project step into ACCEL_LIMIT while keeping Pink limits and collision barrier."""
        dt = self.solver.dt
        change = ACCEL_LIMIT * dt * dt
        mask = self.robot_model.reduced_mask
        vel = np.array(vel, dtype=np.float64)
        step = vel[mask] * dt
        remaining = np.asarray(vel_ik, dtype=np.float64)[mask] * dt
        low, high = step_bounds(remaining, self.last_step[mask], change)
        limited = None
        if np.all(low <= high):
            limited = self.solver.limited_step(step, low, high, capped)
        if limited is not None:
            vel[mask] = limited / dt
            return vel
        for arm in (self.robot_model.left_arm_index, self.robot_model.right_arm_index):
            vel[arm] *= accel_scale(
                vel[arm] * dt, np.asarray(vel_ik)[arm] * dt, self.last_step[arm], change
            )
        return vel


def arm_solver(
    robot_model: RobotModel, profile: RobotProfile, config: dict
) -> tuple[IKSolver, ArmStepLimits]:
    """Return the solver and step limits upper_control_node runs on config (an IK config)."""
    controller = config['controller']
    solver = IKSolver(
        robot_model,
        profile.named_configs,
        dt=1.0 / float(config['frequency']['ctrl_hz']),
        d_min=controller['d_min'],
    )
    return solver, ArmStepLimits(
        robot_model,
        solver,
        profile.ee_frames,
        dq_lim=controller['dq_lim'],
        v_lim=controller['v_lim'],
        w_lim=controller['w_lim'],
    )

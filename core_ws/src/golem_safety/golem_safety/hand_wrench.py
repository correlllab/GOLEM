"""
Estimate the wrench the outside applies to each hand from the arm's joint torques.

What a joint's motor gives (tau_est) less what gravity, the motion and the drive's friction
explain is what the outside does to the arm. Read as one wrench at the hand, J^T w, it is
solved by weighted least squares, each joint weighted by how far its torque may be wrong.

It reads /lowstate alone. The accelerometer gives gravity and the torso's acceleration in one,
so neither the legs nor the attitude are needed.

SAFETY: an estimate to report, not a protection. Nothing may rely on it to stop the robot:

- a joint on its mechanical stop hides the load the stop carries;
- a touch on the forearm or the elbow is read as a wrench at the hand;
- at rest static friction hides loads, and seven joints barely determine six numbers, so the
  whole wrench is far less certain than its size along one known direction (along()).
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

__all__ = ['Estimate', 'HandWrenches', 'along']

# rad/s: the speed over which a joint's friction turns its sign
FRICTION_SPEED = 0.05
# m/s^2: an accelerometer that reads less or more than this gives no gravity to subtract
GRAVITY = (7.0, 13.0)
# s: a longer gap between two samples restarts the filter
LONGEST_GAP = 0.1
# filter time constants after a restart until the estimate counts
SETTLED_AFTER = 5.0


@dataclass(frozen=True)
class Estimate:
    """
    Hold one hand's estimate.

    wrench: (6,) force (N) and torque (N*m) the outside applies, at the origin and in the axes
    of the hand's frame; NaN when reason is not empty. covariance: (6, 6) of its error, NaN
    alike. reason: why there is no estimate.
    """

    wrench: np.ndarray
    covariance: np.ndarray
    reason: str = ''


def _none(reason: str) -> Estimate:
    """Return the estimate that says only why there is none."""
    return Estimate(np.full(6, np.nan), np.full((6, 6), np.nan), reason)


def along(wrench, covariance, direction) -> tuple[float, float]:
    """
    Return which fraction of direction the wrench holds, and that fraction's error.

    direction: (6,) a wrench (N, N*m) in the same frame, not zero, such as the one commanded:
    1.0 means that all of it is there. Forces and torques weigh by what each says about the
    joint torques, so they need no scale against each other.

    SAFETY: this assumes that nothing else acts on the hand, which makes it several times more
    certain than the wrench's own components. A sideways contact can read as part of direction.
    """
    weight = np.linalg.solve(np.reshape(covariance, (6, 6)), np.asarray(direction, dtype=float))
    known = float(weight @ direction)
    return float(weight @ wrench) / known, known ** -0.5


class _Arm:
    """Hold one arm's place in the model and in /lowstate, and its drives' measured values."""

    def __init__(self, model: pin.Model, entry: dict, joints: list[dict]):
        """Find entry's joints and frame in model, and the joints' slots and stops in joints."""
        slots = {joint['name']: joint for joint in joints}
        missing = [n for n in entry['joints'] if n not in slots or not model.existJointName(n)]
        if missing or not model.existFrame(entry['frame']):
            raise ValueError(f"hand wrench: no joints {missing} or no frame {entry['frame']}")
        self.names = entry['joints']
        self.frame = model.getFrameId(entry['frame'])
        self.slots = np.array([slots[name]['slot'] for name in self.names])
        self.low, self.high = np.array([slots[name]['position'] for name in self.names]).T
        self.index = np.array([model.joints[model.getJointId(n)].idx_v for n in self.names])
        self.friction, self.damping, self.armature = (
            np.array(entry[key], dtype=float) for key in ('friction', 'damping', 'armature'))
        if not len(self.names) == len(self.friction) == len(self.damping) == len(self.armature):
            raise ValueError('hand wrench: friction, damping and armature need one entry a joint')


class HandWrenches:
    """Follow /lowstate and estimate the wrench on every hand."""

    def __init__(self, urdf: str, joints: list[dict], config: dict):
        """
        Load the model.

        urdf: the robot's. joints: the robot profile's joint table (robots/<robot>.yaml).
        config: hand_wrench/<robot>.yaml. Raises ValueError on a joint or frame they lack.
        """
        body = pin.buildModelFromUrdf(urdf)
        kept = {name for entry in config['arms'].values() for name in entry['joints']}
        rest = [i for i in range(1, body.njoints) if body.names[i] not in kept]
        # with every other joint fixed the arms hang on the torso, whose IMU gives their gravity
        self._model = pin.buildReducedModel(body, rest, pin.neutral(body))
        self._data = self._model.createData()
        if not self._model.existFrame(config['imu_frame']):
            raise ValueError(f"hand wrench: no frame {config['imu_frame']}")
        pin.framesForwardKinematics(self._model, self._data, pin.neutral(self._model))
        self._imu = self._data.oMf[self._model.getFrameId(config['imu_frame'])].rotation.copy()
        self._arms = {side: _Arm(self._model, entry, joints)
                      for side, entry in config['arms'].items()}
        self._config = config
        # two equal first-order stages whose product falls to half the power at cutoff_hz
        self._time = np.sqrt(np.sqrt(2.0) - 1.0) / (2.0 * np.pi * config['cutoff_hz'])
        self._stages = None
        self._rate = None   # how fast the second stage changes, per s
        self._settled = 0.0

    @property
    def delay(self) -> float:
        """Return how late the filter makes a slow change, s."""
        return 2.0 * self._time

    def restart(self) -> None:
        """Forget the past: the next sample starts the filter anew."""
        self._stages = None

    def add(self, dt: float, q, dq, tau, accelerometer) -> None:
        """
        Take one /lowstate.

        dt: s since the last one. q, dq, tau: the body's joints in slot order (rad, rad/s, N*m).
        accelerometer: m/s^2, the IMU's axes. A dt outside (0, LONGEST_GAP] restarts the filter.
        """
        sample = np.concatenate([q, dq, tau, accelerometer]).astype(float)
        if self._stages is None or not 0.0 < dt <= LONGEST_GAP:
            self._stages, self._settled = [sample, sample.copy()], 0.0
            return
        gain = -np.expm1(-dt / self._time)
        first, second = self._stages
        first += gain * (sample - first)
        step = gain * (first - second)
        second += step
        self._rate = step / dt
        self._settled += dt

    def estimates(self) -> dict[str, Estimate]:
        """Return each hand's estimate from what add() took."""
        if self._stages is None or self._settled < SETTLED_AFTER * self._time:
            return {side: _none('the filter is starting') for side in self._arms}
        if not all(np.isfinite(stage).all() for stage in self._stages):
            self.restart()
            return {side: _none('/lowstate has a value that is not finite') for side in self._arms}
        second = self._stages[1]
        felt = float(np.linalg.norm(second[-3:]))
        if not GRAVITY[0] < felt < GRAVITY[1]:
            reason = f'the accelerometer reads {felt:.1f} m/s^2'
            return {side: _none(reason) for side in self._arms}
        count = (len(second) - 3) // 3
        q, dq, tau = (second[i * count:(i + 1) * count] for i in range(3))
        # the second stage's own rate, so it is as late as everything else
        ddq = self._rate[count:2 * count]

        model, data = self._model, self._data
        full = [np.zeros(model.nv) for _ in range(3)]
        for arm in self._arms.values():
            for whole, value in zip(full, (q, dq, ddq)):
                whole[arm.index] = value[arm.slots]
        model.gravity.linear = -self._imu @ second[-3:]
        rigid = pin.rnea(model, data, *full)
        pin.computeJointJacobians(model, data, full[0])
        pin.updateFramePlacements(model, data)
        return {side: self._estimate(arm, *(value[arm.slots] for value in (q, dq, ddq, tau)),
                                     rigid[arm.index])
                for side, arm in self._arms.items()}

    def _estimate(self, arm: _Arm, q, dq, ddq, tau, rigid) -> Estimate:
        """Return one hand's estimate from its joints' values, in the arm's order."""
        limits = self._config
        room = np.minimum(q - arm.low, arm.high - q)
        if room.min() < limits['stop_margin']:
            return _none(f'{arm.names[int(room.argmin())]} may lean on its mechanical stop')
        jacobian = pin.getFrameJacobian(
            self._model, self._data, arm.frame, pin.ReferenceFrame.LOCAL)[:, arm.index]
        speed = float(np.linalg.norm(jacobian[:3] @ dq))
        if speed > limits['hand_speed']:
            return _none(f'the hand moves at {speed:.2f} m/s')
        drive = (arm.friction * np.tanh(dq / FRICTION_SPEED) + arm.damping * dq
                 + arm.armature * ddq)
        outside = rigid + drive - tau
        weighted = jacobian / np.maximum(arm.friction, limits['torque_error'])
        size, axes = np.linalg.eigh(weighted @ weighted.T)
        if size[0] < 1e-9 * size[-1]:
            return _none('this pose cannot tell every direction')
        covariance = (axes / size) @ axes.T
        force, moment = (float(np.sqrt(np.linalg.eigvalsh(part)[-1]))
                         for part in (covariance[:3, :3], covariance[3:, 3:]))
        if force > limits['force_error'] or moment > limits['moment_error']:
            return _none(f'this pose cannot tell every direction (+-{force:.0f} N, '
                         f'+-{moment:.1f} N*m)')
        scale = np.maximum(arm.friction, limits['torque_error'])
        return Estimate(covariance @ weighted @ (outside / scale), covariance)

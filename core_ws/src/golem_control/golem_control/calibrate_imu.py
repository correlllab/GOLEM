"""
Estimate a robot's torso IMU orientation calibration (roll, pitch) from recorded /lowstate.

Record the robot standing still with both soles flat on level ground and carrying weight, then
run offline:

    ros2 run golem_control calibrate_imu --robot <robot> <bag folder> [<bag folder> ...]

In each run of still samples with both knees loaded, the leg kinematics from each sole, taken as
level, give imu_link's tilt; the reported quaternion's tilt against it is the calibration. Each
foot gives its own estimate, and their disagreement is the quality check. Yaw cannot be observed
this way. The result belongs in config/imu_calibration.yaml, with the method and the bags' numbers.

It reads files only: it starts no ROS node and sends nothing.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from golem_control.sensors.imu import (
    FEET,
    IMU_FRAME,
    StillThresholds,
    calibrate,
    fk_projected_gravity,
    still_and_loaded,
    still_windows,
)
from golem_control.sensors.rotations import quat_from_matrix

__all__ = ['FEET_TOL_DEG', 'LegKinematics', 'estimate', 'main', 'read_lowstate']

FEET_TOL_DEG = 0.5  # deg; feet estimates further apart than this are not to be used
TOPIC = '/lowstate'


class LegKinematics:
    """Give imu_link's tilt from the leg and torso joint angles."""

    def __init__(self, robot: str, urdf: str | None = None) -> None:
        """Load robot's body model from urdf, by default the installed one."""
        from dataclasses import replace

        from golem_control.model.profile import load_profile
        from golem_control.model.robot_model import RobotModel
        import pinocchio as pin

        profile = replace(load_profile(robot), collision=None)
        if urdf is not None:
            profile = replace(profile, urdf_path=urdf)
        body = RobotModel(profile)
        self._pin, self._model, self._data = pin, body.model_body, body.data_body
        self.num_motor = body.num_motor
        for frame in (IMU_FRAME, *FEET):
            if not self._model.existFrame(frame):
                raise ValueError(f'{profile.urdf_path} has no frame {frame}')
        self._ids = [self._model.getFrameId(frame) for frame in (IMU_FRAME, *FEET)]

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """Return (2, 3): imu_link's projected gravity at q (rad) if each sole is level."""
        self._pin.framesForwardKinematics(self._model, self._data, np.asarray(q, dtype=float))
        imu, *feet = (quat_from_matrix(self._data.oMf[i].rotation) for i in self._ids)
        return np.array([fk_projected_gravity(foot, imu) for foot in feet])


def read_lowstate(bag: str, num_motor: int) -> dict[str, np.ndarray]:
    """
    Return a bag's /lowstate as arrays of one row per message.

    t (s from the first message), q (rad), dq (rad/s), tau (N m), quat (w, x, y, z), gyro (rad/s).
    Raises ValueError for a bag without /lowstate.
    """
    from rclpy.serialization import deserialize_message
    import rosbag2_py
    from unitree_hg.msg import LowState

    if not Path(bag).is_dir():
        raise ValueError(f'{bag} is not a bag folder')
    storage = 'mcap' if any(Path(bag).glob('*.mcap')) else 'sqlite3'
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage),
        rosbag2_py.ConverterOptions('cdr', 'cdr'),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[TOPIC]))
    rows = {key: [] for key in ('t', 'q', 'dq', 'tau', 'quat', 'gyro')}
    while reader.has_next():
        _, raw, stamp = reader.read_next()
        msg = deserialize_message(raw, LowState)
        motors = msg.motor_state[:num_motor]
        rows['t'].append(stamp)
        rows['q'].append([m.q for m in motors])
        rows['dq'].append([m.dq for m in motors])
        rows['tau'].append([m.tau_est for m in motors])
        rows['quat'].append(list(msg.imu_state.quaternion))
        rows['gyro'].append(list(msg.imu_state.gyroscope))
    if not rows['t']:
        raise ValueError(f'{bag} has no {TOPIC}')
    stamps = np.array(rows.pop('t'), dtype=np.int64)
    out = {key: np.array(values, dtype=np.float64) for key, values in rows.items()}
    out['t'] = (stamps - stamps[0]) * 1e-9
    return out


def estimate(
    data: dict[str, np.ndarray],
    kinematics: LegKinematics,
    thresholds: StillThresholds,
    min_still_s: float = 1.0,
    stride: int = 5,
) -> dict:
    """
    Return sensors.imu.calibrate's result for a recording, with the still windows used (s).

    data is read_lowstate's; every stride-th sample is used. Raises ValueError if no run of at
    least min_still_s is still with both knees loaded.
    """
    data = {key: values[::stride] for key, values in data.items()}
    still = still_and_loaded(data['dq'], data['gyro'], data['tau'], thresholds)
    keep = still_windows(data['t'], still, min_s=min_still_s)
    if not keep.any():
        raise ValueError(
            f'no {min_still_s} s standing still with both feet loaded ({thresholds})'
        )
    gravity = np.array([kinematics.gravity(q) for q in data['q'][keep]])
    result = calibrate(gravity[:, 0], gravity[:, 1], data['quat'][keep])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
    result['windows_s'] = [
        [round(float(data['t'][a]), 2), round(float(data['t'][b - 1]), 2)]
        for a, b in zip(edges[::2], edges[1::2])
    ]
    return result


def _report(name: str, result: dict) -> str:
    """Return the lines to print for one bag's result."""
    left, right, apart = result['left'], result['right'], result['feet_disagreement']
    lines = [
        f"{name}: roll {result['roll_deg']:+.3f} pitch {result['pitch_deg']:+.3f} deg from "
        f"{result['samples']} still samples (windows {result['windows_s']} s)",
        f'  left foot  roll {left[0]:+.3f} pitch {left[1]:+.3f}',
        f'  right foot roll {right[0]:+.3f} pitch {right[1]:+.3f}'
        f'  (apart by roll {apart[0]:.3f}, pitch {apart[1]:.3f})',
    ]
    if max(apart) > FEET_TOL_DEG:
        lines.append(
            f"  WARNING: don't use this estimate: the feet disagree by more than {FEET_TOL_DEG} "
            'deg. A foot on its edge, uneven ground, the hoist carrying weight or a joint zero '
            'offset does that.'
        )
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print each bag's estimate and their spread; return 1 if a bag gives none."""
    from golem_control.model.profile import known_robots

    th = StillThresholds()
    parser = argparse.ArgumentParser(
        description="Estimate a torso IMU's roll and pitch offset from recorded /lowstate."
    )
    parser.add_argument('--robot', required=True, choices=known_robots())
    parser.add_argument('bags', nargs='+', help='rosbag2 folders with /lowstate')
    parser.add_argument('--urdf', help='URDF (default: the installed one)')
    parser.add_argument('--stride', type=int, default=5, help='use every n-th sample, n >= 1')
    parser.add_argument('--min-still-s', type=float, default=1.0,
                        help='shortest still run to use, s')
    parser.add_argument('--max-leg-dq', type=float, default=th.max_leg_dq,
                        help='fastest leg joint that counts as still, rad/s')
    parser.add_argument('--max-gyro', type=float, default=th.max_gyro,
                        help='fastest torso rate that counts as still, rad/s')
    parser.add_argument('--knee-load-tau', type=float, default=th.knee_load_tau,
                        help='least extension torque of each loaded knee, N m; a large negative '
                             'value uses unloaded samples too')
    parser.add_argument('--json', help='also write the results to this file')
    args = parser.parse_args(argv)
    if args.stride < 1:
        parser.error('--stride must be at least 1')
    th = StillThresholds(args.max_leg_dq, args.max_gyro, args.knee_load_tau)
    results = {}
    try:
        kinematics = LegKinematics(args.robot, args.urdf)
        for bag in args.bags:
            data = read_lowstate(bag, kinematics.num_motor)
            result = estimate(data, kinematics, th, args.min_still_s, args.stride)
            results[str(bag)] = result
            print(_report(Path(bag).resolve().name, result))
    except ValueError as error:
        print(f'calibrate_imu: {error}', file=sys.stderr)
        return 1
    if len(results) > 1:
        each = np.array([[r['roll_deg'], r['pitch_deg']] for r in results.values()])
        spread, mean = np.ptp(each, axis=0), each.mean(0)
        print(f'across bags: mean roll {mean[0]:+.3f} pitch {mean[1]:+.3f} deg; '
              f'spread roll {spread[0]:.3f}, pitch {spread[1]:.3f} deg')
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())

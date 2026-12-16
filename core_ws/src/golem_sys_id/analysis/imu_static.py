"""
Print the torso IMU's static attitude and gyro bias over windows of a bag converted by extract.py.

    python3 imu_static.py --bag <npz> [--window START END] [--window START END ...]

Per window (s from the bag's first /lowstate; default the whole bag): roll and pitch from the
IMU's quaternion and from its accelerometer (gravity, valid only while the robot is still),
the IMU's own rpy, the gyro's mean (its bias while still) and the largest gyro rate (to check
the robot was still). Compare with an inclinometer or phone level on the torso's reference
surface to get the IMU's mounting offset; lmg_deploy/config/imu_calibration.yaml and
golem_lowerbody_rl's real.yaml imu_trim_deg hold the two calibrations this checks.
"""

import argparse

import numpy as np


def quat_roll_pitch(q: np.ndarray) -> tuple:
    """Return roll and pitch (deg) of wxyz quaternions, mean over the rows."""
    w, x, y, z = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return np.degrees(roll.mean()), np.degrees(pitch.mean())


def main():
    """Print each window's attitude and gyro statistics."""
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('--bag', required=True, help='the npz extract.py wrote')
    p.add_argument('--window', nargs=2, type=float, action='append',
                   help='s from the first /lowstate; repeatable')
    args = p.parse_args()
    d = np.load(args.bag)
    t = (d['ls_t'] - d['ls_t'][0]) / 1e9
    for start, end in args.window or [(t[0], t[-1])]:
        m = (t >= start) & (t <= end)
        roll_q, pitch_q = quat_roll_pitch(d['ls_quat'][m])
        acc = d['ls_acc'][m].mean(0)
        roll_a = np.degrees(np.arctan2(acc[1], acc[2]))
        pitch_a = np.degrees(np.arctan2(-acc[0], np.hypot(acc[1], acc[2])))
        rpy = np.degrees(d['ls_rpy'][m].mean(0))
        gyro = d['ls_gyro'][m]
        print(f'{start:.1f}-{end:.1f} s ({m.sum()} samples): quaternion roll {roll_q:+.2f} '
              f'pitch {pitch_q:+.2f} deg | accelerometer roll {roll_a:+.2f} pitch '
              f'{pitch_a:+.2f} deg | rpy {rpy[0]:+.2f} {rpy[1]:+.2f} {rpy[2]:+.2f} deg | '
              f'gyro mean {np.round(gyro.mean(0), 4).tolist()} rad/s, max |gyro| '
              f'{np.abs(gyro).max():.3f}')


if __name__ == '__main__':
    main()

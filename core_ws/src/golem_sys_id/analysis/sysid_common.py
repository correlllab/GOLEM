"""Hold what the analysis scripts share: paths, the H1-2 joint table, npz and odometry helpers."""

import argparse
import os

import numpy as np
import yaml

# The analysis scripts live in core_ws/src/golem_sys_id/analysis/.
HERE = os.path.dirname(os.path.abspath(__file__))
CORE_WS = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
DEFAULT_NPZ_DIR = os.path.join(CORE_WS, 'build', 'sysid_npz')
# golem_safety's robot profile: the source tree's, else the installed package's.
PROFILE = os.path.join(CORE_WS, 'src', 'golem_safety', 'robots', 'h12.yaml')
ZERO_TORQUE_BAGS = ['joint_limits_test', 'joint_limits_test_2', 'ankle_limits_test']
# Left leg joint order in /lowstate slots 0-5 (right: 6-11).
LEG = ['hip_yaw', 'hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll']
# Mirrors a right-leg value into the left's convention: yaw and roll flip sign.
LEG_MIRROR = np.array([-1, 1, -1, 1, 1, -1])
# The URDF's shoulder roll (+-0.19), where golem_safety's table has +-0.38.
URDF_SHOULDER_ROLL = {'left_shoulder_roll_joint': [-0.19, 3.4],
                      'right_shoulder_roll_joint': [-3.4, 0.19]}
STATE_HZ = 500.0


def parser(description: str) -> argparse.ArgumentParser:
    """Return an argument parser with --npz-dir, the directory extract.py wrote."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--npz-dir', default=DEFAULT_NPZ_DIR,
                   help=f'directory of extract.py output (default {DEFAULT_NPZ_DIR})')
    return p


def load(npz_dir: str, bag: str):
    """Return the npz extract.py wrote for bag."""
    return np.load(os.path.join(npz_dir, bag + '.npz'), allow_pickle=True)


def profile_path() -> str:
    """Return golem_safety's robots/h12.yaml: the source tree's, else the installed one."""
    if os.path.exists(PROFILE):
        return PROFILE
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('golem_safety'), 'robots', 'h12.yaml')


def joints() -> list:
    """Return golem_safety's H1-2 joint table: dicts of name, slot, position, velocity, effort."""
    with open(profile_path()) as stream:
        return yaml.safe_load(stream)['joints']


def urdf_limits() -> dict:
    """Return each joint's [low, high] in h1_2_magpie.urdf, rad."""
    limits = {j['name']: list(j['position']) for j in joints()}
    limits.update(URDF_SHOULDER_ROLL)
    return limits


def seconds(d, key: str, t0: int) -> np.ndarray:
    """Return a bag-time array (ns) as s since t0."""
    return (d[key] - t0) / 1e9


def body_frame_odometry(d):
    """
    Return FAST-LIO's /Odometry as (t ns, xy, yaw) in an upright body frame.

    The H1-2's MID-360 is mounted upside down and the stack keeps its raw frame, so the
    odometry is rotated 180 deg about x from the body: y and yaw flip sign.
    """
    p = d['Odometry__p']
    qx, qy, qz, qw = p[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
    xy = np.c_[p[:, 0], -p[:, 1]]
    return d['Odometry__t'], xy, -yaw

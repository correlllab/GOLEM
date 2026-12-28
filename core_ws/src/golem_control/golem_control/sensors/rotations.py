"""
Provide pure-NumPy quaternion and SE3 pose helpers.

Quaternions use (w, x, y, z) convention, matching unitree_hg's IMUState and Isaac Lab.
"""

import numpy as np

__all__ = [
    'axis_angle_from_quat',
    'compute_pose_error',
    'imu_mount_quat',
    'projected_gravity',
    'quat_apply',
    'quat_apply_inverse',
    'quat_conjugate',
    'quat_from_matrix',
    'quat_from_rotvec',
    'quat_mul',
    'quat_unique',
    'wxyz_to_xyzw',
    'xyzw_to_wxyz',
]


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Return the Hamilton product q1 * q2 in float64."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return the conjugate of q, its inverse when q is a unit quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_unique(q: np.ndarray) -> np.ndarray:
    """Return the same rotation with qw >= 0."""
    q = np.asarray(q, dtype=np.float64)
    return -q if q[0] < 0.0 else q.copy()


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector v by unit quaternion q (w, x, y, z)."""
    # plain numbers: np.cross on one vector takes ten times as long, many times a control tick
    w, x, y, z = (float(c) for c in q)
    a, b, c = (float(c) for c in v)
    tx, ty, tz = 2.0 * (y * c - z * b), 2.0 * (z * a - x * c), 2.0 * (x * b - y * a)
    return np.array([
        a + w * tx + y * tz - z * ty,
        b + w * ty + z * tx - x * tz,
        c + w * tz + x * ty - y * tx,
    ])


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector v by q^-1, expressing a world vector in frame q."""
    return quat_apply(quat_conjugate(q), v)


def axis_angle_from_quat(q: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    """Return q's rotation vector (axis times angle, rad), shortest arc."""
    q = -q if q[0] < 0.0 else q
    mag = float(np.linalg.norm(q[1:]))
    half_angle = float(np.arctan2(mag, q[0]))
    angle = 2.0 * half_angle
    ratio = np.sin(half_angle) / angle if abs(angle) > eps else 0.5 - angle * angle / 48.0
    return q[1:] / ratio


def quat_from_rotvec(rotvec: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    """Return the unit quaternion rotating |rotvec| rad about rotvec."""
    angle = float(np.linalg.norm(rotvec))
    axis = rotvec / max(angle, eps)
    half = 0.5 * angle
    return np.concatenate([[np.cos(half)], axis * np.sin(half)])


def imu_mount_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Return the IMU mounting bias Rz(yaw) Ry(pitch) Rx(roll), angles in rad.

    Positive pitch reads tilted forward, positive roll tilted right.
    """
    return quat_mul(
        quat_mul(
            quat_from_rotvec(np.array([0.0, 0.0, yaw])),
            quat_from_rotvec(np.array([0.0, pitch, 0.0])),
        ),
        quat_from_rotvec(np.array([roll, 0.0, 0.0])),
    )


def quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """Return the unit quaternion (w, x, y, z with qw >= 0) of a 3x3 rotation matrix."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        ])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        ])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        ])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        ])
    q /= np.linalg.norm(q)
    return quat_unique(q)


def projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    """
    Return gravity's unit direction in the body/IMU frame, (0, 0, -1) when level.

    Normalises q_wxyz first; raises ValueError if non-finite or zero norm.
    """
    q = np.asarray(q_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f'the IMU quaternion {q.tolist()} is not a rotation')
    w, x, y, z = (float(c) / norm for c in q)
    return np.array([
        2.0 * (w * y - x * z),
        -2.0 * (w * x + y * z),
        1.0 - 2.0 * (w * w + z * z),
    ])


def compute_pose_error(pos_cur, quat_cur, pos_des, quat_des) -> tuple[np.ndarray, np.ndarray]:
    """Return (position error m, axis-angle error rad) from current pose to desired pose."""
    quat_err = quat_mul(quat_des, quat_conjugate(quat_cur) / np.dot(quat_cur, quat_cur))
    return pos_des - pos_cur, axis_angle_from_quat(quat_err)


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """Reorder a (w, x, y, z) quaternion to (x, y, z, w)."""
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """Reorder an (x, y, z, w) quaternion to (w, x, y, z)."""
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

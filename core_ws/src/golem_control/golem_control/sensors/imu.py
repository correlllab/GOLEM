"""
Condition /lowstate IMU measurements: trim, calibration, gravity projection and gyro filter.

Quaternions use (w, x, y, z), matching unitree_hg's IMUState.quaternion.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from golem_control.sensors.rotations import (
    imu_mount_quat,
    projected_gravity,
    quat_apply,
    quat_conjugate,
    quat_mul,
)

__all__ = [
    'CALIBRATION_LIMIT_DEG',
    'FEET',
    'GRAVITY_LEAD_LIMIT_S',
    'GyroLowpass',
    'IDENTITY',
    'IMU_FRAME',
    'KNEES',
    'MAX_DT',
    'NUM_LEG_JOINTS',
    'StandingTiltCheck',
    'StillThresholds',
    'apply_trim',
    'bias_quat',
    'calibrate',
    'correct_imu',
    'estimate_bias',
    'fk_projected_gravity',
    'gravity_z',
    'lead_gravity',
    'load_calibration',
    'projected_gravity',
    'resolve_calibration',
    'still_and_loaded',
    'still_windows',
    'tilt_deg',
    'trim_quaternion',
    'validate_calibration',
]

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
CALIBRATION_LIMIT_DEG = 15.0
FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')
GRAVITY_LEAD_LIMIT_S = 0.05
IMU_FRAME = 'imu_link'
KNEES = (3, 9)
NUM_LEG_JOINTS = 12
MAX_DT = 0.05  # s; a longer gap restarts the Butterworth gyro low-pass filter


def _quat_mul_f32(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Return the Hamilton product q1 * q2 in float32."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )


def trim_quaternion(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """
    Return the correction quaternion (float32) for a fixed IMU mounting bias.

    The angles (deg) are what the raw IMU reads when level (positive pitch nose-down,
    positive roll tilted right). apply_trim right-multiplies by this conjugate so a
    level body reads identity.
    """
    if roll_deg == 0.0 and pitch_deg == 0.0 and yaw_deg == 0.0:
        return IDENTITY.copy()
    roll, pitch, yaw = np.radians(roll_deg), np.radians(pitch_deg), np.radians(yaw_deg)
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    qx = np.array([np.cos(hr), np.sin(hr), 0.0, 0.0], dtype=np.float32)
    qy = np.array([np.cos(hp), 0.0, np.sin(hp), 0.0], dtype=np.float32)
    qz = np.array([np.cos(hy), 0.0, 0.0, np.sin(hy)], dtype=np.float32)
    q_off = _quat_mul_f32(_quat_mul_f32(qz, qy), qx)
    return np.array([q_off[0], -q_off[1], -q_off[2], -q_off[3]], dtype=np.float32)


def apply_trim(q_wxyz: np.ndarray, trim: np.ndarray) -> np.ndarray:
    """Return reading q_wxyz corrected by trim; identity preserves input dtype."""
    if np.array_equal(trim, IDENTITY):
        return np.array(q_wxyz)
    return _quat_mul_f32(q_wxyz, trim)


def gravity_z(q_wxyz: np.ndarray) -> float:
    """Return gravity's z component in the IMU frame: -1 upright, 0 lying, +1 upside down."""
    return float(projected_gravity(q_wxyz)[2])


class GyroLowpass:
    """
    Low-pass each axis with an exact ZOH 2nd-order Butterworth filter at any sample dt.

    Continuous form: y'' + 2 zeta w y' + w^2 y = w^2 u (w = 2 pi cutoff_hz, zeta = 1/sqrt(2)).
    Starts, and restarts after a dropout (dt outside (0, MAX_DT]), at rest on u.
    """

    ZETA = 1.0 / np.sqrt(2.0)

    def __init__(self, cutoff_hz: float):
        """Set cutoff_hz (Hz); raise ValueError unless positive."""
        if cutoff_hz <= 0.0:
            raise ValueError(f'cutoff_hz must be positive, not {cutoff_hz}')
        w = 2.0 * np.pi * float(cutoff_hz)
        self._a = np.array([[0.0, 1.0], [-w * w, -2.0 * self.ZETA * w]])
        self._b = np.array([0.0, w * w])
        self._sigma = self.ZETA * w
        self._wd = w * np.sqrt(1.0 - self.ZETA ** 2)
        self._w2 = w * w
        self._x: np.ndarray | None = None
        self._discrete_at = lru_cache(maxsize=64)(self._discrete)

    def reset(self, u: np.ndarray) -> np.ndarray:
        """Restart the filter at rest on input u and return a copy of u."""
        u = np.asarray(u, dtype=np.float64)
        self._x = np.stack([u, np.zeros_like(u)])
        return u.copy()

    def _discrete(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return exact ZOH (Ad, Bd) for step dt."""
        e = np.exp(-self._sigma * dt)
        c, sn = np.cos(self._wd * dt), np.sin(self._wd * dt)
        k = self._sigma / self._wd
        ad = e * np.array([[c + k * sn, sn / self._wd], [-self._w2 * sn / self._wd, c - k * sn]])
        bd = np.linalg.solve(self._a, (ad - np.eye(2)) @ self._b)
        return ad, bd

    def __call__(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Return filtered output after sample u over step dt (s)."""
        if self._x is None or not 0.0 < dt <= MAX_DT:
            return self.reset(u)
        ad, bd = self._discrete_at(dt)
        self._x = ad @ self._x + np.outer(bd, np.asarray(u, dtype=np.float64))
        return self._x[0].copy()


def lead_gravity(g: np.ndarray, gyro: np.ndarray, lead_s: float) -> np.ndarray:
    """
    Return the projected gravity lead_s seconds on, turned by the gyro (rad/s, g's frame).

    The torso IMU's attitude lags behind its gyro; to first order dg/dt = -gyro x g. gyro must be
    unfiltered: the filter's own delay is about as long as the lag. lead_s 0 returns g itself.
    """
    if lead_s == 0.0:
        return g
    ahead = g - lead_s * np.cross(gyro, g)
    return ahead / np.linalg.norm(ahead)


def validate_calibration(calibration: dict | None) -> dict | None:
    """Validate an IMU calibration (roll_deg, pitch_deg, yaw_deg, rotate_gyro, gravity_lead_s)."""
    if calibration is None:
        return None
    unknown = set(calibration) - {
        'roll_deg', 'pitch_deg', 'yaw_deg', 'rotate_gyro', 'gravity_lead_s'}
    if unknown:
        raise ValueError(f'IMU calibration has unknown keys {sorted(unknown)}')
    out = {'yaw_deg': 0.0, 'rotate_gyro': False, 'gravity_lead_s': 0.0}
    out.update(calibration)
    for key in ('roll_deg', 'pitch_deg', 'yaw_deg'):
        if key not in calibration and key != 'yaw_deg':
            raise ValueError(f'IMU calibration needs {key}')
        value = out[key]
        if (value is None or not np.isfinite(float(value))
                or abs(float(value)) > CALIBRATION_LIMIT_DEG):
            raise ValueError(
                f'IMU calibration {key} must be finite and within +-{CALIBRATION_LIMIT_DEG} deg, '
                f'not {value!r}'
            )
        out[key] = float(value)
    if not isinstance(out['rotate_gyro'], bool):
        raise ValueError(
            f"IMU calibration rotate_gyro must be true or false, not {out['rotate_gyro']!r}"
        )
    out['gravity_lead_s'] = _check_lead('IMU calibration', out['gravity_lead_s'])
    return out


def _check_lead(where: str, value) -> float:
    """Return a gravity_lead_s in s; raise ValueError outside [0, GRAVITY_LEAD_LIMIT_S]."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0.0 <= value <= GRAVITY_LEAD_LIMIT_S):
        raise ValueError(
            f'{where} gravity_lead_s must be within 0 and {GRAVITY_LEAD_LIMIT_S} s, not {value!r}')
    return float(value)


def bias_quat(calibration: dict) -> np.ndarray:
    """Return R_bias (wxyz) from validated calibration dict."""
    return imu_mount_quat(*np.radians([
        calibration['roll_deg'], calibration['pitch_deg'], calibration.get('yaw_deg', 0.0)
    ]))


def correct_imu(
    quat: np.ndarray, gyro: np.ndarray, calibration: dict | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated (quat wxyz, gyro rad/s); calibration None leaves inputs unchanged."""
    if calibration is None:
        return quat, gyro
    r = bias_quat(calibration)
    quat = quat_mul(np.asarray(quat, dtype=np.float64), quat_conjugate(r))
    if calibration.get('rotate_gyro', False):
        gyro = quat_apply(r, np.asarray(gyro, dtype=np.float64))
    return quat, gyro


def load_calibration(path: str, robot: str) -> dict | None:
    """Load and validate robot's entry from an imu_calibration.yaml file."""
    import yaml

    with open(path, encoding='utf-8') as handle:
        table = yaml.safe_load(handle) or {}
    if not isinstance(table, dict):
        raise ValueError(f'{path} must map robot names to calibrations')
    return validate_calibration(table.get(robot))


def resolve_calibration(cfg: dict, calibration: dict | None) -> tuple[dict, str]:
    """
    Resolve and validate calibration against an export.yaml imu block.

    A policy trained with the gravity lead says orientation calibrated_lead and gravity_lead_s,
    which the returned calibration then holds. The robot's own gravity_lead_s is for trying the
    lead with a policy trained without; SAFETY: both at once are refused, not added.
    """
    imu = cfg.get('imu') or {}
    orientation = imu.get('orientation', 'raw')
    if orientation not in ('calibrated', 'calibrated_lead'):
        raise ValueError(
            f'export.yaml imu.orientation {orientation!r}: calibrated torso IMU is required'
        )
    calibration = validate_calibration(calibration)
    if imu.get('source') != 'lowstate':
        raise ValueError(
            'export.yaml imu.orientation calibrated needs imu.source lowstate, '
            f"not {imu.get('source')!r}"
        )
    if calibration is None:
        raise ValueError(
            'export.yaml imu.orientation is calibrated, but this robot has no IMU calibration '
            'in config/imu_calibration.yaml'
        )
    if orientation == 'calibrated_lead':
        lead = _check_lead('export.yaml imu', imu.get('gravity_lead_s', 0.0))
        if lead == 0.0:
            raise ValueError('export.yaml imu.orientation calibrated_lead needs a gravity_lead_s')
        if calibration['gravity_lead_s'] != 0.0:
            raise ValueError('gravity_lead_s is set in export.yaml and in this robot\'s '
                             'config/imu_calibration.yaml: take it out of the second')
        calibration['gravity_lead_s'] = lead
    elif 'gravity_lead_s' in imu:
        raise ValueError(
            'export.yaml imu.gravity_lead_s needs imu.orientation calibrated_lead')
    lead = calibration['gravity_lead_s']
    residual = imu.get('residual_deg')
    return calibration, (
        f"IMU orientation calibrated: applying roll {calibration['roll_deg']:+.2f}, pitch "
        f"{calibration['pitch_deg']:+.2f}, yaw {calibration['yaw_deg']:+.2f} deg, gyro "
        f"{'rotated' if calibration['rotate_gyro'] else 'as reported'}, gravity "
        + (f'{lead * 1000:.0f} ms ahead by the gyro' if lead else 'as measured')
        + (f' (the policy tolerates a residual of {residual})' if residual else '')
    )


def fk_projected_gravity(q_pelvis_foot: np.ndarray, q_pelvis_imu: np.ndarray) -> np.ndarray:
    """Return imu_link's projected gravity assuming the foot link is level."""
    return projected_gravity(quat_mul(quat_conjugate(q_pelvis_foot), q_pelvis_imu))


def tilt_deg(g: np.ndarray) -> np.ndarray:
    """Return (roll, pitch) deg of projected gravity vector(s)."""
    g = np.asarray(g, dtype=np.float64)
    return np.degrees(
        np.stack([np.arctan2(-g[..., 1], -g[..., 2]), np.arctan2(g[..., 0], -g[..., 2])], -1)
    )


def estimate_bias(g_fk: np.ndarray, quats: np.ndarray, iters: int = 20) -> np.ndarray:
    """Return least-squares (roll, pitch) deg bias matching quats' tilts to kinematic g_fk."""
    g_fk = np.atleast_2d(g_fk)
    g_rep = np.array([projected_gravity(q) for q in np.atleast_2d(quats)])
    x = np.zeros(2)

    def residual(params):
        r = imu_mount_quat(params[0], params[1], 0.0)
        return (np.array([quat_apply(r, g) for g in g_rep]) - g_fk).ravel()

    for _ in range(iters):
        f = residual(x)
        jac = np.stack([(residual(x + d) - f) / 1e-7 for d in np.eye(2) * 1e-7], 1)
        step = np.linalg.lstsq(jac, -f, rcond=None)[0]
        x += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return np.degrees(x)


@dataclass
class StillThresholds:
    """Thresholds defining standing still on both feet per /lowstate sample."""

    max_leg_dq: float = 0.2
    max_gyro: float = 0.1
    knee_load_tau: float = 8.0


def still_and_loaded(
    dq: np.ndarray, gyro: np.ndarray, tau: np.ndarray, th: StillThresholds
) -> np.ndarray:
    """Return boolean mask of samples where legs and torso are still and both knees bear load."""
    dq, gyro, tau = np.asarray(dq), np.asarray(gyro), np.asarray(tau)
    still = np.max(np.abs(dq[..., :NUM_LEG_JOINTS]), axis=-1) <= th.max_leg_dq
    still &= np.linalg.norm(gyro, axis=-1) <= th.max_gyro
    return still & np.all(tau[..., list(KNEES)] <= -th.knee_load_tau, axis=-1)


def still_windows(
    t: np.ndarray, mask: np.ndarray, min_s: float = 1.0, trim_s: float = 0.25
) -> np.ndarray:
    """Return mask of samples inside runs of at least min_s, trimmed by trim_s on both ends."""
    keep = np.zeros(len(mask), dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        if t[stop - 1] - t[start] >= min_s:
            keep[start:stop] = (
                (t[start:stop] >= t[start] + trim_s) & (t[start:stop] <= t[stop - 1] - trim_s)
            )
    return keep


def calibrate(g_fk_left: np.ndarray, g_fk_right: np.ndarray, quats: np.ndarray) -> dict:
    """Return combined and per-foot IMU calibration estimates from still loaded samples."""
    left, right = estimate_bias(g_fk_left, quats), estimate_bias(g_fk_right, quats)
    g_both = np.atleast_2d(g_fk_left) + np.atleast_2d(g_fk_right)
    g_both /= np.linalg.norm(g_both, axis=1, keepdims=True)
    both = estimate_bias(g_both, quats)
    g_rep = np.array([projected_gravity(q) for q in np.atleast_2d(quats)])
    return {
        'roll_deg': float(both[0]),
        'pitch_deg': float(both[1]),
        'yaw_deg': 0.0,
        'left': left.tolist(),
        'right': right.tolist(),
        'feet_disagreement': np.abs(left - right).tolist(),
        'samples': int(len(np.atleast_2d(quats))),
        'fk_tilt': tilt_deg(g_both.mean(0)).tolist(),
        'imu_tilt': tilt_deg(g_rep.mean(0)).tolist(),
    }


class StandingTiltCheck:
    """Compare policy IMU tilt against kinematic tilt once standing still for hold_s."""

    def __init__(self, dt: float, hold_s: float = 5.0, tol_deg: float = 1.0):
        """Gather hold_s / dt consecutive standing steps before reporting once."""
        self.need = max(1, int(round(hold_s / dt)))
        self.tol_deg = tol_deg
        self.done = False
        self._g_imu: list[np.ndarray] = []
        self._g_fk: list[np.ndarray] = []

    def update(self, standing: bool, g_imu: np.ndarray, g_fk: np.ndarray) -> dict | None:
        """Accumulate one step; return mismatch report once hold_s has gathered."""
        if self.done:
            return None
        if not standing:
            self._g_imu.clear()
            self._g_fk.clear()
            return None
        self._g_imu.append(np.asarray(g_imu, dtype=np.float64))
        self._g_fk.append(np.asarray(g_fk, dtype=np.float64))
        if len(self._g_imu) < self.need:
            return None
        self.done = True
        imu, fk = tilt_deg(np.mean(self._g_imu, 0)), tilt_deg(np.mean(self._g_fk, 0))
        diff = imu - fk
        return {
            'imu_tilt': imu.tolist(),
            'fk_tilt': fk.tolist(),
            'diff': diff.tolist(),
            'mismatch': bool(np.max(np.abs(diff)) > self.tol_deg),
        }

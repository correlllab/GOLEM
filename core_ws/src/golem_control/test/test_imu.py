"""Verify IMU trim, calibration, gravity projection, rotations, and Butterworth gyro filter."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from golem_control.sensors.imu import (
    GyroLowpass,
    IDENTITY,
    StandingTiltCheck,
    StillThresholds,
    apply_trim,
    calibrate,
    correct_imu,
    estimate_bias,
    gravity_z,
    load_calibration,
    projected_gravity,
    resolve_calibration,
    still_and_loaded,
    still_windows,
    trim_quaternion,
    validate_calibration,
)
from golem_control.sensors.rotations import (
    axis_angle_from_quat,
    compute_pose_error,
    imu_mount_quat,
    quat_apply,
    quat_from_matrix,
    quat_from_rotvec,
    quat_mul,
)
import numpy as np
import pytest


def test_trim_and_projected_gravity():
    """Zero trim preserves dtype; non-zero trim cancels a static mounting bias."""
    raw = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out = apply_trim(raw, IDENTITY)
    assert out.dtype == np.float64
    np.testing.assert_allclose(projected_gravity(raw), [0.0, 0.0, -1.0], atol=1e-12)
    assert gravity_z(raw) == pytest.approx(-1.0)

    # Bias R_bias = Rz(0) Ry(-2 deg) Rx(1.5 deg); applying trim restores level
    bias = imu_mount_quat(np.radians(1.5), np.radians(-2.0), 0.0).astype(np.float32)
    trim = trim_quaternion(1.5, -2.0, 0.0)
    corrected = apply_trim(bias, trim)
    np.testing.assert_allclose(projected_gravity(corrected), [0.0, 0.0, -1.0], atol=1e-5)

    with pytest.raises(ValueError, match='not a rotation'):
        projected_gravity(np.zeros(4))


def test_gyro_lowpass_dc_gain_and_dropout_reset():
    """2nd-order Butterworth passes DC with unit gain and resets cleanly after a long gap."""
    filt = GyroLowpass(8.0)
    y0 = filt(np.array([1.0, -2.0, 0.5]), 0.002)
    np.testing.assert_allclose(y0, [1.0, -2.0, 0.5])
    # Step response converges smoothly to new constant input
    target = np.array([0.0, 0.0, 1.0])
    for _ in range(300):
        y = filt(target, 0.002)
    np.testing.assert_allclose(y, target, atol=1e-3)
    # Gap > MAX_DT resets immediately to new input
    y_reset = filt(np.array([3.0, 0.0, 0.0]), 0.1)
    np.testing.assert_allclose(y_reset, [3.0, 0.0, 0.0])

    with pytest.raises(ValueError, match='positive'):
        GyroLowpass(0.0)


def test_calibration_load_estimate_and_tilt_check():
    """Installed imu_calibration.yaml validates cleanly and Gauss-Newton recovers known bias."""
    cal_path = (
        Path(get_package_share_directory('golem_control')) / 'config' / 'imu_calibration.yaml'
    )
    h12 = load_calibration(str(cal_path), 'h12')
    assert h12 is not None and abs(h12['roll_deg']) < 15.0 and abs(h12['pitch_deg']) < 15.0
    assert load_calibration(str(cal_path), 'g1') is None

    # Synthetic bias recovery
    true_roll, true_pitch = 1.25, -1.75
    r_bias = imu_mount_quat(np.radians(true_roll), np.radians(true_pitch), 0.0)
    q_true = quat_from_rotvec(np.array([0.03, -0.02, 0.1]))
    q_rep = quat_mul(q_true, r_bias)
    g_fk = projected_gravity(q_true)
    est = estimate_bias(
        np.repeat(g_fk[None, :], 10, axis=0), np.repeat(q_rep[None, :], 10, axis=0)
    )
    np.testing.assert_allclose(est, [true_roll, true_pitch], atol=1e-4)

    summary = calibrate(
        np.repeat(g_fk[None, :], 10, axis=0),
        np.repeat(g_fk[None, :], 10, axis=0),
        np.repeat(q_rep[None, :], 10, axis=0),
    )
    assert summary['samples'] == 10
    assert summary['roll_deg'] == pytest.approx(true_roll, abs=1e-4)

    q_corr, gyro_corr = correct_imu(q_rep, np.array([0.1, 0.2, 0.3]), h12)
    assert q_corr.shape == (4,) and gyro_corr.shape == (3,)
    resolved, msg = resolve_calibration(
        {'imu': {'orientation': 'calibrated', 'source': 'lowstate'}}, h12
    )
    assert resolved == h12 and 'calibrated' in msg

    with pytest.raises(ValueError, match='within'):
        validate_calibration({'roll_deg': 20.0, 'pitch_deg': 0.0})

    # Still/loaded & StandingTiltCheck
    dq = np.zeros((5, 27))
    gyro = np.zeros((5, 3))
    tau = np.zeros((5, 27))
    tau[:, [3, 9]] = -15.0
    mask = still_and_loaded(dq, gyro, tau, StillThresholds())
    assert np.all(mask)
    t = np.linspace(0.0, 2.0, 5)
    assert still_windows(t, mask, min_s=1.0, trim_s=0.25).sum() == 3

    check = StandingTiltCheck(dt=0.1, hold_s=0.3, tol_deg=1.0)
    assert check.update(True, g_fk, g_fk) is None
    assert check.update(True, g_fk, g_fk) is None
    report = check.update(True, g_fk, g_fk)
    assert report is not None and not report['mismatch']
    assert check.update(True, g_fk, g_fk) is None


def test_rotation_roundtrips():
    """Quaternion/matrix and pose-error helpers agree across representations."""
    rv = np.array([0.2, -0.3, 0.4])
    q = quat_from_rotvec(rv)
    np.testing.assert_allclose(axis_angle_from_quat(q), rv, atol=1e-10)
    rot_m = np.column_stack([
        quat_apply(q, np.array([1.0, 0.0, 0.0])),
        quat_apply(q, np.array([0.0, 1.0, 0.0])),
        quat_apply(q, np.array([0.0, 0.0, 1.0])),
    ])
    np.testing.assert_allclose(quat_from_matrix(rot_m), q, atol=1e-10)
    p_err, r_err = compute_pose_error(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.ones(3), q)
    np.testing.assert_allclose(p_err, np.ones(3), atol=1e-10)
    np.testing.assert_allclose(r_err, rv, atol=1e-10)

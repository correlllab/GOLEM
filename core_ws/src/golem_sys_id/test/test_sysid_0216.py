"""Synthetic and integrity unit tests for the 2026-12-16 SysID analysis package."""

import os

import numpy as np

from analysis.models import (
    _imu_mount_quat,
    _quat_mul,
    fit_ankle_linkage,
    fit_hip_roll_sea,
    fit_imu_feet,
    fit_imu_static,
    fit_rigid_step,
    fit_rigid_sweep,
    fit_stops_and_ankles,
    prepare_joint_series,
    simulate_sea_2dof,
)
from analysis.phases import (
    HOLD_ARMS_SLOTS,
    check_commanded_slots,
    select_sweep_legs,
    select_test_phase,
    split_step_segments,
)
from analysis.urdf_kinematics import UrdfModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
URDF_PATH = os.path.join(REPO_ROOT, 'CL_Assets', 'ros_assets', 'h1_2_magpie.urdf')


def _make_synthetic_rigid_bag(
    slot: int,
    i_total: float,
    b_damp: float,
    c_fric: float,
    g0: float,
    g1: float,
    delay_ms: float,
    kp_val: float,
    kd_val: float,
    q_cmd_fn,
    duration_s: float = 14.0,
    with_hold_arms: bool = True,
    tau_est_scale: float = 0.88,
    tau_est_offset: float = 0.15,
    noise_q: float = 1e-4,
    seed: int = 0,
) -> dict:
    """Simulate a 1-DOF rigid joint driven by delayed PD commands with optional hold_arms."""
    dt = 0.002
    n = int(round(duration_s / dt))
    t = np.arange(n, dtype=np.float64) * dt
    t_ns = (t * 1e9).astype(np.int64)

    lc_q = np.zeros((n, 27), dtype=np.float64)
    lc_dq = np.zeros((n, 27), dtype=np.float64)
    lc_tau = np.zeros((n, 27), dtype=np.float64)
    lc_kp = np.zeros((n, 27), dtype=np.float64)
    lc_kd = np.zeros((n, 27), dtype=np.float64)
    lc_mode = np.zeros((n, 27), dtype=np.int64)

    # Simulate hold_arms setup (0..2s) and return (duration-2..duration) at kp=60, kd=2.
    if with_hold_arms:
        for s in HOLD_ARMS_SLOTS:
            lc_mode[:, s] = 1
            lc_kp[:, s] = 60.0
            lc_kd[:, s] = 2.0
            # Move arms during [0, 1.5] and [duration-1.5, duration].
            m_up = t < 1.5
            m_dn = t > duration_s - 1.5
            lc_q[m_up, s] = 0.5 * (1.0 - t[m_up] / 1.5)
            lc_q[m_dn, s] = 0.5 * ((t[m_dn] - (duration_s - 1.5)) / 1.5)

    # Test phase sits in [2.0, duration - 2.0] with 0.2 s ramps on either side.
    t_start, t_end = 2.0, duration_s - 2.0
    m_test = (t >= t_start) & (t <= t_end)
    lc_mode[m_test, slot] = 1
    lc_kp[m_test, slot] = kp_val
    lc_kd[m_test, slot] = kd_val
    lc_q[m_test, slot] = q_cmd_fn(t[m_test] - t_start)

    # Integrate joint dynamics with exact substeps and actuation delay.
    delay_steps = int(round(delay_ms / (dt * 1000.0)))
    q_arr = np.zeros(n, dtype=np.float64)
    dq_arr = np.zeros(n, dtype=np.float64)
    tau_arr = np.zeros(n, dtype=np.float64)
    q_cur, dq_cur = 0.0, 0.0
    sub = 4
    h = dt / sub
    for i in range(n):
        q_arr[i] = q_cur
        dq_arr[i] = dq_cur
        ci = max(0, i - delay_steps)
        kp_i = lc_kp[ci, slot]
        kd_i = lc_kd[ci, slot]
        qc_i = lc_q[ci, slot]
        tau_arr[i] = (kp_i * (qc_i - q_cur) - kd_i * dq_cur) * tau_est_scale + tau_est_offset
        for _ in range(sub):
            tau_m = kp_i * (qc_i - q_cur) - kd_i * dq_cur
            fric = c_fric * np.tanh(dq_cur / 0.005)
            ddq = (tau_m - b_damp * dq_cur - fric - g0 - g1 * q_cur) / i_total
            dq_cur += h * ddq
            q_cur += h * dq_cur

    rng = np.random.default_rng(seed)
    ls_q = np.zeros((n, 27), dtype=np.float64)
    ls_dq = np.zeros((n, 27), dtype=np.float64)
    ls_tau = np.zeros((n, 27), dtype=np.float64)
    ls_q[:, slot] = q_arr + rng.normal(0.0, noise_q, n)
    ls_dq[:, slot] = dq_arr + rng.normal(0.0, noise_q * 5.0, n)
    ls_tau[:, slot] = tau_arr + rng.normal(0.0, 0.02, n)
    return {
        'ls_t': t_ns, 'lc_t': t_ns,
        'ls_q': ls_q, 'ls_dq': ls_dq, 'ls_tau': ls_tau, 'ls_mode': lc_mode.copy(),
        'lc_q': lc_q, 'lc_dq': lc_dq, 'lc_tau': lc_tau,
        'lc_kp': lc_kp, 'lc_kd': lc_kd, 'lc_mode': lc_mode,
    }


def test_hold_arms_phase_selection_and_slot_guard():
    """Modal positive (kp, kd) picks test phase kp=40 over hold_arms kp=60 and flags bad slots."""
    def _steps(tr):
        return 0.1 * np.array([1.0, 0.0, -1.0, 0.0])[(tr // 1.5).astype(int) % 4]

    bag = _make_synthetic_rigid_bag(
        slot=13, i_total=0.50, b_damp=1.2, c_fric=0.3, g0=0.0, g1=1.5,
        delay_ms=6.0, kp_val=40.0, kd_val=1.0, q_cmd_fn=_steps, with_hold_arms=True,
    )
    tc = (bag['lc_t'] - bag['lc_t'][0]) * 1e-9
    mask, kp_t, kd_t = select_test_phase(
        tc, bag['lc_mode'], bag['lc_kp'], bag['lc_kd'], bag['lc_q'], test_slot=13,
    )
    assert abs(kp_t - 40.0) < 1e-3
    assert abs(kd_t - 1.0) < 1e-3
    assert mask.sum() > 4500
    assert check_commanded_slots(bag['lc_mode'], bag['lc_kp'], bag['lc_tau'], 13) == []

    # Inject an unexpected active slot (slot 5) and confirm integrity check flags it.
    bag['lc_mode'][1000, 5] = 1
    bag['lc_kp'][1000, 5] = 20.0
    assert check_commanded_slots(bag['lc_mode'], bag['lc_kp'], bag['lc_tau'], 13) == [5]


def test_rigid_step_and_ankle_linkage_recovery():
    """Recover known I, b, c, g0, g1, delay_ms, and tau_est ratio from synthetic steps."""
    def _steps(tr):
        return 0.1 * np.array([1.0, 0.0, -1.0, 0.0])[(tr // 1.5).astype(int) % 4]

    bag = _make_synthetic_rigid_bag(
        slot=4, i_total=0.055, b_damp=0.40, c_fric=0.25, g0=0.30, g1=0.50,
        delay_ms=6.0, kp_val=30.0, kd_val=1.0, q_cmd_fn=_steps, duration_s=18.0,
        tau_est_scale=0.52, tau_est_offset=0.10, noise_q=5e-5, seed=1,
    )
    series = prepare_joint_series(bag, slot=4)
    segs = split_step_segments(series['ts'], series['q_cmd'], series['phase_mask'])
    assert len(segs) >= 8
    fit = fit_ankle_linkage(series, segs, foot_inertia_urdf=0.0051, n_boot=8, seed=0)

    assert fit['is_ankle_linkage'] is True
    assert abs(fit['I_kg_m2'] - 0.055) < 0.005
    assert abs(fit['I_reflected_linkage_kg_m2'] - (0.055 - 0.0051)) < 0.005
    assert abs(fit['b_nms_rad'] - 0.40) < 0.08
    assert abs(fit['c_nm'] - 0.25) < 0.08
    assert abs(fit['delay_ms'] - 6.0) <= 2.0
    assert abs(fit['tau_est_fit']['ratio'] - 0.52) < 0.02
    assert abs(fit['tau_est_fit']['offset_nm'] - 0.10) < 0.05
    assert fit['r2'] > 0.98


def test_rigid_sweep_gravity_canceling_recovery():
    """Recover Coulomb c and viscous b from 3-speed sweeps despite strong gravity torque."""
    c_true, b_true = 0.75, 2.20
    run_list = []
    for idx, spd in enumerate((0.05, 0.10, 0.20)):
        amp = 0.15
        period = 4.0 * amp / spd
        dur = 4.0 + 2.0 * period

        def _tri(tr, p=period, a=amp):
            ph = (tr % p) / p
            return np.where(ph < 0.25, 4 * a * ph,
                            np.where(ph < 0.75, 2 * a - 4 * a * ph, -4 * a + 4 * a * ph))

        bag = _make_synthetic_rigid_bag(
            slot=16, i_total=0.13, b_damp=b_true, c_fric=c_true, g0=4.5, g1=8.0,
            delay_ms=4.0, kp_val=60.0, kd_val=2.0, q_cmd_fn=_tri, duration_s=dur,
            with_hold_arms=True, noise_q=5e-5, seed=10 + idx,
        )
        ser = prepare_joint_series(bag, slot=16)
        legs = select_sweep_legs(ser['ts'], ser['q_cmd'], ser['phase_mask'], spd)
        assert legs.sum() > 200
        run_list.append((spd, ser, legs, f'synth_{spd}'))

    fit = fit_rigid_sweep(run_list, delay_s=0.004, n_boot=50, seed=0)
    assert abs(fit['c_nm'] - c_true) < 0.08
    assert abs(fit['b_nms_rad'] - b_true) < 0.35
    assert fit['r2'] > 0.90


def test_hip_roll_sea_recovery():
    """Recover known J, k, c, b_link, delay_ms on synthetic chirp + step."""
    j_t, k_t, c_t, b_t, d_t = 0.08, 2000.0, 12.0, 6.0, 10.0
    i_link, g_k = 2.10, 35.0
    dt = 0.002

    def _build_sea_bag(mode: str, seed: int, kp_val: float = 200.0, kd_val: float = 5.0) -> dict:
        dur = 23.0 if mode == 'chirp' else 18.0
        n = int(round(dur / dt))
        t = np.arange(n, dtype=np.float64) * dt
        t_ns = (t * 1e9).astype(np.int64)
        lc_q = np.zeros((n, 27), dtype=np.float64)
        lc_kp = np.zeros((n, 27), dtype=np.float64)
        lc_kd = np.zeros((n, 27), dtype=np.float64)
        lc_mode = np.zeros((n, 27), dtype=np.int64)
        lc_mode[:, 2] = 1
        m_on = (t >= 1.0) & (t <= dur - 1.0)
        lc_kp[m_on, 2] = kp_val
        lc_kd[m_on, 2] = kd_val
        m_ex = (t >= 2.0) & (t <= dur - 1.0)
        tr = t[m_ex] - 2.0
        if mode == 'chirp':
            rate = (25.0 - 1.0) / (dur - 3.0)
            lc_q[m_ex, 2] = 0.018 * np.sin(2.0 * np.pi * (1.0 * tr + 0.5 * rate * tr * tr))
        else:
            amp = 0.05 if kp_val > 150.0 else 0.10
            lc_q[m_ex, 2] = amp * np.array([1.0, 0.0, -1.0, 0.0])[(tr // 2.0).astype(int) % 4]
        q_sim = simulate_sea_2dof(
            t, lc_q[:, 2], lc_kp[:, 2], lc_kd[:, 2], t, 0.0,
            j_t, k_t, c_t, i_link, b_t, d_t, gravity_k=g_k,
        )
        rng = np.random.default_rng(seed)
        ls_q = np.zeros((n, 27), dtype=np.float64)
        ls_q[:, 2] = q_sim + rng.normal(0.0, 1e-4, n)
        return {
            'ls_t': t_ns, 'lc_t': t_ns, 'ls_q': ls_q,
            'ls_dq': np.zeros_like(ls_q), 'ls_tau': np.zeros_like(ls_q),
            'ls_mode': lc_mode.copy(),
            'lc_q': lc_q, 'lc_dq': np.zeros_like(lc_q), 'lc_tau': np.zeros_like(lc_q),
            'lc_kp': lc_kp, 'lc_kd': lc_kd, 'lc_mode': lc_mode,
        }

    ser_ch = prepare_joint_series(_build_sea_bag('chirp', 1), slot=2)
    ser_st200 = prepare_joint_series(_build_sea_bag('step', 2, 200.0, 5.0), slot=2)
    ser_st100 = prepare_joint_series(_build_sea_bag('step', 3, 100.0, 3.0), slot=2)
    fit = fit_hip_roll_sea(
        ser_ch, [ser_st200, ser_st100], i_link=i_link, gravity_k=g_k,
        onset_weight=1.0, n_boot=6, seed=0,
    )
    assert abs(fit['J_kg_m2'] - j_t) < 0.020
    assert abs(fit['k_nm_rad'] - k_t) < 200.0
    assert abs(fit['c_nms_rad'] - c_t) < 3.0
    assert abs(fit['b_link_nms_rad'] - b_t) < 2.0
    assert abs(fit['delay_ms'] - d_t) < 1.5
    assert fit['r2'] > 0.99


def test_imu_static_and_feet_calibration_recovery():
    """Recover known static attitude, gyro bias, and feet-based IMU mounting offset."""
    n = 2000
    rng = np.random.default_rng(42)
    roll_true, pitch_true = 1.25, -1.60
    q_bias = _imu_mount_quat(np.radians(roll_true), np.radians(pitch_true), 0.0)

    # Static IMU test.
    q_arr = np.tile(q_bias, (n, 1))
    # Accelerometer tilted +2.0 deg in pitch relative to quaternion.
    p_acc = np.radians(pitch_true + 2.0)
    r_acc = np.radians(roll_true)
    g_vec = np.array([
        -np.sin(p_acc), np.cos(p_acc) * np.sin(r_acc), np.cos(p_acc) * np.cos(r_acc),
    ]) * 9.81
    acc = np.tile(g_vec, (n, 1)) + rng.normal(0.0, 0.01, (n, 3))
    gyro = np.tile([0.002, -0.003, 0.001], (n, 1)) + rng.normal(0.0, 0.0005, (n, 3))
    rpy = np.tile(np.radians([roll_true, pitch_true, 0.0]), (n, 1))
    d_stat = {'ls_quat': q_arr, 'ls_acc': acc, 'ls_gyro': gyro, 'ls_rpy': rpy}
    res_s = fit_imu_static(d_stat, n_boot=40, seed=0)
    assert abs(res_s['quat_roll_deg'] - roll_true) < 0.05
    assert abs(res_s['quat_pitch_deg'] - pitch_true) < 0.05
    assert abs(res_s['quat_minus_acc_pitch_deg'] - (-2.0)) < 0.05
    assert abs(res_s['gyro_bias_rad_s'][1] - (-0.003)) < 0.0005

    # Feet calibration test at neutral pose (where FK imu_link is level).
    if os.path.exists(URDF_PATH):
        urdf = UrdfModel(URDF_PATH)
        joint_names = [j for j in urdf.joints if urdf.joints[j].joint_type == 'revolute'][:27]
        t_ns = (np.arange(n, dtype=np.int64) * 2_000_000)
        q_j = np.zeros((n, 27), dtype=np.float64)
        dq_j = np.zeros((n, 27), dtype=np.float64)
        tau_j = np.zeros((n, 27), dtype=np.float64)
        tau_j[:, [3, 9]] = -18.0  # knees loaded
        # Reported quaternion = true_imu(=identity at q=0) * R_bias.
        q_imu0 = urdf.frame_quat_wxyz({}, 'imu_link')
        q_rep = _quat_mul(q_imu0, q_bias)
        bag_f = {
            'ls_t': t_ns, 'ls_q': q_j, 'ls_dq': dq_j, 'ls_tau': tau_j,
            'ls_quat': np.tile(q_rep, (n, 1)),
            'ls_gyro': np.zeros((n, 3), dtype=np.float64),
        }
        res_f = fit_imu_feet({'A1': bag_f}, urdf, joint_names, stride=5, n_boot=30, seed=0)
        assert abs(res_f['roll_deg'] - roll_true) < 0.05
        assert abs(res_f['pitch_deg'] - pitch_true) < 0.05


def test_stops_and_ankles_recovery():
    """Recover ankle right-minus-left pitch residual and roll offset from synthetic pushes."""
    n = 5000
    t_ns = np.arange(n, dtype=np.int64) * 2_000_000
    t = t_ns * 1e-9
    q = np.zeros((n, 27), dtype=np.float64)
    # 5 pushes to pitch stops with roll=0, 5 pushes to roll stops with pitch=0.
    m_p = t < 5.0
    m_r = t >= 5.0
    q[m_p, 4] = -0.18 + 0.70 * np.sin(2.0 * np.pi * 1.0 * t[m_p])       # left pitch [-0.88, +0.52]
    q[m_p, 10] = q[m_p, 4] + 0.028  # right pitch +0.028 offset
    q[m_r, 5] = 0.30 * np.sin(2.0 * np.pi * 1.0 * t[m_r])                # left roll [-0.30, +0.30]
    q[m_r, 11] = q[m_r, 5] + 0.040                                       # right roll +0.040 offset
    q[:, 2] = np.linspace(-0.4, 3.178, n)                                # left hip roll upper stop
    mode = np.ones((n, 27), dtype=np.int64)
    d = {'ls_t': t_ns, 'ls_q': q, 'ls_mode': mode}
    table = [{'slot': i, 'name': f'j_{i}'} for i in range(27)]
    table[2]['name'] = 'left_hip_roll_joint'

    res = fit_stops_and_ankles(d, d, table, n_boot=40, seed=0)
    assert abs(res['ankles_right_minus_left']['pitch_mean_residual_rad'] - 0.028) < 1e-3
    assert abs(res['ankles_right_minus_left']['roll_mean_offset_rad'] - 0.040) < 1e-3
    assert abs(res['left_hip_roll_upper_stop_rad'] - 3.178) < 1e-3
    assert res['ankles_mode1_frac'] == 1.0


def test_determinism_rigid_step():
    """Running fit_rigid_step twice with the same seed gives identical results."""
    def _steps(tr):
        return 0.08 * np.array([1.0, 0.0, -1.0, 0.0])[(tr // 1.5).astype(int) % 4]

    bag = _make_synthetic_rigid_bag(
        slot=3, i_total=0.35, b_damp=1.5, c_fric=0.4, g0=0.0, g1=2.0,
        delay_ms=4.0, kp_val=100.0, kd_val=3.0, q_cmd_fn=_steps, seed=99,
    )
    ser = prepare_joint_series(bag, slot=3)
    segs = split_step_segments(ser['ts'], ser['q_cmd'], ser['phase_mask'])
    f1 = fit_rigid_step(ser, segs, i_link_urdf=0.31, n_boot=6, seed=7)
    f2 = fit_rigid_step(ser, segs, i_link_urdf=0.31, n_boot=6, seed=7)
    for key in ('I_kg_m2', 'I_ci', 'b_nms_rad', 'b_ci', 'c_nm', 'c_ci', 'delay_ms', 'delay_ci'):
        assert f1[key] == f2[key]

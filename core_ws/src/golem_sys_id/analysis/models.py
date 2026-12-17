"""Explicit physical identification models for the 2026-12-16 H1-2 SysID dataset."""

import numpy as np
from scipy import optimize, signal

from .phases import (
    HOLD_ARMS_SLOTS,
    align_cmd_to_state,
    check_commanded_slots,
    select_test_phase,
)

STATE_HZ = 500.0
CHIRP_BINS_HZ = np.arange(2.0, 25.0, 2.0)
H12_DRIVE_20HZ_REF = {'gain': 0.10, 'phase_deg': -86.0}
MOVING_THRESH = 0.02  # rad/s


def smooth_zero_phase(x: np.ndarray, n: int = 9) -> np.ndarray:
    """Apply a zero-phase double n-tap boxcar (triangular kernel) with edge padding."""
    x = np.asarray(x, dtype=np.float64)
    if n <= 1 or len(x) < n:
        return x.copy()
    k = np.ones(n, dtype=np.float64) / float(n)
    pad = n - 1
    xp = np.pad(x, (pad, pad), mode='edge')
    y = np.convolve(xp, k, mode='same')
    y = np.convolve(y, k, mode='same')
    return y[pad:-pad]


def fit_dq_lowpass(dq_num: np.ndarray, ls_dq: np.ndarray, dt: float) -> dict:
    """Fit a 1st-order low-pass filter y[k] = y[k-1] + a*(dq_num[k] - y[k-1]) to ls_dq."""
    dq_num = np.asarray(dq_num, dtype=np.float64)
    ls_dq = np.asarray(ls_dq, dtype=np.float64)
    var = float(np.var(ls_dq))
    if len(dq_num) < 20 or var < 1e-8:
        return {'fc_hz': float('nan'), 'tau_ms': float('nan'), 'r2': float('nan')}

    def _run(fc: float) -> np.ndarray:
        rc = 1.0 / (2.0 * np.pi * fc)
        alpha = dt / (rc + dt)
        return signal.lfilter(
            [alpha], [1.0, -(1.0 - alpha)], dq_num, zi=[ls_dq[0] * (1.0 - alpha)],
        )[0]

    def _loss(fc: float) -> float:
        diff = _run(fc) - ls_dq
        return float(np.mean(diff * diff))

    res = optimize.minimize_scalar(_loss, bounds=(3.0, 200.0), method='bounded')
    fc = float(res.x)
    y = _run(fc)
    r2 = 1.0 - float(np.var(y - ls_dq)) / var
    return {'fc_hz': fc, 'tau_ms': float(1000.0 / (2.0 * np.pi * fc)), 'r2': r2}


def prepare_joint_series(
    d: dict,
    slot: int,
    hold_slots: tuple = HOLD_ARMS_SLOTS,
) -> dict:
    """Build time-aligned state/command arrays, phase mask, and sensor diagnostics for slot."""
    t0 = int(d['ls_t'][0])
    ts = (d['ls_t'] - t0).astype(np.float64) * 1e-9
    tc = (d['lc_t'] - t0).astype(np.float64) * 1e-9
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else (1.0 / STATE_HZ)

    lc_phase, kp_test, kd_test = select_test_phase(
        tc, d['lc_mode'], d['lc_kp'], d['lc_kd'], d['lc_q'], slot, hold_slots=hold_slots,
    )
    unexpected = check_commanded_slots(
        d['lc_mode'], d['lc_kp'], d['lc_tau'], slot, allowed_extra=hold_slots,
    )

    idx0 = align_cmd_to_state(ts, tc, delay_s=0.0)
    phase_mask = lc_phase[idx0]
    q = d['ls_q'][:, slot].astype(np.float64)
    ls_dq = d['ls_dq'][:, slot].astype(np.float64)
    tau_est = d['ls_tau'][:, slot].astype(np.float64)

    # Differentiate raw position q with uniform sampling for zero-phase velocity/accel.
    q_s = smooth_zero_phase(q, 9)
    dq_q = np.gradient(q_s, dt)
    ddq_q = np.gradient(dq_q, dt)

    # Measure ls_dq low-pass cutoff and encoder unique-update rate during active phase.
    dq_num_raw = np.gradient(q, dt)
    if phase_mask.sum() > 100:
        lpf_info = fit_dq_lowpass(dq_num_raw[phase_mask], ls_dq[phase_mask], dt)
        moving = phase_mask[:-1] & (np.abs(ls_dq[:-1]) > 0.1)
        rep = float(np.mean(np.diff(q)[moving] == 0.0)) if moving.any() else 0.0
        q_pose_median = np.median(d['ls_q'][phase_mask], axis=0).astype(np.float64)
    else:
        lpf_info = {'fc_hz': float('nan'), 'tau_ms': float('nan'), 'r2': float('nan')}
        rep = 0.0
        q_pose_median = np.median(d['ls_q'], axis=0).astype(np.float64)

    return {
        'slot': int(slot),
        'ts': ts,
        'tc': tc,
        'dt': dt,
        'hz': 1.0 / dt,
        'q': q,
        'q_s': q_s,
        'ls_dq': ls_dq,
        'dq_q': dq_q,
        'ddq_q': ddq_q,
        'tau_est': tau_est,
        'tau_est_s': smooth_zero_phase(tau_est, 9),
        'q_cmd': d['lc_q'][idx0, slot].astype(np.float64),
        'dq_cmd': d['lc_dq'][idx0, slot].astype(np.float64),
        'tau_ff': d['lc_tau'][idx0, slot].astype(np.float64),
        'kp': d['lc_kp'][idx0, slot].astype(np.float64),
        'kd': d['lc_kd'][idx0, slot].astype(np.float64),
        'lc_q_slot': d['lc_q'][:, slot].astype(np.float64),
        'lc_dq_slot': d['lc_dq'][:, slot].astype(np.float64),
        'lc_tau_slot': d['lc_tau'][:, slot].astype(np.float64),
        'lc_kp_slot': d['lc_kp'][:, slot].astype(np.float64),
        'lc_kd_slot': d['lc_kd'][:, slot].astype(np.float64),
        'phase_mask': phase_mask,
        'kp_test': kp_test,
        'kd_test': kd_test,
        'unexpected_slots': unexpected,
        'q_pose_median': q_pose_median,
        'dq_lpf': lpf_info,
        'q_repeat_frac': rep,
        'q_update_hz': float((1.0 - rep) / dt),
    }


def compute_pd_torque(series: dict, delay_s: float = 0.0, use_ls_dq: bool = False) -> np.ndarray:
    """Compute motor-local PD torque at /lowstate times with /lowcmd delayed by delay_s."""
    idx = align_cmd_to_state(series['ts'], series['tc'], delay_s=delay_s)
    kp = series['lc_kp_slot'][idx]
    kd = series['lc_kd_slot'][idx]
    q_cmd = series['lc_q_slot'][idx]
    dq_cmd = series['lc_dq_slot'][idx]
    tau_ff = series['lc_tau_slot'][idx]
    dq_fb = series['ls_dq'] if use_ls_dq else series['dq_q']
    return kp * (q_cmd - series['q']) + kd * (dq_cmd - dq_fb) + tau_ff


def _ci5_95(samples: np.ndarray) -> list:
    """Return [5th, 95th] percentile as plain floats."""
    lo, hi = np.percentile(samples, [5.0, 95.0])
    return [float(lo), float(hi)]


def fit_tau_est_ratio(
    tau_pd: np.ndarray,
    tau_est: np.ndarray,
    groups: list,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Fit tau_est against PD-law torque (both affine ratio+offset and zero-intercept ratio)."""
    rows = np.concatenate(groups)
    x = np.asarray(tau_pd[rows], dtype=np.float64)
    y = np.asarray(tau_est[rows], dtype=np.float64)
    if len(x) < 10 or float(np.var(x)) < 1e-10:
        return {
            'ratio': float('nan'), 'ratio_ci': [float('nan'), float('nan')],
            'ratio_zero_int': float('nan'), 'ratio_zero_int_ci': [float('nan'), float('nan')],
            'offset_nm': float('nan'), 'offset_nm_ci': [float('nan'), float('nan')],
            'r2': float('nan'), 'residual_rms_nm': float('nan'), 'n_events': len(groups),
        }

    def _solve(xv: np.ndarray, yv: np.ndarray) -> tuple:
        design = np.c_[xv, np.ones(len(xv))]
        coef, *_ = np.linalg.lstsq(design, yv, rcond=None)
        denom = float(np.dot(xv, xv))
        r0 = float(np.dot(xv, yv) / denom) if denom > 1e-12 else float('nan')
        return float(coef[0]), float(coef[1]), r0

    slope, offset, r0 = _solve(x, y)
    pred = slope * x + offset
    resid = y - pred
    r2 = 1.0 - float(np.var(resid)) / max(float(np.var(y)), 1e-12)
    rms = float(np.sqrt(np.mean(resid * resid)))

    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 3), dtype=np.float64)
    ng = len(groups)
    for b in range(n_boot):
        pick = np.concatenate([groups[int(i)] for i in rng.integers(0, ng, ng)])
        boot[b] = _solve(tau_pd[pick], tau_est[pick])

    return {
        'ratio': slope,
        'ratio_ci': _ci5_95(boot[:, 0]),
        'offset_nm': offset,
        'offset_nm_ci': _ci5_95(boot[:, 1]),
        'ratio_zero_int': r0,
        'ratio_zero_int_ci': _ci5_95(boot[:, 2]),
        'r2': r2,
        'residual_rms_nm': rms,
        'n_events': int(ng),
    }


def _simulate_rigid_window(
    ts: np.ndarray,
    tc: np.ndarray,
    lc_q: np.ndarray,
    lc_dq: np.ndarray,
    lc_tau: np.ndarray,
    lc_kp: np.ndarray,
    lc_kd: np.ndarray,
    q0: float,
    dq0: float,
    q_ref: float,
    inertia: float,
    b_damp: float,
    c_fric: float,
    g0: float,
    g1: float,
    delay_ms: float,
    dt: float = 0.002,
    substeps: int = 2,
) -> np.ndarray:
    """Integrate 1-DOF rigid joint I*ddq + b*dq + c*sign(dq) + g0 + g1*(q-q_ref) = tau(t-d)."""
    t0, t1 = float(ts[0]), float(ts[-1])
    n = int(np.ceil((t1 - t0) / dt)) + 1
    tg = t0 + np.arange(n, dtype=np.float64) * dt
    t_del = tg - delay_ms * 1e-3
    ic = np.clip(np.searchsorted(tc, t_del, side='right') - 1, 0, len(tc) - 1)
    qc = lc_q[ic]
    dqc = lc_dq[ic]
    tff = lc_tau[ic]
    kpc = lc_kp[ic]
    kdc = lc_kd[ic]

    q = float(q0)
    dq = float(dq0)
    out = np.empty(n, dtype=np.float64)
    eff_sub = max(substeps, 4) if inertia < 0.02 else substeps
    h = dt / float(eff_sub)
    inv_i = 1.0 / inertia
    for i in range(n):
        out[i] = q
        qci, dqci, tffi, kpi, kdi = qc[i], dqc[i], tff[i], kpc[i], kdc[i]
        for _ in range(eff_sub):
            tau = kpi * (qci - q) + kdi * (dqci - dq) + tffi
            fric = c_fric * np.tanh(dq * 100.0) if c_fric > 0.0 else 0.0
            ddq = (tau - b_damp * dq - fric - g0 - g1 * (q - q_ref)) * inv_i
            dq += h * ddq
            if dq > 200.0:
                dq = 200.0
            elif dq < -200.0:
                dq = -200.0
            q += h * dq
    return np.interp(ts, tg, out)


def fit_rigid_step(
    series: dict,
    segments: list,
    i_link_urdf: float = 0.0,
    i_link_urdf_free: float = None,
    delay_ms_grid: np.ndarray = None,
    n_boot: int = 30,
    seed: int = 0,
    moving_thresh: float = MOVING_THRESH,
) -> dict:
    """
    Fit rigid-joint dynamics I*ddq + b*dq + c*sign(dq) + g0 + g1*(q-q_ref) = tau(t-d).

    Uses output-error time-domain simulation directly against raw unfiltered ls_q over
    each step transient (with 5x onset weighting on the first 40 ms after each edge to
    separate inertia I from actuation delay), searching delay_ms on a 2 ms grid with
    physical bounds I > 0, b >= 0, c >= 0.
    """
    if delay_ms_grid is None:
        delay_ms_grid = np.arange(0.0, 22.0, 2.0)

    if not segments:
        raise ValueError('No step segments provided to fit_rigid_step')

    ts = series['ts']
    tc = series['tc']
    q_raw = series['q']
    q_cmd = series['q_cmd']
    lc_q = series['lc_q_slot']
    lc_dq = series['lc_dq_slot']
    lc_tau = series['lc_tau_slot']
    lc_kp = series['lc_kp_slot']
    lc_kd = series['lc_kd_slot']
    kp_test = float(series['kp_test'])
    q_ref = float(np.median(q_raw[series['phase_mask']]))

    # Extract step transient windows (10 ms pre-edge to 400 ms post-edge) + onset weights.
    wins = []
    for seg in segments:
        edge = int(seg[0])
        s0 = max(0, edge - 5)
        s1 = min(int(seg[-1]) + 1, edge + 200)
        if s1 - s0 >= 30:
            dq_pre = float(np.median(series['dq_q'][max(0, edge - 10):edge + 1]))
            t_rel = ts[s0:s1] - ts[edge]
            # 5x weight on the first 40 ms after edge to sharply separate delay_ms and I.
            wt = np.where((t_rel >= -0.004) & (t_rel <= 0.040), 5.0, 1.0)
            wins.append((ts[s0:s1], q_raw[s0:s1], float(q_raw[s0]), dq_pre, s0, s1, wt))
    if not wins:
        raise ValueError('No valid step windows for fit_rigid_step')

    # Parameter scaling and physical bounds: [I, b, c, g0, g1].
    i_init = max(float(i_link_urdf) + 0.01, 0.015)
    scale = np.array([
        max(float(i_link_urdf), 0.01),
        max(kp_test * 0.02, 0.1),
        max(kp_test * 0.01, 0.05),
        max(kp_test * 0.05, 0.5),
        max(kp_test * 0.2, 1.0),
    ], dtype=np.float64)
    lo_p = np.array([0.001, 0.0, 0.0, -200.0, -200.0], dtype=np.float64)
    hi_p = np.array([5.0, 50.0, 20.0, 200.0, 200.0], dtype=np.float64)
    lo_u, hi_u = lo_p / scale, hi_p / scale
    u0 = np.clip(np.array([i_init, 0.5, 0.2, 0.0, 0.0]) / scale, lo_u + 1e-6, hi_u - 1e-6)

    def _resid_for(
        u: np.ndarray, d_ms: float, win_list: list, weighted: bool = True,
    ) -> np.ndarray:
        inertia, b_d, c_f, g0, g1 = [float(v) for v in (u * scale)]
        parts = []
        for ts_w, q_w, q0_w, dq0_w, _, _, wt in win_list:
            qp = _simulate_rigid_window(
                ts_w, tc, lc_q, lc_dq, lc_tau, lc_kp, lc_kd,
                q0_w, dq0_w, q_ref, inertia, b_d, c_f, g0, g1, d_ms,
            )
            diff = qp - q_w
            parts.append(diff * wt if weighted else diff)
        return np.concatenate(parts)

    # First estimate tau_est vs tau_pd delay (fast hardware bus-delay reference).
    rows_all = np.concatenate(segments)
    best_te_corr = -np.inf
    best_te_delay = 0.0
    for d_ms in delay_ms_grid:
        tau_raw = compute_pd_torque(series, delay_s=float(d_ms) * 1e-3, use_ls_dq=False)
        te = series['tau_est'][rows_all]
        tp = tau_raw[rows_all]
        if float(np.std(te)) > 1e-8 and float(np.std(tp)) > 1e-8:
            corr = float(np.corrcoef(tp, te)[0, 1])
            if corr > best_te_corr:
                best_te_corr = corr
                best_te_delay = float(d_ms)

    # Search discrete delay grid (every 2 ms) to find global minimum onset-weighted error.
    q_all_centered = np.concatenate([w[1] - w[2] for w in wins])
    q_var = max(float(np.var(q_all_centered)), 1e-12)
    best_cost = np.inf
    best_delay = best_te_delay
    best_sol = None
    delay_r2_curve = []
    warm = optimize.least_squares(
        _resid_for, u0, bounds=(lo_u, hi_u),
        args=(best_te_delay, wins, True), method='trf', max_nfev=50,
    )
    for d_ms in delay_ms_grid:
        sol = optimize.least_squares(
            _resid_for, warm.x, bounds=(lo_u, hi_u),
            args=(float(d_ms), wins, True), method='trf', max_nfev=35,
        )
        r_unw = _resid_for(sol.x, float(d_ms), wins, False)
        r2_d = 1.0 - float(np.var(r_unw)) / q_var
        delay_r2_curve.append([float(d_ms), float(r2_d)])
        cost = float(np.dot(sol.fun, sol.fun))
        if cost < best_cost:
            best_cost = cost
            best_delay = float(d_ms)
            best_sol = sol

    # Final polish at optimal delay.
    best_sol = optimize.least_squares(
        _resid_for, best_sol.x, bounds=(lo_u, hi_u),
        args=(best_delay, wins, True), method='trf', max_nfev=80,
    )
    opt_p = best_sol.x * scale
    best_r = _resid_for(best_sol.x, best_delay, wins, False)
    best_r2 = 1.0 - float(np.var(best_r)) / q_var
    best_rms_rad = float(np.sqrt(np.mean(best_r * best_r)))

    # Build full simulated trace over step segments for plotting.
    q_pred_full = np.full(len(ts), np.nan, dtype=np.float64)
    for ts_w, _, q0_w, dq0_w, s0, s1, _ in wins:
        q_pred_full[s0:s1] = _simulate_rigid_window(
            ts_w, tc, lc_q, lc_dq, lc_tau, lc_kp, lc_kd,
            q0_w, dq0_w, q_ref,
            float(opt_p[0]), float(opt_p[1]), float(opt_p[2]),
            float(opt_p[3]), float(opt_p[4]), best_delay,
        )

    # Step response metrics: overshoot, 2% settling time, 2% onset delay.
    onset_delays = []
    overshoots = []
    settling_s = []
    for seg in segments:
        s0 = int(seg[0])
        size = float(q_cmd[s0] - q_raw[s0])
        if abs(size) < 1e-3:
            continue
        travel = (q_raw[seg] - q_raw[s0]) / size
        overshoots.append(float(max(travel.max() - 1.0, 0.0)))
        outside = np.abs(travel - 1.0) > 0.02
        if not outside[-1]:
            last = int(np.flatnonzero(outside)[-1]) + 1 if outside.any() else 0
            settling_s.append(float(ts[seg[last]] - ts[s0]) if last < len(seg) else float('nan'))
        moved = np.flatnonzero(travel >= 0.02)
        if len(moved) > 0:
            onset_delays.append(float((ts[seg[int(moved[0])]] - ts[s0]) * 1e3))

    # Event-level bootstrap over whole step windows.
    rng = np.random.default_rng(seed)
    ng = len(wins)
    nb = min(int(n_boot), 30)
    boot_p = np.empty((nb, 5), dtype=np.float64)
    boot_delay = np.empty(nb, dtype=np.float64)
    local_delays = [
        float(d) for d in delay_ms_grid if abs(float(d) - best_delay) <= 2.0
    ] or [best_delay]
    for b in range(nb):
        chosen = rng.integers(0, ng, ng)
        w_pick = [wins[int(i)] for i in chosen]
        # Evaluate delay locally at opt_p (3 fast forward evals), then refit params.
        b_d = min(
            local_delays,
            key=lambda d_c: float(np.dot(
                _resid_for(best_sol.x, d_c, w_pick, True),
                _resid_for(best_sol.x, d_c, w_pick, True),
            )),
        )
        sb = optimize.least_squares(
            _resid_for, best_sol.x, bounds=(lo_u, hi_u),
            args=(b_d, w_pick, True), method='trf', max_nfev=25,
        )
        boot_p[b] = sb.x * scale
        boot_delay[b] = b_d

    # Tau_est vs PD-law torque at tau_est-aligned delay.
    tau_pd_te = compute_pd_torque(series, delay_s=best_te_delay * 1e-3, use_ls_dq=True)
    tau_est_fit = fit_tau_est_ratio(
        tau_pd_te, series['tau_est'], segments, n_boot=max(n_boot, 100), seed=seed,
    )

    inertia = float(opt_p[0])
    armature = inertia - float(i_link_urdf)
    armature_boot = boot_p[:, 0] - float(i_link_urdf)
    if i_link_urdf_free is None:
        i_link_urdf_free = float(i_link_urdf)
    armature_free = inertia - float(i_link_urdf_free)
    armature_free_boot = boot_p[:, 0] - float(i_link_urdf_free)

    _ = moving_thresh
    return {
        'I_kg_m2': inertia,
        'I_ci': _ci5_95(boot_p[:, 0]),
        'I_link_urdf_kg_m2': float(i_link_urdf),
        'I_link_urdf_free_kg_m2': float(i_link_urdf_free),
        'armature_kg_m2': armature,
        'armature_ci': _ci5_95(armature_boot),
        'armature_free_base_kg_m2': armature_free,
        'armature_free_base_ci': _ci5_95(armature_free_boot),
        'b_nms_rad': float(opt_p[1]),
        'b_ci': _ci5_95(boot_p[:, 1]),
        'c_nm': float(opt_p[2]),
        'c_ci': _ci5_95(boot_p[:, 2]),
        'g0_nm': float(opt_p[3]),
        'g0_ci': _ci5_95(boot_p[:, 3]),
        'g1_nm_rad': float(opt_p[4]),
        'g1_ci': _ci5_95(boot_p[:, 4]),
        'delay_ms': best_delay,
        'delay_ci': _ci5_95(boot_delay),
        'delay_tau_est_ms': best_te_delay,
        'delay_onset_2pct_ms': float(np.median(onset_delays)) if onset_delays else float('nan'),
        'r2': float(best_r2),
        'residual_rms_rad': float(best_rms_rad),
        'n_events': int(ng),
        'n_samples': int(len(best_r)),
        'kp': kp_test,
        'kd': float(series['kd_test']),
        'overshoot_median': float(np.median(overshoots)) if overshoots else float('nan'),
        'settling_2pct_s_median': float(np.median(settling_s)) if settling_s else float('nan'),
        'tau_est_fit': tau_est_fit,
        'dq_lpf': series['dq_lpf'],
        'q_update_hz': float(series['q_update_hz']),
        'delay_r2_curve': delay_r2_curve,
        '_trace': {
            'q_pred': q_pred_full,
            'tau_pd': smooth_zero_phase(tau_pd_te, 5),
        },
    }


def fit_rigid_sweep(
    run_list: list,
    bin_width_rad: float = 0.02,
    min_per_dir: int = 10,
    delay_s: float = 0.004,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """
    Fit Coulomb friction c and viscous damping b from multi-speed sweeps.

    run_list: list of (nominal_speed_rad_s, series, leg_mask, bag_name).
    In each 0.02 rad angle bin, 0.5 * (mean(tau_up) - mean(tau_down)) cancels gravity
    and equals c + b * v. Pools bins across speeds with stratified bootstrap CIs.
    """
    per_speed = []
    bin_v = []
    bin_half = []
    bin_speed_idx = []
    tau_pd_list = []
    tau_est_list = []
    tau_groups = []
    offset = 0

    for s_idx, (nom_v, series, leg_mask, bag_name) in enumerate(run_list):
        idx = np.flatnonzero(leg_mask)
        if len(idx) < 2 * min_per_dir:
            continue
        tau_pd = compute_pd_torque(series, delay_s=delay_s, use_ls_dq=False)
        q = series['q'][idx]
        dq = series['dq_q'][idx]
        dq_cmd = np.gradient(series['q_cmd'], series['ts'])[idx]
        tp = tau_pd[idx]
        te = series['tau_est'][idx]

        # All samples in leg_mask are already trimmed interior constant-speed sweep legs.
        # Split up vs down by commanded sweep direction so stick-slip ripples do not drop bins.
        q_bins = np.round(q / bin_width_rad).astype(np.int64)
        diffs = []
        vs = []
        for b in np.unique(q_bins):
            m_up = (q_bins == b) & (dq_cmd > 0.0)
            m_dn = (q_bins == b) & (dq_cmd < 0.0)
            if m_up.sum() >= min_per_dir and m_dn.sum() >= min_per_dir:
                hd = 0.5 * (float(np.mean(tp[m_up])) - float(np.mean(tp[m_dn])))
                vm = 0.5 * (
                    float(np.mean(np.abs(dq[m_up]))) + float(np.mean(np.abs(dq[m_dn])))
                )
                diffs.append(hd)
                vs.append(vm)
                bin_v.append(vm)
                bin_half.append(hd)
                bin_speed_idx.append(s_idx)

        if diffs:
            per_speed.append({
                'bag': bag_name,
                'nominal_speed_rad_s': float(nom_v),
                'measured_speed_rad_s': float(np.median(vs)),
                'n_bins': int(len(diffs)),
                'c_plus_bv_median_nm': float(np.median(diffs)),
                'c_plus_bv_iqr_nm': [
                    float(np.percentile(diffs, 25.0)),
                    float(np.percentile(diffs, 75.0)),
                ],
            })
        tau_pd_list.append(tp)
        tau_est_list.append(te)
        tau_groups.append(np.arange(offset, offset + len(tp), dtype=np.int64))
        offset += len(tp)

    if len(per_speed) < 2 or len(bin_v) < 4:
        raise ValueError(
            f'Insufficient sweep speeds/bins ({len(per_speed)} speeds, {len(bin_v)} bins)'
        )

    v_arr = np.asarray(bin_v, dtype=np.float64)
    y_arr = np.asarray(bin_half, dtype=np.float64)
    s_arr = np.asarray(bin_speed_idx, dtype=np.int64)

    design = np.c_[np.ones(len(v_arr)), v_arr]
    coef, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    c_val, b_val = float(coef[0]), float(coef[1])
    pred = design @ coef
    resid = y_arr - pred
    r2 = 1.0 - float(np.var(resid)) / max(float(np.var(y_arr)), 1e-12)
    rms = float(np.sqrt(np.mean(resid * resid)))

    # Stratified bootstrap over angle bins within each speed run.
    rng = np.random.default_rng(seed)
    unique_speeds = np.unique(s_arr)
    speed_indices = [np.flatnonzero(s_arr == s) for s in unique_speeds]
    boot = np.empty((n_boot, 2), dtype=np.float64)
    for k in range(n_boot):
        pick = np.concatenate([
            si[rng.integers(0, len(si), len(si))] for si in speed_indices
        ])
        cb, *_ = np.linalg.lstsq(design[pick], y_arr[pick], rcond=None)
        boot[k] = cb

    tau_est_fit = None
    if tau_pd_list:
        tp_all = np.concatenate(tau_pd_list)
        te_all = np.concatenate(tau_est_list)
        # Split into ~1 s blocks for bootstrap if only 3 runs.
        blocks = []
        blk = int(STATE_HZ)
        for i in range(0, len(tp_all) - blk, blk):
            blocks.append(np.arange(i, i + blk, dtype=np.int64))
        if len(blocks) >= 3:
            tau_est_fit = fit_tau_est_ratio(tp_all, te_all, blocks, n_boot=n_boot, seed=seed)

    return {
        'c_nm': c_val,
        'c_ci': _ci5_95(boot[:, 0]),
        'b_nms_rad': b_val,
        'b_ci': _ci5_95(boot[:, 1]),
        'r2': float(r2),
        'residual_rms_nm': float(rms),
        'n_events': int(len(v_arr)),
        'n_speeds': int(len(per_speed)),
        'per_speed': per_speed,
        'tau_est_fit': tau_est_fit,
        '_bins': {'v': v_arr.tolist(), 'half_diff': y_arr.tolist()},
    }


def simulate_sea_2dof(
    tc: np.ndarray,
    q_cmd: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    ts: np.ndarray,
    q0: float,
    j_rotor: float,
    k_spring: float,
    c_spring: float,
    i_link: float,
    b_link: float,
    delay_ms: float,
    c_link: float = 0.0,
    gravity_k: float = 0.0,
    effort_limit: float = 200.0,
    dt: float = 0.002,
    substeps: int = 4,
) -> np.ndarray:
    """
    Simulate the 2-DOF series-elastic actuator (rotor + spring/damper + rigid link).

    Matches golem_robocasa/h12_drive.py and LMG evals/mujoco/drive.py SeriesDrive:
    encoder reports the rotor angle th, torque command is delayed by delay_ms, and
    the rotor-spring pair is integrated with substeps inside each dt physics step.
    """
    n = int(np.ceil(ts[-1] / dt)) + 1
    t_sim = np.arange(n, dtype=np.float64) * dt
    ic = np.clip(np.searchsorted(tc, t_sim - delay_ms * 1e-3, side='right') - 1, 0, len(tc) - 1)
    q_c = q_cmd[ic]
    kp_c = kp[ic]
    kd_c = kd[ic]

    h = dt / float(substeps)
    th = float(q0)
    dth = 0.0
    ql = float(q0)
    dql = 0.0
    th_out = np.empty(n, dtype=np.float64)

    for i in range(n):
        th_out[i] = th
        qc_i = q_c[i]
        kp_i = kp_c[i]
        kd_i = kd_c[i]
        for _ in range(substeps):
            tau_m = kp_i * (qc_i - th) - kd_i * dth
            if tau_m > effort_limit:
                tau_m = effort_limit
            elif tau_m < -effort_limit:
                tau_m = -effort_limit
            tau_s = k_spring * (th - ql) + c_spring * (dth - dql)
            ddth = (tau_m - tau_s) / j_rotor
            dth += h * ddth
            th += h * dth
            # Link equation: I_link * ddq = tau_s - b_link*dq - c_link*tanh(dq/0.02) - g_k*(q - q0)
            fric = c_link * np.tanh(dql / 0.02) if c_link > 0.0 else 0.0
            ddql = (tau_s - b_link * dql - fric - gravity_k * (ql - q0)) / i_link
            dql += h * ddql
            ql += h * dql
    return np.interp(ts, t_sim, th_out)


def chirp_frequency_response(
    ts: np.ndarray,
    tc: np.ndarray,
    q_cmd: np.ndarray,
    q: np.ndarray,
    phase_mask: np.ndarray,
    bins_hz: np.ndarray = CHIRP_BINS_HZ,
) -> np.ndarray:
    """Compute complex frequency response H(f) = q / q_cmd at bins_hz via Welch CSD."""
    m = phase_mask
    tu = np.arange(ts[m][0], ts[m][-1], 1.0 / STATE_HZ)
    u = np.interp(tu, tc, q_cmd)
    y = np.interp(tu, ts, q)
    u = u - np.mean(u)
    y = y - np.mean(y)
    f, puy = signal.csd(u, y, STATE_HZ, nperseg=1024)
    _, puu = signal.welch(u, STATE_HZ, nperseg=1024)
    h = puy / np.maximum(puu, 1e-18)
    return np.array([
        complex(np.interp(b, f, h.real), np.interp(b, f, h.imag)) for b in bins_hz
    ])


def _extract_step_onset_mask(ts: np.ndarray, tc: np.ndarray, q_cmd: np.ndarray,
                             phase_mask: np.ndarray, onset_s: float = 0.03) -> tuple:
    """Return (amp, onset_mask) for a step series, matching LMG hung_fit.py."""
    m = phase_mask
    amp = max(float(np.ptp(np.interp(ts[m], tc, q_cmd))) / 2.0, 1e-3)
    # Only edges inside the test phase window.
    t_lo, t_hi = float(ts[m][0]), float(ts[m][-1])
    edges = tc[1:][np.abs(np.diff(q_cmd)) > 0.2 * amp]
    edges = edges[(edges >= t_lo) & (edges <= t_hi)]
    w = np.zeros(len(ts), dtype=bool)
    for t0 in edges:
        w |= (ts >= t0 - 0.004) & (ts < t0 + onset_s)
    return amp, w, edges


def _sea_discrete_ab(
    kp: float,
    kd: float,
    j_rotor: float,
    k_spring: float,
    c_spring: float,
    i_link: float,
    b_link: float,
    gravity_k: float = 0.0,
    dt: float = 0.002,
) -> tuple:
    """Return exact ZOH discrete-time (Ad, Bd) for 2-DOF SEA state [th, dth, ql, dql]."""
    from scipy.linalg import expm

    a_mat = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [-(kp + k_spring) / j_rotor, -(kd + c_spring) / j_rotor,
         k_spring / j_rotor, c_spring / j_rotor],
        [0.0, 0.0, 0.0, 1.0],
        [k_spring / i_link, c_spring / i_link,
         -(k_spring + gravity_k) / i_link, -(b_link + c_spring) / i_link],
    ], dtype=np.float64)
    b_vec = np.array([0.0, kp / j_rotor, 0.0, 0.0], dtype=np.float64)
    aug = np.zeros((5, 5), dtype=np.float64)
    aug[:4, :4] = a_mat * dt
    aug[:4, 4] = b_vec * dt
    e_aug = expm(aug)
    return e_aug[:4, :4], e_aug[:4, 4]


def sea_bode_response(
    freqs_hz: np.ndarray,
    kp: float,
    kd: float,
    j_rotor: float,
    k_spring: float,
    c_spring: float,
    i_link: float,
    b_link: float,
    delay_ms: float,
    gravity_k: float = 0.0,
    dt: float = 0.002,
) -> np.ndarray:
    """Return exact 500 Hz ZOH discrete-time transfer function H(e^{jw*dt}) = theta / q_cmd."""
    ad, bd = _sea_discrete_ab(kp, kd, j_rotor, k_spring, c_spring, i_link, b_link, gravity_k, dt)
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * freqs
    z = np.exp(1j * w * dt)
    eye4 = np.eye(4, dtype=np.complex128)
    mats = z[:, None, None] * eye4[None, :, :] - ad[None, :, :]
    rhs = np.broadcast_to(bd.astype(np.complex128), (len(freqs), 4))
    sol = np.linalg.solve(mats, rhs[..., None])[..., 0]
    return sol[:, 0] * np.exp(-1j * w * (delay_ms * 1e-3))


def _sea_unit_step_response(
    t_rel: np.ndarray,
    kp: float,
    kd: float,
    j_rotor: float,
    k_spring: float,
    c_spring: float,
    i_link: float,
    b_link: float,
    delay_ms: float,
    gravity_k: float = 0.0,
    dt: float = 0.002,
) -> np.ndarray:
    """Compute exact 2-DOF SEA unit-step response on t_rel >= 0 via discrete state-space."""
    t_max = float(np.max(t_rel)) + 0.01
    n = max(2, int(np.ceil(t_max / dt)) + 1)
    ad, bd = _sea_discrete_ab(kp, kd, j_rotor, k_spring, c_spring, i_link, b_link, gravity_k, dt)

    th = np.zeros(n, dtype=np.float64)
    x = np.zeros(4, dtype=np.float64)
    for i in range(1, n):
        x = ad @ x + bd
        th[i] = x[0]

    t_grid = np.arange(n, dtype=np.float64) * dt
    t_shifted = np.asarray(t_rel, dtype=np.float64) - delay_ms * 1e-3
    return np.interp(t_shifted, t_grid, th, left=0.0)


def fit_hip_roll_sea(
    chirp_series: dict,
    step_series_list: list,
    i_link: float,
    gravity_k: float = 0.0,
    onset_weight: float = 1.0,
    n_boot: int = 24,
    seed: int = 0,
) -> dict:
    """
    Jointly fit hip-roll SEA (J, k, c, b_link, delay_ms) to chirp + step runs.

    Matches LMG hung_fit.py's objective:
    - chirp: weighted log-complex frequency response error in 2-24 Hz (16-24 Hz x4);
    - step: waveform RMS / amplitude + onset_weight * onset RMS / amplitude (first 30 ms).
    Uses exact closed-form Bode response and exact discrete state-space step integration
    with normalized bounded nonlinear least squares (fast and well-conditioned), then
    verifies on full 2-DOF time-domain simulation.
    """
    h_robot = chirp_frequency_response(
        chirp_series['ts'], chirp_series['tc'],
        chirp_series['lc_q_slot'], chirp_series['q'], chirp_series['phase_mask'],
    )
    w_bins = np.where((CHIRP_BINS_HZ >= 16.0) & (CHIRP_BINS_HZ <= 24.0), 4.0, 1.0)
    kp_ch = float(chirp_series['kp_test'])
    kd_ch = float(chirp_series['kd_test'])

    # Extract individual step-hold windows (t_rel in [0, 0.5 s]) normalized by step delta.
    step_windows = []
    trimmed_steps = []
    for st in step_series_list:
        m = st['phase_mask']
        t0_tr = max(float(st['ts'][0]), float(st['ts'][m][0]) - 0.5)
        t1_tr = min(float(st['ts'][-1]), float(st['ts'][m][-1]) + 0.2)
        ms = (st['ts'] >= t0_tr) & (st['ts'] <= t1_tr)
        mc = (st['tc'] >= t0_tr - 0.1) & (st['tc'] <= t1_tr + 0.1)
        ts_t = st['ts'][ms] - t0_tr
        tc_t = st['tc'][mc] - t0_tr
        q_t = st['q'][ms]
        pm_t = m[ms]
        qc_t = st['lc_q_slot'][mc]
        kp_t = st['lc_kp_slot'][mc]
        kd_t = st['lc_kd_slot'][mc]
        amp, onset_m, edges = _extract_step_onset_mask(ts_t, tc_t, qc_t, pm_t)
        trimmed_steps.append({
            'ts': ts_t, 'tc': tc_t, 'q': q_t, 'phase_mask': pm_t,
            'q_cmd': qc_t, 'kp': kp_t, 'kd': kd_t,
            'q0': float(np.median(q_t[:50])), 'amp': amp,
            'onset_mask': onset_m, 'edges': edges,
            'kp_val': float(st['kp_test']), 'kd_val': float(st['kd_test']),
        })
        # Extract each individual step response relative to pre-step baseline.
        for e_idx, t_edge in enumerate(edges):
            t_next = float(edges[e_idx + 1]) if e_idx + 1 < len(edges) else float(ts_t[pm_t][-1])
            dur = min(0.50, t_next - float(t_edge) - 0.01)
            if dur < 0.15:
                continue
            pre = (ts_t >= t_edge - 0.05) & (ts_t < t_edge)
            seg = (ts_t >= t_edge) & (ts_t <= t_edge + dur)
            if pre.sum() < 5 or seg.sum() < 30:
                continue
            q_pre = float(np.median(q_t[pre]))
            qc_pre = float(np.interp(t_edge - 0.004, tc_t, qc_t))
            qc_post = float(np.interp(t_edge + 0.010, tc_t, qc_t))
            delta = qc_post - qc_pre
            if abs(delta) < 0.01:
                continue
            t_rel = ts_t[seg] - float(t_edge)
            y_norm = (q_t[seg] - q_pre) / delta
            step_windows.append({
                'kp': float(st['kp_test']),
                'kd': float(st['kd_test']),
                't_rel': t_rel,
                'y_norm': y_norm,
                'onset_mask': t_rel < 0.03,
                'step_bag_idx': len(trimmed_steps) - 1,
            })

    # Normalize optimization vector u = params / scale so all axes are O(1).
    scales = np.array([0.08, 2000.0, 10.0, 5.0, 10.0], dtype=np.float64)
    lo_p = np.array([0.01, 400.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hi_p = np.array([0.40, 10000.0, 120.0, 40.0, 30.0], dtype=np.float64)
    lo_u, hi_u = lo_p / scales, hi_p / scales

    # Precompute chirp FFT on uniform 500 Hz grid so Welch CSD leakage cancels identically.
    m_ch = chirp_series['phase_mask']
    tu_ch = np.arange(chirp_series['ts'][m_ch][0], chirp_series['ts'][m_ch][-1], 1.0 / STATE_HZ)
    u_ch = np.interp(tu_ch, chirp_series['tc'], chirp_series['lc_q_slot'])
    u_ch = u_ch - np.mean(u_ch)
    n_fft = int(2 ** np.ceil(np.log2(len(u_ch) + 1024)))
    u_fft = np.fft.rfft(u_ch, n=n_fft)
    f_fft = np.fft.rfftfreq(n_fft, 1.0 / STATE_HZ)
    _, puu_ch = signal.welch(u_ch, STATE_HZ, nperseg=1024)
    puu_ch = np.maximum(puu_ch, 1e-18)

    def _sim_chirp_bode(j_r, k_s, c_s, b_l, d_ms) -> np.ndarray:
        h_all = sea_bode_response(
            f_fft, kp_ch, kd_ch, j_r, k_s, c_s, i_link, b_l, d_ms, gravity_k,
        )
        y_sim = np.fft.irfft(u_fft * h_all, n=n_fft)[:len(u_ch)]
        f_w, puy = signal.csd(u_ch, y_sim, STATE_HZ, nperseg=1024)
        h_w = puy / puu_ch
        return np.array([
            complex(np.interp(b, f_w, h_w.real), np.interp(b, f_w, h_w.imag))
            for b in CHIRP_BINS_HZ
        ])

    def _residual_vec(u: np.ndarray, bin_w: np.ndarray, win_weights: np.ndarray) -> np.ndarray:
        j_r, k_s, c_s, b_l, d_ms = [float(v) for v in (u * scales)]
        h_sim = _sim_chirp_bode(j_r, k_s, c_s, b_l, d_ms)
        lr = np.log(h_sim / h_robot)
        w_norm = np.sqrt(bin_w / max(float(np.sum(bin_w)), 1e-12))
        res_parts = [w_norm * lr.real, w_norm * lr.imag]

        # Group step windows by (kp, kd) to evaluate each unit-step response once.
        if step_windows:
            cache = {}
            n_w = float(np.sum(win_weights))
            if n_w > 0.0:
                for idx_w, sw in enumerate(step_windows):
                    wt = float(win_weights[idx_w])
                    if wt <= 0.0:
                        continue
                    key = (sw['kp'], sw['kd'])
                    if key not in cache:
                        cache[key] = _sea_unit_step_response(
                            sw['t_rel'], sw['kp'], sw['kd'],
                            j_r, k_s, c_s, i_link, b_l, d_ms, gravity_k,
                        )
                    pred = cache[key]
                    if len(pred) != len(sw['t_rel']):
                        pred = _sea_unit_step_response(
                            sw['t_rel'], sw['kp'], sw['kd'],
                            j_r, k_s, c_s, i_link, b_l, d_ms, gravity_k,
                        )
                    diff = pred - sw['y_norm']
                    # Weight whole waveform and onset so onset SNR matches chirp Bode.
                    s_wf = 4.0 * np.sqrt(wt / (n_w * len(diff)))
                    res_parts.append(diff * s_wf)
                    if onset_weight > 0.0 and sw['onset_mask'].any():
                        d_on = diff[sw['onset_mask']]
                        s_on = 10.0 * np.sqrt(onset_weight * wt / (n_w * len(d_on)))
                        res_parts.append(d_on * s_on)
        return np.concatenate(res_parts)

    win_w_ones = np.ones(len(step_windows), dtype=np.float64)

    # Fast coarse grid over (J, k, c, delay_ms) to avoid local minima.
    best_cost = np.inf
    best_u = np.array([1.0, 1.0, 1.0, 0.6, 0.8], dtype=np.float64)
    for j_r in (0.04, 0.08, 0.14):
        for k_s in (1200.0, 2000.0, 3500.0):
            for c_s in (5.0, 15.0, 30.0):
                for d_ms in (4.0, 8.0, 14.0, 20.0):
                    u = np.array([j_r, k_s, c_s, 3.0, d_ms], dtype=np.float64) / scales
                    r = _residual_vec(u, w_bins, win_w_ones)
                    cost = float(np.dot(r, r))
                    if cost < best_cost:
                        best_cost = cost
                        best_u = u

    sol = optimize.least_squares(
        _residual_vec, best_u, bounds=(lo_u, hi_u),
        args=(w_bins, win_w_ones), method='trf', max_nfev=300,
    )
    opt_p = sol.x * scales
    j_opt, k_opt, c_opt, b_opt, d_opt = [float(v) for v in opt_p]

    # Full time-domain verification on trimmed step bags and chirp Bode.
    h_sim = sea_bode_response(
        CHIRP_BINS_HZ, kp_ch, kd_ch, j_opt, k_opt, c_opt, i_link, b_opt, d_opt, gravity_k,
    )
    lr = np.log(h_sim / h_robot)
    chirp_err = float(np.sum(w_bins * (lr.real ** 2 + lr.imag ** 2)) / np.sum(w_bins))

    step_errs = []
    onset_errs = []
    sim_steps = []
    for st in trimmed_steps:
        q_st = simulate_sea_2dof(
            st['tc'], st['q_cmd'], st['kp'], st['kd'], st['ts'], st['q0'],
            j_opt, k_opt, c_opt, i_link, b_opt, d_opt, gravity_k=gravity_k,
        )
        sim_steps.append(q_st)
        ms = st['phase_mask']
        step_errs.append(float(np.sqrt(np.mean((q_st[ms] - st['q'][ms]) ** 2)) / st['amp']))
        om = st['onset_mask']
        onset_errs.append(
            float(np.sqrt(np.mean((q_st[om] - st['q'][om]) ** 2)) / st['amp']) if om.any() else 0.0
        )

    total = float(np.mean([chirp_err] + step_errs))
    if onset_weight > 0.0 and onset_errs:
        total += onset_weight * float(np.mean(onset_errs))

    st0 = trimmed_steps[0]
    m0 = st0['phase_mask']
    resid0 = st0['q'][m0] - sim_steps[0][m0]
    r2_step = 1.0 - float(np.var(resid0)) / max(float(np.var(st0['q'][m0])), 1e-12)
    rms_step = float(np.sqrt(np.mean(resid0 * resid0)))

    i20 = int(np.argmin(np.abs(CHIRP_BINS_HZ - 20.0)))
    rob_20 = [float(abs(h_robot[i20])), float(np.degrees(np.angle(h_robot[i20])))]
    sim_20 = [float(abs(h_sim[i20])), float(np.degrees(np.angle(h_sim[i20])))]
    h_h12 = sea_bode_response(
        CHIRP_BINS_HZ, kp_ch, kd_ch, 0.08, 2000.0, 10.0, i_link, 10.0, 4.0, gravity_k,
    )
    h12_20 = [float(abs(h_h12[i20])), float(np.degrees(np.angle(h_h12[i20])))]

    # Fast bootstrap over chirp frequency bins and individual step windows.
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 5), dtype=np.float64)
    n_bins = len(CHIRP_BINS_HZ)
    n_sw = len(step_windows)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_bins, n_bins), minlength=n_bins).astype(np.float64)
        wb = w_bins * counts
        if wb.sum() <= 0.0:
            wb = w_bins
        if n_sw > 0:
            ww = np.bincount(rng.integers(0, n_sw, n_sw), minlength=n_sw).astype(np.float64)
        else:
            ww = win_w_ones
        sb = optimize.least_squares(
            _residual_vec, sol.x, bounds=(lo_u, hi_u),
            args=(wb, ww), method='trf', max_nfev=80,
        )
        boot[b] = sb.x * scales

    j_eff = (j_opt * i_link) / (j_opt + i_link)
    f_res_hz = float(np.sqrt(k_opt / j_eff) / (2.0 * np.pi))

    return {
        'J_kg_m2': j_opt,
        'J_ci': _ci5_95(boot[:, 0]),
        'k_nm_rad': k_opt,
        'k_ci': _ci5_95(boot[:, 1]),
        'c_nms_rad': c_opt,
        'c_ci': _ci5_95(boot[:, 2]),
        'b_link_nms_rad': b_opt,
        'b_link_ci': _ci5_95(boot[:, 3]),
        'delay_ms': d_opt,
        'delay_ci': _ci5_95(boot[:, 4]),
        'I_link_kg_m2': float(i_link),
        'f_resonance_hz': f_res_hz,
        'loss': float(total),
        'chirp_log_err': float(chirp_err),
        'step_norm_rms': [float(v) for v in step_errs],
        'step_onset_norm_rms': [float(v) for v in onset_errs],
        'r2': float(r2_step),
        'residual_rms_rad': float(rms_step),
        'n_events': int(len(step_windows) + len(CHIRP_BINS_HZ)),
        'robot_20Hz': {'gain': rob_20[0], 'phase_deg': rob_20[1]},
        'model_20Hz': {'gain': sim_20[0], 'phase_deg': sim_20[1]},
        'h12_drive_sim_20Hz': {'gain': h12_20[0], 'phase_deg': h12_20[1]},
        'h12_drive_ref_20Hz': dict(H12_DRIVE_20HZ_REF),
        'bode_bins_hz': CHIRP_BINS_HZ.tolist(),
        'bode_robot_gain': [float(abs(h)) for h in h_robot],
        'bode_robot_phase_deg': [float(np.degrees(np.angle(h))) for h in h_robot],
        'bode_model_gain': [float(abs(h)) for h in h_sim],
        'bode_model_phase_deg': [float(np.degrees(np.angle(h))) for h in h_sim],
        'bode_h12_drive_gain': [float(abs(h)) for h in h_h12],
        'bode_h12_drive_phase_deg': [float(np.degrees(np.angle(h))) for h in h_h12],
        '_step0_trace': {
            'ts': st0['ts'],
            'q_robot': st0['q'],
            'q_sim': sim_steps[0],
            'q_cmd': np.interp(st0['ts'], st0['tc'], st0['q_cmd']),
            'edges': st0['edges'],
        },
    }


def fit_ankle_linkage(
    series: dict,
    segments: list,
    foot_inertia_urdf: float,
    delay_ms_grid: np.ndarray = None,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Fit ankle step response and explicitly flag that URDF inertia holds only the foot."""
    base = fit_rigid_step(
        series, segments, i_link_urdf=foot_inertia_urdf,
        delay_ms_grid=delay_ms_grid, n_boot=n_boot, seed=seed,
    )
    base['is_ankle_linkage'] = True
    base['urdf_foot_only_flag'] = (
        'URDF holds only the foot link inertia; armature_kg_m2 here is the total '
        'linkage-reflected motor and pushrod inertia seen at the PR joint.'
    )
    base['I_foot_urdf_kg_m2'] = float(foot_inertia_urdf)
    base['I_reflected_linkage_kg_m2'] = float(base['armature_kg_m2'])
    base['I_reflected_linkage_ci'] = list(base['armature_ci'])
    return base


def _quat_roll_pitch_deg(q: np.ndarray) -> tuple:
    """Return (roll_deg, pitch_deg) per row of wxyz quaternions."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return roll, pitch


def fit_imu_static(
    d: dict,
    inclinometer_deg: tuple = (1.3, 0.2),
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Estimate static IMU attitude (quat vs acc vs rpy vs inclinometer) and gyro bias."""
    quat = d['ls_quat'].astype(np.float64)
    acc = d['ls_acc'].astype(np.float64)
    gyro = d['ls_gyro'].astype(np.float64)
    rpy = np.degrees(d['ls_rpy'].astype(np.float64))

    r_q, p_q = _quat_roll_pitch_deg(quat)

    # Block bootstrap over 1 s blocks (500 samples).
    blk = int(STATE_HZ)
    n = len(quat)
    starts = np.arange(0, max(1, n - blk + 1), blk)
    if len(starts) < 2:
        starts = np.arange(0, n, max(1, n // 10))
        blk = max(1, n // 10)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 9), dtype=np.float64)
    for b in range(n_boot):
        pick = np.concatenate([
            np.arange(s, min(s + blk, n)) for s in rng.choice(starts, len(starts))
        ])
        am = acc[pick].mean(axis=0)
        ra = float(np.degrees(np.arctan2(am[1], am[2])))
        pa = float(np.degrees(np.arctan2(-am[0], np.hypot(am[1], am[2]))))
        rq, pq = float(r_q[pick].mean()), float(p_q[pick].mean())
        gm = gyro[pick].mean(axis=0)
        boot[b] = [rq, pq, ra, pa, rq - ra, pq - pa, gm[0], gm[1], gm[2]]

    acc_m = acc.mean(axis=0)
    roll_q, pitch_q = float(r_q.mean()), float(p_q.mean())
    roll_a = float(np.degrees(np.arctan2(acc_m[1], acc_m[2])))
    pitch_a = float(np.degrees(np.arctan2(-acc_m[0], np.hypot(acc_m[1], acc_m[2]))))
    gyro_mean = gyro.mean(axis=0)
    gyro_max = float(np.abs(gyro).max())
    inc_x, inc_y = float(inclinometer_deg[0]), float(inclinometer_deg[1])

    return {
        'n_samples': int(n),
        'n_blocks': int(len(starts)),
        'quat_roll_deg': roll_q,
        'quat_roll_ci': _ci5_95(boot[:, 0]),
        'quat_pitch_deg': pitch_q,
        'quat_pitch_ci': _ci5_95(boot[:, 1]),
        'acc_roll_deg': roll_a,
        'acc_roll_ci': _ci5_95(boot[:, 2]),
        'acc_pitch_deg': pitch_a,
        'acc_pitch_ci': _ci5_95(boot[:, 3]),
        'rpy_mean_deg': [float(v) for v in rpy.mean(axis=0)],
        'quat_minus_acc_roll_deg': roll_q - roll_a,
        'quat_minus_acc_roll_ci': _ci5_95(boot[:, 4]),
        'quat_minus_acc_pitch_deg': pitch_q - pitch_a,
        'quat_minus_acc_pitch_ci': _ci5_95(boot[:, 5]),
        'inclinometer_torso_deg': {'x_deg': inc_x, 'y_deg': inc_y},
        'gyro_bias_rad_s': [float(v) for v in gyro_mean],
        'gyro_bias_ci': [_ci5_95(boot[:, 6]), _ci5_95(boot[:, 7]), _ci5_95(boot[:, 8])],
        'gyro_max_abs_rad_s': gyro_max,
        'acc_norm_m_s2': float(np.linalg.norm(acc_m)),
    }


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate of wxyz quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector v by unit wxyz quaternion q."""
    w = q[0]
    u = q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    """Return [0, 0, -1] expressed in the body frame of unit wxyz quaternion q_wxyz."""
    return _quat_apply(_quat_conj(q_wxyz), np.array([0.0, 0.0, -1.0]))


def _imu_mount_quat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Return wxyz quaternion Rz(yaw) Ry(pitch) Rx(roll), matching lmg_deploy/rotations.py."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def _tilt_deg(g: np.ndarray) -> np.ndarray:
    """Return (roll_deg, pitch_deg) of projected gravity g."""
    g = np.asarray(g, dtype=np.float64)
    return np.degrees(np.stack([
        np.arctan2(-g[..., 1], -g[..., 2]),
        np.arctan2(g[..., 0], -g[..., 2]),
    ], axis=-1))


def _quat_apply_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate (N, 3) vectors v by unit wxyz quaternion q."""
    w = q[0]
    u = q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _estimate_imu_bias_gn(g_fk: np.ndarray, g_rep: np.ndarray, iters: int = 20) -> np.ndarray:
    """Gauss-Newton solver for (roll_deg, pitch_deg) carrying g_rep onto g_fk."""
    x = np.zeros(2, dtype=np.float64)

    def _resid(xv: np.ndarray) -> np.ndarray:
        r = _imu_mount_quat(xv[0], xv[1], 0.0)
        return (_quat_apply_batch(r, g_rep) - g_fk).ravel()

    for _ in range(iters):
        f = _resid(x)
        jac = np.stack([(_resid(x + d) - f) / 1e-7 for d in np.eye(2) * 1e-7], axis=1)
        step = np.linalg.lstsq(jac, -f, rcond=None)[0]
        x += step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return np.degrees(x)


def fit_imu_feet(
    bags_dict: dict,
    urdf_model,
    joint_names: list,
    stride: int = 5,
    max_leg_dq: float = 0.2,
    max_gyro: float = 0.1,
    knee_load_tau: float = 8.0,
    min_still_s: float = 1.0,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """
    Estimate torso IMU mounting offset (roll, pitch deg) from feet-flat bags via URDF FK.

    Matches lmg_deploy/imu_calibration.py's exact still-and-loaded filter and Gauss-Newton
    solver, adding per-pair (A/B floor-slope canceling) and block-bootstrap 5-95% CIs.
    """
    per_bag = {}
    all_g_both = []
    all_g_rep = []
    block_slices = []
    offset = 0

    for bag_name, d in sorted(bags_dict.items()):
        t = (d['ls_t'] - d['ls_t'][0]).astype(np.float64) * 1e-9
        t_s = t[::stride]
        q_s = d['ls_q'][::stride].astype(np.float64)
        dq_s = d['ls_dq'][::stride].astype(np.float64)
        tau_s = d['ls_tau'][::stride].astype(np.float64)
        quat_s = d['ls_quat'][::stride].astype(np.float64)
        gyro_s = d['ls_gyro'][::stride].astype(np.float64)

        still = np.max(np.abs(dq_s[:, :12]), axis=1) <= max_leg_dq
        still &= np.linalg.norm(gyro_s, axis=1) <= max_gyro
        still &= np.all(tau_s[:, [3, 9]] <= -knee_load_tau, axis=1)

        keep = np.zeros(len(t_s), dtype=bool)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(np.int8), [0]])))
        windows = []
        for s0, s1 in zip(edges[::2], edges[1::2]):
            if t_s[s1 - 1] - t_s[s0] >= min_still_s:
                m = (t_s[s0:s1] >= t_s[s0] + 0.25) & (t_s[s0:s1] <= t_s[s1 - 1] - 0.25)
                keep[s0:s1] = m
                if m.any():
                    idxs = np.flatnonzero(m) + s0
                    windows.append([round(float(t_s[idxs[0]]), 2), round(float(t_s[idxs[-1]]), 2)])

        if not keep.any():
            per_bag[bag_name] = {'error': 'no still loaded windows found'}
            continue

        g_left = []
        g_right = []
        g_rep = []
        from .urdf_kinematics import _rot_to_quat_wxyz
        for q_row, quat_row in zip(q_s[keep], quat_s[keep]):
            q_map = {name: float(q_row[i]) for i, name in enumerate(joint_names)}
            poses = urdf_model.forward_kinematics(q_map)
            q_imu = _rot_to_quat_wxyz(poses['imu_link'][1])
            q_fl = _rot_to_quat_wxyz(poses['left_ankle_roll_link'][1])
            q_fr = _rot_to_quat_wxyz(poses['right_ankle_roll_link'][1])
            g_left.append(_projected_gravity(_quat_mul(_quat_conj(q_fl), q_imu)))
            g_right.append(_projected_gravity(_quat_mul(_quat_conj(q_fr), q_imu)))
            g_rep.append(_projected_gravity(quat_row / np.linalg.norm(quat_row)))

        g_l = np.asarray(g_left, dtype=np.float64)
        g_r = np.asarray(g_right, dtype=np.float64)
        g_m = g_l + g_r
        g_m /= np.linalg.norm(g_m, axis=1, keepdims=True)
        g_q = np.asarray(g_rep, dtype=np.float64)

        left_est = _estimate_imu_bias_gn(g_l, g_q)
        right_est = _estimate_imu_bias_gn(g_r, g_q)
        both_est = _estimate_imu_bias_gn(g_m, g_q)
        per_bag[bag_name] = {
            'roll_deg': float(both_est[0]),
            'pitch_deg': float(both_est[1]),
            'left_deg': [float(left_est[0]), float(left_est[1])],
            'right_deg': [float(right_est[0]), float(right_est[1])],
            'feet_disagreement_deg': [
                float(abs(left_est[0] - right_est[0])),
                float(abs(left_est[1] - right_est[1])),
            ],
            'fk_tilt_deg': [float(v) for v in _tilt_deg(g_m.mean(axis=0))],
            'imu_tilt_deg': [float(v) for v in _tilt_deg(g_q.mean(axis=0))],
            'n_samples': int(len(g_m)),
            'windows_s': windows,
        }

        all_g_both.append(g_m)
        all_g_rep.append(g_q)
        # Partition into ~1 s blocks (100 samples at stride=5).
        blk = max(10, int(STATE_HZ / stride))
        for start in range(0, len(g_m), blk):
            end = min(start + blk, len(g_m))
            if end - start >= 10:
                block_slices.append(np.arange(offset + start, offset + end, dtype=np.int64))
        offset += len(g_m)

    # A/B pair averages (cancel floor slope).
    pairs = {}
    for pair_id in ('1', '2'):
        ka = next(
            (k for k in per_bag if k.endswith(f'A{pair_id}') and 'roll_deg' in per_bag[k]),
            None,
        )
        kb = next(
            (k for k in per_bag if k.endswith(f'B{pair_id}') and 'roll_deg' in per_bag[k]),
            None,
        )
        if ka and kb:
            pairs[f'pair_{pair_id}'] = {
                'bags': [ka, kb],
                'roll_deg': 0.5 * (per_bag[ka]['roll_deg'] + per_bag[kb]['roll_deg']),
                'pitch_deg': 0.5 * (per_bag[ka]['pitch_deg'] + per_bag[kb]['pitch_deg']),
                'floor_slope_est_deg': [
                    0.5 * (per_bag[ka]['roll_deg'] - per_bag[kb]['roll_deg']),
                    0.5 * (per_bag[ka]['pitch_deg'] - per_bag[kb]['pitch_deg']),
                ],
            }

    valid_bags = [v for v in per_bag.values() if 'roll_deg' in v]
    mean_roll = float(np.mean([v['roll_deg'] for v in valid_bags])) if valid_bags else float('nan')
    mean_pitch = (
        float(np.mean([v['pitch_deg'] for v in valid_bags])) if valid_bags else float('nan')
    )

    # Bootstrap across 1 s blocks from all valid bags.
    roll_ci, pitch_ci = [float('nan'), float('nan')], [float('nan'), float('nan')]
    if all_g_both and len(block_slices) >= 2:
        g_all = np.vstack(all_g_both)
        q_all = np.vstack(all_g_rep)
        rng = np.random.default_rng(seed)
        boot = np.empty((n_boot, 2), dtype=np.float64)
        nb = len(block_slices)
        for b in range(n_boot):
            pick = np.concatenate([block_slices[int(i)] for i in rng.integers(0, nb, nb)])
            boot[b] = _estimate_imu_bias_gn(g_all[pick], q_all[pick])
        roll_ci = _ci5_95(boot[:, 0])
        pitch_ci = _ci5_95(boot[:, 1])

    return {
        'roll_deg': mean_roll,
        'roll_ci': roll_ci,
        'pitch_deg': mean_pitch,
        'pitch_ci': pitch_ci,
        'n_bags': int(len(valid_bags)),
        'pairs': pairs,
        'per_bag': per_bag,
    }


def _find_stop_pushes(t: np.ndarray, x: np.ndarray, other: np.ndarray,
                      upper: bool, window: float = 0.03, gap_s: float = 0.5) -> list:
    """Return each separate approach within window of extreme as (t_s, val, other_val)."""
    extreme = float(x.max() if upper else x.min())
    near = np.flatnonzero(x >= extreme - window if upper else x <= extreme + window)
    if len(near) == 0:
        return []
    groups = np.split(near, np.flatnonzero(np.diff(t[near]) >= gap_s) + 1)
    pushes = []
    for g in groups:
        k = int(g[np.argmax(x[g])] if upper else g[np.argmin(x[g])])
        pushes.append((float(t[k]), float(x[k]), float(other[k])))
    return pushes


def fit_stops_and_ankles(
    enc_data: dict,
    ankle_data: dict,
    joint_table: list,
    limits_yaml: dict = None,
    bin_width: float = 0.05,
    min_samples: int = 50,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Analyse mode-1 encoder stops across all 27 joints and detailed ankle stop geometry."""
    q_enc = enc_data['ls_q'].astype(np.float64)
    mode_enc = enc_data['ls_mode']
    jump_enc = np.abs(np.diff(q_enc, axis=0)).max(axis=0)
    per_joint = {}
    ref_joints = (limits_yaml or {}).get('joints', {})

    for j in joint_table:
        slot = int(j['slot'])
        name = j['name']
        q_j = q_enc[:, slot]
        lo, hi = float(q_j.min()), float(q_j.max())
        held_lo = float(((q_j - lo) < 0.01).sum() / STATE_HZ)
        held_hi = float(((hi - q_j) < 0.01).sum() / STATE_HZ)
        mode1_frac = float((mode_enc[:, slot] == 1).mean())
        entry = {
            'slot': slot,
            'min_rad': lo,
            'max_rad': hi,
            'held_min_s': held_lo,
            'held_max_s': held_hi,
            'max_step_rad': float(jump_enc[slot]),
            'mode1_frac': mode1_frac,
        }
        if name in ref_joints:
            lo_rec = ref_joints[name]['lower']
            hi_rec = ref_joints[name]['upper']
            rlo = float(lo_rec.get('stop', lo_rec.get('measured_stop')))
            rhi = float(hi_rec.get('stop', hi_rec.get('measured_stop')))
            entry['cl_assets_1215_min_rad'] = rlo
            entry['cl_assets_1215_max_rad'] = rhi
            entry['delta_min_rad'] = lo - rlo
            entry['delta_max_rad'] = hi - rhi
        per_joint[name] = entry

    # Detailed ankle analysis from 0216_encoders_ankles.
    t_a = (ankle_data['ls_t'] - ankle_data['ls_t'][0]).astype(np.float64) * 1e-9
    q_a = ankle_data['ls_q'].astype(np.float64)
    mode_a = ankle_data['ls_mode']
    ankle_slots = {
        'left_pitch': 4, 'left_roll': 5,
        'right_pitch': 10, 'right_roll': 11,
    }
    aq = {k: q_a[:, s] for k, s in ankle_slots.items()}
    half = bin_width / 2.0
    rng = np.random.default_rng(seed)

    def _range_where(x: np.ndarray, mask: np.ndarray) -> list:
        xs = x[mask]
        if xs.size < min_samples:
            return [float('nan'), float('nan')]
        return [float(xs.min()), float(xs.max())]

    square = {}
    pushes_summary = {}
    for side in ('left', 'right'):
        p, r = aq[f'{side}_pitch'], aq[f'{side}_roll']
        square[side] = {
            'pitch_rad': _range_where(p, np.abs(r) < half),
            'roll_rad': _range_where(r, np.abs(p) < half),
        }
        for axis, x, other in (('pitch', p, r), ('roll', r, p)):
            for bound, upper in (('lower', False), ('upper', True)):
                ps = _find_stop_pushes(t_a, x, other, upper=upper)
                vals = np.array([v[1] for v in ps], dtype=np.float64)
                if len(vals) >= 2:
                    b_means = np.array([
                        vals[rng.integers(0, len(vals), len(vals))].mean()
                        for _ in range(n_boot)
                    ])
                    ci = _ci5_95(b_means)
                else:
                    ci = (
                        [float(vals[0]), float(vals[0])]
                        if len(vals) == 1
                        else [float('nan'), float('nan')]
                    )
                extreme_val = (
                    float(vals.max() if upper else vals.min())
                    if len(vals)
                    else float('nan')
                )
                pushes_summary[f'{side}_{axis}_{bound}'] = {
                    'n_pushes': int(len(vals)),
                    'extreme_rad': extreme_val,
                    'mean_rad': float(vals.mean()) if len(vals) else float('nan'),
                    'std_rad': float(vals.std()) if len(vals) else float('nan'),
                    'mean_ci': ci,
                }

    lp, lr = square['left']['pitch_rad'], square['left']['roll_rad']
    rp, rr = square['right']['pitch_rad'], square['right']['roll_rad']
    r_minus_l = {
        'pitch_lower_rad': float(rp[0] - lp[0]),
        'pitch_upper_rad': float(rp[1] - lp[1]),
        'pitch_mean_residual_rad': float(0.5 * ((rp[0] - lp[0]) + (rp[1] - lp[1]))),
        'roll_lower_rad': float(rr[0] - lr[0]),
        'roll_upper_rad': float(rr[1] - lr[1]),
        'roll_mean_offset_rad': float(0.5 * ((rr[0] - lr[0]) + (rr[1] - lr[1]))),
        'roll_mirrored_sum_lower_upper_rad': [float(rr[0] + lr[1]), float(rr[1] + lr[0])],
    }

    # Pitch-vs-roll stop envelope.
    lim = max(float(np.abs(aq['left_roll']).max()), float(np.abs(aq['right_roll']).max()))
    edges = np.arange(-np.ceil(lim / bin_width), np.ceil(lim / bin_width) + 1) * bin_width
    envelope = []
    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        m_l = (aq['left_roll'] >= lo_e) & (aq['left_roll'] < hi_e)
        m_r = (aq['right_roll'] >= lo_e) & (aq['right_roll'] < hi_e)
        m_rm = (-aq['right_roll'] >= lo_e) & (-aq['right_roll'] < hi_e)
        envelope.append({
            'roll_bin_rad': [round(float(lo_e), 3), round(float(hi_e), 3)],
            'left_pitch_rad': _range_where(aq['left_pitch'], m_l),
            'right_pitch_rad': _range_where(aq['right_pitch'], m_r),
            'right_mirrored_pitch_rad': _range_where(aq['right_pitch'], m_rm),
        })

    return {
        'all_joints_mode1': per_joint,
        'left_hip_roll_upper_stop_rad': per_joint['left_hip_roll_joint']['max_rad'],
        'ankles_mode1_frac': float((mode_a[:, [4, 5, 10, 11]] == 1).mean()),
        'ankles_square_foot': square,
        'ankles_right_minus_left': r_minus_l,
        'ankles_pushes': pushes_summary,
        'ankles_envelope': envelope,
    }

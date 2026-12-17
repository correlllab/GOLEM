"""Diagnostic figure generators for the 2026-12-16 H1-2 SysID analysis."""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_step_fit(
    joint_name: str,
    bag_name: str,
    series: dict,
    segments: list,
    fit: dict,
    out_path: str,
) -> None:
    """Save step response and torque fit vs data figure for one joint."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    trace = fit.get('_trace', {})
    ts = series['ts']
    seg_all = np.concatenate(segments)
    t0 = ts[seg_all[0]]
    sl = slice(max(0, int(seg_all[0]) - 50), min(len(ts), int(seg_all[-1]) + 50))
    t_rel = ts[sl] - t0

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t_rel, series['q_cmd'][sl], 'k--', lw=1.0, label='q_cmd')
    axes[0].plot(t_rel, series['q'][sl], 'tab:blue', lw=1.3, label='q_robot')
    q_pred = trace.get('q_pred')
    if q_pred is not None:
        axes[0].plot(t_rel, q_pred[sl], 'tab:orange', lw=1.1, ls='-.', label='model fit')
    axes[0].set_ylabel('angle (rad)')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(
        f'{joint_name} ({bag_name}): I={fit["I_kg_m2"]:.4f} '
        f'(fixed-URDF arm={fit["armature_kg_m2"]:+.4f}), b={fit["b_nms_rad"]:.3f}, '
        f'c={fit["c_nm"]:.3f}, delay={fit["delay_ms"]:.0f} ms, R2={fit["r2"]:.4f}'
    )

    tau_pd = trace.get('tau_pd')
    if tau_pd is not None:
        axes[1].plot(t_rel, tau_pd[sl], 'tab:blue', lw=1.2, label='tau_PD (aligned)')
        axes[1].plot(t_rel, series['tau_est_s'][sl], 'tab:green', lw=1.0, alpha=0.8,
                     label='tau_est')
        axes[1].set_ylabel('torque (N m)')
        axes[1].legend(loc='upper right', fontsize=8)
        axes[1].grid(True, alpha=0.3)

    if q_pred is not None:
        resid_mrad = (series['q'][sl] - q_pred[sl]) * 1e3
        axes[2].plot(t_rel, resid_mrad, 'tab:red', lw=0.9)
        axes[2].axhline(0.0, color='k', lw=0.7)
        axes[2].set_ylabel('q residual (mrad)')
        axes[2].set_xlabel('time from first step (s)')
        axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_sweep_fit(joint_name: str, fit: dict, out_path: str) -> None:
    """Save gravity-canceling sweep friction/damping fit figure for one joint."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bins = fit.get('_bins', {})
    v = np.asarray(bins.get('v', []), dtype=np.float64)
    y = np.asarray(bins.get('half_diff', []), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    if len(v) > 0:
        ax.scatter(v, y, s=20, alpha=0.55, color='tab:blue', label='0.02 rad bins')
        v_line = np.linspace(0.0, max(float(v.max()) * 1.1, 0.25), 100)
        y_line = fit['c_nm'] + fit['b_nms_rad'] * v_line
        y_lo = fit['c_ci'][0] + fit['b_ci'][0] * v_line
        y_hi = fit['c_ci'][1] + fit['b_ci'][1] * v_line
        ax.plot(v_line, y_line, 'tab:orange', lw=2.0,
                label=f'c={fit["c_nm"]:.3f} N m, b={fit["b_nms_rad"]:.2f} N m s/rad')
        ax.fill_between(v_line, y_lo, y_hi, color='tab:orange', alpha=0.18, label='5-95% CI')
    ax.set_xlabel('sweep speed |dq| (rad/s)')
    ax.set_ylabel('0.5 * (tau_up - tau_down) (N m)')
    ax.set_title(f'{joint_name} sweeps (R2={fit["r2"]:.3f}, n={fit["n_events"]} bins)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_hip_roll_sea(side: str, fit: dict, out_path: str) -> None:
    """Save Bode plot (gain & phase) and step-onset zoom for a hip-roll SEA fit."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    f = np.asarray(fit['bode_bins_hz'], dtype=np.float64)
    g_rob = np.asarray(fit['bode_robot_gain'], dtype=np.float64)
    p_rob = np.asarray(fit['bode_robot_phase_deg'], dtype=np.float64)
    g_mod = np.asarray(fit['bode_model_gain'], dtype=np.float64)
    p_mod = np.asarray(fit['bode_model_phase_deg'], dtype=np.float64)
    g_h12 = np.asarray(fit['bode_h12_drive_gain'], dtype=np.float64)
    p_h12 = np.asarray(fit['bode_h12_drive_phase_deg'], dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5))
    axes[0].semilogy(f, g_rob, 'ko-', lw=1.6, label='real robot')
    axes[0].semilogy(f, g_mod, 'tab:orange', marker='s', lw=1.5, label='fitted SEA')
    axes[0].semilogy(f, g_h12, 'tab:blue', ls='--', marker='^', lw=1.2, label='h12_drive.py')
    axes[0].axvline(20.0, color='gray', ls=':', lw=1.0)
    axes[0].set_ylabel('gain |q / q_cmd|')
    axes[0].set_title(
        f'{side}_hip_roll SEA: J={fit["J_kg_m2"]:.3f}, k={fit["k_nm_rad"]:.0f}, '
        f'c={fit["c_nms_rad"]:.1f}, b_link={fit["b_link_nms_rad"]:.1f}, '
        f'delay={fit["delay_ms"]:.1f} ms (f_res={fit["f_resonance_hz"]:.1f} Hz)'
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which='both', alpha=0.3)

    axes[1].plot(f, p_rob, 'ko-', lw=1.6, label='real robot')
    axes[1].plot(f, p_mod, 'tab:orange', marker='s', lw=1.5, label='fitted SEA')
    axes[1].plot(f, p_h12, 'tab:blue', ls='--', marker='^', lw=1.2, label='h12_drive.py')
    axes[1].axvline(20.0, color='gray', ls=':', lw=1.0)
    axes[1].set_xlabel('frequency (Hz)')
    axes[1].set_ylabel('phase (deg)')
    axes[1].grid(True, alpha=0.3)

    tr = fit.get('_step0_trace', {})
    if tr and len(tr.get('edges', [])) > 0:
        t0 = float(tr['edges'][0])
        ts = tr['ts']
        m = (ts >= t0 - 0.02) & (ts <= t0 + 0.25)
        dt_ms = (ts[m] - t0) * 1e3
        axes[2].plot(dt_ms, tr['q_cmd'][m], 'k--', lw=1.0, label='q_cmd')
        axes[2].plot(dt_ms, tr['q_robot'][m], 'k-', lw=1.6, label='q_robot')
        axes[2].plot(dt_ms, tr['q_sim'][m], 'tab:orange', lw=1.4, label='q_SEA_fit')
        axes[2].set_xlabel('ms after first step edge')
        axes[2].set_ylabel('angle (rad)')
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_ankle_envelope(stops: dict, out_path: str) -> None:
    """Save ankle pitch-vs-roll stop envelope plot comparing left, right, and mirrored right."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    env = stops['ankles_envelope']
    centers = [0.5 * (e['roll_bin_rad'][0] + e['roll_bin_rad'][1]) for e in env]
    l_lo = [e['left_pitch_rad'][0] for e in env]
    l_hi = [e['left_pitch_rad'][1] for e in env]
    r_lo = [e['right_pitch_rad'][0] for e in env]
    r_hi = [e['right_pitch_rad'][1] for e in env]
    rm_lo = [e['right_mirrored_pitch_rad'][0] for e in env]
    rm_hi = [e['right_mirrored_pitch_rad'][1] for e in env]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(centers, l_lo, 'tab:blue', marker='o', label='left')
    ax.plot(centers, l_hi, 'tab:blue', marker='o')
    ax.plot(centers, r_lo, 'tab:orange', marker='s', ls='--', label='right')
    ax.plot(centers, r_hi, 'tab:orange', marker='s', ls='--')
    ax.plot(centers, rm_lo, 'tab:green', marker='^', ls=':', label='right (-roll)')
    ax.plot(centers, rm_hi, 'tab:green', marker='^', ls=':')
    ax.axvline(0.0, color='gray', lw=0.7)
    ax.set_xlabel('ankle roll (rad)')
    ax.set_ylabel('ankle pitch stop (rad)')
    rml = stops['ankles_right_minus_left']
    ax.set_title(
        f'Mode-1 Ankle Stops: R-L pitch {rml["pitch_mean_residual_rad"]:+.3f} rad, '
        f'R-L roll {rml["roll_mean_offset_rad"]:+.3f} rad'
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_summary_bars(results: dict, out_path: str) -> None:
    """Save 27-joint overview chart: armature, delay, and tau_est / PD ratio."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joints = results['joints']
    names = list(joints.keys())
    short = [n.replace('_joint', '').replace('left_', 'L_').replace('right_', 'R_') for n in names]
    x = np.arange(len(names))

    arm = [joints[n].get('step', {}).get('armature_kg_m2', np.nan) for n in names]
    arm_lo = [joints[n].get('step', {}).get('armature_ci', [np.nan, np.nan])[0] for n in names]
    arm_hi = [joints[n].get('step', {}).get('armature_ci', [np.nan, np.nan])[1] for n in names]

    d_dyn = [joints[n].get('step', {}).get('delay_ms', np.nan) for n in names]
    d_te = [joints[n].get('step', {}).get('delay_tau_est_ms', np.nan) for n in names]

    te_r = [
        joints[n].get('step', {}).get('tau_est_fit', {}).get('ratio_zero_int', np.nan)
        for n in names
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    err_lo = [max(0.0, a - lo) if np.isfinite(a) and np.isfinite(lo) else 0.0
              for a, lo in zip(arm, arm_lo)]
    err_hi = [max(0.0, hi - a) if np.isfinite(a) and np.isfinite(hi) else 0.0
              for a, hi in zip(arm, arm_hi)]
    axes[0].bar(x, arm, yerr=[err_lo, err_hi], capsize=2, color='tab:blue', alpha=0.8)
    axes[0].axhline(0.01, color='tab:orange', ls='--', lw=1.1, label='Isaac armature (0.01)')
    axes[0].axhline(0.10, color='tab:red', ls=':', lw=1.1, label='MJCF armature (0.10)')
    axes[0].set_ylabel('armature (kg m^2)')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis='y', alpha=0.3)
    axes[0].set_title('2026-12-16 H1-2 Real-Robot Step Identification Summary (27 Body Joints)')

    axes[1].bar(x - 0.18, d_dyn, width=0.36, color='tab:purple', label='dynamics fit delay (ms)')
    axes[1].bar(x + 0.18, d_te, width=0.36, color='tab:cyan', label='tau_est vs PD delay (ms)')
    axes[1].set_ylabel('delay (ms)')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis='y', alpha=0.3)

    axes[2].bar(x, te_r, color='tab:green', alpha=0.85)
    axes[2].axhline(1.0, color='k', ls='--', lw=1.0)
    axes[2].set_ylabel('tau_est / tau_PD')
    axes[2].set_ylim(0.0, 1.25)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, rotation=60, ha='right', fontsize=8)
    axes[2].grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

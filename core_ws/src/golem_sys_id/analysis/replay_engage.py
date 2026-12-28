"""
Open-loop plant replay of Item 8 (0216_paper15dof_engage{2,3}) in MuJoCo.

Replays the exact recorded /lowcmd stream through:
- lmg_eval_robocasa: LMG MuJoCo eval plant (robocasa physics, explicit PD, pyramidal cone);
- lmg_eval_isaac: LMG MuJoCo eval plant (isaac physics, explicit PD, gravcomp=0, armature=0.01);
- golem_robocasa: GOLEM RoboCasa plant (h12_drive SEA + implicit kd + elliptic cone + impratio 20);
- measured_sysid (optional): plant updated with Phase C measured parameters.

Compares simulated (q, dq, tau_est, torso pitch/roll) against recorded /lowstate over
both the initial 1.0 s engage transient and the full engaged window.
"""

import argparse
from collections import deque
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
DEFAULT_MJCF = os.path.join(REPO_ROOT, 'CL_Assets', 'mujoco_assets', 'h1_2_magpie.xml')
DEFAULT_PROFILE = os.path.join(
    REPO_ROOT, 'core_ws', 'src', 'golem_safety', 'robots', 'h12.yaml',
)
LAG_SLOTS = (0, 1, 2, 3, 6, 7, 8, 9, 12)
DRIVE_SLOTS = (2, 8)


class _Butter2:
    """2nd-order Butterworth low-pass filter matching golem_robocasa/h12_drive.py."""

    ZETA = 1.0 / np.sqrt(2.0)

    def __init__(self, cutoff_hz: float):
        """Initialize continuous state-space matrices for cutoff_hz."""
        w = 2.0 * np.pi * float(cutoff_hz)
        self._a = np.array([[0.0, 1.0], [-w * w, -2.0 * self.ZETA * w]])
        self._b = np.array([0.0, w * w])
        self._sigma = self.ZETA * w
        self._wd = w * np.sqrt(1.0 - self.ZETA ** 2)
        self._w2 = w * w
        self._x = None

    def __call__(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Advance filter by dt and return filtered vector."""
        u = np.asarray(u, dtype=np.float64)
        if self._x is None:
            self._x = np.stack([u, np.zeros_like(u)])
            return u.copy()
        e = np.exp(-self._sigma * dt)
        c = np.cos(self._wd * dt)
        sn = np.sin(self._wd * dt)
        k = self._sigma / self._wd
        ad = e * np.array([
            [c + k * sn, sn / self._wd],
            [-self._w2 * sn / self._wd, c - k * sn],
        ])
        bd = np.linalg.solve(self._a, (ad - np.eye(2)) @ self._b)
        self._x = ad @ self._x + np.outer(bd, u)
        return self._x[0].copy()


def _quat_pitch_roll_deg(q: np.ndarray) -> tuple:
    """Return (roll_deg, pitch_deg) arrays for (N, 4) wxyz quaternions."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return roll, pitch


def _build_plant(mjcf_path: str, joint_names: list, variant: str,
                 measured_params: dict = None) -> tuple:
    """Configure MuJoCo model and plant options for variant."""
    spec = mujoco.MjSpec.from_file(mjcf_path)
    # Add ground plane at z=0 if absent.
    has_floor = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms)
    if not has_floor:
        g = spec.worldbody.add_geom()
        g.name = 'floor'
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50.0, 50.0, 0.1]
        g.friction = [1.0, 0.005, 0.0001]
    m = spec.compile()

    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=np.int64)
    vadr = np.array([m.jnt_dofadr[j] for j in jids], dtype=np.int64)
    frc = np.array([
        float(m.jnt_actfrcrange[j, 1]) if m.jnt_actfrclimited[j] else 200.0
        for j in jids
    ], dtype=np.float64)

    cfg = {
        'implicit_kd': False,
        'delay_steps': 2,
        'sea_J': 0.08,
        'sea_k': 2000.0,
        'sea_c': 10.0,
        'lag_hz': 21.0,
        'use_lag': True,
        'use_sea': True,
    }

    if variant == 'lmg_eval_robocasa':
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        m.opt.impratio = 1.0
        for s in DRIVE_SLOTS:
            m.dof_armature[vadr[s]] = 0.01
    elif variant == 'lmg_eval_isaac':
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        m.opt.impratio = 1.0
        m.dof_armature[vadr] = 0.01
        m.dof_damping[vadr] = 0.0
        m.dof_frictionloss[vadr] = 0.0
        m.body_gravcomp[:] = 0.0
        cfg['sea_c'] = 16.0
    elif variant == 'golem_robocasa':
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 20.0
        for s in DRIVE_SLOTS:
            m.dof_armature[vadr[s]] = 0.01
        cfg['implicit_kd'] = True
    elif variant == 'measured_sysid':
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 20.0
        m.body_gravcomp[:] = 0.0
        cfg['implicit_kd'] = True
        if measured_params:
            for k, name in enumerate(joint_names):
                jp = measured_params.get('joints', {}).get(name, {})
                if 'armature' in jp:
                    m.dof_armature[vadr[k]] = max(0.005, float(jp['armature']))
                if 'damping' in jp:
                    m.dof_damping[vadr[k]] = max(0.0, float(jp['damping']))
                if 'frictionloss' in jp:
                    m.dof_frictionloss[vadr[k]] = max(0.0, float(jp['frictionloss']))
            sea = measured_params.get('sea', {})
            cfg['sea_J'] = float(sea.get('J', 0.08))
            cfg['sea_k'] = float(sea.get('k', 2000.0))
            cfg['sea_c'] = float(sea.get('c', 10.0))
            cfg['delay_steps'] = int(round(float(sea.get('delay_ms', 6.0)) / 2.0))
            cfg['lag_hz'] = float(sea.get('lag_hz', 21.0))
            for s in DRIVE_SLOTS:
                m.dof_armature[vadr[s]] = 0.01
    else:
        raise ValueError(f'Unknown variant {variant}')

    return m, jids, qadr, vadr, frc, cfg


def _engage_time(z, t0: int) -> float | None:
    """
    Return when the whole-body policy took over, s after t0 (ns), or None if z does not say.

    A recording names the controller's state topic and its engaged state by the node that ran.
    """
    for topic, engaged in (('control__state', 'engaged'), ('marl_deploy_node__state', 'nav')):
        if topic + '__t' in z:
            for t, state in zip(z[topic + '__t'], z[topic + '__d']):
                if str(state).strip() == engaged:
                    return float((t - t0) * 1e-9)
    return None


def replay_bag(
    npz_path: str,
    mjcf_path: str,
    joint_names: list,
    variant: str,
    measured_params: dict = None,
    pre_s: float = 0.5,
    max_engage_s: float = 2.5,
) -> dict:
    """Replay one engage bag from t_engage - pre_s to min(estop, t_engage + max_engage_s)."""
    z = np.load(npz_path, allow_pickle=True)
    t0 = int(z['ls_t'][0])
    ts = (z['ls_t'] - t0).astype(np.float64) * 1e-9
    tc = (z['lc_t'] - t0).astype(np.float64) * 1e-9

    t_eng = _engage_time(z, t0)
    if t_eng is None:
        t_eng = float(ts[0]) + pre_s

    # Find estop timestamp (last active kp > 10), capped to max_engage_s after engage.
    on_lc = np.flatnonzero(z['lc_kp'].max(axis=1) > 10.0)
    t_estop = float(tc[on_lc[-1]]) if len(on_lc) > 0 else float(ts[-1])
    t_end = min(t_estop, t_eng + max_engage_s)
    t_start = max(float(ts[0]), t_eng - pre_s)

    m, jids, qadr, vadr, frc, cfg = _build_plant(mjcf_path, joint_names, variant, measured_params)
    passive_damping = m.dof_damping[vadr].copy()
    d = mujoco.MjData(m)

    # Initialize pose at t_start with feet planted on floor z = 0 (SOLE_Z = -0.045 m).
    i0 = int(np.searchsorted(ts, t_start))
    q_init = z['ls_q'][i0].astype(np.float64)
    d.qpos[:7] = m.qpos0[:7]
    d.qpos[qadr] = q_init
    mujoco.mj_forward(m, d)
    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'left_ankle_roll_link')
    fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'right_ankle_roll_link')
    sole_z = min(float(d.xpos[fl, 2]), float(d.xpos[fr, 2])) - 0.045
    d.qpos[2] -= sole_z
    mujoco.mj_forward(m, d)

    # Taut hoist matching real engage2/3 (bags/README.md: "hoist taut") and GOLEM ElasticBand:
    # rope hooked at (0, 0, 0.55) on torso_link, pulling up only (f_z >= 0) so feet stay loaded.
    imu_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
    hook_local = np.array([0.0, 0.0, 0.55], dtype=np.float64)
    band_k, band_c = 1.0e4, 2.0e3
    anchor = d.xpos[imu_body] + d.xmat[imu_body].reshape(3, 3) @ hook_local
    vel6 = np.zeros(6, dtype=np.float64)

    def _apply_hoist():
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, imu_body, vel6, 0)
        rot = d.xmat[imu_body].reshape(3, 3)
        arm = rot @ hook_local + d.xpos[imu_body] - d.xipos[imu_body]
        x_h = d.xipos[imu_body] + arm
        v_h = vel6[3:] + np.cross(vel6[:3], arm)
        f = -band_k * (x_h - anchor) - band_c * v_h
        f[2] = max(f[2], 0.0)
        d.xfrc_applied[imu_body, :3] = f
        d.xfrc_applied[imu_body, 3:] = np.cross(arm, f)

    # Settle for 0.2 s under pre-pose command at t_start before replaying.
    ic0 = int(np.clip(np.searchsorted(tc, t_start, side='right') - 1, 0, len(tc) - 1))
    dt = float(m.opt.timestep)
    for _ in range(int(round(0.2 / dt))):
        q_cur, dq_cur = d.qpos[qadr], d.qvel[vadr]
        tau = np.clip(
            z['lc_kp'][ic0] * (z['lc_q'][ic0] - q_cur) - z['lc_kd'][ic0] * dq_cur,
            -frc, frc,
        )
        d.ctrl[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[vadr] = tau
        _apply_hoist()
        mujoco.mj_step(m, d)

    # Setup SEA rotors, command delay line, and dq low-pass.
    drive_slots = np.asarray(DRIVE_SLOTS, dtype=int)
    th = d.qpos[qadr[drive_slots]].copy()
    thd = d.qvel[vadr[drive_slots]].copy()
    tau_pd_sea = np.zeros(len(drive_slots), dtype=np.float64)
    delay_steps = int(cfg['delay_steps'])
    cmd_q = deque([None] * delay_steps, maxlen=delay_steps + 1)
    lag = _Butter2(cfg['lag_hz'])
    lag_slots = np.asarray(LAG_SLOTS, dtype=int)

    n_steps = int(np.ceil((t_end - t_start) / dt))
    t_sim = t_start + np.arange(n_steps, dtype=np.float64) * dt
    ic_arr = np.clip(np.searchsorted(tc, t_sim, side='right') - 1, 0, len(tc) - 1)

    q_sim = np.empty((n_steps, 27), dtype=np.float64)
    dq_sim = np.empty((n_steps, 27), dtype=np.float64)
    tau_sim = np.empty((n_steps, 27), dtype=np.float64)
    quat_sim = np.empty((n_steps, 4), dtype=np.float64)
    pelvis_z = np.empty(n_steps, dtype=np.float64)

    substeps = 10
    h = dt / float(substeps)
    j_r, k_s, c_s = cfg['sea_J'], cfg['sea_k'], cfg['sea_c']

    for i in range(n_steps):
        ci = int(ic_arr[i])
        cmd_now = (
            z['lc_mode'][ci] == 1,
            z['lc_q'][ci], z['lc_dq'][ci], z['lc_tau'][ci], z['lc_kp'][ci], z['lc_kd'][ci],
        )
        cmd_q.append(cmd_now)
        cmd = cmd_q[0]

        q_enc = d.qpos[qadr].copy()
        dq_enc = d.qvel[vadr].copy()
        if cfg['use_sea']:
            q_enc[drive_slots] = th
            dq_enc[drive_slots] = thd

        # Record reported state (with dq low-pass on LAG_SLOTS).
        dq_rep = dq_enc.copy()
        if cfg['use_lag']:
            dq_rep[lag_slots] = lag(dq_rep[lag_slots], dt)
        q_sim[i] = q_enc
        dq_sim[i] = dq_rep
        quat_sim[i] = d.xquat[imu_body].copy()
        pelvis_z[i] = float(d.qpos[2])

        if cmd is None:
            tau_apply = np.zeros(27, dtype=np.float64)
            tau_rep = np.zeros(27, dtype=np.float64)
            m.dof_damping[vadr] = passive_damping
        else:
            on, qc, dqc, tff, kp, kd = cmd
            tau_raw = np.where(on, kp * (qc - q_enc) + kd * (dqc - dq_enc) + tff, 0.0)
            tau_clamped = np.clip(tau_raw, -frc, frc)
            tau_rep = tau_clamped.copy()

            if cfg['implicit_kd']:
                kd_imp = np.where(on & (np.abs(tau_raw) <= frc), kd, 0.0)
                if cfg['use_sea']:
                    kd_imp[drive_slots] = 0.0
                m.dof_damping[vadr] = passive_damping + kd_imp
                tau_apply = np.where(
                    kd_imp > 0.0,
                    kp * (qc - q_enc) + kd * dqc + tff,
                    tau_clamped,
                )
            else:
                m.dof_damping[vadr] = passive_damping
                tau_apply = tau_clamped

            if cfg['use_sea']:
                ql, qdl = d.qpos[qadr[drive_slots]], d.qvel[vadr[drive_slots]]
                lim_s = frc[drive_slots]
                spring_sum = np.zeros(len(drive_slots), dtype=np.float64)
                for _ in range(substeps):
                    pd_s = (
                        kp[drive_slots] * (qc[drive_slots] - th)
                        + kd[drive_slots] * (dqc[drive_slots] - thd)
                        + tff[drive_slots]
                    )
                    tau_pd_sea = np.where(on[drive_slots], np.clip(pd_s, -lim_s, lim_s), 0.0)
                    sp = k_s * (th - ql) + c_s * (thd - qdl)
                    thd = thd + h * (tau_pd_sea - sp) / j_r
                    th = th + h * thd
                    spring_sum += sp
                tau_apply[drive_slots] = spring_sum / float(substeps)
                tau_rep[drive_slots] = tau_pd_sea

        tau_sim[i] = tau_rep
        d.ctrl[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[vadr] = tau_apply
        _apply_hoist()
        mujoco.mj_step(m, d)

    # Interpolate recorded /lowstate onto t_sim for direct comparison.
    q_rob = np.column_stack([np.interp(t_sim, ts, z['ls_q'][:, k]) for k in range(27)])
    dq_rob = np.column_stack([np.interp(t_sim, ts, z['ls_dq'][:, k]) for k in range(27)])
    tau_rob = np.column_stack([np.interp(t_sim, ts, z['ls_tau'][:, k]) for k in range(27)])
    quat_rob = np.column_stack([np.interp(t_sim, ts, z['ls_quat'][:, k]) for k in range(4)])
    quat_rob /= np.linalg.norm(quat_rob, axis=1, keepdims=True)

    r_rob, p_rob = _quat_pitch_roll_deg(quat_rob)
    r_sim, p_sim = _quat_pitch_roll_deg(quat_sim)

    groups = {
        'all_legs': list(range(12)),
        'hip_rolls': [2, 8],
        'hip_pitch_yaw': [0, 1, 6, 7],
        'knees': [3, 9],
        'ankles': [4, 5, 10, 11],
        'torso': [12],
        'arms_proximal': [13, 14, 15, 16, 20, 21, 22, 23],
        'wrists': [17, 18, 19, 24, 25, 26],
    }

    def _window_stats(mask: np.ndarray) -> dict:
        if not mask.any():
            return {}
        out = {
            'duration_s': float(t_sim[mask][-1] - t_sim[mask][0]),
            'q_rmse_rad': {},
            'dq_rmse_rad_s': {},
            'tau_rmse_nm': {},
            'torso_pitch_rmse_deg': float(np.sqrt(np.mean((p_sim[mask] - p_rob[mask]) ** 2))),
            'torso_roll_rmse_deg': float(np.sqrt(np.mean((r_sim[mask] - r_rob[mask]) ** 2))),
            'min_pelvis_z_m': float(pelvis_z[mask].min()),
        }
        for gname, slots in groups.items():
            out['q_rmse_rad'][gname] = float(
                np.sqrt(np.mean((q_sim[mask][:, slots] - q_rob[mask][:, slots]) ** 2))
            )
            out['dq_rmse_rad_s'][gname] = float(
                np.sqrt(np.mean((dq_sim[mask][:, slots] - dq_rob[mask][:, slots]) ** 2))
            )
            out['tau_rmse_nm'][gname] = float(
                np.sqrt(np.mean((tau_sim[mask][:, slots] - tau_rob[mask][:, slots]) ** 2))
            )
        return out

    m_pre = (t_sim >= t_eng - 1.0) & (t_sim < t_eng)
    m_tr05 = (t_sim >= t_eng) & (t_sim <= t_eng + 0.5)
    m_tr10 = (t_sim >= t_eng) & (t_sim <= t_eng + 1.0)
    m_full = (t_sim >= t_eng) & (t_sim <= t_end)
    fell = np.flatnonzero((t_sim >= t_eng) & (pelvis_z < 0.55))
    fall_s = float(t_sim[fell[0]] - t_eng) if len(fell) > 0 else None

    return {
        'bag': os.path.basename(npz_path).replace('.npz', ''),
        'variant': variant,
        't_engage_s': t_eng,
        't_end_s': t_end,
        'fall_after_engage_s': fall_s,
        'pre_pose_1s': _window_stats(m_pre),
        'transient_0p5s': _window_stats(m_tr05),
        'transient_1p0s': _window_stats(m_tr10),
        'full_engaged': _window_stats(m_full),
        '_trace': {
            't_rel': t_sim - t_eng,
            'q_rob': q_rob, 'q_sim': q_sim,
            'tau_rob': tau_rob, 'tau_sim': tau_sim,
            'p_rob': p_rob, 'p_sim': p_sim,
            'pelvis_z': pelvis_z,
        },
    }


def _plot_engage_comparison(bag_name: str, runs: dict, out_path: str) -> None:
    """Save 4-panel engage transient replay figure comparing robot vs plants."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 9.5), sharex=True)
    first = next(iter(runs.values()))['_trace']
    m = (first['t_rel'] >= -0.2) & (first['t_rel'] <= 2.0)
    t_r = first['t_rel'][m]

    panels = [
        (0, 8, 'right hip roll q (rad)', 'q'),
        (1, 9, 'right knee q (rad)', 'q'),
        (2, 10, 'right ankle pitch q (rad)', 'q'),
        (3, None, 'torso pitch (deg)', 'pitch'),
    ]
    colors = {
        'lmg_eval_robocasa': ('tab:blue', '--'),
        'lmg_eval_isaac': ('tab:green', '-.'),
        'golem_robocasa': ('tab:orange', '-'),
        'measured_sysid': ('tab:red', ':'),
    }
    for ax_i, slot, ylabel, kind in panels:
        ax = axes[ax_i]
        if kind == 'q':
            ax.plot(t_r, first['q_rob'][m, slot], 'k-', lw=2.0, label='real robot')
        else:
            ax.plot(t_r, first['p_rob'][m], 'k-', lw=2.0, label='real robot')
        for vname, run in runs.items():
            tr = run['_trace']
            col, ls = colors.get(vname, ('gray', '-'))
            mv = (tr['t_rel'] >= -0.2) & (tr['t_rel'] <= 2.0)
            y = tr['q_sim'][mv, slot] if kind == 'q' else tr['p_sim'][mv]
            ax.plot(tr['t_rel'][mv], y, color=col, ls=ls, lw=1.4, label=vname)
        ax.axvline(0.0, color='gray', ls=':', lw=1.0)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if ax_i == 0:
            ax.legend(loc='upper right', fontsize=8, ncol=3)
            ax.set_title(f'{bag_name}: open-loop /lowcmd replay across MuJoCo plants')
    axes[-1].set_xlabel('time from engage confirm (s)')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv=None):
    """Run Item 8 open-loop engage plant replays and save JSON summary + figures."""
    p = argparse.ArgumentParser(description='Replay Item 8 engage bags through MuJoCo plants.')
    p.add_argument('--npz-dir', required=True, help='directory with 0216_paper15dof_engage*.npz')
    p.add_argument('--out', required=True, help='output directory for JSON and PNG figures')
    p.add_argument('--mjcf', default=DEFAULT_MJCF, help='path to h1_2_magpie.xml')
    p.add_argument('--profile', default=DEFAULT_PROFILE, help='path to golem_safety h12.yaml')
    p.add_argument('--results', default=None, help='optional results_0216.json for measured_sysid')
    args = p.parse_args(argv)

    with open(args.profile) as stream:
        joint_names = [j['name'] for j in yaml.safe_load(stream)['joints']]

    measured = None
    variants = ['lmg_eval_robocasa', 'lmg_eval_isaac', 'golem_robocasa']
    if args.results and os.path.exists(args.results):
        with open(args.results) as stream:
            res = json.load(stream)
        j_map = {}
        for jn, jd in res.get('joints', {}).items():
            st = jd.get('step') or {}
            sw = jd.get('sweep') or {}
            j_map[jn] = {
                'armature': st.get('armature_kg_m2', 0.01) or 0.01,
                'damping': (sw.get('b_nms_rad') if sw.get('b_nms_rad') is not None
                            else st.get('b_nms_rad', 0.5)),
                'frictionloss': (sw.get('c_nm') if sw.get('c_nm') is not None
                                 else st.get('c_nm', 0.2)),
            }
        sea_l = res.get('hip_roll_sea', {}).get('left', {})
        sea_r = res.get('hip_roll_sea', {}).get('right', {})
        measured = {
            'joints': j_map,
            'sea': {
                'J': 0.5 * (sea_l.get('J_kg_m2', 0.08) + sea_r.get('J_kg_m2', 0.08)),
                'k': 0.5 * (sea_l.get('k_nm_rad', 2000.0) + sea_r.get('k_nm_rad', 2000.0)),
                'c': 0.5 * (sea_l.get('c_nms_rad', 10.0) + sea_r.get('c_nms_rad', 10.0)),
                'delay_ms': 0.5 * (sea_l.get('delay_ms', 8.0) + sea_r.get('delay_ms', 8.0)),
                'lag_hz': 18.0,
            },
        }
        variants.append('measured_sysid')

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for bag in ('0216_paper15dof_engage2', '0216_paper15dof_engage3'):
        npz = os.path.join(args.npz_dir, f'{bag}.npz')
        if not os.path.exists(npz):
            continue
        runs = {}
        summary[bag] = {}
        for var in variants:
            r = replay_bag(npz, args.mjcf, joint_names, var, measured_params=measured)
            runs[var] = r
            summary[bag][var] = {k: v for k, v in r.items() if not k.startswith('_')}
        _plot_engage_comparison(bag, runs, os.path.join(args.out, f'engage_replay_{bag}.png'))

    out_json = os.path.join(args.out, 'engage_replay_results.json')
    with open(out_json, 'w') as stream:
        json.dump(summary, stream, indent=2)
    print(f'wrote {out_json}')


if __name__ == '__main__':
    main()

"""
MuJoCo dry-run validation for Phase B rigid-joint and hip-roll SEA fitters.

Replays recorded /lowcmd sequences through a welded-pelvis MuJoCo H1-2 plant with known
ground-truth actuator/drive parameters, then runs the Phase B fitters blind and reports
recovery errors per parameter.

Usage:
    python3 -m analysis.validate_sim_dry_run --bags <bags_dir> [--out <json>]
"""

import argparse
import json
import os

import mujoco
import numpy as np
import yaml

from .cdr_extract import extract_bag
from .models import (
    fit_hip_roll_sea,
    fit_rigid_step,
    fit_rigid_sweep,
    prepare_joint_series,
)
from .phases import select_sweep_legs, split_step_segments

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
DEFAULT_MJCF = os.path.join(REPO_ROOT, 'CL_Assets', 'mujoco_assets', 'h1_2_magpie.xml')
DEFAULT_PROFILE = os.path.join(
    REPO_ROOT, 'core_ws', 'src', 'golem_safety', 'robots', 'h12.yaml',
)


def _build_welded_mj(mjcf_path: str) -> mujoco.MjModel:
    """Load h1_2_magpie.xml with the pelvis welded to the world and contacts disabled."""
    spec = mujoco.MjSpec.from_file(mjcf_path)
    eq = spec.add_equality()
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = 'pelvis'
    eq.name2 = 'world'
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


def _replay_mujoco_rigid(
    bag: dict,
    joint_names: list,
    slot: int,
    mjcf_path: str,
    armature: float,
    damping: float,
    frictionloss: float,
    delay_ms: float,
    tau_est_scale: float = 0.85,
    noise_std: float = 1e-4,
    seed: int = 0,
) -> tuple:
    """Replay bag's /lowcmd on one rigid MuJoCo joint (other joints locked by high damping)."""
    m = _build_welded_mj(mjcf_path)
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=np.int64)
    vadr = np.array([m.jnt_dofadr[j] for j in jids], dtype=np.int64)

    # Lock non-test joints cleanly via very high damping (matches mode-0 braked robot).
    for k, a in enumerate(vadr):
        if k == slot:
            m.dof_armature[a] = 0.0
            m.dof_damping[a] = damping
            m.dof_frictionloss[a] = frictionloss
        else:
            m.dof_armature[a] = 1.0
            m.dof_damping[a] = 500.0
            m.dof_frictionloss[a] = 0.0

    d = mujoco.MjData(m)
    q0 = bag['ls_q'][0].astype(np.float64)
    d.qpos[:7] = m.qpos0[:7]
    d.qpos[qadr] = q0
    mujoco.mj_forward(m, d)
    # Exact MJCF distal link inertia at test pose (with armature = 0).
    full_m = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full_m, d.qM)
    i_link_mj = float(full_m[vadr[slot], vadr[slot]])
    m.dof_armature[vadr[slot]] = armature
    mujoco.mj_forward(m, d)

    t0 = int(bag['ls_t'][0])
    ts = (bag['ls_t'] - t0).astype(np.float64) * 1e-9
    tc = (bag['lc_t'] - t0).astype(np.float64) * 1e-9
    dt = float(m.opt.timestep)
    n = int(np.ceil(ts[-1] / dt)) + 1
    t_sim = np.arange(n, dtype=np.float64) * dt
    ic = np.clip(np.searchsorted(tc, t_sim - delay_ms * 1e-3, side='right') - 1, 0, len(tc) - 1)

    q_hist = np.empty(n, dtype=np.float64)
    dq_hist = np.empty(n, dtype=np.float64)
    tau_hist = np.empty(n, dtype=np.float64)
    dof = int(vadr[slot])
    effort = float(np.abs(m.jnt_actfrcrange[jids[slot]]).max())
    if effort <= 0.0:
        effort = 200.0

    for i in range(n):
        ci = int(ic[i])
        q_c = float(bag['lc_q'][ci, slot])
        dq_c = float(bag['lc_dq'][ci, slot])
        kp_c = float(bag['lc_kp'][ci, slot])
        kd_c = float(bag['lc_kd'][ci, slot])
        tff_c = float(bag['lc_tau'][ci, slot])
        q_cur = float(d.qpos[qadr[slot]])
        dq_cur = float(d.qvel[dof])
        tau = np.clip(kp_c * (q_c - q_cur) + kd_c * (dq_c - dq_cur) + tff_c, -effort, effort)
        q_hist[i] = q_cur
        dq_hist[i] = dq_cur
        tau_hist[i] = tau * tau_est_scale
        d.ctrl[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[dof] = tau
        mujoco.mj_step(m, d)

    rng = np.random.default_rng(seed)
    out = dict(bag)
    ls_q = np.tile(q0, (len(ts), 1))
    ls_dq = np.zeros_like(ls_q)
    ls_tau = np.zeros_like(ls_q)
    ls_q[:, slot] = np.interp(ts, t_sim, q_hist) + rng.normal(0.0, noise_std, len(ts))
    ls_dq[:, slot] = np.interp(ts, t_sim, dq_hist) + rng.normal(0.0, noise_std * 10.0, len(ts))
    ls_tau[:, slot] = np.interp(ts, t_sim, tau_hist) + rng.normal(0.0, 0.05, len(ts))
    out['ls_q'], out['ls_dq'], out['ls_tau'] = ls_q, ls_dq, ls_tau
    return out, i_link_mj


def _replay_mujoco_sea(
    bag: dict,
    joint_names: list,
    slot: int,
    mjcf_path: str,
    j_rotor: float,
    k_spring: float,
    c_spring: float,
    b_link: float,
    delay_ms: float,
    noise_std: float = 2e-4,
    seed: int = 0,
) -> tuple:
    """Replay bag's /lowcmd through MuJoCo welded pelvis + SeriesDrive on hip roll."""
    m = _build_welded_mj(mjcf_path)
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=np.int64)
    vadr = np.array([m.jnt_dofadr[j] for j in jids], dtype=np.int64)

    for k, a in enumerate(vadr):
        if k == slot:
            m.dof_armature[a] = 0.0
            m.dof_damping[a] = b_link
            m.dof_frictionloss[a] = 0.0
        else:
            m.dof_armature[a] = 1.0
            m.dof_damping[a] = 500.0
            m.dof_frictionloss[a] = 0.0

    d = mujoco.MjData(m)
    q0 = bag['ls_q'][0].astype(np.float64)
    d.qpos[:7] = m.qpos0[:7]
    d.qpos[qadr] = q0
    mujoco.mj_forward(m, d)
    full_m = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full_m, d.qM)
    i_link_mj = float(full_m[vadr[slot], vadr[slot]])
    # Set small link armature 0.01 matching h12_drive / hung_fit.py.
    m.dof_armature[vadr[slot]] = 0.01
    mujoco.mj_forward(m, d)

    t0 = int(bag['ls_t'][0])
    ts = (bag['ls_t'] - t0).astype(np.float64) * 1e-9
    tc = (bag['lc_t'] - t0).astype(np.float64) * 1e-9
    dt = float(m.opt.timestep)
    n = int(np.ceil(ts[-1] / dt)) + 1
    t_sim = np.arange(n, dtype=np.float64) * dt
    ic = np.clip(np.searchsorted(tc, t_sim - delay_ms * 1e-3, side='right') - 1, 0, len(tc) - 1)

    dof = int(vadr[slot])
    effort = 200.0
    th = float(q0[slot])
    dth = 0.0
    th_hist = np.empty(n, dtype=np.float64)
    substeps = 4
    h = dt / float(substeps)

    for i in range(n):
        th_hist[i] = th
        ci = int(ic[i])
        q_c = float(bag['lc_q'][ci, slot])
        kp_c = float(bag['lc_kp'][ci, slot])
        kd_c = float(bag['lc_kd'][ci, slot])
        q_l = float(d.qpos[qadr[slot]])
        dq_l = float(d.qvel[dof])
        spring_avg = 0.0
        for _ in range(substeps):
            tau_m = np.clip(kp_c * (q_c - th) - kd_c * dth, -effort, effort)
            tau_s = k_spring * (th - q_l) + c_spring * (dth - dq_l)
            dth += h * (tau_m - tau_s) / j_rotor
            th += h * dth
            spring_avg += tau_s
        spring_avg /= float(substeps)
        d.ctrl[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[dof] = spring_avg
        mujoco.mj_step(m, d)

    rng = np.random.default_rng(seed)
    out = dict(bag)
    ls_q = np.tile(q0, (len(ts), 1))
    ls_q[:, slot] = np.interp(ts, t_sim, th_hist) + rng.normal(0.0, noise_std, len(ts))
    out['ls_q'] = ls_q
    out['ls_dq'] = np.zeros_like(ls_q)
    out['ls_tau'] = np.zeros_like(ls_q)
    return out, i_link_mj + 0.01


def run_dry_run(bags_dir: str, mjcf_path: str = DEFAULT_MJCF,
                profile_path: str = DEFAULT_PROFILE) -> dict:
    """Execute blind MuJoCo dry-run validations for rigid step, rigid sweep, and SEA hip roll."""
    with open(profile_path) as stream:
        joint_table = yaml.safe_load(stream)['joints']
    joint_names = [j['name'] for j in joint_table]
    slot_of = {j['name']: int(j['slot']) for j in joint_table}

    report = {}

    # 1. Rigid step dry run using recorded left_knee_step /lowcmd.
    knee_slot = slot_of['left_knee_joint']
    truth_step = {
        'armature': 0.05, 'damping': 2.5, 'frictionloss': 0.8,
        'delay_ms': 6.0, 'tau_est_scale': 0.90,
    }
    raw_knee = extract_bag(os.path.join(bags_dir, '0216_excite_left_knee_step'))
    sim_knee, i_link_knee = _replay_mujoco_rigid(
        raw_knee, joint_names, knee_slot, mjcf_path, **truth_step, seed=1,
    )
    ser_knee = prepare_joint_series(sim_knee, knee_slot)
    segs_knee = split_step_segments(ser_knee['ts'], ser_knee['q_cmd'], ser_knee['phase_mask'])
    fit_knee = fit_rigid_step(ser_knee, segs_knee, i_link_urdf=i_link_knee, n_boot=50, seed=0)
    truth_i_knee = i_link_knee + truth_step['armature']
    report['rigid_step_knee'] = {
        'truth': {**truth_step, 'I_total': truth_i_knee, 'I_link': i_link_knee},
        'recovered': {
            'I_total': fit_knee['I_kg_m2'],
            'armature': fit_knee['armature_kg_m2'],
            'damping': fit_knee['b_nms_rad'],
            'frictionloss': fit_knee['c_nm'],
            'delay_ms': fit_knee['delay_ms'],
            'tau_est_scale': fit_knee['tau_est_fit']['ratio_zero_int'],
            'r2': fit_knee['r2'],
        },
        'abs_error': {
            'I_total': abs(fit_knee['I_kg_m2'] - truth_i_knee),
            'armature': abs(fit_knee['armature_kg_m2'] - truth_step['armature']),
            'damping': abs(fit_knee['b_nms_rad'] - truth_step['damping']),
            'frictionloss': abs(fit_knee['c_nm'] - truth_step['frictionloss']),
            'delay_ms': abs(fit_knee['delay_ms'] - truth_step['delay_ms']),
            'tau_est_scale': abs(
                fit_knee['tau_est_fit']['ratio_zero_int'] - truth_step['tau_est_scale']
            ),
        },
    }

    # 2. Multi-speed sweep dry run using recorded left_knee_sweep_{0.05,0.1,0.2} /lowcmd.
    truth_sweep = {'armature': 0.05, 'damping': 2.5, 'frictionloss': 0.8, 'delay_ms': 4.0}
    run_list = []
    for spd in (0.05, 0.1, 0.2):
        bname = f'0216_excite_left_knee_sweep_{spd:g}'
        raw_sw = extract_bag(os.path.join(bags_dir, bname))
        sim_sw, _ = _replay_mujoco_rigid(
            raw_sw, joint_names, knee_slot, mjcf_path,
            armature=truth_sweep['armature'],
            damping=truth_sweep['damping'],
            frictionloss=truth_sweep['frictionloss'],
            delay_ms=truth_sweep['delay_ms'],
            seed=2,
        )
        ser_sw = prepare_joint_series(sim_sw, knee_slot)
        legs = select_sweep_legs(ser_sw['ts'], ser_sw['q_cmd'], ser_sw['phase_mask'], spd)
        run_list.append((spd, ser_sw, legs, bname))
    fit_sw = fit_rigid_sweep(run_list, delay_s=0.004, n_boot=50, seed=0)
    report['rigid_sweep_knee'] = {
        'truth': truth_sweep,
        'recovered': {
            'frictionloss': fit_sw['c_nm'],
            'damping': fit_sw['b_nms_rad'],
            'r2': fit_sw['r2'],
        },
        'abs_error': {
            'frictionloss': abs(fit_sw['c_nm'] - truth_sweep['frictionloss']),
            'damping': abs(fit_sw['b_nms_rad'] - truth_sweep['damping']),
        },
    }

    # 3. Hip-roll SEA dry run using recorded left_hip_roll_{chirp,step} /lowcmd.
    hr_slot = slot_of['left_hip_roll_joint']
    truth_sea = {'J': 0.08, 'k': 2000.0, 'c': 10.0, 'b_link': 4.0, 'delay_ms': 8.0}
    raw_ch = extract_bag(os.path.join(bags_dir, '0216_excite_left_hip_roll_chirp'))
    raw_st = extract_bag(os.path.join(bags_dir, '0216_excite_left_hip_roll_step'))
    sim_ch, i_link_hr = _replay_mujoco_sea(
        raw_ch, joint_names, hr_slot, mjcf_path,
        j_rotor=truth_sea['J'], k_spring=truth_sea['k'], c_spring=truth_sea['c'],
        b_link=truth_sea['b_link'], delay_ms=truth_sea['delay_ms'], seed=3,
    )
    sim_st, _ = _replay_mujoco_sea(
        raw_st, joint_names, hr_slot, mjcf_path,
        j_rotor=truth_sea['J'], k_spring=truth_sea['k'], c_spring=truth_sea['c'],
        b_link=truth_sea['b_link'], delay_ms=truth_sea['delay_ms'], seed=4,
    )
    ser_ch = prepare_joint_series(sim_ch, hr_slot)
    ser_st = prepare_joint_series(sim_st, hr_slot)
    fit_sea = fit_hip_roll_sea(
        ser_ch, [ser_st], i_link=i_link_hr, gravity_k=35.0,
        onset_weight=1.0, n_boot=10, seed=0,
    )
    report['hip_roll_sea'] = {
        'truth': {**truth_sea, 'I_link': i_link_hr},
        'recovered': {
            'J': fit_sea['J_kg_m2'],
            'k': fit_sea['k_nm_rad'],
            'c': fit_sea['c_nms_rad'],
            'b_link': fit_sea['b_link_nms_rad'],
            'delay_ms': fit_sea['delay_ms'],
            'r2_step': fit_sea['r2'],
        },
        'abs_error': {
            'J': abs(fit_sea['J_kg_m2'] - truth_sea['J']),
            'k': abs(fit_sea['k_nm_rad'] - truth_sea['k']),
            'c': abs(fit_sea['c_nms_rad'] - truth_sea['c']),
            'b_link': abs(fit_sea['b_link_nms_rad'] - truth_sea['b_link']),
            'delay_ms': abs(fit_sea['delay_ms'] - truth_sea['delay_ms']),
        },
    }
    return report


def main(argv=None):
    """Run MuJoCo dry-run validation and print parameter recovery errors."""
    p = argparse.ArgumentParser(description='MuJoCo dry-run validation of Phase B fitters.')
    p.add_argument('--bags', required=True, help='directory containing 0216_* bags')
    p.add_argument('--mjcf', default=DEFAULT_MJCF, help='path to h1_2_magpie.xml')
    p.add_argument('--out', default=None, help='optional JSON path to save recovery report')
    args = p.parse_args(argv)
    rep = run_dry_run(args.bags, mjcf_path=args.mjcf)
    print(json.dumps(rep, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as stream:
            json.dump(rep, stream, indent=2)


if __name__ == '__main__':
    main()

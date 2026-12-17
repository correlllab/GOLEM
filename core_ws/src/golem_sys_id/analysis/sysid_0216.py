"""
Single entry point for the 2026-12-16 H1-2 SysID bag analysis pipeline.

Usage:
    python3 -m analysis.sysid_0216 --bags <bags_dir> --out <out_dir> [--cache <dir>] [--workers 4]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import traceback

import numpy as np
import yaml

from .cdr_extract import extract_bag_cached
from .models import (
    fit_ankle_linkage,
    fit_hip_roll_sea,
    fit_imu_feet,
    fit_imu_static,
    fit_rigid_step,
    fit_rigid_sweep,
    fit_stops_and_ankles,
    prepare_joint_series,
)
from .phases import select_sweep_legs, split_step_segments
from .plots import (
    plot_ankle_envelope,
    plot_hip_roll_sea,
    plot_step_fit,
    plot_summary_bars,
    plot_sweep_fit,
)
from .urdf_kinematics import UrdfModel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
DEFAULT_URDF = os.path.join(REPO_ROOT, 'CL_Assets', 'ros_assets', 'h1_2_magpie.urdf')
DEFAULT_PROFILE = os.path.join(
    REPO_ROOT, 'core_ws', 'src', 'golem_safety', 'robots', 'h12.yaml',
)
DEFAULT_LIMITS = os.path.join(
    REPO_ROOT, 'CL_Assets', 'robots', 'h1_2', 'joint_limits.yaml',
)

SWEEP_SPEEDS = (0.05, 0.1, 0.2)
SWEEP_JOINTS = (
    'left_hip_yaw_joint', 'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_knee_joint',
    'right_hip_yaw_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_knee_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_elbow_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_elbow_joint',
)
ANKLE_JOINTS = {
    'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_ankle_pitch_joint', 'right_ankle_roll_joint',
}


def step_bag_name(joint_name: str) -> str:
    """Return the 2026-12-16 primary step bag name for a body joint."""
    stem = joint_name.replace('_joint', '')
    if 'wrist' in joint_name:
        return f'0216_wrist_step_{stem}'
    return f'0216_excite_{stem}_step'


def sweep_bag_name(joint_name: str, speed: float) -> str:
    """Return the 2026-12-16 sweep bag name for joint_name at speed (0.05, 0.1, 0.2)."""
    stem = joint_name.replace('_joint', '')
    return f'0216_excite_{stem}_sweep_{speed:g}'


def manifest_bags(joint_names: list) -> list:
    """Return the ordered list of all 82 2026-12-16 SysID bags from bags/README.md."""
    bags = [
        '0216_imu_hung',
        '0216_encoders',
        '0216_encoders_ankles',
        '0216_imucal_A1', '0216_imucal_B1', '0216_imucal_A2', '0216_imucal_B2',
        '0216_excite_left_hip_roll_chirp', '0216_excite_right_hip_roll_chirp',
        '0216_excite_left_hip_roll_step_kp100', '0216_excite_right_hip_roll_step_kp100',
        '0216_paper15dof_engage2', '0216_paper15dof_engage3',
    ]
    for name in joint_names:
        bags.append(step_bag_name(name))
    for name in SWEEP_JOINTS:
        for spd in SWEEP_SPEEDS:
            bags.append(sweep_bag_name(name, spd))
    return sorted(set(bags))


def _extract_worker(args: tuple) -> tuple:
    """Extract one bag into cache_dir; returns (name, npz_path, sha256, error_str)."""
    bag_name, bag_dir, cache_dir = args
    try:
        npz_path, oid = extract_bag_cached(bag_dir, cache_dir)
        return bag_name, npz_path, oid, None
    except Exception as exc:  # noqa: BLE001
        return bag_name, None, None, f'{type(exc).__name__}: {exc}'


def _fit_joint_worker(args: tuple) -> tuple:
    """Fit step, secondary kp100 step, and sweeps for one body joint."""
    (
        jname, slot, joint_names, slot_of, i_link_neutral_val,
        urdf_path, extracted, fig_dir, make_plots, n_boot, seed,
    ) = args
    urdf = UrdfModel(urdf_path)
    entry = {
        'slot': slot,
        'I_link_urdf_neutral_kg_m2': float(i_link_neutral_val),
    }
    local_errors = []

    bname = step_bag_name(jname)
    if bname in extracted:
        try:
            d = _load_npz(extracted[bname])
            series = prepare_joint_series(d, slot)
            if series['unexpected_slots']:
                local_errors.append({
                    'bag': bname, 'stage': 'integrity',
                    'error': f'unexpected commanded slots {series["unexpected_slots"]}',
                })
            else:
                segs = split_step_segments(series['ts'], series['q_cmd'], series['phase_mask'])
                q_map = {n: float(series['q_pose_median'][slot_of[n]]) for n in joint_names}
                i_link_pose = urdf.crba_diagonal(q_map, [jname])[jname]
                i_link_free = urdf.crba_free_base_diagonal(q_map, [jname])[jname]
                if jname in ANKLE_JOINTS:
                    fit = fit_ankle_linkage(
                        series, segs, foot_inertia_urdf=i_link_pose,
                        n_boot=min(n_boot, 30), seed=seed + slot,
                    )
                else:
                    fit = fit_rigid_step(
                        series, segs, i_link_urdf=i_link_pose,
                        i_link_urdf_free=i_link_free,
                        n_boot=min(n_boot, 30), seed=seed + slot,
                    )
                m_ph = series['phase_mask']
                dq_j = series['dq_q'][m_ph]
                gy = d['ls_gyro'][m_ph].astype(np.float64)
                denom = float(np.dot(dq_j, dq_j))
                if denom > 1e-6:
                    fit['torso_gyro_recoil_slope'] = [
                        float(np.dot(dq_j, gy[:, ax]) / denom) for ax in range(3)
                    ]
                fit['source_bag'] = bname
                if make_plots:
                    plot_step_fit(
                        jname, bname, series, segs, fit,
                        os.path.join(fig_dir, f'step_{jname}.png'),
                    )
                entry['step'] = _strip_private(fit)
        except Exception as exc:  # noqa: BLE001
            local_errors.append({
                'bag': bname, 'stage': 'step',
                'error': f'{type(exc).__name__}: {exc}',
            })

    if jname in ('left_hip_roll_joint', 'right_hip_roll_joint'):
        b_kp100 = f'0216_excite_{jname.replace("_joint", "")}_step_kp100'
        if b_kp100 in extracted:
            try:
                d2 = _load_npz(extracted[b_kp100])
                ser2 = prepare_joint_series(d2, slot)
                if not ser2['unexpected_slots']:
                    segs2 = split_step_segments(ser2['ts'], ser2['q_cmd'], ser2['phase_mask'])
                    q_map2 = {n: float(ser2['q_pose_median'][slot_of[n]]) for n in joint_names}
                    i_link2 = urdf.crba_diagonal(q_map2, [jname])[jname]
                    i_free2 = urdf.crba_free_base_diagonal(q_map2, [jname])[jname]
                    fit2 = fit_rigid_step(
                        ser2, segs2, i_link_urdf=i_link2, i_link_urdf_free=i_free2,
                        n_boot=min(n_boot, 30), seed=seed + 100 + slot,
                    )
                    fit2['source_bag'] = b_kp100
                    entry['step_kp100'] = _strip_private(fit2)
            except Exception as exc:  # noqa: BLE001
                local_errors.append({'bag': b_kp100, 'stage': 'step_kp100', 'error': str(exc)})

    if jname in SWEEP_JOINTS:
        run_list = []
        sw_bags = []
        for spd in SWEEP_SPEEDS:
            sb = sweep_bag_name(jname, spd)
            if sb not in extracted:
                continue
            try:
                ds = _load_npz(extracted[sb])
                sers = prepare_joint_series(ds, slot)
                if sers['unexpected_slots']:
                    local_errors.append({
                        'bag': sb, 'stage': 'integrity',
                        'error': f'unexpected commanded slots {sers["unexpected_slots"]}',
                    })
                    continue
                legs = select_sweep_legs(sers['ts'], sers['q_cmd'], sers['phase_mask'], spd)
                if legs.any():
                    run_list.append((spd, sers, legs, sb))
                    sw_bags.append(sb)
            except Exception as exc:  # noqa: BLE001
                local_errors.append({'bag': sb, 'stage': 'sweep_load', 'error': str(exc)})
        if len(run_list) >= 2:
            try:
                sw_fit = fit_rigid_sweep(run_list, n_boot=n_boot, seed=seed + 200 + slot)
                sw_fit['source_bags'] = sw_bags
                if make_plots:
                    plot_sweep_fit(
                        jname, sw_fit, os.path.join(fig_dir, f'sweep_{jname}.png'),
                    )
                entry['sweep'] = _strip_private(sw_fit)
            except Exception as exc:  # noqa: BLE001
                local_errors.append({
                    'bag': ','.join(sw_bags), 'stage': 'sweep', 'error': str(exc),
                })

    return jname, entry, local_errors


def _strip_private(obj):
    """Recursively drop keys starting with '_' and convert numpy scalars for YAML/JSON."""
    if isinstance(obj, dict):
        return {
            str(k): _strip_private(v)
            for k, v in obj.items()
            if not str(k).startswith('_')
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_private(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else round(val, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _load_npz(path: str) -> dict:
    """Load an extracted .npz file into a plain dict of arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_pipeline(
    bags_dir: str,
    out_dir: str,
    cache_dir: str = None,
    urdf_path: str = DEFAULT_URDF,
    profile_path: str = DEFAULT_PROFILE,
    limits_path: str = DEFAULT_LIMITS,
    workers: int = 4,
    make_plots: bool = True,
    n_boot: int = 200,
    n_boot_sea: int = 24,
    seed: int = 0,
) -> dict:
    """Run the complete 2026-12-16 SysID analysis pipeline and write YAML/JSON + figures."""
    os.makedirs(out_dir, exist_ok=True)
    if cache_dir is None:
        cache_dir = os.path.join(out_dir, 'npz_cache')
    fig_dir = os.path.join(out_dir, 'figures')
    if make_plots:
        os.makedirs(fig_dir, exist_ok=True)

    with open(profile_path) as stream:
        joint_table = yaml.safe_load(stream)['joints']
    joint_names = [j['name'] for j in joint_table]
    slot_of = {j['name']: int(j['slot']) for j in joint_table}

    limits_yaml = None
    if limits_path and os.path.exists(limits_path):
        with open(limits_path) as stream:
            limits_yaml = yaml.safe_load(stream)

    urdf = UrdfModel(urdf_path)
    i_link_neutral = urdf.crba_diagonal({}, joint_names)

    # 1. Extract all present manifest bags once into cache (parallel up to workers).
    expected_bags = manifest_bags(joint_names)
    tasks = []
    missing_bags = []
    for name in expected_bags:
        bdir = os.path.join(bags_dir, name)
        if os.path.isdir(bdir):
            tasks.append((name, bdir, cache_dir))
        else:
            missing_bags.append(name)

    extracted = {}
    bag_hashes = {}
    errors = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, 4)) as pool:
            res_iter = list(pool.map(_extract_worker, tasks))
    else:
        res_iter = [_extract_worker(t) for t in tasks]

    for name, npz_path, oid, err in res_iter:
        if err:
            errors.append({'bag': name, 'stage': 'extract', 'error': err})
        else:
            extracted[name] = npz_path
            bag_hashes[name] = oid

    results = {
        'metadata': {
            'dataset': '2026-12-16_h12_sysid',
            'seed': int(seed),
            'n_boot': int(n_boot),
            'n_boot_sea': int(n_boot_sea),
            'n_manifest_bags': len(expected_bags),
            'n_extracted_bags': len(extracted),
            'missing_bags': missing_bags,
            'urdf': (
                os.path.relpath(urdf_path, REPO_ROOT)
                if urdf_path.startswith(REPO_ROOT)
                else urdf_path
            ),
        },
        'bag_hashes': dict(sorted(bag_hashes.items())),
        'errors': errors,
        'imu_static': None,
        'imu_feet': None,
        'stops_and_ankles': None,
        'hip_roll_sea': {},
        'joints': {},
    }

    # 2. Item 1: Static IMU hung.
    if '0216_imu_hung' in extracted:
        try:
            d_imu = _load_npz(extracted['0216_imu_hung'])
            res_imu = fit_imu_static(d_imu, inclinometer_deg=(1.3, 0.2), n_boot=n_boot, seed=seed)
            res_imu['source_bag'] = '0216_imu_hung'
            results['imu_static'] = res_imu
        except Exception as exc:  # noqa: BLE001
            errors.append({'bag': '0216_imu_hung', 'stage': 'imu_static', 'error': str(exc)})

    # 3. Item 2: Encoders and ankle stops.
    if '0216_encoders' in extracted and '0216_encoders_ankles' in extracted:
        try:
            d_enc = _load_npz(extracted['0216_encoders'])
            d_ank = _load_npz(extracted['0216_encoders_ankles'])
            res_stops = fit_stops_and_ankles(
                d_enc, d_ank, joint_table, limits_yaml=limits_yaml, n_boot=n_boot, seed=seed,
            )
            res_stops['source_bags'] = ['0216_encoders', '0216_encoders_ankles']
            results['stops_and_ankles'] = res_stops
            if make_plots:
                plot_ankle_envelope(res_stops, os.path.join(fig_dir, 'ankle_stops_envelope.png'))
        except Exception as exc:  # noqa: BLE001
            errors.append({'bag': '0216_encoders', 'stage': 'stops', 'error': str(exc)})

    # 4. Item 7: Feet-based IMU calibration.
    imucal_names = ['0216_imucal_A1', '0216_imucal_B1', '0216_imucal_A2', '0216_imucal_B2']
    imucal_loaded = {k: _load_npz(extracted[k]) for k in imucal_names if k in extracted}
    if imucal_loaded:
        try:
            res_feet = fit_imu_feet(
                imucal_loaded, urdf, joint_names, stride=5, n_boot=n_boot, seed=seed,
            )
            res_feet['source_bags'] = sorted(imucal_loaded.keys())
            results['imu_feet'] = res_feet
        except Exception as exc:  # noqa: BLE001
            errors.append({'bag': '0216_imucal_*', 'stage': 'imu_feet', 'error': str(exc)})

    # 5-6. Items 3, 5 & 6: Per-joint step and sweep fits across all 27 body joints.
    joint_tasks = [
        (
            jname, slot_of[jname], joint_names, slot_of, i_link_neutral[jname],
            urdf_path, extracted, fig_dir, make_plots, n_boot, seed,
        )
        for jname in joint_names
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, 4)) as pool:
            joint_results = list(pool.map(_fit_joint_worker, joint_tasks))
    else:
        joint_results = [_fit_joint_worker(t) for t in joint_tasks]

    for jname, entry, local_errs in joint_results:
        results['joints'][jname] = entry
        errors.extend(local_errs)

    # 7. Item 4: Hip-roll SEA joint chirp + step (kp200 + kp100) fits.
    for side in ('left', 'right'):
        jname = f'{side}_hip_roll_joint'
        slot = slot_of[jname]
        b_ch = f'0216_excite_{side}_hip_roll_chirp'
        b_st200 = f'0216_excite_{side}_hip_roll_step'
        b_st100 = f'0216_excite_{side}_hip_roll_step_kp100'
        if b_ch in extracted and b_st200 in extracted:
            try:
                ser_ch = prepare_joint_series(_load_npz(extracted[b_ch]), slot)
                step_sers = [prepare_joint_series(_load_npz(extracted[b_st200]), slot)]
                src_bags = [b_ch, b_st200]
                if b_st100 in extracted:
                    step_sers.append(prepare_joint_series(_load_npz(extracted[b_st100]), slot))
                    src_bags.append(b_st100)
                q_map = {n: float(ser_ch['q_pose_median'][slot_of[n]]) for n in joint_names}
                i_link_hr = urdf.crba_diagonal(q_map, [jname])[jname]
                # Linearized gravity stiffness from rigid step g1 if available.
                g_k = max(
                    0.0, float(results['joints'][jname].get('step', {}).get('g1_nm_rad', 0.0)),
                )
                sea_fit = fit_hip_roll_sea(
                    ser_ch, step_sers, i_link=i_link_hr, gravity_k=g_k,
                    onset_weight=1.0, n_boot=n_boot_sea,
                    seed=seed + (300 if side == 'left' else 301),
                )
                sea_fit['source_bags'] = src_bags
                results['hip_roll_sea'][side] = sea_fit
                if make_plots:
                    plot_hip_roll_sea(
                        side, sea_fit, os.path.join(fig_dir, f'sea_{side}_hip_roll.png'),
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append({
                    'bag': b_ch, 'stage': 'hip_roll_sea',
                    'error': f'{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}',
                })

    if make_plots:
        plot_summary_bars(results, os.path.join(fig_dir, 'summary_27joints.png'))

    clean = _strip_private(results)
    yaml_path = os.path.join(out_dir, 'results_0216.yaml')
    json_path = os.path.join(out_dir, 'results_0216.json')
    with open(yaml_path, 'w') as stream:
        yaml.safe_dump(clean, stream, sort_keys=True, width=110)
    with open(json_path, 'w') as stream:
        json.dump(clean, stream, sort_keys=True, indent=2)
    return clean


def main(argv=None):
    """Run the 2026-12-16 SysID analysis CLI."""
    p = argparse.ArgumentParser(description='Analyse all 2026-12-16 H1-2 SysID bags.')
    p.add_argument('--bags', required=True, help='directory containing 0216_* rosbag2 folders')
    p.add_argument('--out', required=True, help='output directory for results and figures')
    p.add_argument('--cache', default=None, help='directory for cached extracted .npz files')
    p.add_argument('--urdf', default=DEFAULT_URDF, help='path to h1_2_magpie.urdf')
    p.add_argument('--profile', default=DEFAULT_PROFILE, help='path to golem_safety h12.yaml')
    p.add_argument('--limits', default=DEFAULT_LIMITS, help='path to CL_Assets joint_limits.yaml')
    p.add_argument('--workers', type=int, default=4, help='parallel bag extraction workers (<=4)')
    p.add_argument('--no-plots', action='store_true', help='skip generating diagnostic PNGs')
    p.add_argument(
        '--n-boot', type=int, default=200, help='bootstrap resamples for rigid/IMU/stops',
    )
    p.add_argument('--n-boot-sea', type=int, default=24, help='bootstrap resamples for SEA fits')
    p.add_argument('--seed', type=int, default=0, help='deterministic RNG seed')
    args = p.parse_args(argv)

    res = run_pipeline(
        bags_dir=args.bags,
        out_dir=args.out,
        cache_dir=args.cache,
        urdf_path=args.urdf,
        profile_path=args.profile,
        limits_path=args.limits,
        workers=min(max(args.workers, 1), 4),
        make_plots=not args.no_plots,
        n_boot=args.n_boot,
        n_boot_sea=args.n_boot_sea,
        seed=args.seed,
    )
    print(
        f'sysid_0216 done: {res["metadata"]["n_extracted_bags"]}/'
        f'{res["metadata"]["n_manifest_bags"]} bags extracted, '
        f'{len(res["errors"])} errors -> {os.path.join(args.out, "results_0216.yaml")}'
    )


if __name__ == '__main__':
    main()

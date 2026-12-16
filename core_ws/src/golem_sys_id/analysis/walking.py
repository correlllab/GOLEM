"""
Analyse the lmg_deploy walking bags: events, command tracking, leg symmetry and gait timing.

    python3 walking.py overview|tracking|legs|gait [--npz-dir DIR]
    python3 walking.py drift --bag <npz> [--window START END]

- overview: per bag, the policy's states, the cmd_vel windows, the odometry span and the
  /rosout lines about engaging, goals and estops;
- tracking: body velocity from FAST-LIO (rotated upright, sysid_common.body_frame_odometry)
  against /cmd_vel per walk segment, with the lag fitted, then measured = gain * cmd + bias
  pooled over the segments;
- legs: left against right leg (the right mirrored into the left's convention) in each stand
  and walk segment: mean q, tau_est, tracking error q_cmd - q, kp, and the torso IMU's roll
  and pitch;
- gait: each leg's stance and swing time from knee load (filtered, with hysteresis), and the
  torso gyro's yaw rate while walking less while standing;
- drift: over a window of a standing bag (s from its first /lowstate; default all of it), the
  pelvis's drift over the floor from FAST-LIO (rotated upright): its least-squares rate
  (mm/min), the net drift and path length over 1 s means (mm; the raw path is FAST-LIO's
  jitter), and the heading change (deg, deg/min).

The segment windows (s from the bag's first /lowstate) are read off the overview.
"""

import numpy as np

import sysid_common as common

BAGS = ['coop150k_walk_ankleoffsets_2026-11-24_1418', 'coop150k_walk_ankleoffsets_2026-11-24_1433',
        'lmg_legsenergy200k_s43_2026-11-20_1157', 'lmg_legsenergy200k_s43_2026-11-20_1449',
        'coop150k_standing_1', 'coop150k_standing_2']
# Nav2 walk windows and the /cmd_vel topic each bag recorded (1433 lacks /cmd_vel).
WALKS = {
    'coop150k_walk_ankleoffsets_2026-11-24_1418': ('cmd_vel', [(47.7, 56.4)]),
    'coop150k_walk_ankleoffsets_2026-11-24_1433': ('cmd_vel_nav', [(18.1, 27.4)]),
    'coop150k_standing_1': ('cmd_vel', [(85.5, 93.3), (116.4, 126.7)]),
    'coop150k_standing_2': ('cmd_vel', [(39.6, 71.0)]),
}
# Stand and straight-walk windows for the leg and gait comparisons.
LEG_SEGMENTS = {
    'coop150k_walk_ankleoffsets_2026-11-24_1418': {'stand': (30, 47), 'walk': (48, 56.5)},
    'coop150k_walk_ankleoffsets_2026-11-24_1433': {'stand': (35, 55), 'walk': (18.5, 27.5)},
    'coop150k_standing_1': {'stand': (50, 84), 'walk': (86, 93.3)},
    'coop150k_standing_2': {'stand': (18, 39)},
}
EVENT_WORDS = ['estop', 'engag', 'fault', 'latched', 'goal', 'Goal', 'confirm', 'policy']


def overview(npz_dir: str):
    """Print each bag's states, cmd_vel windows, odometry span and key /rosout lines."""
    for bag in BAGS:
        d = common.load(npz_dir, bag)
        t0 = d['ls_t'][0]
        print(f'\n=== {bag}: {common.seconds(d, "ls_t", t0)[-1]:.0f} s')
        if 'marl_deploy_node__state__d' in d:
            states = zip(common.seconds(d, 'marl_deploy_node__state__t', t0),
                         d['marl_deploy_node__state__d'])
            print('  state:', [(round(float(t), 1), s) for t, s in states])
        for key in ['cmd_vel', 'cmd_vel_nav']:
            if key + '__v' in d and len(d[key + '__v']):
                v, t = d[key + '__v'], common.seconds(d, key + '__t', t0)
                moving = np.abs(v).sum(1) > 1e-3
                if moving.any():
                    print(f'  {key}: moving {t[moving].min():.1f}-{t[moving].max():.1f} s, mean '
                          f'vx {v[moving, 0].mean():+.3f} vy {v[moving, 1].mean():+.3f} '
                          f'wz {v[moving, 2].mean():+.3f}')
        if 'Odometry__p' in d:
            p = d['Odometry__p']
            path = np.sum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))
            print(f'  odometry path {path:.1f} m (a standing robot with tens of m has diverged)')
        if 'rosout__s' in d:
            for t, line in zip(common.seconds(d, 'rosout__t', t0), d['rosout__s']):
                if any(w in line for w in EVENT_WORDS):
                    print(f'   [{t:6.1f}] {line[:160]}')


def segment_velocity(d, cmd_key: str, start: float, end: float):
    """Return (command, measured) [vx, vy, wz] in one walk segment, at the best-fitting lag."""
    t0 = d['ls_t'][0]
    t_ns, xy, yaw = common.body_frame_odometry(d)
    to = (t_ns - t0) / 1e9
    tc, cmd = common.seconds(d, cmd_key + '__t', t0), d[cmd_key + '__v']
    m = (to >= start) & (to <= end + 1.5)
    tt, p, y = to[m], xy[m], yaw[m]
    k = 5   # samples each side: a 0.33 s central difference at FAST-LIO's 30 Hz
    dt = tt[2 * k:] - tt[:-2 * k]
    vxw, vyw = (p[2 * k:, 0] - p[:-2 * k, 0]) / dt, (p[2 * k:, 1] - p[:-2 * k, 1]) / dt
    wz = (y[2 * k:] - y[:-2 * k]) / dt
    yc, tm = y[k:-k], tt[k:-k]
    meas = np.c_[np.cos(yc) * vxw + np.sin(yc) * vyw, -np.sin(yc) * vxw + np.cos(yc) * vyw, wz]
    best = None
    for lag in np.arange(0.0, 1.01, 0.1):
        idx = np.clip(np.searchsorted(tc, tm - lag) - 1, 0, len(tc) - 1)
        sel = tm - lag <= end
        err = np.sum((meas[sel] - cmd[idx][sel]) ** 2)
        if best is None or err < best[0]:
            best = (err, lag, cmd[idx][sel], meas[sel])
    return best[1:]


def tracking(npz_dir: str):
    """Print each segment's lag and mean error, then the pooled gain and bias per axis."""
    cmds, meas = [], []
    for bag, (cmd_key, windows) in WALKS.items():
        d = common.load(npz_dir, bag)
        for start, end in windows:
            lag, c, m = segment_velocity(d, cmd_key, start, end)
            cmds.append(c)
            meas.append(m)
            print(f'{bag} {start}-{end} s: lag {lag:.1f} s, mean cmd {np.round(c.mean(0), 3)}, '
                  f'meas {np.round(m.mean(0), 3)}, meas - cmd {np.round((m - c).mean(0), 3)}')
    c, m = np.vstack(cmds), np.vstack(meas)
    print(f'\npooled: {len(c)} samples')
    for i, axis in enumerate(['vx', 'vy', 'wz']):
        a = np.c_[c[:, i], np.ones(len(c))]
        (gain, bias), *_ = np.linalg.lstsq(a, m[:, i], rcond=None)
        print(f'  {axis}: meas = {gain:.2f} * cmd {bias:+.3f} '
              f'(residual rms {(m[:, i] - a @ [gain, bias]).std():.3f})')


def legs(npz_dir: str):
    """Print left against right leg means in each stand and walk segment."""
    for bag, segments in LEG_SEGMENTS.items():
        d = common.load(npz_dir, bag)
        t0 = d['ls_t'][0]
        ts, tc = common.seconds(d, 'ls_t', t0), common.seconds(d, 'lc_t', t0)
        q, tau = d['ls_q'], d['ls_tau']
        idx = np.clip(np.searchsorted(tc, ts) - 1, 0, len(tc) - 1)
        q_cmd, kp = d['lc_q'][idx], d['lc_kp'][idx]
        for name, (start, end) in segments.items():
            m = (ts >= start) & (ts <= end)
            print(f'\n{bag} [{name} {start}-{end} s] (right mirrored; diff = right - left)')
            print(f'  {"":11s} {"q L":>7s} {"q R":>7s} {"diff":>7s} | {"tau L":>6s} '
                  f'{"tau R":>6s} | {"err L":>7s} {"err R":>7s} {"diff":>7s} | kp L/R')
            for j, joint in enumerate(common.LEG):
                s = common.LEG_MIRROR[j]
                q_l, q_r = q[m, j].mean(), s * q[m, 6 + j].mean()
                t_l, t_r = tau[m, j].mean(), s * tau[m, 6 + j].mean()
                e_l = (q_cmd[m, j] - q[m, j]).mean()
                e_r = s * (q_cmd[m, 6 + j] - q[m, 6 + j]).mean()
                print(f'  {joint:11s} {q_l:+7.3f} {q_r:+7.3f} {q_r - q_l:+7.3f} | {t_l:+6.1f} '
                      f'{t_r:+6.1f} | {e_l:+7.3f} {e_r:+7.3f} {e_r - e_l:+7.3f} | '
                      f'{kp[m, j].mean():.0f}/{kp[m, 6 + j].mean():.0f}')
            rpy = np.degrees(d['ls_rpy'][m].mean(0))
            hip_yaw_l, hip_yaw_r = q[m, 0].max(), -q[m, 6].min()
            print(f'  torso IMU roll {rpy[0]:+.2f} pitch {rpy[1]:+.2f} deg; hip yaw outward '
                  f'peak L {hip_yaw_l:+.3f} R {hip_yaw_r:+.3f}')


def stance_swing(knee_tau: np.ndarray) -> tuple:
    """Return (stance s, swing s) lists of one leg from its knee tau_est, with hysteresis."""
    x = np.convolve(knee_tau, np.ones(25) / 25, mode='same')   # 50 ms moving mean
    lo, hi = np.percentile(x, 20), np.percentile(x, 80)
    on, off = lo + 0.6 * (hi - lo), lo + 0.4 * (hi - lo)   # knee tau is negative under load
    loaded = np.zeros(len(x), bool)
    state = x[0] < off
    for i, v in enumerate(x):
        state = (v < on) if state else (v < off)
        loaded[i] = state
    runs = np.split(loaded, np.flatnonzero(np.diff(loaded.astype(int))) + 1)[1:-1]
    stance = [len(r) / common.STATE_HZ for r in runs if r[0]]
    swing = [len(r) / common.STATE_HZ for r in runs if not r[0]]
    return stance, swing


def gait(npz_dir: str):
    """Print each leg's stance and swing time and the walk's yaw rate from the torso gyro."""
    for bag, segments in LEG_SEGMENTS.items():
        if 'walk' not in segments:
            continue
        d = common.load(npz_dir, bag)
        t = common.seconds(d, 'ls_t', d['ls_t'][0])
        walk = (t >= segments['walk'][0]) & (t <= segments['walk'][1])
        stand = (t >= segments['stand'][0]) & (t <= segments['stand'][1])
        for side, knee in (('L', 3), ('R', 9)):
            stance, swing = stance_swing(d['ls_tau'][walk, knee])
            print(f'{bag} {side}: {len(swing)} swings, stance {np.mean(stance):.3f}'
                  f'+-{np.std(stance):.3f} s, swing {np.mean(swing):.3f}+-{np.std(swing):.3f} s')
        gz = d['ls_gyro'][walk, 2].mean() - d['ls_gyro'][stand, 2].mean()
        print(f'  torso gyro z, walk less stand: {gz:+.4f} rad/s')


def drift(bag_npz: str, window) -> None:
    """Print the pelvis's horizontal drift and heading change over a window of a standing bag."""
    d = np.load(bag_npz, allow_pickle=True)
    t0 = d['ls_t'][0]
    t_ns, xy, yaw = common.body_frame_odometry(d)
    t = (t_ns - t0) / 1e9
    start, end = window if window else (t[0], t[-1])
    m = (t >= start) & (t <= end)
    if m.sum() < 2:
        raise SystemExit(f'no /Odometry in {start}-{end} s of {bag_npz}')
    tm, p, y = t[m], xy[m], yaw[m]
    minutes = (tm[-1] - tm[0]) / 60.0
    # 1 s means: FAST-LIO's ~30 Hz jitter would otherwise add up to metres of path
    bins = np.floor(tm - tm[0]).astype(int)
    p1 = np.array([p[bins == b].mean(0) for b in np.unique(bins)])
    net = np.linalg.norm(p1[-1] - p1[0]) * 1000.0
    path = np.sum(np.linalg.norm(np.diff(p1, axis=0), axis=1)) * 1000.0
    # least-squares drift rate over the window, mm/min
    a = np.c_[tm - tm[0], np.ones(len(tm))]
    vx, vy = (np.linalg.lstsq(a, p[:, k], rcond=None)[0][0] for k in (0, 1))
    rate = np.hypot(vx, vy) * 60000.0
    turn = np.degrees(y[-1] - y[0])
    print(f'{bag_npz} {tm[0]:.1f}-{tm[-1]:.1f} s ({minutes:.2f} min): pelvis drift rate '
          f'{rate:.1f} mm/min (least squares), net {net:.1f} mm and path {path:.1f} mm over '
          f'1 s means, heading {turn:+.2f} deg ({turn / minutes:+.2f} deg/min)')


def main():
    """Run the analysis named on the command line."""
    p = common.parser(__doc__.strip().splitlines()[0])
    p.add_argument('analysis', choices=['overview', 'tracking', 'legs', 'gait', 'drift'])
    p.add_argument('--bag', help='drift: the npz extract.py wrote for a standing bag')
    p.add_argument('--window', nargs=2, type=float, help='drift: s from the first /lowstate')
    args = p.parse_args()
    if args.analysis == 'drift':
        drift(args.bag, args.window)
        return
    {'overview': overview, 'tracking': tracking, 'legs': legs, 'gait': gait}[args.analysis](
        args.npz_dir)


if __name__ == '__main__':
    main()

"""
Analyse the H1-2's wrists: tracking while walking, and their motors-off friction.

    python3 wrists.py walk|split|coast|stiction|ident [--npz-dir DIR] [--limits LIMITS]
    python3 wrists.py step --bag <npz of a wrist_step bag> --joint <wrist joint>

- walk: per walking bag, engaged and walking, each wrist joint's gains, |q - q_cmd|
  percentiles, range, command range, nearest approach to its measured stop and largest |dq|;
  then pitch and yaw |q - q_cmd| pooled over the walks, binned by the torso's angular speed;
- split: the walks' signed q - q_cmd per wrist pitch and yaw: its mean (a steady offset), its
  std, and the 99th percentile of the error less its 1 s moving mean (the swing);
- coast: in the zero-torque runs, every coast-down from above 0.5 rad/s that does not end on
  a stop, fitted with a linear decay of dq (Coulomb friction) and an exponential one
  (viscous damping): deceleration, time constant and which fits better;
- stiction: in the zero-torque runs, how much of the time the shoulder or elbow swings
  (|dq| > 0.5 rad/s) each wrist stays still (|dq| < 0.02), and the holds of 0.3 s or more;
- ident: in the walking bags' engaged time (kp 20 / kd 1), fit tau = I ddq + b dq +
  c sign(dq) + an offset per window, over moving samples (|dq| > 0.05), for two torque sources:
  tau_est and the PD law kp (q_cmd - q) + kd (dq_cmd - dq) + tau_ff. I is the joint's whole
  effective inertia (rotor and distal links). ddq comes from differentiating dq twice, and its
  noise biases I low (errors in a regressor): read I as a lower bound. The 5-95% intervals
  come from 200 bootstrap resamples of 1 s blocks;
- step: a wrist_step run (launch/h12_wrist_step.launch.py, converted by extract.py): while the
  joint's gains are at full scale, fit the PD-law torque kp (q_cmd - q) - kd dq =
  I ddq + b dq + c sign(dq) + offset, with the inertia well excited (5-95% from 200 bootstrap
  resamples of whole steps), and print each step's overshoot and 2% settling time.

walk reads the measured stops from the table make_limits_yaml.py writes (--limits).
"""

import numpy as np
import sysid_common as common
import yaml

WRISTS = {17: 'L_wrist_roll', 18: 'L_wrist_pitch', 19: 'L_wrist_yaw',
          24: 'R_wrist_roll', 25: 'R_wrist_pitch', 26: 'R_wrist_yaw'}
PITCH_YAW = [18, 19, 25, 26]
# Policy running (s from the bag's first /lowstate), from walking.py overview.
ENGAGED = {
    'coop150k_walk_ankleoffsets_2026-11-24_1418': [(28.5, 61.5)],
    'coop150k_walk_ankleoffsets_2026-11-24_1433': [(0, 56)],
    'coop150k_standing_1': [(41.5, 178)],
    'coop150k_standing_2': [(17, 117)],
}
# Nav2 walks (s from the bag's first /lowstate), from walking.py overview.
WALK_WINDOWS = {
    'coop150k_walk_ankleoffsets_2026-11-24_1418': [(48, 56.5)],
    'coop150k_walk_ankleoffsets_2026-11-24_1433': [(18.5, 27.5)],
    'coop150k_standing_1': [(86, 93.3), (116.4, 126.7)],
    'coop150k_standing_2': [(39.6, 71)],
}


def tracking_arrays(d) -> tuple:
    """Return (t s, q, q_cmd, kp, kd, mode, |gyro|) per /lowstate; q_cmd the latest /lowcmd's."""
    t0 = d['ls_t'][0]
    ts, tc = common.seconds(d, 'ls_t', t0), common.seconds(d, 'lc_t', t0)
    idx = np.clip(np.searchsorted(tc, ts) - 1, 0, len(tc) - 1)
    return (ts, d['ls_q'], d['lc_q'][idx], d['lc_kp'][idx], d['lc_kd'][idx], d['lc_mode'][idx],
            np.linalg.norm(d['ls_gyro'], axis=1))


def in_windows(ts: np.ndarray, windows: list) -> np.ndarray:
    """Return the mask of ts inside any (start, end) window."""
    m = np.zeros(len(ts), bool)
    for start, end in windows:
        m |= (ts >= start) & (ts <= end)
    return m


def walk(npz_dir: str, limits_path: str):
    """Print the wrists' tracking per bag and the pooled error against body angular speed."""
    with open(limits_path) as stream:
        limits = yaml.safe_load(stream)['joints']
    names = list(limits)
    pooled_err, pooled_rate = [], []
    for bag in ENGAGED:
        d = common.load(npz_dir, bag)
        ts, q, q_cmd, kp, kd, mode, rate = tracking_arrays(d)
        dq = d['ls_dq']
        for label, windows in (('engaged', ENGAGED[bag]), ('walk', WALK_WINDOWS[bag])):
            m = in_windows(ts, windows)
            print(f'\n{bag} [{label}] {m.sum() / common.STATE_HZ:.0f} s; |gyro| mean '
                  f'{rate[m].mean():.2f} p95 {np.percentile(rate[m], 95):.2f} max '
                  f'{rate[m].max():.2f} rad/s')
            for s, name in WRISTS.items():
                err = np.abs(q[m, s] - q_cmd[m, s])
                lo = limits[names[s]]['lower']['measured_stop']
                hi = limits[names[s]]['upper']['measured_stop']
                to_stop = np.minimum(q[m, s] - lo, hi - q[m, s]).min()
                print(f'  {name:13s} kp {kp[m, s].mean():4.1f} kd {kd[m, s].mean():4.2f} mode '
                      f'{np.unique(mode[m, s])} | |q-q_cmd| median {np.median(err):.4f} p95 '
                      f'{np.percentile(err, 95):.4f} max {err.max():.4f} | q '
                      f'[{q[m, s].min():+.3f},{q[m, s].max():+.3f}] cmd '
                      f'[{q_cmd[m, s].min():+.3f},{q_cmd[m, s].max():+.3f}] | to stop '
                      f'{to_stop:.3f} | max|dq| {np.abs(dq[m, s]).max():.2f}')
            if label == 'walk':
                pooled_err.append(np.abs(q[m][:, PITCH_YAW] - q_cmd[m][:, PITCH_YAW]))
                pooled_rate.append(rate[m])
    err, rate = np.vstack(pooled_err), np.concatenate(pooled_rate)
    print('\nwalks, wrist pitch and yaw: |q - q_cmd| by torso angular speed')
    for lo, hi in [(0, .1), (.1, .2), (.2, .4), (.4, .8), (.8, 5)]:
        m = (rate >= lo) & (rate < hi)
        if m.any():
            print(f'  {lo:.1f}-{hi:.1f} rad/s: {m.sum() / common.STATE_HZ:5.1f} s, median '
                  f'{np.median(err[m]):.4f}, p95 {np.percentile(err[m], 95):.4f}, max '
                  f'{err[m].max():.4f}, above 0.1: {np.mean(err[m] > 0.1):.4f}')


def split(npz_dir: str):
    """Print the walks' wrist pitch and yaw error as a steady offset and a swing."""
    pooled = {s: [] for s in PITCH_YAW}
    for bag, windows in WALK_WINDOWS.items():
        d = common.load(npz_dir, bag)
        ts, q, q_cmd = tracking_arrays(d)[:3]
        m = in_windows(ts, windows)
        row = []
        for s in PITCH_YAW:
            e = q[m, s] - q_cmd[m, s]
            pooled[s].append(e)
            swing = e - np.convolve(e, np.ones(500) / 500, mode='same')   # less its 1 s mean
            row.append(f'{WRISTS[s]} mean {e.mean():+.3f} std {e.std():.3f} swing p99 '
                       f'{np.percentile(np.abs(swing[250:-250]), 99):.3f}')
        print(bag[:34], ' | '.join(row))
    print('\npooled walks, signed q - q_cmd:')
    for s in PITCH_YAW:
        e = np.concatenate(pooled[s])
        print(f'  {WRISTS[s]}: mean {e.mean():+.4f}, std {e.std():.4f}, '
              f'min {e.min():+.4f}, max {e.max():+.4f}')


def coast_fits(q: np.ndarray, dq_raw: np.ndarray) -> list:
    """Return (linear decel, exp time constant, R2 linear, R2 exp, s to stop, peak) per coast."""
    dq = np.convolve(dq_raw, np.ones(5) / 5, mode='same')
    lo, hi = q.min(), q.max()
    hz = int(common.STATE_HZ)
    fits, i = [], 1
    while i < len(dq) - hz:
        peak = abs(dq[i]) > 0.5 and abs(dq[i]) >= abs(dq[i - 1]) and abs(dq[i]) >= abs(dq[i + 1])
        if not peak:
            i += 1
            continue
        sign, j = np.sign(dq[i]), i
        while (j < len(dq) - 1 and sign * dq[j + 1] < sign * dq[j] + 0.02
               and sign * dq[j] > 0.03 and j - i < hz):
            j += 1
        seg = sign * dq[i:j + 1]
        # A motion that ends on a stop is ended by contact, not friction.
        on_stop = min(abs(q[j] - lo), abs(q[j] - hi)) < 0.03
        if j - i >= 10 and seg[-1] < 0.1 * seg[0] and not on_stop:
            k1, k2 = np.argmax(seg < 0.8 * seg[0]), np.argmax(seg < 0.15 * seg[0])
            if k2 - k1 >= 5:
                t, v = np.arange(k1, k2) / common.STATE_HZ, seg[k1:k2]
                lin, ex = np.polyfit(t, v, 1), np.polyfit(t, np.log(v), 1)
                ss = np.sum((v - v.mean()) ** 2)
                r2_lin = 1 - np.sum((v - np.polyval(lin, t)) ** 2) / ss
                r2_exp = 1 - np.sum((v - np.exp(np.polyval(ex, t))) ** 2) / ss
                fits.append((-lin[0], -1 / ex[0], r2_lin, r2_exp, len(seg) / hz, seg[0]))
        i = j + 1
    return fits


def coast(npz_dir: str):
    """Print each wrist joint's coast-down deceleration and decay shape, motors off."""
    runs = [common.load(npz_dir, b) for b in common.ZERO_TORQUE_BAGS[:2]]
    for s, name in WRISTS.items():
        f = np.array([x for d in runs for x in coast_fits(d['ls_q'][:, s], d['ls_dq'][:, s])])
        decel, tau, r2_lin, r2_exp, stop, peak = f.T
        print(f'{name:13s} {len(f):3d} coasts | peak {np.median(peak):.2f} rad/s | stops in '
              f'{np.median(stop):.3f} s | linear decel {np.median(decel):5.1f} rad/s^2 [IQR '
              f'{np.percentile(decel, 25):.1f}-{np.percentile(decel, 75):.1f}] R2 '
              f'{np.median(r2_lin):.3f} | exp time const {np.median(tau) * 1000:4.1f} ms R2 '
              f'{np.median(r2_exp):.3f} | linear better in {np.mean(r2_lin > r2_exp):.0%}')


def stiction(npz_dir: str):
    """Print how much a motors-off wrist stays still while the arm around it swings."""
    arms = {'L': ([13, 14, 15, 16], [17, 18, 19]), 'R': ([20, 21, 22, 23], [24, 25, 26])}
    for bag in common.ZERO_TORQUE_BAGS[:2]:
        dq = common.load(npz_dir, bag)['ls_dq']
        for side, (proximal, wrists) in arms.items():
            swinging = np.abs(dq[:, proximal]).max(1) > 0.5
            out = []
            for s in wrists:
                still = np.abs(dq[:, s]) < 0.02
                both = swinging & still
                runs = np.split(both, np.flatnonzero(np.diff(both.astype(int))) + 1)
                holds = sum(1 for r in runs if r[0] and len(r) >= 0.3 * common.STATE_HZ)
                out.append(f'{WRISTS[s]}: still {np.mean(still[swinging]):.0%}, {holds} holds')
            print(f'{bag} {side} arm swinging {swinging.sum() / common.STATE_HZ:.0f} s | '
                  + ' | '.join(out))


def ident_rows(npz_dir: str, slot: int, source: str) -> tuple:
    """Return (ddq, dq, tau, window id) over the engaged windows for one wrist joint."""
    hz = common.STATE_HZ
    rows, window = [], 0
    for bag, windows in ENGAGED.items():
        d = common.load(npz_dir, bag)
        ts, q, q_cmd = tracking_arrays(d)[:3]
        tc = common.seconds(d, 'lc_t', d['ls_t'][0])
        idx = np.clip(np.searchsorted(tc, ts) - 1, 0, len(tc) - 1)
        for start, end in windows:
            m = (ts >= start) & (ts <= end)
            dq_raw = d['ls_dq'][m, slot]
            dq = smooth(dq_raw)
            ddq = np.gradient(smooth(dq)) * hz
            if source == 'est':
                tau = d['ls_tau'][m, slot]
            else:
                kp, kd, dq_cmd, tau_ff = (d[k][idx][m, slot] for k in
                                          ('lc_kp', 'lc_kd', 'lc_dq', 'lc_tau'))
                tau = kp * (q_cmd[m, slot] - q[m, slot]) + kd * (dq_cmd - dq_raw) + tau_ff
            rows.append((ddq, dq, smooth(tau), np.full(m.sum(), window)))
            window += 1
    return tuple(np.concatenate([r[k] for r in rows]) for k in range(4))


def smooth(x: np.ndarray) -> np.ndarray:
    """Return x through an 18 ms moving mean (9 samples at 500 Hz)."""
    return np.convolve(x, np.ones(9) / 9, mode='same')


def ident_fit(ddq, dq, tau, window) -> np.ndarray:
    """Return [I, b, c] of tau = I ddq + b dq + c sign(dq) + an offset per window."""
    offsets = np.eye(int(window.max()) + 1)[window]
    x = np.c_[ddq, dq, np.sign(dq), offsets]
    coef, *_ = np.linalg.lstsq(x, tau, rcond=None)
    return coef[:3]


def ident(npz_dir: str):
    """Print each wrist joint's powered fit of inertia, damping and friction, both sources."""
    rng = np.random.default_rng(0)
    block = int(common.STATE_HZ)   # 1 s blocks for the bootstrap
    print(f'{"joint":13s} src | {"I kg*m^2 [5-95%]":>24s} | {"b N*m*s/rad":>11s} | '
          f'{"c N*m":>6s} | moving s')
    for slot, name in WRISTS.items():
        for source in ('est', 'pd'):
            ddq, dq, tau, window = ident_rows(npz_dir, slot, source)
            moving = np.abs(dq) > 0.05
            ddq, dq, tau, window = ddq[moving], dq[moving], tau[moving], window[moving]
            inertia, damping, friction = ident_fit(ddq, dq, tau, window)
            starts = np.arange(0, len(dq) - block, block)
            boot = []
            for _ in range(200):
                pick = np.concatenate([np.arange(s, s + block)
                                       for s in rng.choice(starts, len(starts))])
                boot.append(ident_fit(ddq[pick], dq[pick], tau[pick], window[pick])[0])
            lo, hi = np.percentile(boot, [5, 95])
            print(f'{name:13s} {source:3s} | {inertia:7.4f} [{lo:7.4f},{hi:7.4f}] | '
                  f'{damping:11.3f} | {friction:6.3f} | {moving.sum() / common.STATE_HZ:.0f}')


def step(bag_npz: str, joint: str):
    """Print a wrist_step run's fitted inertia, damping and friction, and each step's response."""
    slot = [j['name'] for j in common.joints()].index(joint)
    d = np.load(bag_npz)
    t0 = d['ls_t'][0]
    ts, tc = common.seconds(d, 'ls_t', t0), common.seconds(d, 'lc_t', t0)
    idx = np.clip(np.searchsorted(tc, ts) - 1, 0, len(tc) - 1)
    q, dq_raw = d['ls_q'][:, slot], d['ls_dq'][:, slot]
    q_cmd, kp, kd = (d[k][idx, slot] for k in ('lc_q', 'lc_kp', 'lc_kd'))
    full = kp > 0.99 * kp.max()
    if not full.any():
        raise SystemExit(f'no command with gains on {joint} in {bag_npz}')
    dq = smooth(dq_raw)
    ddq = np.gradient(smooth(dq)) * common.STATE_HZ
    tau = smooth(kp * (q_cmd - q) - kd * dq_raw)
    # each step starts where the target changes while the gains are full
    changes = np.flatnonzero(full[1:] & (np.abs(np.diff(q_cmd)) > 1e-4)) + 1
    edges = list(changes) + [np.flatnonzero(full)[-1]]
    steps = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 50]
    window = np.concatenate([np.full(len(s), i) for i, s in enumerate(steps)])
    pick = np.concatenate(steps)
    moving = np.abs(dq[pick]) > 0.02
    sel = pick[moving]
    inertia, damping, friction = ident_fit(ddq[sel], dq[sel], tau[sel], window[moving])
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(200):
        chosen = rng.integers(0, len(steps), len(steps))
        rows = np.concatenate([steps[i] for i in chosen])
        win = np.concatenate([np.full(len(steps[i]), k) for k, i in enumerate(chosen)])
        m = np.abs(dq[rows]) > 0.02
        boot.append(ident_fit(ddq[rows][m], dq[rows][m], tau[rows][m], win[m]))
    boot = np.array(boot)
    print(f'{joint}: {len(steps)} steps at kp {kp.max():.1f}, kd {kd[full].mean():.2f}')
    for name, value, column in (('I kg*m^2', inertia, 0), ('b N*m*s/rad', damping, 1),
                                ('c N*m', friction, 2)):
        lo, hi = np.percentile(boot[:, column], [5, 95])
        print(f'  {name:12s} {value:8.4f}  [5-95% {lo:8.4f}, {hi:8.4f}]')
    print('  per step: target change, overshoot (fraction), 2% settling s')
    for s in steps:
        start, target = q[s[0]], q_cmd[s[0]]
        size = target - start
        if abs(size) < 1e-3:
            continue
        travel = (q[s] - start) / size
        outside = np.abs(travel - 1.0) > 0.02
        if outside[-1]:
            settled = 'not within 2% by the end of the hold'
        else:
            last = np.flatnonzero(outside)[-1] + 1 if outside.any() else 0
            settled = f'settles in {last / common.STATE_HZ:.3f} s'
        print(f'    {size:+.3f} rad: overshoot {max(travel.max() - 1.0, 0.0):.3f}, {settled}')


def main():
    """Run the analysis named on the command line."""
    p = common.parser(__doc__.strip().splitlines()[0])
    p.add_argument('analysis', choices=['walk', 'split', 'coast', 'stiction', 'ident', 'step'])
    p.add_argument('--bag', help='step: the npz extract.py wrote for a wrist_step bag')
    p.add_argument('--joint', help='step: the wrist joint the run stepped')
    p.add_argument('--limits', default='h1_2_joint_limits.yaml',
                   help="make_limits_yaml.py's table, for walk's distance to the stops")
    args = p.parse_args()
    if args.analysis == 'walk':
        walk(args.npz_dir, args.limits)
    elif args.analysis == 'step':
        step(args.bag, args.joint)
    else:
        analyses = {'split': split, 'coast': coast, 'stiction': stiction, 'ident': ident}
        analyses[args.analysis](args.npz_dir)


if __name__ == '__main__':
    main()

"""
Fit joint_excite runs (launch/h12_joint_excite.launch.py), each converted by extract.py.

    python3 excite.py step|chirp --bag <npz> --joint <joint>
    python3 excite.py sweep --joint <joint> <npz> [<npz> ...]

The torque is the PD law of the relayed /lowcmd, kp (q_cmd - q) + kd (dq_cmd - dq), which is
what golem_safety wrote (after its total-torque bound), with tau_est beside it as a check.

- step and chirp fit tau(t - d) = I ddq + b dq + c sign(dq) + g0 + g1 q over the samples
  where the gains are at full scale and the joint moves (|dq| > 0.02): I the effective inertia
  (rotor and distal links), b viscous damping, c Coulomb friction, g0 + g1 q gravity over the
  small range. The actuation delay d is the one, 0-20 ms, that fits best. The 5-95% intervals
  come from 200 bootstrap resamples of whole steps (step) or 1 s blocks (chirp). Both print
  tau_est against the PD-law torque (their ratio checks tau_est's torque constant). chirp also
  prints the frequency response q / q_cmd (gain and phase) in bands up to its f1.
- sweep pools runs at one or more speeds: per 0.02 rad bin of angle, half the difference
  between the moving-up and moving-down torque is c + b v at that speed (gravity is the same
  both ways and cancels; inertia is zero at constant speed). Over speeds this fits c and b.
  Only samples near the sweep speed and barely accelerating count: a sweep whose legs are too
  short to reach a steady speed (amplitude / speed under ~0.5 s) overstates c + b v.
"""

import argparse

import numpy as np
import sysid_common as common

HZ = common.STATE_HZ
DELAYS = np.arange(0, 11)            # samples of 2 ms: 0-20 ms
MOVING = 0.02                        # rad/s


def smooth(x: np.ndarray, n: int = 9) -> np.ndarray:
    """Return x through an n-sample moving mean (9 samples = 18 ms at 500 Hz)."""
    return np.convolve(x, np.ones(n) / n, mode='same')


def joint_arrays(npz: str, joint: str) -> dict:
    """Return one joint's per-/lowstate arrays: t, q, dq, ddq, tau (PD law), tau_est, gains."""
    slot = [j['name'] for j in common.joints()].index(joint)
    d = np.load(npz)
    t0 = d['ls_t'][0]
    ts, tc = common.seconds(d, 'ls_t', t0), common.seconds(d, 'lc_t', t0)
    idx = np.clip(np.searchsorted(tc, ts) - 1, 0, len(tc) - 1)
    q, dq_raw = d['ls_q'][:, slot], d['ls_dq'][:, slot]
    q_cmd, dq_cmd, kp, kd = (d[k][idx, slot] for k in ('lc_q', 'lc_dq', 'lc_kp', 'lc_kd'))
    dq = smooth(dq_raw)
    return {'t': ts, 'q': q, 'dq': dq, 'ddq': np.gradient(smooth(dq)) * HZ,
            'tau': smooth(kp * (q_cmd - q) + kd * (dq_cmd - dq_raw)),
            'tau_est': smooth(d['ls_tau'][:, slot]), 'q_cmd': q_cmd, 'kp': kp, 'kd': kd}


def fit(a: dict, rows: np.ndarray, delay: int) -> tuple:
    """Return ([I, b, c, g0, g1], R^2) over rows, with the torque taken delay samples earlier."""
    rows = rows[rows >= delay]
    tau = a['tau'][rows - delay]
    x = np.c_[a['ddq'][rows], a['dq'][rows], np.sign(a['dq'][rows]), np.ones(len(rows)),
              a['q'][rows]]
    coef, *_ = np.linalg.lstsq(x, tau, rcond=None)
    residual = tau - x @ coef
    return coef, 1.0 - residual.var() / tau.var()


def best_delay(a: dict, rows: np.ndarray) -> int:
    """Return the delay, in samples, whose fit explains the torque best."""
    return int(max(DELAYS, key=lambda d: fit(a, rows, d)[1]))


def report(name: str, a: dict, groups: list, rng) -> None:
    """Print the fit over the row groups, its bootstrap intervals and the tau_est check."""
    rows = np.concatenate(groups)
    rows = rows[np.abs(a['dq'][rows]) > MOVING]
    delay = best_delay(a, rows)
    coef, r2 = fit(a, rows, delay)
    boot = []
    for _ in range(200):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        pick = pick[np.abs(a['dq'][pick]) > MOVING]
        boot.append(fit(a, pick, delay)[0])
    boot = np.array(boot)
    print(f'{name}: {len(groups)} segments, kp {a["kp"].max():.1f}, actuation delay '
          f'{delay * 1000 / HZ:.0f} ms (best of 0-20), R^2 {r2:.3f}')
    for label, k in (('I kg*m^2', 0), ('b N*m*s/rad', 1), ('c N*m', 2), ('g0 N*m', 3),
                     ('g1 N*m/rad', 4)):
        lo, hi = np.percentile(boot[:, k], [5, 95])
        print(f'  {label:12s} {coef[k]:9.4f}  [5-95% {lo:9.4f}, {hi:9.4f}]')
    full = rows
    ratio, *_ = np.linalg.lstsq(a['tau'][full][:, None], a['tau_est'][full], rcond=None)
    print(f'  tau_est / PD-law torque: {ratio[0]:.3f} (1 = tau_est reports the PD torque)')


def full_gain_rows(a: dict) -> np.ndarray:
    """Return the indices where the joint's gain is at its most common positive kp."""
    pos = a['kp'] > 0.0
    if not pos.any():
        return np.zeros(0, dtype=np.int64)
    vals, counts = np.unique(np.round(a['kp'][pos], 2), return_counts=True)
    kp_mode = float(vals[int(np.argmax(counts))])
    return np.flatnonzero(np.abs(a['kp'] - kp_mode) <= max(1e-2, 1e-2 * kp_mode))


def step(npz: str, joint: str) -> None:
    """Fit a step run and print each step's overshoot."""
    a = joint_arrays(npz, joint)
    full = full_gain_rows(a)
    changes = [i for i in np.flatnonzero(np.abs(np.diff(a['q_cmd'])) > 1e-4) + 1
               if i in set(full)]
    edges = changes + [full[-1]]
    groups = [np.arange(s, e) for s, e in zip(edges[:-1], edges[1:]) if e - s > 50]
    report(joint, a, groups, np.random.default_rng(0))
    print('  per step: target change, overshoot (fraction)')
    for g in groups:
        size = a['q_cmd'][g[0]] - a['q'][g[0]]
        if abs(size) > 1e-3:
            travel = (a['q'][g] - a['q'][g[0]]) / size
            print(f'    {size:+.3f} rad: overshoot {max(travel.max() - 1.0, 0.0):.3f}')


def chirp(npz: str, joint: str) -> None:
    """Fit a chirp run and print its frequency response by band."""
    a = joint_arrays(npz, joint)
    full = full_gain_rows(a)
    blocks = [full[i:i + int(HZ)] for i in range(0, len(full) - int(HZ), int(HZ))]
    report(joint, a, blocks, np.random.default_rng(0))
    q_in = a['q_cmd'][full] - a['q_cmd'][full].mean()
    q_out = a['q'][full] - a['q'][full].mean()
    window = np.hanning(len(full))
    cin, cout = np.fft.rfft(q_in * window), np.fft.rfft(q_out * window)
    freq = np.fft.rfftfreq(len(full), 1.0 / HZ)
    print('  frequency response q / q_cmd: band Hz, gain, phase deg')
    for lo, hi in ((0.5, 1), (1, 2), (2, 4), (4, 7), (7, 10), (10, 15), (15, 20), (20, 25),
                   (25, 30)):
        m = (freq >= lo) & (freq < hi) & (np.abs(cin) > 0.05 * np.abs(cin).max())
        if m.any():
            h = np.sum(cout[m] * np.conj(cin[m])) / np.sum(np.abs(cin[m]) ** 2)
            phase = np.degrees(np.angle(h))
            print(f'    {lo:4.1f}-{hi:4.1f}: gain {abs(h):.3f}, phase {phase:+7.1f}')


def sweep(npzs: list, joint: str) -> None:
    """Fit friction and damping from sweeps: up/down torque difference per angle bin."""
    speeds, halves = [], []
    for npz in npzs:
        a = joint_arrays(npz, joint)
        full = full_gain_rows(a)
        v = a['dq'][full]
        speed = np.median(np.abs(v[np.abs(v) > MOVING]))
        # the constant-speed legs: near the sweep speed and no longer accelerating
        steady = full[(np.abs(np.abs(v) - speed) < 0.3 * speed)
                      & (np.abs(a['ddq'][full]) < 2.0 * speed)]
        q_bins = np.round(a['q'][steady] / 0.02).astype(int)
        diffs = []
        for b in np.unique(q_bins):
            m = q_bins == b
            up = a['tau'][steady][m & (a['dq'][steady] > 0)]
            down = a['tau'][steady][m & (a['dq'][steady] < 0)]
            if len(up) > 5 and len(down) > 5:
                diffs.append(0.5 * (up.mean() - down.mean()))
        if diffs:
            speeds.append(speed)
            halves.append(np.median(diffs))
            print(f'{npz}: speed {speed:.3f} rad/s, {len(diffs)} bins, c + b v = '
                  f'{np.median(diffs):.3f} N*m (IQR {np.percentile(diffs, 25):.3f}-'
                  f'{np.percentile(diffs, 75):.3f})')
    if len(speeds) >= 2:
        (b, c), *_ = np.linalg.lstsq(np.c_[speeds, np.ones(len(speeds))], halves, rcond=None)
        print(f'{joint}: Coulomb c {c:.3f} N*m, viscous b {b:.3f} N*m*s/rad '
              f'(over {len(speeds)} speeds)')
    elif speeds:
        print(f'{joint}: one speed only: c + b v = {halves[0]:.3f} N*m at {speeds[0]:.3f} rad/s; '
              'run two or more speeds to separate c and b')


def main():
    """Run the fit named on the command line."""
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('analysis', choices=['step', 'chirp', 'sweep'])
    p.add_argument('--joint', required=True, help='the joint the run excited')
    p.add_argument('--bag', help='step, chirp: the npz extract.py wrote for the run')
    p.add_argument('npz', nargs='*', help='sweep: one npz per speed')
    args = p.parse_intermixed_args()
    if args.analysis == 'sweep':
        sweep(args.npz, args.joint)
    else:
        {'step': step, 'chirp': chirp}[args.analysis](args.bag, args.joint)


if __name__ == '__main__':
    main()

"""
Fit every joint's motors-off coast-downs with Coulomb plus viscous deceleration, and bound damping.

    python3 friction.py <link_inertia.json> [--npz-dir DIR] [--armature-max 0.1] [--out fit.json]

For each body joint, every coast-down in the zero-torque runs (a peak above 0.5 rad/s that
slows without reversing to under 10% of the peak, not ending within 0.03 rad of a stop) is
pooled into deceleration = A + B * |dq|: A = Coulomb / I, B = viscous / I, independent of the
inertia I. The 5-95% intervals come from 300 bootstrap resamples of whole coasts (samples
within one coast are correlated). link_inertia.json (link_inertia.py) gives the distal links'
inertia; with an armature of at most --armature-max, B's upper bound gives an upper bound on
the viscous damping, upper(B) * (I_link + armature_max).

Caveats printed with the table: gravity acts during a coast on every joint whose axis is not
vertical with the robot hanging (hip pitch and roll, knee, shoulder pitch and roll, elbow), so
A there is not friction alone; the ankles are driven through a linkage whose motors' inertia
the URDF does not hold, so I_link understates their inertia.
"""

import json

import numpy as np
import sysid_common as common

MIN_COASTS = 8
BOOTSTRAP = 300


def coasts(q: np.ndarray, dq_raw: np.ndarray) -> list:
    """Return each coast-down's (|dq| samples, deceleration samples, s to stop, sign)."""
    dq = np.convolve(dq_raw, np.ones(5) / 5, mode='same')
    lo, hi = q.min(), q.max()
    hz = int(common.STATE_HZ)
    out, i = [], 1
    while i < len(dq) - hz:
        if not (abs(dq[i]) > 0.5 and abs(dq[i]) >= abs(dq[i - 1])
                and abs(dq[i]) >= abs(dq[i + 1])):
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
                v = seg[k1:k2]
                out.append((v, -np.gradient(v) * common.STATE_HZ, len(seg) / hz, sign))
        i = j + 1
    return out


def fit(events: list) -> tuple:
    """Return (A, B) of deceleration = A + B * |dq| over the events' samples."""
    v = np.concatenate([e[0] for e in events])
    d = np.concatenate([e[1] for e in events])
    (b, a), *_ = np.linalg.lstsq(np.c_[v, np.ones(len(v))], d, rcond=None)
    return a, b


def main():
    """Print and optionally write each joint's A, B, intervals and the damping bound."""
    p = common.parser(__doc__.strip().splitlines()[0])
    p.add_argument('link_inertia', help="link_inertia.py's JSON")
    p.add_argument('--armature-max', type=float, default=0.1,
                   help='kg*m^2, the largest rotor armature assumed for the damping bound')
    p.add_argument('--out', help='write the fits to this JSON file')
    args = p.parse_args()
    with open(args.link_inertia) as stream:
        link = json.load(stream)
    runs = [common.load(args.npz_dir, b) for b in common.ZERO_TORQUE_BAGS[:2]]
    rng = np.random.default_rng(0)
    results = {}
    print(f'{"joint":27s} {"coasts":>6s} {"stop s":>6s} | {"A rad/s^2 [5-95%]":>20s} | '
          f'{"B 1/s [5-95%]":>19s} | I_link | b upper (I_link + {args.armature_max})')
    for slot, joint in enumerate(common.joints()):
        name = joint['name']
        events = [e for d in runs for e in coasts(d['ls_q'][:, slot], d['ls_dq'][:, slot])]
        if len(events) < MIN_COASTS:
            print(f'{name:27s} {len(events):6d} too few coasts')
            continue
        a, b = fit(events)
        boot = np.array([fit([events[k] for k in rng.integers(0, len(events), len(events))])
                         for _ in range(BOOTSTRAP)])
        a5, a95 = np.percentile(boot[:, 0], [5, 95])
        b5, b95 = np.percentile(boot[:, 1], [5, 95])
        b_upper = max(b95, 0.0) * (link[name] + args.armature_max)
        results[name] = {'coasts': len(events), 'A': a, 'A_5_95': [a5, a95], 'B': b,
                         'B_5_95': [b5, b95], 'I_link': link[name],
                         'damping_upper': b_upper,
                         'stop_s': float(np.median([e[2] for e in events]))}
        print(f'{name:27s} {len(events):6d} {results[name]["stop_s"]:6.3f} | {a:6.1f} '
              f'[{a5:5.1f},{a95:5.1f}] | {b:5.1f} [{b5:5.1f},{b95:5.1f}] | '
              f'{link[name]:.4f} | {b_upper:.2f} N*m*s/rad')
    print('\ngravity acts during the coasts of hip pitch/roll, knee, shoulder pitch/roll and '
          "elbow (A is not friction alone there); the ankles' linkage motors are not in "
          'I_link.')
    if args.out:
        with open(args.out, 'w') as stream:
            json.dump(results, stream, indent=1, default=float)
        print('wrote', args.out)


if __name__ == '__main__':
    main()

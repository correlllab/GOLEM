"""
Print each joint's measured range in the zero-torque runs against the model, and check the stops.

    python3 limits.py [--npz-dir DIR]

For each body joint: golem_safety's table and the URDF, both whole-body runs' min and max,
the gaps (measured - model) and the largest |dq|. Then, per run, the largest change between
consecutive samples (a glitch would be large), the s spent within 0.01 rad of each extreme
(a stop pushed by hand is held, a spike is not), and the motor mode /lowstate reports.
"""

import numpy as np

import sysid_common as common


def main():
    """Print the range table and the stop checks."""
    args = common.parser(__doc__.strip().splitlines()[0]).parse_args()
    table = common.joints()
    urdf = common.urdf_limits()
    runs = {}
    for bag in common.ZERO_TORQUE_BAGS:
        d = common.load(args.npz_dir, bag)
        q = d['ls_q']
        step = np.diff(d['ls_tick'].astype(np.int64))
        runs[bag] = d
        print(f'{bag}: {len(q)} samples, {(d["ls_t"][-1] - d["ls_t"][0]) / 1e9:.0f} s, '
              f'tick step ms median {np.median(step):.0f} max {step.max()}, '
              f'|tau_est| max {np.abs(d["ls_tau"]).max():.2f} N*m')
    a, b = (runs[k]['ls_q'] for k in common.ZERO_TORQUE_BAGS[:2])
    print(f'\n{"slot joint":30s} {"table":>17s} {"URDF":>17s} | {"run 1":>17s} | '
          f'{"run 2":>17s} | gap low  gap high  max|dq|')
    for i, joint in enumerate(table):
        name = joint['name']
        low, high = min(a[:, i].min(), b[:, i].min()), max(a[:, i].max(), b[:, i].max())
        t_lo, t_hi = joint['position']
        dq = max(np.abs(runs[k]['ls_dq'][:, i]).max() for k in common.ZERO_TORQUE_BAGS[:2])
        print(f'{i:2d} {name:27s} [{t_lo:7.3f},{t_hi:7.3f}] '
              f'[{urdf[name][0]:7.3f},{urdf[name][1]:7.3f}] | '
              f'{a[:, i].min():7.3f}..{a[:, i].max():7.3f} | '
              f'{b[:, i].min():7.3f}..{b[:, i].max():7.3f} | '
              f'{low - t_lo:+7.3f} {high - t_hi:+7.3f}   {dq:5.2f}')
    for bag in common.ZERO_TORQUE_BAGS[:2]:
        q, mode = runs[bag]['ls_q'], runs[bag]['ls_mode']
        jump = np.abs(np.diff(q, axis=0)).max(0)
        held_lo = ((q - q.min(0)) < 0.01).sum(0) / common.STATE_HZ
        held_hi = ((q.max(0) - q) < 0.01).sum(0) / common.STATE_HZ
        print(f'\n{bag}: largest sample-to-sample change {jump.max():.3f} rad '
              f'(slot {jump.argmax()})')
        print('  s within 0.01 rad of min:', np.round(held_lo, 2).tolist())
        print('  s within 0.01 rad of max:', np.round(held_hi, 2).tolist())
        for value in np.unique(mode):
            print(f'  reported motor mode {value}: fraction per slot',
                  np.round((mode == value).mean(0), 2).tolist())


if __name__ == '__main__':
    main()

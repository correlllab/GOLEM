"""
Write h1_2_joint_limits.yaml: the measured joint stops, with the e-stop and clip derived from them.

    python3 make_limits_yaml.py <out.yaml> [--npz-dir DIR]

measured_stop is the extreme over the zero-torque runs (the ankles' over the ankle run too);
estop is 1 deg inside it (ankles 1 deg + 0.02 rad), target_clip 2 deg inside, and, for the
ankles, target_clip_recommended 2 deg + 0.02 rad inside. The file's own header gives the
method, the rules, the right ankle pitch's encoder residual and the ankle linkage coupling.
"""

import numpy as np
import sysid_common as common
import yaml

BAGS = common.ZERO_TORQUE_BAGS
DEG = np.radians(1.0)            # 0.017453 rad
ANKLE_EXTRA = 0.02               # rad, for the ankle's pitch/roll linkage coupling
HOLD_TOL = 0.01                  # rad: within this of the extreme counts as on the stop

HEADER = {
    'robot': 'h1_2',
    'units': 'rad, joint angle as rt/lowstate reports it (PR ankle mode, mode_pr 0)',
    'date_measured': '2026-12-15',
    'method': (
        'Every body motor off (golem_sys_id h12_zero_motors, motor_mode 0), robot on its gantry, '
        'each joint pushed by hand to both hard stops; /lowstate at 500 Hz. measured_stop is the '
        'extreme over the runs listed in source (whole-body runs joint_limits_test and '
        'joint_limits_test_2; ankles also ankle_limits_test). Bags: GOLEM main, '
        'core_ws/src/golem_sys_id/bags/ (PRs #99-#101).'),
    'rules': {
        'estop': 'measured_stop moved inward by 1 deg (0.017453 rad); ankles by 1 deg + 0.02 rad',
        'target_clip': 'measured_stop moved inward by 2 deg (0.034907 rad), every joint',
        'target_clip_recommended': (
            'ankles only: 2 deg + 0.02 rad inward. With the rules as given, an ankle target_clip '
            '(0.0349 inside the stop) lies OUTSIDE its estop (0.0375 inside), so a policy could '
            'command an ankle past its own estop. Decide which applies.'),
    },
    'uncertainty_meaning': (
        'rad. 0.015: the stop was held >= 0.1 s and reached within 0.02 rad in at least two runs. '
        '0.03: touched briefly or reached in one run only. A hand-pushed stop is at most this far '
        'INSIDE the true stop (a stop is never overshot), so a measured_stop errs toward narrow.'),
    'measured_flag': (
        'true on every entry: every joint end was swept. The torso and the left hip roll upper '
        'end were swept in joint_limits_test only (see reached_within_0p02_in).'),
    'calibration': {
        'right_ankle_pitch_joint_encoder_residual': {
            'value': 0.021,
            'units': 'rad, reported minus true (right reads higher than left)',
            'evidence': (
                'ankle_limits_test, foot square: right pitch stops -0.871 / +0.560 against left '
                '-0.893 / +0.541, the same +0.021 (+-0.002) at both ends; golem_sys_id '
                'ankle_limits'),
            'holds_with': (
                'motor controller zero offsets set 2026-11-24 in the Unitree app: motor 10 '
                '(right_ankle_pitch) -3.4, motor 11 (right_ankle_roll) 4.7. Re-zeroing '
                'invalidates it.'),
            'not_folded_in': (
                'The limits below are as /lowstate reports them, residual included. If the '
                'residual is corrected (q_true = q_reported - 0.021), subtract 0.021 from every '
                'right_ankle_pitch_joint value below too, or the right ankle limits shift by '
                '0.021.'),
            'right_ankle_roll': 'no residual: roll stops mirror the left within 0.002 rad',
        },
    },
    'ankle_linkage_coupling': (
        'Pitch and roll are driven through a two-motor linkage, so the pitch stop depends on '
        'roll. '
        'ankle_limits_test: the right pitch upper stop is +0.592 at roll -0.27 and +0.516 at '
        'roll +0.27; the left is flat. The measured_stop values are the outer envelope over all '
        'roll; at large |roll| the true pitch stop is up to ~0.04 rad tighter. A box '
        '(independent pitch, roll) limit is an approximation; the extra 0.02 rad on the ankle '
        'estop is for this.'),
    'mirror_note': (
        'Left and right are measured independently and differ by up to ~0.05 rad (hand-push '
        'spread plus the right ankle residual). A model that needs symmetric limits should take, '
        'per mirrored pair, the narrower of the two.'),
    'not_identified': (
        'velocity and effort limits (unchanged, all sources agree), PD, armature, friction, '
        'inertia, hip-roll drive, delays'),
}


def r(x) -> float:
    """Return x rounded to 0.1 mrad, as a plain float for YAML."""
    return float(round(float(x), 4))


def end_entry(i: int, ankle: bool, side: str, model: float, data: dict) -> dict:
    """Return one joint end's measured stop, its evidence, and the e-stop and clips from it."""
    bags = BAGS if ankle else BAGS[:2]
    fn, sign = (np.min, 1) if side == 'lower' else (np.max, -1)
    per = {b: float(fn(data[b]['ls_q'][:, i])) for b in bags}
    stop = fn(list(per.values()))
    source = [b for b, v in per.items() if v == stop][0]
    q = data[source]['ls_q'][:, i]
    held = float(np.sum(np.abs(q - stop) < HOLD_TOL) / common.STATE_HZ)
    reached_in = [b for b, v in per.items() if abs(v - stop) < 0.02]
    entry = {
        'measured_stop': r(stop),
        'measured': True,
        'uncertainty': 0.015 if (held >= 0.1 and len(reached_in) >= 2) else 0.03,
        'source': source,
        'reached_within_0p02_in': reached_in,
        'seconds_on_stop': round(held, 2),
        'estop': r(stop + sign * (DEG + (ANKLE_EXTRA if ankle else 0.0))),
        'target_clip': r(stop + sign * 2 * DEG),
    }
    if ankle:
        entry['target_clip_recommended'] = r(stop + sign * (2 * DEG + ANKLE_EXTRA))
    entry['vs_urdf'] = r(stop - model)
    return entry


def joint_entries(data: dict) -> dict:
    """Return every joint's model ranges and both ends' entries, keyed by URDF joint name."""
    urdf = common.urdf_limits()
    out = {}
    for i, joint in enumerate(common.joints()):
        name = joint['name']
        ankle = 'ankle' in name
        out[name] = {
            'slot': i,
            'model_urdf': [r(v) for v in urdf[name]],
            'model_golem_safety': [r(v) for v in joint['position']],
            'lower': end_entry(i, ankle, 'lower', urdf[name][0], data),
            'upper': end_entry(i, ankle, 'upper', urdf[name][1], data),
        }
    return out


def main():
    """Write the table to the path given."""
    p = common.parser(__doc__.strip().splitlines()[0])
    p.add_argument('out', help='the YAML file to write')
    args = p.parse_args()
    data = {b: common.load(args.npz_dir, b) for b in BAGS}
    doc = dict(HEADER, joints=joint_entries(data))
    with open(args.out, 'w') as stream:
        yaml.safe_dump(doc, stream, sort_keys=False, width=110)
    print('wrote', args.out)


if __name__ == '__main__':
    main()

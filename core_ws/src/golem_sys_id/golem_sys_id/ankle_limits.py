"""
Report each ankle's stops from a zero-torque bag of /lowstate, left against right.

    ros2 run golem_sys_id ankle_limits <bag> [--robot h12] [--window 0.03] [--bin 0.05]

The bag is one recorded while the operator moves the ankles by hand to their stops (README
"Ankle limits"). The report has three parts, every angle in rad as /lowstate reports it in
PR mode (pitch and roll, not the two linkage motors):

1. each stop push: every separate approach (0.5 s or more apart) within --window of the
   joint's extreme, with the other ankle axis at that moment, since the linkage makes one
   axis's stop depend on the other;
2. at the square foot: each ankle's pitch range with |roll| under --bin / 2 and its roll
   range with |pitch| under --bin / 2, and the right ankle less the left;
3. the pitch range in each roll bin of width --bin, the left's, the right's at the same
   roll and the right's at the mirrored roll; a bin with fewer than --min-samples samples
   is left blank. A range that shrinks in some bins can be a stop or a place the hand never
   reached: the push table says which.
"""

import argparse
import os
import sys

from ament_index_python.packages import get_package_share_directory
import numpy as np
import yaml

ANKLE_JOINTS = (
    'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_ankle_pitch_joint', 'right_ankle_roll_joint',
)


def ankle_slots(robot: str) -> dict:
    """Return each ankle joint's motor slot from golem_safety's robots/<robot>.yaml."""
    path = os.path.join(get_package_share_directory('golem_safety'), 'robots', f'{robot}.yaml')
    if not os.path.exists(path):
        raise ValueError(f"no golem_safety robot profile for robot '{robot}' ({path})")
    with open(path) as stream:
        joints = {joint['name']: int(joint['slot']) for joint in yaml.safe_load(stream)['joints']}
    missing = [name for name in ANKLE_JOINTS if name not in joints]
    if missing:
        raise ValueError(f'{path} has no {", ".join(missing)}')
    return {name: joints[name] for name in ANKLE_JOINTS}


def read_ankles(bag: str, slots: dict, topic: str = '/lowstate') -> tuple:
    """Return the receive times (s from the first message) and each ankle joint's q array."""
    # Imported here so the pure functions below load without a ROS workspace.
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from unitree_hg.msg import LowState

    with open(os.path.join(bag, 'metadata.yaml')) as stream:
        storage = yaml.safe_load(stream)['rosbag2_bagfile_information']['storage_identifier']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    times, rows = [], []
    while reader.has_next():
        _, data, stamp = reader.read_next()
        msg = deserialize_message(data, LowState)
        times.append(stamp * 1e-9)
        rows.append([msg.motor_state[slots[name]].q for name in ANKLE_JOINTS])
    if not times:
        raise ValueError(f'{bag} has no {topic} messages')
    q = np.array(rows)
    t = np.array(times)
    return t - t[0], {name: q[:, i] for i, name in enumerate(ANKLE_JOINTS)}


def find_pushes(t, x, other, upper: bool, window: float, gap_s: float = 0.5) -> list:
    """
    Return each push to x's stop as (time s, x, other), one per approach.

    A push is a run of samples within window (rad) of x's extreme on that side; runs closer
    than gap_s apart are one push, and its sample is the one nearest the extreme.
    """
    t, x, other = np.asarray(t), np.asarray(x), np.asarray(other)
    extreme = x.max() if upper else x.min()
    near = np.flatnonzero(x >= extreme - window if upper else x <= extreme + window)
    groups = np.split(near, np.flatnonzero(np.diff(t[near]) >= gap_s) + 1)
    pushes = []
    for group in groups:
        k = group[np.argmax(x[group])] if upper else group[np.argmin(x[group])]
        pushes.append((float(t[k]), float(x[k]), float(other[k])))
    return pushes


def range_where(x, mask, min_samples: int):
    """Return (min, max) of x where mask holds, or (nan, nan) with fewer than min_samples."""
    x = np.asarray(x)[np.asarray(mask)]
    if x.size < min_samples:
        return float('nan'), float('nan')
    return float(x.min()), float(x.max())


def pitch_envelope(pitch, roll, edges, min_samples: int) -> list:
    """Return the pitch (min, max) in each roll bin [edges[i], edges[i + 1])."""
    roll = np.asarray(roll)
    return [range_where(pitch, (roll >= lo) & (roll < hi), min_samples)
            for lo, hi in zip(edges[:-1], edges[1:])]


def _fmt(value: float) -> str:
    """Return value as a signed rad string, or blanks for nan."""
    return '     ' if np.isnan(value) else f'{value:+.3f}'


def report(t, q: dict, window: float, bin_width: float, min_samples: int) -> str:
    """Return the three-part ankle report as text (the module docstring lists the parts)."""
    lines = [f'{t[-1]:.1f} s, {len(t)} samples']
    lines.append('')
    lines.append(f'1. stop pushes (within {window:g} rad of the extreme, 0.5 s apart)')
    for side in ('left', 'right'):
        pitch, roll = q[f'{side}_ankle_pitch_joint'], q[f'{side}_ankle_roll_joint']
        for axis, x, other, other_name in (('pitch', pitch, roll, 'roll'),
                                           ('roll', roll, pitch, 'pitch')):
            for upper in (False, True):
                pushes = find_pushes(t, x, other, upper, window)
                lines.append(f'  {side} {axis} {"upper" if upper else "lower"}: '
                             f'{len(pushes)} pushes')
                for when, value, at in pushes:
                    lines.append(f'      t {when:7.1f} s  {axis} {value:+.3f}  '
                                 f'{other_name} {at:+.3f}')

    half = bin_width / 2
    lines.append('')
    lines.append(f'2. at the square foot (the other axis within +-{half:g} rad)')
    square = {}
    for side in ('left', 'right'):
        pitch, roll = q[f'{side}_ankle_pitch_joint'], q[f'{side}_ankle_roll_joint']
        square[side] = (range_where(pitch, np.abs(roll) < half, min_samples),
                        range_where(roll, np.abs(pitch) < half, min_samples))
        (p_lo, p_hi), (r_lo, r_hi) = square[side]
        lines.append(f'  {side:5s}  pitch {_fmt(p_lo)} to {_fmt(p_hi)}   '
                     f'roll {_fmt(r_lo)} to {_fmt(r_hi)}')
    (lp, lr), (rp, rr) = square['left'], square['right']
    lines.append(f'  right - left  pitch {_fmt(rp[0] - lp[0])} / {_fmt(rp[1] - lp[1])}   '
                 f'roll {_fmt(rr[0] - lr[0])} / {_fmt(rr[1] - lr[1])}')

    lim = max(np.abs(q[name]).max() for name in ('left_ankle_roll_joint',
                                                 'right_ankle_roll_joint'))
    edges = np.arange(-np.ceil(lim / bin_width), np.ceil(lim / bin_width) + 1) * bin_width
    left = pitch_envelope(q['left_ankle_pitch_joint'], q['left_ankle_roll_joint'],
                          edges, min_samples)
    right = pitch_envelope(q['right_ankle_pitch_joint'], q['right_ankle_roll_joint'],
                           edges, min_samples)
    mirrored = pitch_envelope(q['right_ankle_pitch_joint'], -q['right_ankle_roll_joint'],
                              edges, min_samples)
    lines.append('')
    lines.append(f'3. pitch range per roll bin (fewer than {min_samples} samples: blank)')
    lines.append('     roll bin       |  left min  max  |  right min  max  | '
                 'right(-roll) min  max')
    for lo, hi, l_rng, r_rng, m_rng in zip(edges[:-1], edges[1:], left, right, mirrored):
        lines.append(f'  [{lo:+.2f}, {hi:+.2f})  |  {_fmt(l_rng[0])} {_fmt(l_rng[1])}  |  '
                     f'{_fmt(r_rng[0])} {_fmt(r_rng[1])}  |  '
                     f'{_fmt(m_rng[0])} {_fmt(m_rng[1])}')
    return '\n'.join(lines)


def main(argv=None):
    """Print the ankle report of the bag given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument('bag', help='the bag directory (holding metadata.yaml)')
    parser.add_argument('--robot', default='h12', help="golem_safety robot profile (h12)")
    parser.add_argument('--topic', default='/lowstate', help='the LowState topic')
    parser.add_argument('--window', type=float, default=0.03,
                        help='rad from the extreme that counts as at the stop (0.03)')
    parser.add_argument('--bin', type=float, default=0.05, dest='bin_width',
                        help='rad: roll bin width, and twice the square-foot band (0.05)')
    parser.add_argument('--min-samples', type=int, default=50,
                        help='samples a bin needs to be reported (50, 0.1 s at 500 Hz)')
    args = parser.parse_args(argv)
    try:
        t, q = read_ankles(args.bag, ankle_slots(args.robot), args.topic)
    except (OSError, ValueError) as error:
        print(f'ankle_limits: {error}', file=sys.stderr)
        return 1
    print(report(t, q, args.window, args.bin_width, args.min_samples))
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""
Solve a finished collection run and say how far its camera poses can be trusted.

    ros2 run golem_sys_id solve_hand_calibration bags/hand_calibration_<YYYYmmdd-HHMMSS>

It reads the run's folder (dataset.py) and writes solution.yaml into it: per hand the camera's
pose in the mount, the static transform a launch file needs, the predicted error and whether the
result is reliable, with the reasons when it is not. It changes nothing else: a person copies
the values. solve.py has the method.

It needs no robot and makes no ROS node. This module imports no ROS package.
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

from golem_sys_id.hand_calibration.board import BoardSpec
from golem_sys_id.hand_calibration.dataset import matrix, plain, transform, write_yaml
from golem_sys_id.hand_calibration.reach import inverse, pose_gap
from golem_sys_id.hand_calibration.settings import ARMS
from golem_sys_id.hand_calibration.solve import (
    CAMERA_SIGMA, HandViews, OUTLIER, solve, SolveError)
import numpy as np
import yaml

# a result is reliable with at least this many views,
MIN_VIEWS = 8
# a predicted error of at most this much, m and rad (the real one can be larger),
MAX_ERROR_M = 0.0015
MAX_ERROR_RAD = math.radians(0.2)
# an arm whose reading is off by at most this much between views, rad,
MAX_ARM_RAD = math.radians(0.1)
# camera numbers within this many of their standard deviations from camera_info's,
MAX_CAMERA_SIGMAS = 3.0
# no dropped view after this share of them,
LATE = 0.75
# and the two hands' boards at most this far apart, m: joint errors of 0.1 deg gave about 7 mm in
# the simulator, where they were 1 mm apart without
MAX_HANDS_APART_M = 0.003

# what the operator has to know of every result
COMPARED = 'RELIABLE means that the views fit together and the hands agree on the board.'
ALONE = (
    'RELIABLE means only that the views fit together. Wrong zeros of the arm\'s joints, a wrong',
    'square size and a camera that shifted during the run went unchecked.')
UNSEEN = (
    'It does not mean that the values are right. Check by hand what shows in no view: a wrong',
    'zero of the last wrist joint or the torso, and a bowed board. And what is often missed:',
    'a wrist pitch zero 0.5 deg off (2 mm) and squares 0.5 % off the stated size (3 mm).')


class BadRun(Exception):
    """Say why a folder is not a usable run."""


@dataclass(frozen=True)
class Hand:
    """Hold what a run says about one hand."""

    views: HandViews
    # the frame the arm carries, the link under it that carries the camera, and the camera's
    # optical frame in that link, 4x4
    mount: str
    link: str
    T_link_cam: np.ndarray


# -- reading a run --------------------------------------------------------------------


def _read(path):
    """Return a YAML file's contents; BadRun when it cannot be read or is empty."""
    try:
        with open(path, encoding='utf-8') as stream:
            # the C loader where there is one: a run's views take the other two seconds
            contents = yaml.load(stream, getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    # ValueError: not UTF-8, or an impossible date
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise BadRun(f'{path} cannot be read: {error}') from None
    if not contents:
        raise BadRun(f'{path} is empty')
    return contents


def _frames(path):
    """Return a view file's usable frames as HandViews' per-frame values; BadRun when broken."""
    view = _read(path)
    try:
        frames = [{
            'T_foot_mount': inverse(matrix(frame['T_pelvis_feet']['left']))
            @ matrix(frame['T_pelvis_mount']),
            'T_cam_board': matrix(frame['T_cam_board']),
            'corners': np.array(frame['corners'], dtype=float),
            'view': view['view'], 'epoch': view['board_epoch'],
            'stamp': frame['stamp']['sec'] + frame['stamp']['nanosec'] * 1e-9,
            'T_mount_cam': matrix(frame['T_mount_optical'])}
            for frame in view['frames'] if frame['reason'] is None] if view['accepted'] else []
        finite = all(np.isfinite(value).all() for frame in frames for value in frame.values())
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise BadRun(f'{path} is not a complete view: {type(error).__name__}: {error}') from None
    if not finite:
        raise BadRun(f'{path} has a number that is not finite')
    return frames


def load_views(root, arm, spec, camera):
    """
    Return `arm`'s HandViews from run folder `root`; BadRun when it has no usable frame.

    `camera`: the contents of its camera_info.yaml.
    """
    frames = [frame for path in sorted((root / arm).glob('view_*.yaml'))
              for frame in _frames(path)]
    if not frames:
        raise BadRun(f'no usable view of the {arm} hand')
    # the mount in use is one pose for all
    nominal = [frame.pop('T_mount_cam') for frame in frames][0]
    return HandViews(
        **{name: np.array([frame[name] for frame in frames]) for name in frames[0]},
        points=spec.object_points(), K=np.array(camera['k'], dtype=float).reshape(3, 3),
        D=np.array(camera['d'], dtype=float), T_mount_cam=nominal)


def camera_link(static, mount, optical):
    """Return (link, T_link_optical): the link under `mount` that carries frame `optical`."""
    above = {edge['child']: edge for edge in static}
    T, link = np.eye(4), optical
    while link in above:
        edge = above.pop(link)
        if edge['parent'] == mount:
            return link, T
        T, link = matrix(edge) @ T, edge['parent']
    raise BadRun(f'tf_static.yaml has no way from {mount} to {optical}')


def _load_hand(root, arm, spec, static):
    """Return `arm`'s Hand; BadRun when its files do not give one."""
    path = root / arm / 'camera_info.yaml'
    camera = _read(path)
    try:
        views = load_views(root, arm, spec, camera)
        if not (np.isfinite(views.K).all() and np.isfinite(views.D).all()):
            raise BadRun(f'{path} has a number that is not finite')
        mount = camera['mount_frame']
        return Hand(views, mount, *camera_link(static, mount, camera['frame_id']))
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise BadRun(f"the {arm} hand's files are not complete: {type(error).__name__}: "
                     f'{error}') from None


def _load(root):
    """Return (run.yaml's contents, {arm: Hand, or why it has none}); BadRun when unusable."""
    run = _read(root / 'run.yaml')
    static = _read(root / 'tf_static.yaml')
    try:
        spec = BoardSpec(**run['board'])
        run['domain'], run['arguments']['move_board'], run['outcome']['state']
    except (KeyError, TypeError, ValueError) as error:
        raise BadRun(f"{root / 'run.yaml'} is not complete: {type(error).__name__}: "
                     f'{error}') from None
    hands = {}
    for arm in ARMS:
        if (root / arm).is_dir():
            try:
                hands[arm] = _load_hand(root, arm, spec, static)
            except BadRun as error:
                hands[arm] = str(error)
    return run, hands


# -- judging a solution ---------------------------------------------------------------


def doubts(solution):
    """Return why one hand's Solution is not reliable, an empty list when it is."""
    out = []
    if len(solution.views) < MIN_VIEWS:
        out.append(f'only {len(solution.views)} views, fewer than {MIN_VIEWS}')
    # not (<=): a NaN is a doubt too
    if not (solution.error_m <= MAX_ERROR_M and solution.error_rad <= MAX_ERROR_RAD):
        out.append(f'the predicted error is {solution.error_m * 1e3:.1f} mm and '
                   f'{math.degrees(solution.error_rad):.2f} deg')
    if solution.arm_rad > MAX_ARM_RAD:
        out.append(f"the arm's reading is off by {math.degrees(solution.arm_rad):.1f} deg "
                   'between views')
    if not solution.worst <= OUTLIER:
        out.append('views still disagree after the worst were dropped')
    if np.abs(solution.camera / CAMERA_SIGMA).max() > MAX_CAMERA_SIGMAS:
        out.append("the camera's focal length, centre or lens is far from camera_info's")
    # SAFETY: after a late knock the pose is the old one, and wrong. The views since then are
    # dropped, or only the first of them and the rest passes for a foot that creeps
    order = sorted((*solution.views, *solution.dropped))
    places = sorted(order.index(view) for view in solution.dropped)
    if places and (places[-1] >= LATE * len(order) or 1 in np.diff(places)):
        out.append('neighbouring views or one of the last quarter were dropped: the camera may '
                   'have been knocked, or the foot stepped')
    return out


def hands_apart(solutions):
    """
    Return how far apart (m) two hands place the board, one's last view against the next's first.

    Between those two the foot had the least time to creep.
    """
    first, second = sorted(solutions, key=lambda solution: solution.stamps[0])
    return float(np.linalg.norm(first.T_foot_board[1][:3, 3] - second.T_foot_board[0][:3, 3]))


def _entry(solution, hand, reasons):
    """Return one hand's part of solution.yaml."""
    moved_m, moved_rad = pose_gap(hand.views.T_mount_cam, solution.T_mount_cam)
    return {
        'reliable': not reasons, 'reasons': reasons,
        'T_mount_optical': transform(solution.T_mount_cam),
        'static_transform': {'parent': hand.mount, 'child': hand.link,
                             **transform(solution.T_mount_cam @ inverse(hand.T_link_cam))},
        'from_nominal': {'mm': moved_m * 1e3, 'deg': math.degrees(moved_rad)},
        'predicted_error': {'mm': solution.error_m * 1e3, 'deg': math.degrees(solution.error_rad)},
        'covariance': solution.covariance,
        'camera_correction': dict(zip(('focal_share', 'cx_px', 'cy_px', 'k1', 'k2'),
                                      solution.camera)),
        'noise': {'creep_mm_per_root_s': solution.creep * 1e3,
                  'arm_deg': math.degrees(solution.arm_rad), 'foot_jumped': solution.jumped},
        'views': solution.views, 'dropped_views': solution.dropped}


def solve_run(root):
    """Return solution.yaml's contents for the run in folder `root`; BadRun when unusable."""
    run, hands = _load(root)
    solved, reasons = {}, {}
    for arm, hand in hands.items():
        if isinstance(hand, str):
            reasons[arm] = [hand]
            continue
        try:
            solved[arm] = solve(hand.views)
            reasons[arm] = doubts(solved[arm])
        except SolveError as error:
            reasons[arm] = [str(error)]
    if not solved:
        raise BadRun('; '.join(why for whys in reasons.values() for why in whys)
                     or f'{root} has no view of either hand')
    apart = None
    if run['arguments']['move_board']:
        compared = 'No: the board was moved to the other hand'
    elif len(hands) < len(ARMS):
        compared = 'No: the run has only one hand'
    elif any(reasons.values()):
        # the good hand is not to blame for the other one
        compared = 'No: that needs two hands without a doubt of their own'
    else:
        compared = 'yes'
        apart = hands_apart(solved.values())
        if apart > MAX_HANDS_APART_M:
            for whys in reasons.values():
                whys.append(f'the two hands place the board {apart * 1e3:.1f} mm apart: an arm '
                            'joint may be off, or a foot stepped or the board moved between them')
    return plain({
        'domain': run['domain'], 'state': run['outcome']['state'], 'hands_compared': compared,
        'hands_apart_mm': None if apart is None else apart * 1e3,
        'hands': {arm: _entry(solved[arm], hands[arm], reasons[arm]) if arm in solved else
                  {'reliable': False, 'reasons': reasons[arm]} for arm in hands}})


# -- the program ----------------------------------------------------------------------


def report(contents):
    """Return solution.yaml's `contents` as text for the operator."""
    lines = []
    for arm, hand in contents['hands'].items():
        lines.append(f"{arm} hand: {'RELIABLE' if hand['reliable'] else 'NOT RELIABLE'}")
        lines += [f'  - {reason}' for reason in hand['reasons']]
        if 'static_transform' not in hand:
            continue
        edge, error = hand['static_transform'], hand['predicted_error']
        moved, dropped = hand['from_nominal'], hand['dropped_views']
        values = [*edge['translation'], *edge['rotation_xyzw']]
        lines += [
            f"  {edge['parent']} -> {edge['child']}, x y z (m) and qx qy qz qw"
            + (':' if hand['reliable'] else ', DO NOT USE:'),
            '    ' + ' '.join(f'{value:.6f}' for value in values),
            f"  {moved['mm']:.1f} mm and {moved['deg']:.2f} deg from the mount in use",
            f"  predicted error {error['mm']:.1f} mm and {error['deg']:.2f} deg, but the real one "
            'can be larger',
            f"  {len(hand['views'])} views used" + (f', dropped: {dropped}' if dropped else '')]
    compared = contents['hands_compared'] == 'yes'
    if compared:
        lines += [f"The two hands place the board {contents['hands_apart_mm']:.1f} mm apart.",
                  COMPARED]
    else:
        lines += [f"Were the hands compared? {contents['hands_compared']}.", *ALONE]
    lines += UNSEEN
    if contents['state'] != 'complete':
        lines.append(f"The run did not end as planned: its state is '{contents['state']}'.")
    if contents['domain'] != 0:
        lines.append(f"The run is from ROS domain {contents['domain']}, a simulator: its values "
                     "are not for the real robot's cameras.")
    return '\n'.join(lines)


def main(arguments=None):
    """
    Solve one run.

    Exits 0 when every hand of the run is reliable, 1 when one is not and 2 when nothing could be
    solved or written.
    """
    parser = argparse.ArgumentParser(
        prog='solve_hand_calibration',
        description='Solve where the hand cameras sit from a collect_hand_calibration run and '
                    'write solution.yaml into its folder. It changes no other file.')
    parser.add_argument('run', type=Path, help="the run's folder, hand_calibration_<date>-<time>")
    options = parser.parse_args(arguments)
    try:
        contents = solve_run(options.run)
    except BadRun as error:
        print(f'not solved: {error}')
        sys.exit(2)
    print(report(contents))
    path = options.run / 'solution.yaml'
    try:
        write_yaml(path, contents)
    except OSError as error:
        print(f'NOT WRITTEN: {error}')
        sys.exit(2)
    print(f'written: {path}')
    sys.exit(0 if all(hand['reliable'] for hand in contents['hands'].values()) else 1)


if __name__ == '__main__':
    main()

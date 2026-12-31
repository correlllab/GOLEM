"""Test the hand-camera solver on made-up runs, whose camera pose is known, written by Dataset."""

from dataclasses import replace
from datetime import datetime
import math

from golem_sys_id.hand_calibration import solve_report
from golem_sys_id.hand_calibration.board import BoardSpec, project
from golem_sys_id.hand_calibration.dataset import Dataset, matrix, transform
from golem_sys_id.hand_calibration.reach import inverse, pose_gap, translation
from golem_sys_id.hand_calibration.solve import solve
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_calibration_board import CAMERAS
import yaml

SPEC = BoardSpec(8, 5, 0.04)
# a real hand camera's lens
K, D, _ = CAMERAS['left']
# as many views as the collector takes, and the time from one to the next
VIEWS, FRAMES, VIEW_S = 20, 3, 7.0


def pose(xyz, turn_deg=(0.0, 0.0, 0.0)):
    """Return the pose at `xyz` (m) turned by the rotation vector `turn_deg`."""
    T = translation(xyz)
    T[:3, :3] = Rotation.from_rotvec(np.radians(turn_deg)).as_matrix()
    return T


NOMINAL = pose((0.0, 0.0, 0.05), (0.0, 0.0, 180.0))
# where the camera really is: 3.7 mm and 1.4 deg from there
MOUNT = NOMINAL @ pose((0.003, -0.002, 0.001), (0.8, -1.0, 0.5))
# the camera's own offset between the link the mount carries and the optical frame
LINK_COLOUR = pose((0.0, 0.015, 0.0002), (0.4, 0.0, 0.3))
COLOUR_OPTICAL = pose((0, 0, 0), (0.0, 90.0, 0.0))
LINK_OPTICAL = LINK_COLOUR @ COLOUR_OPTICAL
# the board in the left foot's frame, upright 1.3 m ahead: its +Z along the foot's +X
BOARD = np.array([[0.0, 0.0, 1.0, 1.3], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.2],
                  [0.0, 0.0, 0.0, 1.0]])


def cameras(rng):
    """Return camera poses in the board's frame, tilted to all sides and rolled."""
    out = []
    for number in range(VIEWS):
        side = 2.0 * math.pi * number / 5.0
        tilt = 38.0 if number % 3 else 13.0
        turn = pose((0, 0, 0), (tilt * math.cos(side), tilt * math.sin(side), 0.0))
        roll = pose((0, 0, 0), (0.0, 0.0, -60.0 + 35.0 * (number % 4)))
        aim = translation((*rng.uniform(-0.05, 0.05, 2), 0.0))
        out.append(aim @ turn @ translation((0, 0, -(0.85 + 0.09 * (number % 5)))) @ roll)
    return out


class MadeUp:
    """Write a run whose hands see one board; the methods are what a test may put wrong."""

    def __init__(self, parent, arms=('left', 'right'), noise_px=0.03, creep_m=1e-4, seed=0,
                 **arguments):
        """Take the run's setup; write() makes its folder."""
        self.parent, self.arms, self.noise_px, self.creep_m = parent, arms, noise_px, creep_m
        self.arguments = {'move_board': False, **arguments}
        self.rng = np.random.default_rng(seed)
        self.camera_info = {'k': K.ravel(), 'd': D}

    def foot(self, arm, number):
        """Return how far the foot has moved from where it was at the start, 4x4."""
        return np.eye(4)

    def reading(self, arm, number):
        """Return (before, after): the errors of the arm's reading around the true mount pose."""
        return np.eye(4), np.eye(4)

    def epoch(self, number):
        """Return the view's board epoch."""
        return 0

    def write(self):
        """Write the run and return its folder."""
        run = Dataset(self.parent, {'domain': 62, 'arguments': self.arguments, 'board': {
            'cols': SPEC.cols, 'rows': SPEC.rows, 'square_m': SPEC.square_m}},
            datetime(2026, 1, 2, 3, 4, 5))
        edges, stamp, crept = [], 10.0, np.eye(4)
        for arm in self.arms:
            mount, link, optical = f'{arm[0]}g_mount', f'{arm}_link', f'{arm}_optical'
            edges += [('wrist', mount, np.eye(4)), (mount, link, NOMINAL @ inverse(LINK_OPTICAL)),
                      (link, f'{arm}_colour', LINK_COLOUR),
                      (f'{arm}_colour', optical, COLOUR_OPTICAL)]
            run.camera(arm, {**self.camera_info, 'mount_frame': mount, 'frame_id': optical})
            for number, T_board_cam in enumerate(cameras(self.rng)):
                steps = self.creep_m * math.sqrt(VIEW_S) * self.rng.normal(size=3)
                crept = crept @ pose((*steps[:2], 0.0), (0, 0, math.degrees(steps[2] / 0.57)))
                run.add_view(arm, {'accepted': True, 'board_epoch': self.epoch(number)}, [
                    (b'', 'jpg', self.frame(arm, number, stamp + 0.1 * k, crept, T_board_cam))
                    for k in range(FRAMES)])
                stamp += VIEW_S
        run.static_transforms(edges)
        run.finish({'state': 'complete'})
        return run.root

    def frame(self, arm, number, stamp, crept, T_board_cam):
        """Return one frame's saved dict."""
        T_cam_board = inverse(T_board_cam)
        corners = project(SPEC.object_points(), T_cam_board, K, D)
        before, after = self.reading(arm, number)
        foot_mount = inverse(crept @ self.foot(arm, number)) @ BOARD @ T_board_cam @ inverse(MOUNT)
        # the pelvis sways over the foot from frame to frame
        foot = pose((0.0, 0.18, -0.94) + self.rng.normal(scale=0.02, size=3),
                    (0.5, -1.0, 2.0) + self.rng.normal(scale=2.0, size=3))
        return {
            'stamp': {'sec': int(stamp), 'nanosec': int((stamp % 1.0) * 1e9)}, 'reason': None,
            'corners': corners + self.rng.normal(scale=self.noise_px, size=corners.shape),
            'T_cam_board': transform(T_cam_board), 'T_mount_optical': transform(NOMINAL),
            'T_pelvis_feet': {'left': transform(foot)},
            'T_pelvis_mount': transform(foot @ before @ foot_mount @ after)}


def info(root, arm):
    """Return the contents of `arm`'s camera_info.yaml."""
    return yaml.safe_load((root / arm / 'camera_info.yaml').read_text())


def solved(run):
    """Return {arm: hand} of solution.yaml's contents for MadeUp `run`."""
    return solve_report.solve_run(run.write())['hands']


def off(hand, truth=MOUNT):
    """Return how far a solved hand's camera is from `truth`, (mm, deg)."""
    m, rad = pose_gap(truth, matrix(hand['T_mount_optical']))
    return m * 1e3, math.degrees(rad)


def test_perfect_views_give_the_camera_exactly(tmp_path):
    """Without noise the known pose comes back, from a start 3.7 mm and 1.4 deg away."""
    for hand in solved(MadeUp(tmp_path, noise_px=0.0, creep_m=0.0)).values():
        mm, deg = off(hand)
        assert mm < 0.02 and deg < 0.002, hand
        assert hand['from_nominal']['mm'] == pytest.approx(math.sqrt(14.0), abs=0.02)


@pytest.mark.parametrize('seed', range(4))
def test_a_creeping_foot_is_solved_within_the_reliable_error(tmp_path, seed):
    """With corner noise and a foot that creeps both hands are reliable, and within 1.5 mm."""
    for hand in solved(MadeUp(tmp_path, seed=seed)).values():
        assert hand['reliable'], hand['reasons']
        assert off(hand)[0] < 1.5 and off(hand)[1] < 0.2
        # a good view passes for a wrong one once in a while, which costs little
        assert len(hand['dropped_views']) <= 1 and not hand['noise']['foot_jumped']


def test_a_wrong_camera_info_is_corrected(tmp_path):
    """A focal length 0.4 % and a lens 0.03 off are found instead of moving the camera."""
    run = MadeUp(tmp_path)
    run.camera_info = {'k': (K * [[1.004], [1.004], [1.0]]).ravel(), 'd': (D[0] + 0.03, *D[1:])}
    for hand in solved(run).values():
        assert off(hand)[0] < 0.8, hand
        assert hand['camera_correction']['focal_share'] == pytest.approx(-0.004, abs=0.001)
        assert hand['camera_correction']['k1'] == pytest.approx(-0.03, abs=0.01)


def test_the_predicted_error_is_neither_too_small_nor_too_large(tmp_path):
    """Over 12 made-up hands the squared distance to the truth is about its 6 numbers."""
    far = []
    for seed in range(6):
        (tmp_path / str(seed)).mkdir()
        run = MadeUp(tmp_path / str(seed), seed=seed, creep_m=3e-4)
        for hand in solved(run).values():
            gap = inverse(matrix(hand['T_mount_optical'])) @ MOUNT
            motion = np.r_[gap[:3, 3], Rotation.from_matrix(gap[:3, :3]).as_rotvec()]
            far.append(motion @ np.linalg.solve(np.array(hand['covariance']), motion))
    assert 3.0 < np.mean(far) < 12.0, far


@pytest.mark.parametrize('noticed, share', [(True, 1.0), (True, 5.0), (False, 1.0)])
def test_a_foot_that_steps(tmp_path, noticed, share):
    """A small or big step between two board epochs is solved; a missed one is not reliable."""
    run = MadeUp(tmp_path, arms=('left',))
    stepped = pose((0.05 * share, -0.03 * share, 0.0), (0, 0, 5.0 * share))
    run.foot = lambda arm, number: stepped if number >= VIEWS // 2 else np.eye(4)
    run.epoch = lambda number: int(noticed and number >= VIEWS // 2)
    hand = solved(run)['left']
    assert hand['reliable'] is noticed and hand['noise']['foot_jumped'] is noticed
    if noticed:
        assert off(hand)[0] < 1.5


def test_views_that_disagree_are_dropped(tmp_path):
    """Two views with a wrong arm reading are found, and the rest gives the camera."""
    run = MadeUp(tmp_path)
    wrong = {3: pose((0.01, 0.0, 0.004), (0.0, 1.5, 0.0)), 9: pose((0.0, -0.012, 0.0), (1, 0, 1))}
    run.reading = lambda arm, number: (np.eye(4), wrong.get(number, np.eye(4)))
    for hand in solved(run).values():
        assert hand['dropped_views'] == [3, 9]
        assert hand['reliable'] and off(hand)[0] < 1.0


def test_too_many_wrong_views_are_not_reliable(tmp_path):
    """With every third view wrong the rest cannot be told apart, and the result says so."""
    run = MadeUp(tmp_path)
    wrong = {number: pose(run.rng.normal(scale=0.006, size=3), run.rng.normal(scale=0.9, size=3))
             for number in range(0, VIEWS, 3)}
    run.reading = lambda arm, number: (np.eye(4), wrong.get(number, np.eye(4)))
    assert not any(hand['reliable'] for hand in solved(run).values())


@pytest.mark.parametrize('first', [2, VIEWS // 2, VIEWS - 4, VIEWS - 1])
@pytest.mark.parametrize('size', [1.0, 5.0])
def test_a_knocked_camera_is_not_reliable(tmp_path, first, size):
    """SAFETY: a knock of 6 mm and 1.5 deg or more is reported, however few views come after it."""
    run = MadeUp(tmp_path, arms=('left',))
    knock = MOUNT @ pose((0.006 * size, 0, 0), (0, 1.5 * size, 0)) @ inverse(MOUNT)
    run.reading = lambda arm, number: (np.eye(4), knock if number >= first else np.eye(4))
    assert not any(hand['reliable'] for hand in solved(run).values())


def test_the_hands_are_compared_where_the_foot_had_least_time(tmp_path):
    """The first hand's last view against the second's first, whichever arm began."""
    for arms in (('left', 'right'), ('right', 'left')):
        (tmp_path / arms[0]).mkdir()
        run = MadeUp(tmp_path / arms[0], arms=arms)
        # 1 mm a view: 20 mm over one hand's views, 1 mm from one hand to the other
        run.foot = lambda arm, number: translation(
            (0.001 * (number + VIEWS * arms.index(arm)), 0.0, 0.0))
        root = run.write()
        apart = solve_report.hands_apart([
            solve(solve_report.load_views(root, arm, SPEC, info(root, arm)))
            for arm in ('left', 'right')])
        assert apart < 0.004


def test_two_hands_that_disagree_make_both_unreliable(tmp_path):
    """One arm read 8 mm off at its base fits its own views, but not the other hand's board."""
    def solution(name, **arguments):
        """Return solution.yaml's contents of a run with `arguments`."""
        (tmp_path / name).mkdir()
        run = MadeUp(tmp_path / name, **arguments)
        run.reading = lambda arm, number: (
            translation((0.0, 0.008 * (arm == 'left'), 0.0)), np.eye(4))
        return solve_report.solve_run(run.write())
    compared = solution('fixed')
    assert compared['hands_apart_mm'] == pytest.approx(8.0, abs=2.0)
    for hand in compared['hands'].values():
        assert not hand['reliable'] and 'mm apart' in hand['reasons'][0]
    # a board that was carried to the other hand says nothing
    moved = solution('moved', move_board=True)
    assert moved['hands_apart_mm'] is None
    assert all(hand['reliable'] for hand in moved['hands'].values())
    text = solve_report.report(moved)
    assert 'the board was moved' in text and 'square size' in text and 'agree' not in text


def test_a_good_hand_is_not_blamed_for_the_other(tmp_path):
    """Only hands without a doubt of their own are compared."""
    run = MadeUp(tmp_path)
    turn = pose((0, 0, 0), (0, 0, 2.0))
    run.reading = lambda arm, number: (
        np.eye(4), turn if arm == 'left' and number % 2 else np.eye(4))
    contents = solve_report.solve_run(run.write())
    assert not contents['hands']['left']['reliable'] and contents['hands']['right']['reliable']
    assert contents['hands_apart_mm'] is None and contents['hands_compared'].startswith('No')
    text = solve_report.report(contents)
    assert text.count('DO NOT USE') == 1 and 'went unchecked' in text


@pytest.mark.parametrize('changes, words', [
    ({'views': tuple(range(7))}, 'only 7 views'),
    ({'covariance': np.diag([2.3e-6, 0, 0, 0, 0, 0])}, 'predicted error is 1.5 mm'),
    ({'covariance': np.diag([0, 0, 0, 1.3e-5, 0, 0])}, 'and 0.21 deg'),
    ({'arm_rad': math.radians(0.2)}, 'off by 0.2 deg between views'),
    ({'worst': 23.0}, 'still disagree'),
    ({'worst': math.nan}, 'still disagree'),
    ({'views': (*range(15), *range(16, 20)), 'dropped': (15,)}, 'have been knocked'),
    ({'views': (0, 1, 2, *range(5, 20)), 'dropped': (3, 4)}, 'have been knocked'),
    ({'camera': np.array([0.0, 0.0, -6.1, 0.0, 0.0])}, 'far from camera_info')])
def test_every_limit_raises_its_own_doubt(tmp_path, changes, words):
    """A good solution pushed past one limit is not reliable, for that reason alone."""
    root = MadeUp(tmp_path, arms=('left',)).write()
    good = solve(solve_report.load_views(root, 'left', SPEC, info(root, 'left')))
    assert solve_report.doubts(good) == []
    (doubt,) = solve_report.doubts(replace(good, **changes))
    assert words in doubt


def test_a_wrong_last_joint_goes_unseen_and_the_report_says_so(tmp_path):
    """A constant turn at the mount moves the solved camera and raises no doubt."""
    turn = pose((0, 0, 0), (0, 1.0, 0))
    run = MadeUp(tmp_path)
    run.reading = lambda arm, number: (np.eye(4), turn)
    solution = solve_report.solve_run(run.write())
    for hand in solution['hands'].values():
        assert hand['reliable'] and off(hand, inverse(turn) @ MOUNT)[0] < 1.0
        assert off(hand)[1] == pytest.approx(1.0, abs=0.1)
    text = solve_report.report(solution)
    assert 'It does not mean' in text and 'last wrist joint' in text and 'bowed board' in text


def test_the_static_transform_leads_to_the_solved_camera(tmp_path):
    """Mount to link, with the camera's own link to optical frame, is the solved pose."""
    hand = solved(MadeUp(tmp_path))['right']
    edge = hand['static_transform']
    assert (edge['parent'], edge['child']) == ('rg_mount', 'right_link')
    np.testing.assert_allclose(matrix(edge) @ LINK_OPTICAL, matrix(hand['T_mount_optical']),
                               atol=1e-9)


def test_rejected_views_and_frames_are_not_used(tmp_path):
    """Only accepted views' frames without a reason count, as the README says."""
    root = MadeUp(tmp_path, arms=('left',)).write()
    for number in (2, 5):
        path = root / 'left' / f'view_{number:03d}.yaml'
        view = yaml.safe_load(path.read_text())
        if number == 2:
            view['accepted'] = False
        else:
            view['frames'][0].update(reason='no board found', corners=None, T_cam_board=None)
        path.write_text(yaml.safe_dump(view))
    hand = solve_report.load_views(root, 'left', SPEC, info(root, 'left'))
    assert len(hand.view) == VIEWS * FRAMES - FRAMES - 1 and 2 not in hand.view
    assert len(solve(hand).views) == VIEWS - 1


def test_the_program_writes_only_its_solution(tmp_path, capsys):
    """It exits 0, prints the values to copy and leaves the run's own files as they were."""
    root = MadeUp(tmp_path).write()
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    with pytest.raises(SystemExit) as end:
        solve_report.main([str(root)])
    assert end.value.code == 0
    after = {path for path in root.rglob('*') if path.is_file()}
    assert after - set(before) == {root / 'solution.yaml'}
    assert all(path.read_bytes() == data for path, data in before.items())
    saved = yaml.safe_load((root / 'solution.yaml').read_text())
    edge = saved['hands']['left']['static_transform']
    text = capsys.readouterr().out
    assert 'left hand: RELIABLE' in text and f"{edge['translation'][2]:.6f}" in text
    assert 'can be larger' in text and "not for the real robot's cameras" in text


def test_a_result_that_cannot_be_written_is_still_printed(tmp_path, capsys, monkeypatch):
    """A folder of another user costs the file, not the values."""
    def refuse(path, value):
        """Fail as a folder without write permission does."""
        raise PermissionError(f'no permission: {path}')
    monkeypatch.setattr(solve_report, 'write_yaml', refuse)
    with pytest.raises(SystemExit) as end:
        solve_report.main([str(MadeUp(tmp_path).write())])
    text = capsys.readouterr().out
    assert end.value.code == 2 and 'left hand: RELIABLE' in text and 'NOT WRITTEN' in text


def test_a_run_that_did_not_end_as_planned_is_told(tmp_path):
    """The views of a stopped run are solved, and the text says how it ended."""
    root = MadeUp(tmp_path).write()
    path = root / 'run.yaml'
    path.write_text(path.read_text().replace('state: complete', 'state: stopped'))
    assert "its state is 'stopped'" in solve_report.report(solve_report.solve_run(root))


def test_a_run_with_too_few_views_exits_1_or_2(tmp_path, capsys):
    """One hand without enough views leaves the other's result; none at all ends with 2."""
    root = MadeUp(tmp_path).write()
    for path in sorted((root / 'left').glob('view_*.yaml'))[3:]:
        path.unlink()
    with pytest.raises(SystemExit) as end:
        solve_report.main([str(root)])
    text = capsys.readouterr().out
    assert end.value.code == 1
    assert 'only 3 usable views' in text and 'right hand: RELIABLE' in text
    (root / 'solution.yaml').unlink()
    for path in (root / 'right').glob('view_*.yaml'):
        path.unlink()
    with pytest.raises(SystemExit) as end:
        solve_report.main([str(root)])
    assert end.value.code == 2 and 'not solved' in capsys.readouterr().out
    assert not (root / 'solution.yaml').exists()


@pytest.mark.parametrize('name', ['run.yaml', 'tf_static.yaml'])
@pytest.mark.parametrize('data, words', [
    (b'', 'is empty'), (b'\xff\xfe\x00', 'cannot be read'), (None, 'cannot be read')])
def test_a_broken_run_is_refused_by_name(tmp_path, name, data, words, capsys):
    """An empty, unreadable or missing file of the run ends with 2 and nothing is written."""
    root = MadeUp(tmp_path).write()
    (root / name).unlink()
    if data is not None:
        (root / name).write_bytes(data)
    with pytest.raises(SystemExit) as end:
        solve_report.main([str(root)])
    text = capsys.readouterr().out
    assert end.value.code == 2 and name in text and words in text
    assert not (root / 'solution.yaml').exists()


@pytest.mark.parametrize('name, old, new, words', [
    ('camera_info.yaml', None, '', 'is empty'),
    ('view_004.yaml', None, '', 'is empty'),
    ('view_004.yaml', 'board_epoch', 'epoch', 'is not a complete view'),
    ('view_004.yaml', 'sec: 38', 'sec: .nan', 'not finite')])
def test_a_broken_file_costs_only_its_own_hand(tmp_path, name, old, new, words):
    """The hand's reason names the file, and the other hand is solved."""
    root = MadeUp(tmp_path).write()
    path = root / 'left' / name
    text = path.read_text()
    assert old is None or old in text
    path.write_text(new if old is None else text.replace(old, new))
    hands = solve_report.solve_run(root)['hands']
    (reason,) = hands['left']['reasons']
    assert name in reason and words in reason
    assert not hands['left']['reliable'] and hands['right']['reliable']


def test_a_loop_of_frames_ends():
    """Frames that carry each other have no link under the mount; it is said, not searched."""
    edge = transform(np.eye(4))
    static = [{'parent': 'a', 'child': 'b', **edge}, {'parent': 'b', 'child': 'a', **edge}]
    with pytest.raises(solve_report.BadRun, match='no way from mount to a'):
        solve_report.camera_link(static, 'mount', 'a')

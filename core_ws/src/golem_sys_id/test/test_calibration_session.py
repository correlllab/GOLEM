"""Test what a hand calibration run decides, on a simulated robot and its board."""

import copy
from dataclasses import replace
import functools
import math
import os
import re
from types import SimpleNamespace

import cv2
from golem_sys_id.hand_calibration.belief import BoardBelief
from golem_sys_id.hand_calibration.board import BoardSpec, Detection
from golem_sys_id.hand_calibration.dataset import Dataset
from golem_sys_id.hand_calibration.reach import inverse, pose_gap, RouteCheck, translation
from golem_sys_id.hand_calibration.session import (
    ArmState, Camera, CONTACT_M, FAILED, Frame, GO, Look, Moved, NOT_REACHED, ODOM_FROZEN,
    ODOM_NONE, ODOM_OK, REACHED, REFUSED, Session, SKIP, STOP, Stop, STOPPED, Watch)
from golem_sys_id.hand_calibration.settings import ARMS, load_settings
from golem_sys_id.hand_calibration.view_planner import PlannerConfig, ViewPlanner
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'hand_calibration.yaml')
# the board both hands see from home, and the small one that is moved between them
SPEC, SMALL = BoardSpec(8, 5, 0.04), BoardSpec(8, 5, 0.01)
SIZE = (848, 480)
K = np.array([[433.0, 0.0, 423.5], [0.0, 433.0, 239.5], [0.0, 0.0, 1.0]])
D = np.zeros(5)
IMAGE = cv2.imencode('.jpg', np.zeros((SIZE[1], SIZE[0]), np.uint8))[1].tobytes()
HOME = {'left': translation((0.466, 0.2095, 0.096)), 'right': translation((0.466, -0.2095, 0.096))}
# the optical frame in the grasp frame: +Z ahead, the image's right up at home, 0.103 m back
T_GRASP_CAM = np.array([[0.0, 0.0, 1.0, -0.103], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0]])
# boards facing the robot upright, +Z ahead. The small one lies: +X to the robot's right, +Y down.
# The large one stands: +X up, +Y to the robot's right
UPRIGHT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
STANDING = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
FEET = {'left': translation((0.0, 0.1, -0.95)), 'right': translation((0.0, -0.1, -0.95))}


def board_at(y):
    """Return the pelvis pose of a small board in front of the hand at `y`, pitched up 20 deg."""
    pitch = math.radians(20.0)
    T = translation((0.711, y, 0.167))
    T[:3, :3] = Rotation.from_euler('y', pitch).as_matrix() @ UPRIGHT
    return T


def far_board(yaw=10.0, back=12.0, spin=-10.0, xyz=(1.36, 0.02, 0.17)):
    """Return the pelvis pose of the large board, turned by three angles (deg)."""
    T = translation(xyz)
    T[:3, :3] = (Rotation.from_euler('ZY', [yaw, back], degrees=True).as_matrix() @ STANDING
                 @ Rotation.from_euler('z', spin, degrees=True).as_matrix())
    return T


def random_board(rng):
    """Return a pelvis pose of the large board, as the simulator draws it, that both hands see."""
    while True:
        board = far_board(rng.uniform(-25, 25), rng.uniform(0, 25), rng.uniform(-20, 20),
                          rng.uniform((1.27, -0.09, -0.06), (1.45, 0.09, 0.39)))
        # with room for the mount's error
        if all(whole(inverse(HOME[arm] @ T_GRASP_CAM) @ board, SPEC, 30.0) for arm in ARMS):
            return board


def whole(T_cam_board, spec, margin_px=0.0):
    """Return whether a board is whole in the image, beside the fingertips, from its front."""
    if T_cam_board[2, 3] <= 0.0 or T_cam_board[:3, 2] @ T_cam_board[:3, 3] <= 0.0:
        return False
    corners, share = spec.outline(), np.linspace(0.0, 1.0, 12)[:, None]
    edge = np.concatenate([a + share * (b - a)
                           for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    points = edge @ T_cam_board[:3, :3].T + T_cam_board[:3, 3]
    if points[:, 2].min() <= 0.0:
        return False
    x, y = (points[:, :2] / points[:, 2:]).T
    px = np.column_stack([x, y]) * 433.0 + (423.5, 239.5)
    slot = margin_px / 433.0
    hidden = (x > -0.045 - slot) & (x < 0.125 + slot) & (np.abs(y) > 0.44 - slot)
    return bool(px.min() >= margin_px and (px <= np.array(SIZE) - 1 - margin_px).all()
                and not hidden.any())


class SimRobot:
    """Move its hands where they are sent and see the board both have in view."""

    spec = SPEC

    def __init__(self, boards=None):
        """`boards`: {arm: the board its camera sees, in the pelvis frame}."""
        self.boards = boards or {arm: far_board() for arm in ARMS}
        self.hands = dict(HOME)
        self.feet_now = dict(FEET)
        self.odom_foot = translation((1.0, 0.0, 0.05))
        self.odometry = ODOM_OK
        self.goals_ended = True
        # what the next moves do: outcomes, or exceptions to raise; REACHED when empty
        self.script = []
        # per arm: what blinds its next looks; True for no board
        self.blind = {'left': [], 'right': []}
        # what the next waits for a quiet spell, and the checks after a look, say; None when empty
        self.sways, self.spoils = [], []
        # the camera's true pose in its nominal optical frame
        self.mount_error = translation((0.008, -0.006, 0.01))
        self.moves, self.watches, self.pauses = [], [], []
        self.stop = None
        self._looking = None

    @property
    def T_fixed_pelvis(self):
        """Return the pelvis in the fixed frame, the left foot's."""
        return inverse(self.feet_now['left'])

    def check(self):
        """Raise what a test set."""
        if self.stop:
            raise self.stop

    def camera(self, arm):
        """Return the camera."""
        return Camera(K, D, SIZE, {'width': SIZE[0], 'height': SIZE[1], 'd': D})

    def arm_state(self, arm):
        """Return where `arm` is."""
        return ArmState(('q',), (0.0,), self.T_fixed_pelvis, self.T_fixed_pelvis @ self.hands[arm],
                        T_GRASP_CAM)

    def feet(self):
        """Return the feet."""
        return dict(self.feet_now)

    def foot_in_odom(self):
        """Return the left foot in the odometry, and whether that can be trusted."""
        return (self.odom_foot if self.odometry == ODOM_OK else None), self.odometry

    def move(self, targets, timeout_s, watch):
        """Take the next scripted outcome, and move unless it says the hand stayed."""
        self.moves.append(targets)
        self.watches.append(watch)
        outcome = self.script.pop(0) if self.script else REACHED
        if isinstance(outcome, Exception):
            raise outcome
        if outcome not in (REFUSED, FAILED):
            for arm, T in targets.items():
                self.hands[arm] = np.array(T)
        return Moved(outcome, f'message of {outcome}')

    def pause(self, wait_s):
        """Note the wait."""
        self.pauses.append(wait_s)

    def quiet(self):
        """Return why no quiet spell came, or None."""
        return self.sways.pop(0) if self.sways else None

    def swaying(self):
        """Return why the look just taken is spoiled, or None."""
        return self.spoils.pop(0) if self.spoils else None

    def look(self, arm):
        """Return three frames from where the hand is."""
        T_cam = self.hands[arm] @ T_GRASP_CAM
        blind = self.blind[arm].pop(0) if self.blind[arm] else False
        self._looking = None if blind else inverse(T_cam @ self.mount_error) @ self.boards[arm]
        frame = Frame(IMAGE, 'jpg', (5, 0), HOME[arm], T_GRASP_CAM, self.feet(),
                      self.T_fixed_pelvis @ T_cam, None, {'q': 0.0})
        return Look((frame,) * 3)

    def detect(self, gray, k, d, spec):
        """Return the board when it is whole in the image and seen from its front."""
        assert gray.shape == (SIZE[1], SIZE[0]) and k is K and d is D and spec is self.spec
        T = self._looking
        if T is None or not whole(T, spec):
            return None, 'no board found'
        # inf: what board.detect() says when a flat board fits one pose only
        return Detection(np.zeros((40, 2)), T, 0.1, math.inf, 8.0, 10.0), None


class MovedBoard(SimRobot):
    """Have the small board, which the operator moves from the left hand to the right."""

    spec = SMALL

    def __init__(self):
        """Start with it in front of the left hand; the right camera sees nothing."""
        super().__init__({'left': board_at(0.2095), 'right': board_at(-0.2095)})
        self.at = 'left'

    def moved_by(self, operator):
        """Have the board moved when `operator` is asked to."""
        ask = operator.ask

        def move(text, always=False):
            """Move it, and answer."""
            if always:
                self.at = 'right'
            return ask(text, always)
        operator.ask = move

    def look(self, arm):
        """Return three frames, without a board when it is at the other hand."""
        if arm != self.at:
            self.blind[arm].insert(0, True)
        return super().look(arm)


class Clear:
    """Find every way clear, or refuse what `why(request)` says."""

    def __init__(self, why=lambda request: None):
        """`why(request)`: a kind of refusal, or None."""
        self.why, self.requests = why, []
        # what the robot's own body has against goals ({arm: pelvis pose}, ...), and all asked
        self.body, self.goals = lambda goals: None, []
        self.clearance_m = self.start_m = 0.2

    def home(self, name):
        """Return the home poses."""
        assert name == 'home'
        return HOME

    def check(self, request):
        """Return the RouteCheck."""
        self.requests.append(request)
        kind = self.why(request)
        return RouteCheck(kind and f'refused for {kind}', kind, self.clearance_m,
                          'fingers to board', self.start_m, 0.3)

    def body_check(self, names, positions, goals):
        """Return the RouteCheck of goals against the robot's own body."""
        self.goals.append(goals)
        why = self.body(goals)
        return RouteCheck(why, why and 'body')


class Asked:
    """Answer the operator's questions from a list, then go."""

    def __init__(self, answers=()):
        """Take the answers."""
        self.answers, self.asked = list(answers), []
        # the questions that --auto does not answer
        self.always = []

    def ask(self, text, always=False):
        """Return the next answer."""
        self.asked.append(text)
        if always:
            self.always.append(text)
        return self.answers.pop(0) if self.answers else GO


@functools.lru_cache
def planner(config, spec=SPEC):
    """Return an unused ViewPlanner, to be copied: making one takes a while."""
    return ViewPlanner(spec, K, D, SIZE, config)


@pytest.fixture
def make(tmp_path):
    """Return a function that makes a run's parts and its Session."""
    # one folder for each: two runs of one second would share a name
    made = []

    def build(robot=None, checker=None, answers=(), arms=ARMS, min_views=4,
              move_board=False, real_robot=False, config=None, surface=(None, None)):
        """Return the parts; without `config` the planner wants `min_views` and little else."""
        parts = SimpleNamespace(robot=robot or SimRobot(), checker=checker or Clear(),
                                operator=Asked(answers), said=[],
                                dataset=Dataset(tmp_path / str(len(made)), {}))
        made.append(parts)
        settings = load_settings(CONFIG)
        settings = replace(settings, scene=replace(
            settings.scene, surface_below_m=surface[0], surface_extent_m=surface[1]))
        config = config or PlannerConfig(
            min_views=min_views, max_attempts=12, sides=1, side_views=1, min_axis_angle_deg=0.0,
            axis_span_deg=0.0, roll_span_deg=0.0, distance_views=0)
        spec = parts.robot.spec
        parts.settings = settings
        parts.session = Session(
            parts.robot, parts.checker, parts.operator, parts.dataset, settings, spec, arms,
            detect=parts.robot.detect, make_belief=BoardBelief,
            make_planner=lambda camera: copy.deepcopy(planner(config, spec)),
            move_board=move_board, real_robot=real_robot, say=parts.said.append)
        parts.views = lambda arm: [
            yaml.safe_load(path.read_text())
            for path in sorted((parts.dataset.root / arm).glob('view_*.yaml'))]
        return parts
    return build


def at_home(robot, arm):
    """Return whether `arm` is home."""
    return np.allclose(robot.hands[arm], HOME[arm], atol=1e-6)


def moved_arms(robot):
    """Return the arm of every move, without repeats in a row."""
    arms = [next(iter(targets)) for targets in robot.moves]
    return [arm for i, arm in enumerate(arms) if not i or arm != arms[i - 1]]


# -- a whole run ----------------------------------------------------------------------


def test_a_run_covers_both_arms_one_at_a_time_and_ends_at_home(make):
    """Each arm collects its views and is home before the other one moves."""
    run = make()
    outcome = run.session.run()
    assert outcome['state'] == 'complete' and not outcome['arms_held']
    assert moved_arms(run.robot) == ['left', 'right']
    assert at_home(run.robot, 'left') and at_home(run.robot, 'right')
    assert all(len(targets) == 1 for targets in run.robot.moves)
    for arm in ARMS:
        assert sum(view['accepted'] for view in run.views(arm)) >= 4
    saved = yaml.safe_load((run.dataset.root / 'run.yaml').read_text())
    assert saved['outcome']['state'] == 'complete'


def test_the_default_coverage_is_collected(make):
    """With the planner's own defaults, and every pose in reach, both arms are covered."""
    run = make(config=PlannerConfig())
    outcome = run.session.run()
    assert outcome['state'] == 'complete', outcome
    assert all(report['coverage']['views'] >= 20 for report in outcome['arms'].values())


def like_an_arm(request):
    """Refuse a route that ends as far from home as the H1-2's arm seldom gets."""
    away, turn = pose_gap(HOME[request.arm] @ T_GRASP_CAM, request.hops[-1] @ T_GRASP_CAM)
    lean = math.acos(min(1.0, request.hops[-1][0, 0]))
    return 'reach' if away > 0.25 or lean > math.radians(38.0) or turn > 1.8 else None


@pytest.mark.parametrize('kind, seed', [('far', seed) for seed in range(6)] + [
    ('near', seed) for seed in range(3)])
def test_both_kinds_of_board_are_covered_through_a_wrong_mount(make, kind, seed):
    """Large boards at random places and small moved ones: 40 attempts are enough for both arms."""
    rng = np.random.default_rng(seed)
    if kind == 'far':
        robot, board = SimRobot(), random_board(rng)
        robot.boards = {arm: board for arm in ARMS}
    else:
        robot = MovedBoard()
    turn, way = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
    robot.mount_error = translation(rng.uniform(0.005, 0.010) * way)
    robot.mount_error[:3, :3] = Rotation.from_rotvec(
        math.radians(rng.uniform(1.0, 3.0)) * turn).as_matrix()
    run = make(robot, Clear(like_an_arm), config=PlannerConfig(), move_board=kind == 'near')
    if kind == 'near':
        robot.moved_by(run.operator)
    outcome = run.session.run()
    assert outcome['state'] == 'complete', outcome
    for report in outcome['arms'].values():
        assert report['attempts'] <= 40 and report['coverage']['axis_span_deg'] >= 45.0


def test_arms_away_from_home_go_there_first_and_it_is_asked(make):
    """Both arms go in one goal, after a warning that this move is not checked."""
    robot = SimRobot()
    robot.hands['right'] = translation((0.3, -0.3, 0.0))
    run = make(robot)
    run.session.run()
    assert set(robot.moves[0]) == {'left', 'right'}
    assert 'NOT checked against the board, its stand or any table' in run.operator.asked[0]


@pytest.mark.parametrize('surface, words', [
    ((None, None), 'No table or other surface is checked'),
    ((0.25, 0.9), "0.250 m below the board's centre is checked up to 0.90 m")])
def test_the_operator_is_told_whether_a_table_is_checked(make, surface, words):
    """SAFETY: before the first move it is said what is checked below the board, and how far."""
    run = make(surface=surface)
    run.session.run()
    assert words in run.said[1]


def test_a_view_is_saved_with_what_was_asked_and_what_happened(make):
    """A view's yaml has the commanded pose, the action's end and each frame's own poses."""
    run = make(arms=('left',))
    run.session.run()
    view = run.views('left')[1]
    assert view['purpose'] == 'view' and view['action']['outcome'] == REACHED
    assert view['commanded']['frame'] == 'pelvis' and view['commanded']['grasp_frame']
    frame = view['frames'][0]
    assert frame['stamp'] == {'sec': 5, 'nanosec': 0} and frame['T_odom_pelvis'] is None
    assert frame['ambiguity'] == math.inf
    assert set(frame['T_pelvis_feet']) == {'left', 'right'} and frame['T_cam_board']


def test_a_board_the_camera_cannot_do_is_told_before_any_move(make):
    """The planner's reason ends the run with both arms where they were."""
    robot = SimRobot()
    robot.hands['left'] = translation((0.3, 0.3, 0.0))
    run = make(robot)

    def make_planner(camera):
        """Use squares far too small to be seen."""
        return ViewPlanner(BoardSpec(8, 5, 0.002), camera.K, camera.D, camera.size,
                           PlannerConfig())
    run.session._make_planner = make_planner
    outcome = run.session.run()
    assert outcome['kind'] == 'setup' and 'use another board' in outcome['reason']
    assert not robot.moves and not run.operator.asked


def test_the_report_has_the_planners_counts(make):
    """run.yaml says what the views cover; a view repeated in place counts once."""
    robot = SimRobot()
    robot.blind['left'] = [False, True]
    run = make(robot, arms=('left',))
    run.session.run()
    saved = yaml.safe_load((run.dataset.root / 'run.yaml').read_text())['outcome']['arms']['left']
    planner = run.session.runs['left'].planner
    assert saved['coverage'] == planner.coverage() and saved['attempts'] == planner.attempts
    kept = sum(view['accepted'] for view in run.views('left'))
    # home was looked from twice: at the start and after the blind view
    assert saved['coverage']['views'] == kept - 1 and saved['looks'] == kept + 1


# -- the board: left alone, or moved between the arms ----------------------------------


@pytest.mark.parametrize('arms, move_board', [(ARMS, False), (('left',), True)])
def test_nobody_is_invited_near_a_board_that_stays(make, arms, move_board):
    """SAFETY: --auto answers every question, and it is said first that nobody comes near."""
    run = make(arms=arms, move_board=move_board)
    assert run.session.run()['state'] == 'complete'
    assert not run.operator.always
    first = run.said[0]
    assert 'STAY OUT' in first and 'UNTIL THE RUN ENDS' in first and 'stays where it is' in first
    for text in run.said + run.operator.asked:
        assert not re.search('put the board|step back|come near', text, re.IGNORECASE)


def test_the_second_arm_looks_for_the_same_board_from_home(make):
    """Nothing is asked or waited for in between; its own look must find the board."""
    robot = SimRobot()
    robot.blind['right'] = [True] * 3
    run = make(robot)
    outcome = run.session.run()
    assert outcome['arms']['left']['end'] == 'covered'
    assert outcome['arms']['right']['end'] == 'board not found'
    assert not run.operator.always and moved_arms(robot) == ['left']


def test_the_operator_moves_the_one_board_while_both_arms_are_home(make):
    """SAFETY: asked even with --auto, both arms home, nothing sent until the board is seen."""
    robot = MovedBoard()
    run = make(robot, move_board=True)
    original, at_the_question = run.operator.ask, []

    def ask(text, always=False):
        """Move the board when that is what is asked."""
        if always:
            assert at_home(robot, 'left') and at_home(robot, 'right')
            at_the_question.append(len(robot.moves))
            robot.at = 'right'
        return original(text, always)
    run.operator.ask = ask
    outcome = run.session.run()
    assert outcome['state'] == 'complete'
    assert 'only when you are asked' in run.said[0]
    question, = run.operator.always
    assert 'RIGHT hand' in question and 'MOTORS STAY ON' in question
    assert 'step back' in question
    # the first of its moves came after a look that saw the board
    first = robot.moves[at_the_question[0]]
    assert list(first) == ['right'] and run.views('right')[0]['purpose'] == 'home'
    assert run.views('right')[0]['accepted']


def test_only_the_board_in_front_of_the_arm_is_kept_clear_of(make):
    """The first arm's is gone once the board was moved."""
    robot = MovedBoard()
    run = make(robot, move_board=True)
    robot.moved_by(run.operator)
    run.session.run()
    assert {request.arm for request in run.checker.requests} == set(ARMS)
    for request in run.checker.requests:
        assert set(request.scene.names) == {'board', 'post'}
        y = request.scene.poses[request.scene.names.index('board')][1, 3]
        assert (y > 0) == (request.arm == 'left')


def test_a_board_that_is_not_seen_after_the_move_is_asked_for_again(make):
    """Nothing moves meanwhile, and the operator may end it there."""
    robot = MovedBoard()
    run = make(robot, move_board=True)
    original = run.operator.ask

    def ask(text, always=False):
        """Say go twice without having moved the board, then skip."""
        original(text, always)
        return SKIP if len(run.operator.always) == 3 else GO
    run.operator.ask = ask
    outcome = run.session.run()
    assert len(run.operator.always) == 3 and 'not in view' in run.operator.always[1]
    assert outcome['arms']['right']['end'] == 'skipped by the operator'
    assert outcome['state'] == 'incomplete' and moved_arms(robot) == ['left']


@pytest.mark.parametrize('how', ['stop', 'heartbeat'])
def test_the_run_can_end_while_the_board_is_moved(make, how):
    """SAFETY: a stop there leaves both arms at home and sends nothing."""
    run = make(MovedBoard(), move_board=True)
    original = run.operator.ask

    def ask(text, always=False):
        """End the run at the board's question."""
        original(text, always)
        if always and how == 'heartbeat':
            raise Stop('heartbeat', 'lost')
        return STOP if always else GO
    run.operator.ask = ask
    outcome = run.session.run()
    assert outcome['state'] == 'stopped'
    assert outcome['kind'] == ('operator' if how == 'stop' else 'heartbeat')
    assert moved_arms(run.robot) == ['left'] and at_home(run.robot, 'left')


def test_the_real_robots_arms_go_home_before_the_board_is_placed(make):
    """SAFETY: home first, then the board, then the left arm; the right one has its own go."""
    robot = SimRobot()
    robot.hands = {arm: T @ translation((0.0, 0.0, -0.1)) for arm, T in HOME.items()}
    run = make(robot, real_robot=True)
    moves_when_asked = []
    ask = run.operator.ask

    def note(text, always=False):
        """Note how many goals were sent before the question."""
        moves_when_asked.append(len(robot.moves))
        return ask(text, always)
    run.operator.ask = note
    assert run.session.run()['state'] == 'complete'
    asked = run.operator.asked
    assert 'NOT checked against the board' in asked[0] and 'on its marked spot' in asked[1]
    assert moves_when_asked[:2] == [0, 1] and set(robot.moves[0]) == {'left', 'right'}
    assert any('must NOT be there yet' in text for text in run.said)
    assert [text.splitlines()[0] for text in run.operator.always] == [
        '*** Put the board on its marked spot, where the hand cameras see it whole. ***',
        '*** The RIGHT arm is next. ***']
    second = moves_when_asked[asked.index(run.operator.always[1])]
    assert all('right' not in goal for goal in robot.moves[1:second])
    assert all('left' not in goal for goal in robot.moves[second:])


@pytest.mark.parametrize('away', [
    translation((-0.2, 0.0, 0.0)), Rotation.from_euler('x', 40.0, degrees=True)])
def test_the_real_robots_arms_are_not_sent_home_from_afar(make, away):
    """SAFETY: the unchecked first move is at most one hop; from farther nothing is sent."""
    if isinstance(away, Rotation):
        turn, away = away.as_matrix(), np.eye(4)
        away[:3, :3] = turn
    robot = SimRobot()
    robot.hands['right'] = HOME['right'] @ away
    run = make(robot, real_robot=True)
    outcome = run.session.run()
    assert outcome['kind'] == 'setup' and 'not near home' in outcome['reason']
    assert 'restart the bringup' in outcome['reason']
    assert not robot.moves and not run.operator.asked


def test_a_swaying_robot_is_waited_for_and_asked_about(make):
    """No look is taken while the body sways; the size is told, and each go waits once more."""
    robot = SimRobot()
    robot.sways = ['livox_link moved 12.0 cm'] * 2
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete'
    assert len(run.operator.always) == 2 and not robot.sways
    assert all('moved 12.0 cm' in text for text in run.operator.always)
    assert run.views('left')[0]['accepted']


@pytest.mark.parametrize('answer', [SKIP, STOP])
def test_a_run_ends_when_the_robot_goes_on_swaying(make, answer):
    """SAFETY: the arms hold, and no view of a swaying robot is saved."""
    robot = SimRobot()
    robot.sways = ['livox_link moved 12.0 cm']
    run = make(robot, arms=('left',), answers=[answer])
    outcome = run.session.run()
    assert outcome['kind'] == 'sway' and '12.0 cm' in outcome['reason'] and outcome['arms_held']
    assert not robot.moves and not run.views('left')


def test_a_look_that_a_sway_spoils_is_taken_again(make):
    """A sway that starts during a look costs that look, and the third in a row a question."""
    robot = SimRobot()
    robot.spoils = ['livox_link moved 5.0 cm'] * 2
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete' and not run.operator.always
    robot = SimRobot()
    robot.spoils = ['livox_link moved 5.0 cm'] * 3
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete' and len(run.operator.always) == 1


def test_the_real_robots_board_is_asked_for_until_both_cameras_see_it(make):
    """A board hidden from the right hand is moved before the left arm starts, not after it."""
    robot = SimRobot()
    robot.blind['right'] = [True]
    run = make(robot, real_robot=True)
    moves_when_asked = []
    ask = run.operator.ask
    run.operator.ask = lambda text, always=False: (
        moves_when_asked.append(len(robot.moves)), ask(text, always))[1]
    assert run.session.run()['state'] == 'complete'
    first, second = run.operator.always[:2]
    assert 'not in view' not in first and 'not in view (right hand: ' in second
    assert 'none behind a finger' in second and moves_when_asked[:2] == [0, 0]
    # the looks that only check the place are no views
    checks = [view for view in run.views('right') if view['purpose'] == 'placement']
    assert len(checks) == 2 and not any(view['accepted'] for view in checks)
    assert not any(view['purpose'] == 'placement' for view in run.views('left'))


@pytest.mark.parametrize('answer', [SKIP, STOP])
def test_the_real_robots_second_arm_needs_its_own_go(make, answer):
    """SAFETY: without it the right arm sends no goal and the run ends."""
    run = make(real_robot=True)
    ask = run.operator.ask
    run.operator.ask = lambda text, always=False: (
        answer if 'RIGHT arm is next' in text else ask(text, always))
    outcome = run.session.run()
    assert outcome['kind'] == 'operator' and 'right arm was not confirmed' in outcome['reason']
    assert run.robot.moves and all('right' not in goal for goal in run.robot.moves)


@pytest.mark.parametrize('real_robot, stops', [(True, True), (False, False)])
@pytest.mark.parametrize('outcome, away_m', [(STOPPED, 0.0), (NOT_REACHED, 0.08)])
def test_the_first_goal_that_goes_wrong_ends_a_run_on_the_real_robot(
        make, real_robot, stops, outcome, away_m):
    """SAFETY: a goal ended by the watch or far from its target is the last one sent."""
    class Short(SimRobot):
        """End its first goal `away_m` from the target."""

        def move(self, targets, timeout_s, watch):
            """Move, the first time not all the way."""
            if not self.moves:
                self.script = [outcome]
                targets = {arm: translation((-away_m, 0.0, 0.0)) @ T
                           for arm, T in targets.items()}
            return super().move(targets, timeout_s, watch)
    run = make(Short(), real_robot=real_robot)
    end = run.session.run()
    assert (end['state'] == 'stopped' and len(run.robot.moves) == 1) == stops
    if stops:
        assert end['kind'] == 'fault' and outcome in end['reason']


@pytest.mark.parametrize('outcome', [NOT_REACHED, REFUSED])
def test_the_real_robot_goes_on_after_a_near_end_or_a_refusal(make, outcome):
    """A hand that settles near its target, or a goal that moved nothing, ends no run."""
    robot = SimRobot()
    robot.script = [outcome]
    run = make(robot, real_robot=True)
    assert run.session.run()['state'] == 'complete'


def test_the_board_is_not_moved_with_an_arm_away_from_home(make):
    """SAFETY: nobody is asked to reach in next to an arm that is not where it should be."""
    robot = MovedBoard()
    run = make(robot, move_board=True)
    original = run.session._go_home

    def go_home(arm_run):
        """Go home, and then drift."""
        original(arm_run)
        robot.hands['right'] = translation((0.1, 0, 0)) @ robot.hands['right']
    run.session._go_home = go_home
    outcome = run.session.run()
    assert outcome['kind'] == 'fault' and 'right arm' in outcome['reason']
    assert not run.operator.always


def test_each_arm_starts_with_its_own_belief_and_planner(make):
    """The right arm finds the board from its own views alone, at the same place."""
    run = make()
    run.session.run()
    left, right = (run.session.runs[arm] for arm in ARMS)
    assert left.belief is not right.belief and left.planner is not right.planner
    for arm_run in (left, right):
        gap = pose_gap(inverse(FEET['left']) @ run.robot.boards['left'], arm_run.belief.pose)
        assert gap[0] < 0.03


def test_another_board_is_never_adopted(make):
    """However often it is seen, this arm's belief stays where it was."""
    robot = SimRobot()
    run = make(robot, arms=('left',))
    session, mine = run.session, robot.boards['left']
    original = robot.look

    def look(arm):
        """Once the hand has moved, show a board 0.4 m further away than the real one."""
        if robot.moves:
            robot.boards['left'] = robot.hands['left'] @ inverse(HOME['left']) \
                @ translation((0.4, 0.0, 0.0)) @ mine
        return original(arm)
    robot.look = look
    outcome = session.run()
    assert outcome['arms']['left']['end'] == 'board lost'
    believed = inverse(FEET['left']) @ mine
    assert np.linalg.norm(session.runs['left'].belief.pose[:3, 3] - believed[:3, 3]) < 0.05
    assert any('far from where' in str(view['reason']) for view in run.views('left'))


# -- outcomes -------------------------------------------------------------------------


@pytest.mark.parametrize('outcome', [NOT_REACHED, STOPPED])
def test_a_hand_that_stops_short_still_looks(make, outcome):
    """The view is judged by where the hand is, not by the action's word."""
    robot = SimRobot()
    # every hop of the first view's way
    robot.script = [outcome] * 4
    run = make(robot, arms=('left',))
    run.session.run()
    views = [view for view in run.views('left') if view['purpose'] == 'view']
    assert any(v['action']['outcome'] == outcome and v['accepted'] for v in views)


def test_a_failed_goal_is_not_looked_at_and_several_stop_the_run(make):
    """Three faults in a row stop the run with the arms held."""
    robot = SimRobot()
    robot.script = [FAILED] * 10
    run = make(robot)
    outcome = run.session.run()
    assert outcome['state'] == 'stopped' and outcome['kind'] == 'fault'
    assert outcome['arms_held'] and len(robot.moves) == 3
    assert [view['purpose'] for view in run.views('left')] == ['home']


def test_arms_are_not_called_held_when_a_goal_was_not_seen_to_end(make):
    """SAFETY: neither the outcome nor run.yaml says so."""
    robot = SimRobot()
    robot.script, robot.goals_ended = [Stop('interrupted', 'Ctrl-C')], False
    run = make(robot)
    outcome = run.session.run()
    saved = yaml.safe_load((run.dataset.root / 'run.yaml').read_text())['outcome']
    assert outcome['arms_held'] is saved['arms_held'] is False
    assert saved['goals_ended'] is False


def test_the_first_arms_refusals_do_not_count_against_the_second(make):
    """Each arm may have as many in a row as the settings allow."""
    robot = SimRobot()
    run = make(robot)
    limit = run.settings.limits.refusals_in_a_row
    # the first arm ends at the limit, already home; the second then has one less than that
    robot.script = [REFUSED] * (2 * limit - 1)
    outcome = run.session.run()
    assert outcome['arms']['left']['end'] == 'moves refused'
    assert outcome['arms']['right']['end'] == 'covered'


def test_a_refused_goal_is_no_fault(make):
    """Refusals before any motion lead to other views, and then end the arm."""
    robot = SimRobot()
    robot.script = [REFUSED, FAILED, REFUSED, FAILED, REFUSED]
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete'
    robot = SimRobot()
    robot.script = [REFUSED] * 8
    run = make(robot, arms=('left',))
    assert run.session.run()['arms']['left']['end'] == 'moves refused'


def test_the_operator_may_skip_or_stop(make):
    """Skip asks for another view without moving; stop leaves the arms where they are."""
    run = make(answers=[SKIP, STOP], arms=('left',))
    outcome = run.session.run()
    assert outcome['kind'] == 'operator' and not run.robot.moves
    assert 'left arm:' in run.operator.asked[0] and 'closest clearance' in run.operator.asked[0]


@pytest.mark.parametrize('kind', ['heartbeat', 'interrupted'])
def test_after_a_safety_stop_nothing_moves(make, kind):
    """SAFETY: a stop during a move ends the run there: no way home, a finished dataset."""
    robot = SimRobot()
    robot.script = [REACHED, REACHED, Stop(kind, 'lost')]
    run = make(robot)
    outcome = run.session.run()
    assert outcome['state'] == 'stopped' and outcome['kind'] == kind and outcome['arms_held']
    assert len(robot.moves) == 3
    saved = yaml.safe_load((run.dataset.root / 'run.yaml').read_text())
    assert saved['outcome']['reason'] == 'lost' and saved['outcome']['arms']['left']['gaps']


# -- the clearance under way ----------------------------------------------------------


@pytest.mark.parametrize('start_m', [0.2, 0.06, 0.04, 0.031, 0.02, 0.004])
def test_the_floor_under_a_move_never_sinks_to_contact(make, start_m):
    """SAFETY: whatever the route's clearance, the watch trips at clearance_m or above."""
    checker = Clear()
    checker.clearance_m = checker.start_m = start_m
    run = make(checker=checker, arms=('left',))
    run.session.run()
    least = run.settings.clearance.clearance_m
    assert run.robot.watches
    assert all(watch.floor_m >= least for watch in run.robot.watches)


def test_a_hand_that_starts_below_the_floor_must_keep_what_it_gains():
    """SAFETY: the limit follows the best clearance up, and is above contact at any start."""
    watch = Watch('left', None, 0.03)
    assert watch.limit(0.2) == watch.limit(0.05) == 0.03
    assert watch.limit(0.02) == pytest.approx(0.017)
    assert watch.limit(0.025) > watch.limit(0.02)
    assert watch.limit(0.002) == CONTACT_M > 0.0


def test_a_hand_that_does_not_get_away_stops_the_run(make):
    """SAFETY: stops in a row cannot lead a hand that is too near down to contact."""
    robot, checker = SimRobot(), Clear()
    checker.clearance_m = checker.start_m = 0.02
    robot.script = [STOPPED]
    outcome = make(robot, checker, arms=('left',)).session.run()
    assert outcome['kind'] == 'fault' and 'did not get away' in outcome['reason']
    assert len(robot.moves) == 1


# -- the way --------------------------------------------------------------------------


def test_a_blocked_way_is_tried_with_a_back_off(make):
    """A way without clearance is tried again backing off first; none is sent unchecked."""
    checker = Clear(lambda request: 'clearance' if len(request.hops) < 3 else None)
    run = make(checker=checker, arms=('left',))
    run.session.run()
    assert run.robot.moves
    assert len(checker.requests) > sum(len(r.hops) >= 3 for r in checker.requests) > 0


@pytest.mark.parametrize('outcome, rest_is_clear, sent', [
    (NOT_REACHED, True, 2), (NOT_REACHED, False, 1),
    # the line that was checked is the one it is on
    (REACHED, False, 2)])
def test_the_rest_of_the_way_is_checked_again_after_a_short_hop(
        make, outcome, rest_is_clear, sent):
    """SAFETY: from a place that was not planned the next hop goes only where it is clear."""
    robot = SimRobot()
    robot.script = [outcome]
    run = make(robot, arms=('left',))
    run.session._prepare()
    run.session.home = dict(HOME)
    arm_run = run.session.runs['left']
    assert run.session._look(arm_run, 'home', None, None, None)[0]
    start = robot.arm_state('left').T_fixed_grasp
    hops = [start @ translation((-0.05 * n, 0, 0)) for n in (1, 2)]
    scene = run.session._scene(arm_run)
    check = run.checker.check(SimpleNamespace())
    run.checker.why = lambda request: None if rest_is_clear else 'clearance'
    moved, _ = run.session._go(arm_run, hops, scene, check)
    assert len(robot.moves) == sent
    if sent == 1:
        assert moved.outcome == outcome and 'stopped at hop 1 of 2' in moved.message


def test_without_a_clear_way_nothing_moves(make):
    """An arm with no reachable view ends, and says what refused the views."""
    run = make(checker=Clear(lambda request: 'reach'), arms=('left',))
    outcome = run.session.run()
    assert not run.robot.moves
    assert outcome['arms']['left']['end'] in ('no clear view left', 'attempts used up')
    assert outcome['arms']['left']['attempts'] <= 12


def test_a_hand_inside_an_obstacle_stops_the_run(make):
    """The scene is wrong then, and no move is safe."""
    run = make(checker=Clear(lambda request: 'start'))
    outcome = run.session.run()
    assert outcome['kind'] == 'fault' and not run.robot.moves


# -- losing the board -----------------------------------------------------------------


def test_no_board_from_home_ends_that_arm_only(make):
    """The report says what was tried, and the other arm still runs."""
    robot = SimRobot()
    robot.blind['left'] = [True] * 3
    run = make(robot)
    outcome = run.session.run()
    left = outcome['arms']['left']
    assert left['end'] == 'board not found' and '3 looks' in left['detail']
    assert outcome['state'] == 'incomplete' and outcome['arms']['right']['end'] == 'covered'


def test_a_lost_board_is_looked_for_where_it_was_last_seen(make):
    """After a view without the board the hand returns to the last pose that saw it."""
    robot = SimRobot()
    robot.blind['left'] = [False, True]
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete'
    assert [view['purpose'] for view in run.views('left')][:3] == ['home', 'view', 'return']


def test_a_board_that_stays_lost_ends_the_arm_at_home(make):
    """Last pose, then home, then the arm is given up."""
    robot = SimRobot()
    robot.blind['left'] = [False, False] + [True] * 10
    run = make(robot, arms=('left',))
    assert run.session.run()['arms']['left']['end'] == 'board lost'
    assert at_home(robot, 'left')


def refuse_home(run, times):
    """Have `run`'s arm server refuse the first `times` goals sent once the left arm is covered."""
    planner, move = None, run.robot.move

    def refusing(targets, timeout_s, watch):
        """Refuse a way home while refusals are left."""
        nonlocal planner, times
        planner = run.session.runs['left'].planner
        if planner.done and times:
            times -= 1
            run.robot.script.insert(0, REFUSED)
        return move(targets, timeout_s, watch)
    run.robot.move = refusing


def test_a_refused_way_home_is_tried_again_after_a_wait(make):
    """The planner's map forgets the arm's own trace; every try is a route checked anew."""
    run = make(arms=('left',))
    limits = run.settings.limits
    refuse_home(run, limits.return_retries)
    assert run.session.run()['state'] == 'complete'
    assert at_home(run.robot, 'left')
    assert run.robot.pauses == [limits.return_wait_s] * limits.return_retries


def test_a_way_home_that_stays_refused_stops_the_run(make):
    """SAFETY: the tries are bounded, and the arm then holds where it is."""
    run = make(arms=('left',))
    limits = run.settings.limits
    refuse_home(run, 1000)
    outcome = run.session.run()
    assert outcome['kind'] == 'fault' and 'did not get home' in outcome['reason']
    assert outcome['arms_held'] and not at_home(run.robot, 'left')
    assert len(run.robot.pauses) == limits.return_retries


def way_home_refused(kind, clear_after=None):
    """
    Return a Clear that refuses the ways home once the arm has its views.

    All but those by way of `clear_after` poses or more.

    `clear_after`: how many of the poses in between must lead there; None for no way at all.
    """
    def why(request):
        """Refuse by the number of the hops before the last that end at a place been to."""
        home = HOME[request.arm]
        if pose_gap(request.hops[-1], home)[0] > 1e-6 or not checker.done():
            return None
        passed = sum(any(pose_gap(hop, T)[0] < 1e-6 for T in checker.been)
                     for hop in request.hops[:-1])
        return None if clear_after is not None and passed >= clear_after else kind
    checker = Clear(why)
    checker.been = []
    return checker


def note_views(run):
    """Have the run's checker know where, but home, the left arm has seen the board from."""
    believe = run.session._believe

    def noted(arm_run, *view):
        """Believe, and note where the hand is."""
        why = believe(arm_run, *view)
        hand = run.robot.hands['left']
        if why is None and pose_gap(hand, HOME['left'])[0] > 0.01:
            run.checker.been.append(np.array(hand))
        return why
    run.session._believe = noted
    run.checker.done = lambda: run.session.runs['left'].planner.done


@pytest.mark.parametrize('kind', ['limit', 'reach'])
def test_a_way_home_out_of_reach_is_retraced(make, kind):
    """Home by way of the poses it has been at, newest first, sent exactly as it was checked."""
    run = make(checker=way_home_refused(kind, 2), arms=('left',))
    note_views(run)
    assert run.session.run()['state'] == 'complete'
    assert at_home(run.robot, 'left')
    been, last = run.checker.been, run.checker.requests[-1]
    sent = [targets['left'] for targets in run.robot.moves[-len(last.hops):]]
    np.testing.assert_allclose(sent, last.hops, atol=1e-9)
    # the newest is where the arm is already
    passed = [i for hop in last.hops for i, T in enumerate(been) if pose_gap(hop, T)[0] < 1e-6]
    assert passed == [len(been) - 2, len(been) - 3]
    # SAFETY: with the clearances and margins of any other move
    first = run.checker.requests[0]
    for name in ('least_m', 'reach_m', 'reach_rad', 'joint_margin_rad'):
        assert getattr(last, name) == getattr(first, name)
    assert last.required_m >= run.settings.clearance.clearance_m
    assert set(last.scene.names) == {'board', 'post'}


@pytest.mark.parametrize('kind, moves', [('reach', False), ('limit', False), ('clearance', True)])
def test_a_view_without_a_way_home_is_not_taken(make, kind, moves):
    """The way back is followed before the arm leaves; only a too near one may be tried later."""
    def why(request):
        """Refuse every way home."""
        return kind if pose_gap(request.hops[-1], HOME['left'])[0] < 1e-6 else None
    run = make(checker=Clear(why), arms=('left',))
    run.session.run()
    assert bool(run.robot.moves) == moves


def test_a_way_home_against_the_body_is_not_taken(make):
    """SAFETY: a way home too near the board as well as the body does not count as the former."""
    def why(request):
        """Refuse every way home for the board."""
        return 'clearance' if pose_gap(request.hops[-1], HOME['left'])[0] < 1e-6 else None
    checker = Clear(why)
    checker.body = lambda goals: 'the arm guard could stop it' if len(goals) > 1 else None
    run = make(checker=checker, arms=('left',))
    run.session.run()
    assert not run.robot.moves


def test_a_hop_the_arm_guard_would_stop_is_not_sent(make):
    """SAFETY: each hop is predicted again from the measured joints, right before it is sent."""
    checker = Clear()
    run = make(checker=checker, arms=('left',))
    checker.body = lambda goals: 'the arm guard could stop it' if len(goals) == 1 else None
    outcome = run.session.run()
    assert not run.robot.moves and outcome['arms']['left']['end'] == 'moves refused'


@pytest.mark.parametrize('real_robot', [False, True])
def test_the_first_way_home_is_checked_for_both_arms(make, real_robot):
    """SAFETY: no question is asked and nothing moves when the arms cannot go home cleanly."""
    robot, checker = SimRobot(), Clear()
    for arm in ARMS:
        robot.hands[arm] = translation((-0.05, 0.0, 0.0)) @ HOME[arm]
    checker.body = lambda goals: 'the arm guard could stop it'
    run = make(robot, checker, real_robot=real_robot)
    outcome = run.session.run()
    assert outcome['kind'] == 'setup' and 'cannot go home' in outcome['reason']
    assert set(checker.goals[0][0]) == set(ARMS)
    assert not robot.moves and not run.operator.asked


@pytest.mark.parametrize('answer, state', [(STOP, 'stopped'), (GO, 'incomplete')])
def test_too_few_views_are_told_before_the_first_move(make, answer, state):
    """The operator decides at home, with --auto too, for both arms at once."""
    run = make(checker=Clear(lambda request: 'body'), answers=[answer])
    outcome = run.session.run()
    assert not run.robot.moves and outcome['state'] == state
    assert len(run.operator.always) == 1
    assert '0 of 4 views for the left arm and 0 of 4 views for the right' in (
        run.operator.always[0])


def test_the_views_within_reach_are_counted_without_moving(make):
    """A board that both arms can cover is said to be so before the first question of a move."""
    run = make()
    moves, say = [], run.said.append
    run.session.say = lambda text: (say(text), moves.append((text, len(run.robot.moves))))
    assert run.session.run()['state'] == 'complete'
    told = [(text, count) for text, count in moves if 'views are within reach' in text]
    assert len(told) == 2 and all(count == 0 for _, count in told)
    assert not run.operator.always


@pytest.mark.parametrize('kind, retraced', [('limit', True), ('clearance', False)])
def test_without_any_clear_way_home_the_run_stops(make, kind, retraced):
    """SAFETY: the arm then holds; a way too near an obstacle is not looked for elsewhere."""
    run = make(checker=way_home_refused(kind), arms=('left',))
    note_views(run)
    outcome = run.session.run()
    assert outcome['kind'] == 'fault' and 'no clear way back to home' in outcome['reason']
    assert outcome['arms_held'] and not at_home(run.robot, 'left')
    been = run.checker.been
    by_a_view = any(pose_gap(hop, T)[0] < 1e-6 for hop in run.checker.requests[-1].hops[:-1]
                    for T in been[:-1])
    assert by_a_view == retraced


@pytest.mark.parametrize('slip', ['step', 'both feet'])
@pytest.mark.parametrize('seen', [True, False])
def test_a_foot_that_moves_costs_the_belief(make, slip, seen):
    """SAFETY: the board is found again where the hand is, or nothing moves any more."""
    robot = SimRobot()
    run = make(robot, arms=('left',))
    original, hands = run.operator.ask, []

    def ask(text, always=False):
        """Move a foot, or slip both, while the first question is on the screen."""
        if len(run.operator.asked) == 1:
            hands.append(np.array(robot.hands['left']))
            if slip == 'step':
                robot.feet_now['left'] = translation((0.03, 0.1, -0.95))
            else:
                robot.odom_foot = translation((1.05, 0.0, 0.05))
            if not seen:
                robot.blind['left'] = [True] * 20
        return original(text, always)
    run.operator.ask = ask
    outcome = run.session.run()
    if seen:
        assert outcome['state'] == 'complete'
        assert max(view['board_epoch'] for view in run.views('left')) == 1
    else:
        assert outcome['kind'] == 'fault' and 'foot moved' in outcome['reason']
        np.testing.assert_allclose(robot.hands['left'], hands[0])


class Slipping(SimRobot):
    """Slip both feet together by `step_m` at every move; pelvis and feet stay consistent."""

    step_m = 0.004

    def move(self, *args):
        """Move, and slip: the boards stay in the world."""
        moved = super().move(*args)
        self.odom_foot = self.odom_foot @ translation((self.step_m, 0, 0))
        for arm in self.boards:
            self.boards[arm] = translation((-self.step_m, 0, 0)) @ self.boards[arm]
        return moved


def test_slow_slip_starts_a_new_epoch_before_it_adds_up(make):
    """Steps far below the limit count from the epoch's start, and each view says how far."""
    robot = Slipping()
    run = make(robot, arms=('left',), config=PlannerConfig())
    run.session.run()
    limit = run.settings.move.foot_slipped_m
    assert robot.odom_foot[0, 3] - 1.0 > 2 * limit
    views = [view for view in run.views('left') if view['accepted']]
    slips = {}
    for view in views:
        start = view['slip']['since_epoch_start']
        assert view['slip']['odometry'] == ODOM_OK and start['m'] <= limit
        assert start['T_foot_at_start_foot']['translation'][0] == pytest.approx(start['m'])
        slips.setdefault(view['board_epoch'], []).append(start['m'])
    assert len(slips) >= 3
    assert all(found[0] == 0.0 and found == sorted(found) for found in slips.values())
    assert max(max(found) for found in slips.values()) > limit / 2


@pytest.mark.parametrize('state, words', [
    (ODOM_NONE, 'No odometry'), (ODOM_FROZEN, 'THE ODOMETRY IS FROZEN')])
def test_odometry_that_cannot_tell_is_reported_not_taken_for_no_slip(make, state, words):
    """It is said once, and every view's yaml has it instead of a slip of zero."""
    robot = SimRobot()
    robot.odometry = state
    run = make(robot, arms=('left',))
    assert run.session.run()['state'] == 'complete'
    assert sum(words in text for text in run.said) == 1
    for view in run.views('left'):
        assert view['slip'] == {'odometry': state, 'since_epoch_start': None}


class Stepping(SimRobot):
    """Step the left foot 20 mm at every move."""

    def move(self, *args):
        """Move, and step."""
        moved = super().move(*args)
        self.feet_now['left'] = translation((0.02 * (len(self.moves) % 2), 0.1, -0.95))
        return moved


def test_views_that_each_have_their_own_epoch_cover_nothing(make):
    """A board pose for every view leaves nothing to learn the mount from."""
    run = make(Stepping(), arms=('left',), config=PlannerConfig())
    outcome = run.session.run()
    left = outcome['arms']['left']
    assert outcome['state'] != 'complete' and left['end'] != 'covered'
    assert left['coverage']['views'] == 0 and len(left['coverage']['epochs']) > 5
    assert not any(epoch['counts'] for epoch in left['coverage']['epochs'])
    assert 'count for nothing' in left['gaps'][0]

"""Test the hand calibration's routes, clearances, route checks and the checker's process."""

from dataclasses import replace
import math
import os
import signal
from types import SimpleNamespace

from golem_sys_id.hand_calibration import reach
from golem_sys_id.hand_calibration.body_moves import BodyCheck
from golem_sys_id.hand_calibration.reach import (
    arm_clearance, board_scene, line, plate_half, pose_gap, ReachError, ReachProcess, route,
    RouteChecker, RouteRequest, serve, translation)
from golem_sys_id.hand_calibration.session import Stop
from golem_sys_id.hand_calibration.settings import load_settings, SceneSettings
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'hand_calibration.yaml')
SETTINGS = SceneSettings(plate_margin_m=0.02, plate_depth_m=0.02, post_side_m=0.04,
                         surface_below_m=0.3, surface_extent_m=0.4, plate_margin_squares=0.0)
# a board standing upright 0.6 m ahead: its +Z, into the board, along the frame's +X
UPRIGHT = np.array([[0.0, 0.0, 1.0, 0.6], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0]])
SCENE = board_scene(UPRIGHT, 8, 5, 0.01, SETTINGS)


def turned(axis, angle, xyz=(0.0, 0.0, 0.0)):
    """Return the pose at `xyz` turned by `angle` rad about `axis`."""
    T = translation(xyz)
    T[:3, :3] = Rotation.from_rotvec(angle * np.asarray(axis, dtype=float)).as_matrix()
    return T


def hand_at(x):
    """Return the hand's clearance with its grasp frame at (x, 0, 0), pointing at the board."""
    links = {link: (x - 0.5, 0.0, 0.0) for link in reach.ARM_LINKS}
    return arm_clearance(SCENE, translation((x, 0, 0)), links)


# -- routes ---------------------------------------------------------------------------


def test_a_line_keeps_to_its_steps_and_ends_exactly():
    """No step is longer than asked in m or rad, and the last pose is the goal."""
    goal = turned((0, 0, 1), 1.0, (0.31, 0, 0))
    poses = [np.eye(4), *line(np.eye(4), goal, 0.1, 0.3)]
    gaps = [pose_gap(a, b) for a, b in zip(poses, poses[1:])]
    assert max(gap[0] for gap in gaps) <= 0.1 + 1e-9
    assert max(gap[1] for gap in gaps) <= 0.3 + 1e-6
    np.testing.assert_allclose(poses[-1], goal)


def test_a_route_backs_off_before_it_crosses():
    """With a back-off the hand leaves and arrives along the camera's axis."""
    goal = translation((0.0, 0.3, 0.0))
    hops = route(np.eye(4), goal, (1, 0, 0), 0.06, 0.15, 0.6)
    positions = np.array([hop[:3, 3] for hop in hops])
    np.testing.assert_allclose(positions[0], (-0.06, 0, 0), atol=1e-12)
    np.testing.assert_allclose(positions[-2], (-0.06, 0.3, 0), atol=1e-12)
    np.testing.assert_allclose(positions[-1], (0, 0.3, 0), atol=1e-12)


# -- clearances -----------------------------------------------------------------------


def test_the_fingers_count():
    """The clearance ahead is the fingertips' (0.047 m past the grasp frame), never overstated."""
    distance, nearest = hand_at(0.45)
    truth = 0.15 - 0.047
    assert nearest in ('fingers to board', 'fingers to post')
    assert truth - reach.SAMPLE_SLACK_M - 1e-9 <= distance <= truth


def test_a_hand_in_the_board_is_inside():
    """Fingertips through the printed face give a negative clearance."""
    assert hand_at(0.57)[0] < 0.0


def test_the_post_and_the_surface_are_kept_clear():
    """The post behind the board and the table below are obstacles; above the board is free."""
    post, above = SCENE.clearance([(0.62, 0.0, -0.2)]), SCENE.clearance([(0.61, 0.0, 0.2)])
    assert post[0] < 0.0 and post[1] == 'post'
    assert above[0] == pytest.approx(0.2 - 0.05, abs=1e-9)
    assert SCENE.clearance([(0.4, 0.0, -0.29)]) == (pytest.approx(0.01), 'surface')


def test_the_post_stands_behind_a_board_whichever_way_it_faces():
    """Its box starts at the board's centre and lies on the side away from the camera."""
    for yaw in (0.0, 1.0, 2.5, -2.0):
        turn = turned((0, 0, 1), yaw)
        scene = board_scene(turn @ UPRIGHT, 8, 5, 0.01, SETTINGS)
        behind, ahead = (turn @ (0.639, 0, -0.2, 1))[:3], (turn @ (0.58, 0, -0.2, 1))[:3]
        assert scene.clearance([behind])[0] < 0.0 < scene.clearance([ahead])[0]


def test_without_a_surface_only_the_post_is_below():
    """The post then goes down out of reach, and beside it nothing is in the way."""
    scene = board_scene(UPRIGHT, 8, 5, 0.01, replace(SETTINGS, surface_below_m=None))
    assert set(scene.names) == {'board', 'post'}
    assert scene.clearance([(0.62, 0.0, -1.0)])[0] < 0.0
    assert scene.clearance([(0.4, 0.0, -0.5)])[0] > 0.15


def test_the_shipped_scene_covers_a_plate_with_a_square_of_border():
    """The simulator's board: 40 mm squares on a 440 x 320 mm plate."""
    settings = load_settings(CONFIG).scene
    x, y, _ = 2.0 * plate_half(8, 5, 0.04, settings)
    assert x >= 0.440 and y >= 0.320
    # and the small board's 15 mm of plain plate
    assert (2.0 * plate_half(8, 5, 0.01, settings)[:2] >= [0.12, 0.09]).all()


def test_a_scene_moves_with_its_frame():
    """The clearance is the same in any frame."""
    T, hand = turned((0, 0.6, 0.8), 0.7, (1, 2, 3)), translation((0.4, 0.05, 0.02))
    links = {link: (0.0, 0.1, 0.1) for link in reach.ARM_LINKS}
    moved = {link: (T @ (*xyz, 1.0))[:3] for link, xyz in links.items()}
    assert arm_clearance(SCENE.moved(T), T @ hand, moved)[0] == pytest.approx(
        arm_clearance(SCENE, hand, links)[0], abs=1e-9)


def test_a_hand_that_is_too_near_may_only_leave():
    """SAFETY: the limit is what is required, or just under the best the route has had."""
    limit = reach.clearance_limit
    assert limit(0.05, 0.03, 0.2) == limit(0.05, 0.03, 0.05) == 0.05
    assert limit(0.05, 0.03, 0.04) == pytest.approx(0.04 - reach.START_SLACK_M)
    # below the floor under every move there is no slack beyond the IK's noise
    assert limit(0.05, 0.03, 0.02) == pytest.approx(0.02 - reach.LEAVE_SLACK_M)
    assert reach.LEAVE_SLACK_M <= 0.0005


# -- the route check ------------------------------------------------------------------


class FreeBody:
    """Stand in for BodyMoves: a robot whose own body is never in the way."""

    def __init__(self, why=None):
        """`why`: what it has against every move."""
        self.why = why

    def check(self, names, positions, goals):
        """Return the BodyCheck, the arm where it was."""
        return BodyCheck(self.why, 0.2, 'left_elbow_link to torso_link', tuple(positions))


class PointArm:
    """Stand in for ReachModel: a hand whose joints are its grasp frame's x, y, z and yaw."""

    def __init__(self, reach_m=10.0, margin=1.0, detour_m=0.0):
        """`reach_m`: how far along +X it gets. `detour_m`: added to x between the IK's poses."""
        self.robot = SimpleNamespace(pinch_frames={'left': 'left_grasp', 'right': 'right_grasp'})
        self.profile = SimpleNamespace(enabled_joints=['x', 'y', 'z', 'yaw'],
                                       named_configs={'home': [0.1, 0.2, 0.3, 0.0]})
        self.ik = SimpleNamespace(q_reduced=np.zeros(4))
        self.model = self
        self.reach_m, self.margin, self.detour_m = reach_m, margin, detour_m

    def body_q(self, names, positions):
        """Return the joints as given."""
        return np.array(positions, dtype=float)

    def start(self, q):
        """Take the joints."""
        self.ik.q_reduced = np.array(q)

    def frame_pose(self, frame):
        """Return the hand's pose."""
        return self.get_frame_transformation_reduced(frame, self.ik.q_reduced)

    def get_frame_transformation_reduced(self, frame, q):
        """Return the hand's pose at `q`; the arm's links stay out of the way."""
        if not frame.endswith('_grasp'):
            return translation((-5.0, 0.0, 0.0))
        T = turned((0, 0, 1), q[3], q[:3])
        if q is not self.ik.q_reduced:
            T[0, 3] += self.detour_m
        return T

    def follow(self, frame, T):
        """Go to `T` as far as the arm reaches; return the (m, rad) left."""
        x = min(T[0, 3], self.reach_m)
        self.ik.q_reduced = np.array([x, T[1, 3], T[2, 3], math.atan2(T[1, 0], T[0, 0])])
        return abs(T[0, 3] - x), 0.0

    def joint_margin(self, arm):
        """Return the least joint margin."""
        return self.margin, f'{arm}_wrist_yaw_joint'


def request(goal, start=(0.3, 0.0, 0.0, 0.0)):
    """Return the RouteRequest straight from `start` to `goal`, 0.05 m clear."""
    here = turned((0, 0, 1), start[3], start[:3])
    return RouteRequest(
        arm='left', names=('x', 'y', 'z', 'yaw'), positions=start,
        hops=tuple(route(here, goal, (1, 0, 0), 0.0, 0.15, 0.6)), scene=SCENE,
        required_m=0.05, least_m=0.03, reach_m=0.01, reach_rad=0.05, joint_margin_rad=0.05)


def test_a_clear_route_passes():
    """A route away from everything passes and says how near it came."""
    check = RouteChecker('h12', PointArm(), FreeBody()).check(
        request(translation((0.4, 0.1, 0.0))))
    assert check.why is None and 0.05 < check.clearance_m < 0.2 and check.nearest


def test_the_way_is_checked_not_only_its_end():
    """Both ends are clear, but the straight way sweeps the hand through the board."""
    goal = turned((0, 0, 1), -math.pi / 2, (0.6, -0.4, 0))
    checker = RouteChecker('h12', PointArm(), FreeBody())
    check = checker.check(request(goal, (0.6, 0.35, 0.0, -math.pi / 2)))
    assert check.kind == 'clearance'
    assert checker.check(request(goal, (0.6, -0.4, 0.0, -math.pi / 2))).why is None


@pytest.mark.parametrize('detour_m, kind', [(0.0, None), (0.2, 'clearance')])
def test_the_straight_joint_motion_is_checked_too(detour_m, kind):
    """A joint motion that bulges into the board between the IK's poses is refused."""
    goal = translation((0.4, 0.114, 0.0))
    check = RouteChecker('h12', PointArm(detour_m=detour_m), FreeBody()).check(
        request(goal, (0.4, 0.0, 0.0, 0.0)))
    assert check.kind == kind


def test_a_route_out_of_reach_is_refused():
    """A hop the arm stops short of is refused, saying which."""
    check = RouteChecker('h12', PointArm(reach_m=0.35), FreeBody()).check(
        request(translation((0.42, 0.0, 0.0))))
    assert check.kind == 'reach' and 'hop 1 of 1' in check.why


def test_a_view_at_a_joint_limit_is_refused():
    """The arm must keep its joints off their limits at the end."""
    check = RouteChecker('h12', PointArm(margin=0.01), FreeBody()).check(
        request(translation((0.35, 0.0, 0.0))))
    assert check.kind == 'limit' and 'left_wrist_yaw_joint' in check.why


def test_a_way_the_arm_guard_would_stop_is_refused():
    """SAFETY: a way clear of the board is refused for the robot's own body, as its own kind."""
    check = RouteChecker('h12', PointArm(), FreeBody('too near')).check(
        request(translation((0.4, 0.1, 0.0))))
    assert check.kind == 'body' and check.why == 'too near'
    assert check.body_nearest == 'left_elbow_link to torso_link'


def test_a_hand_already_inside_is_not_moved():
    """A start inside the board means the board is not where it is believed."""
    check = RouteChecker('h12', PointArm(), FreeBody()).check(
        request(translation((0.3, 0.0, 0.0)), (0.58, 0.0, 0.0, 0.0)))
    assert check.kind == 'start'


@pytest.mark.parametrize('ends, kind', [
    # straight away from the board
    ([0.45], None),
    # away, and back to nearer than required
    ([0.50, 0.53], 'clearance'),
    # a little nearer at once, still nowhere near contact
    ([0.530], 'clearance'), ([0.527], 'clearance'),
    # away until it has what is required, then up to that again but no nearer
    ([0.40, 0.49], None), ([0.40, 0.51], 'clearance')])
def test_a_route_from_too_near_never_loses_what_it_gained(ends, kind):
    """SAFETY: from 0.02 m off the board, below the 0.03 m floor, the way only leads out."""
    start, hops = (0.526, 0.0, 0.0, 0.0), []
    here = translation(start[:3])
    for x in ends:
        hops += route(here, translation((x, 0, 0)), (1, 0, 0), 0.0, 0.15, 0.6)
        here = hops[-1]
    checker = RouteChecker('h12', PointArm(), FreeBody())
    check = checker.check(replace(request(here, start), hops=tuple(hops)))
    assert check.kind == kind, check.why
    assert 0.015 < check.start_m < 0.025


def test_home_is_the_named_configs_poses():
    """Both arms' home poses come from forward kinematics; an unknown name is an error."""
    checker = RouteChecker('h12', PointArm(), FreeBody())
    home = checker.home('home')
    assert set(home) == {'left', 'right'}
    np.testing.assert_allclose(home['left'][:3, 3], (0.1, 0.2, 0.3))
    with pytest.raises(KeyError):
        checker.home('hme')


# -- the checker's process ------------------------------------------------------------


class FakeChecker:
    """Answer requests without a model, in the child process."""

    def __init__(self, robot):
        """Fail to build for one name, as a missing model would."""
        if robot == 'broken':
            raise RuntimeError('no such model')

    def home(self, name):
        """Return the name, or end the process at once."""
        if name == 'die':
            os._exit(1)
        return {'left': name}

    def check(self, request):
        """Fail."""
        raise ValueError('bad route')


def test_the_process_answers_and_outlives_a_bad_request():
    """A request that fails raises, and the next one is still answered."""
    process = ReachProcess('h12', make_checker=FakeChecker)
    try:
        assert process.home('home') == {'left': 'home'}
        with pytest.raises(ReachError, match='bad route'):
            process.check(None)
        assert process.home('again') == {'left': 'again'}
    finally:
        process.close()


@pytest.mark.parametrize('robot, name, words', [
    ('broken', 'home', 'no such model'), ('h12', 'die', 'ended')])
def test_a_process_that_fails_raises(robot, name, words):
    """SAFETY: no answer is ever taken for a clear way."""
    process = ReachProcess(robot, make_checker=FakeChecker)
    try:
        with pytest.raises(ReachError, match=words):
            process.home(name)
    finally:
        process.close()


def test_a_lost_heartbeat_ends_the_wait_for_the_model():
    """What poll() raises comes through while the process is still building."""
    def poll():
        """Report a lost heartbeat."""
        raise Stop('heartbeat', 'lost')
    process = ReachProcess('h12', poll=poll, make_checker=FakeChecker)
    try:
        with pytest.raises(Stop):
            process.wait_ready()
    finally:
        process.close()


def test_serve_stops_when_the_collector_is_gone():
    """The child ends when its pipe closes, so it never outlives the collector."""
    sent = []

    def closed():
        """Say the other end is gone."""
        raise EOFError
    before = signal.getsignal(signal.SIGINT)
    try:
        serve(SimpleNamespace(send=sent.append, recv=closed), 'h12', FakeChecker)
        assert sent == [('ready', None)]
    finally:
        signal.signal(signal.SIGINT, before)

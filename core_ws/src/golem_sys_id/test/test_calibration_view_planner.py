"""Test the view planner's geometry, coverage rules and simulated collection runs."""

from dataclasses import replace
import math
import time
from types import SimpleNamespace

from golem_sys_id.hand_calibration.belief import BoardBelief
from golem_sys_id.hand_calibration.board import BoardSpec, project
from golem_sys_id.hand_calibration.view_planner import (
    PlannerConfig, pose_of, View, view_of, ViewPlanner)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

# a small board near the camera and a large one far off: each with its distance at home, m
BOARDS = {'near': (BoardSpec(8, 5, 0.01), 0.32), 'far': (BoardSpec(8, 5, 0.04), 1.0)}
SPEC = BOARDS['near'][0]
F = 128.0 / math.tan(math.radians(29.0))
CAMERAS = {
    'sim 256': (np.array([[F, 0.0, 128.0], [0.0, F, 128.0], [0.0, 0.0, 1.0]]), np.zeros(5),
                (256, 256)),
    # the robot's left hand camera, from its camera_info
    'left': (np.array([[434.18, 0.0, 421.07], [0.0, 433.71, 241.46], [0.0, 0.0, 1.0]]),
             np.array([-0.05109, 0.06165, -0.00035, 0.00094, -0.02098]), (848, 480)),
}
SPREAD = (0.03, math.radians(5.0))


def rigid(rotvec, position):
    """Return a 4x4 pose from a rotation vector (rad) and a position (m)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = position
    return T


def view(distance, tilt, azimuth, roll, x=0.0, y=0.0):
    """Return a View from m and deg."""
    return View(distance, *np.radians([tilt, azimuth, roll]).tolist(), x, y)


def seen(a_view):
    """Return what add_view() reads of a detection of `a_view`."""
    return SimpleNamespace(T_cam_board=pose_of(a_view))


def planner(name='sim 256', board='near', **config):
    """Return a ViewPlanner of a test board for a camera."""
    return ViewPlanner(BOARDS[board][0], *CAMERAS[name], PlannerConfig(**config))


def started(*args, **config):
    """Return (planner(), the camera at home) after a look there, the board at the origin."""
    plan, home = planner(*args, **config), view(0.32, 20.0, 40.0, 10.0)
    plan.add_view(seen(home))
    return plan, np.linalg.inv(pose_of(home))


def whole(T_cam_board, name, spec=SPEC):
    """Return whether the printed squares are inside the image and beside the fingertips."""
    corners = spec.outline()
    edge = np.concatenate([a + np.linspace(0.0, 1.0, 40)[:, None] * (b - a)
                           for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    points = edge @ T_cam_board[:3, :3].T + T_cam_board[:3, 3]
    x, y = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
    K, D, size = CAMERAS[name]
    px = project(edge, T_cam_board, K, D)
    hidden = (np.abs(y) > 0.44) & (x > -0.045) & (x < 0.125)
    return bool((points[:, 2] > 0.0).all() and not hidden.any()
                and (px > 1).all() and (px < np.array(size) - 2).all())


def collect(name, seed, accept, count=12, board='near', mount_m=0.025, mount_deg=5.0, **config):
    """
    Run a collection with a wrong mount; return (planner, looks that missed the board).

    The mount is off by `mount_m` and `mount_deg` in a random direction, the arm by a few mm and
    deg. `accept(view, rng)`: whether the arm takes a view; `count`: candidates asked for at once.
    """
    spec, home_m = BOARDS[board]
    rng = np.random.default_rng(seed)
    axis, way = rng.normal(size=(2, 3))
    mount = rigid(axis / np.linalg.norm(axis) * math.radians(mount_deg),
                  way / np.linalg.norm(way) * mount_m)
    T_board = rigid(rng.normal(size=3), rng.normal(size=3))
    plan, belief = planner(name, board, **config), BoardBelief()

    def look(camera, candidate=None):
        """Return whether the board is whole from nominal pose `camera`; take it if so."""
        T = np.linalg.inv(camera @ mount) @ T_board
        # SAFETY: the fingertips never reach the board
        assert (spec.outline() @ T[2, :3] + T[2, 3]).min() > 0.16
        if not whole(T, name, spec):
            return False
        assert belief.add(camera @ T, np.linalg.norm(T[:3, 3]))
        plan.add_view(SimpleNamespace(T_cam_board=T), 0, candidate)
        return True

    # off to one side of the camera's axis, as a board both hands see is
    start = view(home_m, 20.0, 200.0, rng.uniform(-60.0, 60.0), 0.05, 0.2)
    now = home = T_board @ np.linalg.inv(pose_of(start)) @ np.linalg.inv(mount)
    assert look(now)
    lost = 0
    for _ in range(200):
        if plan.done or plan.exhausted:
            return plan, lost
        for candidate in plan.propose(belief.pose, belief.spread(), now, home, count):
            if not accept(candidate.view, rng):
                plan.add_refusal(candidate, 'refused')
                continue
            there = candidate.T_fixed_cam @ rigid(rng.normal(size=3) * 0.02,
                                                  rng.normal(size=3) * 0.004)
            if look(there, candidate):
                now = there
            else:
                lost += 1
                plan.add_refusal(candidate, 'not seen')
            break
    raise AssertionError('the run does not end')


@pytest.mark.parametrize('a_view', [
    view(0.3, 0.0, 0.0, 50.0), view(0.25, 40.0, 0.0, 0.0), view(0.4, 45.0, -120.0, 170.0),
    view(0.3, 10.0, 90.0, -80.0)])
@pytest.mark.parametrize('ray', [(0.0, 0.0), (0.2, -0.1)])
def test_a_view_survives_the_round_trip(a_view, ray):
    """view_of() reads back what pose_of() built, wherever the board is in the image."""
    a_view = replace(a_view, centre_x=ray[0], centre_y=ray[1])
    back = view_of(pose_of(a_view))
    assert (back.centre_x, back.centre_y) == pytest.approx(ray)
    assert back.distance_m == pytest.approx(a_view.distance_m)
    assert back.tilt_rad == pytest.approx(a_view.tilt_rad, abs=1e-7)
    assert back.roll_rad == pytest.approx(a_view.roll_rad, abs=1e-7)
    if a_view.tilt_rad:
        assert back.azimuth_rad == pytest.approx(a_view.azimuth_rad, abs=1e-7)


def test_a_tilt_is_the_optical_axis_s_wherever_the_board_is_in_the_image():
    """A camera turned on the spot sees the board move across the image and its tilt change."""
    face_on = pose_of(view(1.0, 0.0, 0.0, 0.0))
    turned = rigid([0.0, -math.radians(20.0), 0.0], [0.0, 0.0, 0.0]) @ face_on
    back = view_of(turned)
    assert back.distance_m == pytest.approx(1.0)
    assert math.degrees(back.tilt_rad) == pytest.approx(20.0)
    assert abs(back.centre_x) == pytest.approx(math.tan(math.radians(20.0)))


def test_azimuth_names_the_side_the_camera_is_on():
    """A camera displaced towards the board's +Y has azimuth 90 deg."""
    camera = np.linalg.inv(pose_of(view(0.3, 30.0, 90.0, 0.0)))[:3, 3]
    assert np.allclose(camera, [0.0, 0.15, -0.3 * math.cos(math.radians(30.0))])


@pytest.mark.parametrize('board', BOARDS)
@pytest.mark.parametrize('name', CAMERAS)
def test_proposals_are_whole_clear_in_reach_distinct_and_ordered(name, board):
    """Each candidate shows the whole board beside the fingertips, and matches its View."""
    spec, home_m = BOARDS[board]
    plan, start = planner(name, board), view(home_m, 20.0, 40.0, 10.0, 0.05, 0.2)
    plan.add_view(seen(start))
    T_board = rigid([0.3, -2.0, 0.4], [0.5, 0.2, 0.1])
    home = T_board @ np.linalg.inv(pose_of(start))
    # from somewhere else than home, which is what the reach counts from
    now = home @ rigid([0.2, 0.0, 0.3], [0.1, 0.05, -0.1])
    found = plan.propose(T_board, SPREAD, now, home, 200)
    assert len(found) == 200
    assert [c.gain for c in found] == sorted((c.gain for c in found), reverse=True)
    for candidate in found:
        T = np.linalg.inv(candidate.T_fixed_cam) @ T_board
        assert whole(T, name, spec)
        assert (spec.outline() @ T[2, :3] + T[2, 3]).min() > 0.15 + 0.05 + SPREAD[0]
        assert np.allclose(pose_of(candidate.view), T) and np.allclose(pose_of(view_of(T)), T)
        away = np.linalg.inv(home) @ candidate.T_fixed_cam
        assert np.linalg.norm(away[:3, 3]) <= plan.config.reach_m
        assert Rotation.from_matrix(away[:3, :3]).magnitude() <= math.radians(
            plan.config.reach_deg) + 1e-6
        assert home_m - 0.25 - 1e-6 <= candidate.view.distance_m <= home_m + 0.10 + 1e-6
    assert len({c.view for c in found}) == 200


@pytest.mark.parametrize('board', BOARDS)
def test_no_possible_view_has_the_board_in_front_of_a_fingertip(board):
    """The grid keeps the printed squares out of the two slots, which it would not without them."""
    spec, home_m = BOARDS[board]
    share = []
    for config in ({}, {'fingertip_y': 5.0}):
        plan = planner('left', board, **config)
        plan.add_view(seen(view(home_m, 10.0, 0.0, 0.0)))
        rows = np.random.default_rng(0).choice(len(plan._grid), 1500, replace=False)
        share.append(np.mean([whole(T, 'left', spec) for T in plan._grid.T[rows]]))
    assert share[0] == 1.0 > share[1]


def test_the_distances_follow_from_the_first_look():
    """Near and far are thirds of what is usable round the distance at home."""
    for board, (_, home_m) in BOARDS.items():
        plan = planner('left', board)
        assert plan.near_m is None and '0 of 3 near views' in plan.gaps()[-2]
        plan.add_view(seen(view(home_m, 10.0, 0.0, 0.0)))
        assert home_m - 0.25 < plan.near_m < home_m < plan.far_m + 0.05 < home_m + 0.15
        assert f'{plan.near_m:.2f} m' in plan.gaps()[-2]


def test_nothing_is_proposed_before_the_board_was_seen():
    """Its distance is not known, so no view can be."""
    plan = planner()
    assert plan.propose(np.eye(4), SPREAD, np.eye(4), np.eye(4), 5) == [] and plan.exhausted


def test_a_larger_spread_keeps_the_hand_farther():
    """The nearest board corner of every candidate stays back by the spread."""
    plan, home = started('left')
    for spread in (0.0, 0.03, 0.06):
        found = plan.propose(np.eye(4), (spread, 0.0), home, home, 200)
        assert found
        for candidate in found:
            T = np.linalg.inv(candidate.T_fixed_cam)
            assert (SPEC.outline() @ T[2, :3] + T[2, 3]).min() > 0.20 + spread


def test_a_refused_region_is_left_alone():
    """No refused view comes back, and the next best lies well away from the refused ones."""
    plan, home = started()
    first = plan.propose(np.eye(4), SPREAD, home, home, 1)[0]
    plan.add_refusal(first, 'joint limit')
    again = plan.propose(np.eye(4), SPREAD, home, home, 300)
    assert first.view not in [c.view for c in again]
    turn = Rotation.from_matrix(first.T_fixed_cam[:3, :3].T @ again[0].T_fixed_cam[:3, :3])
    moved = np.linalg.norm(first.T_fixed_cam[:3, 3] - again[0].T_fixed_cam[:3, 3])
    assert math.degrees(turn.magnitude()) > 25.0 or moved > 0.06


def test_coverage_counts_measured_views_only():
    """Refusals and proposals fill no gap; the right measured views fill all of them."""
    plan, home = started(min_views=12)
    for candidate in plan.propose(np.eye(4), SPREAD, home, home, 12):
        plan.add_refusal(candidate, 'refused')
    assert len(plan.gaps()) == 7 and not plan.done
    for i, azimuth in enumerate((0.0, 90.0, 180.0) * 4):
        plan.add_view(seen(view((0.2, 0.42)[i % 2], 40.0, azimuth + i, 30.0 * (i % 4))))
    assert plan.gaps() == [] and plan.done


def test_parallel_tilts_are_a_gap():
    """Tilts to three sides about nearly one axis do not count as complete."""
    plan, _ = started(min_views=1)
    for i, azimuth in enumerate((40.0, 41.0, 49.0, 50.0, 222.0, 223.0)):
        plan.add_view(seen(view((0.2, 0.42)[i % 2], 40.0, azimuth, 20.0 * i)))
    assert len(plan.gaps()) == 1 and 'tilts\' axes' in plan.gaps()[0]


def test_two_sides_near_each_other_are_a_gap():
    """Two tilted sides are not enough when all the cameras still look nearly the same way."""
    plan, _ = started(min_views=1, min_axis_angle_deg=10.0)
    for i, azimuth in enumerate((35.0, 36.0, 55.0, 56.0) * 2):
        plan.add_view(seen(view((0.2, 0.42)[i % 2], 36.0, azimuth, 20.0 * i)))
    assert len(plan.gaps()) == 1 and 'span' in plan.gaps()[0]
    plan.add_view(seen(view(0.3, 20.0, 225.0, 0.0)))
    assert plan.done


def test_repeats_of_a_view_count_once():
    """The same view taken again is not a second one."""
    plan = planner()
    for _ in range(5):
        plan.add_view(seen(view(0.3, 40.0, 0.0, 0.0)))
    assert plan.coverage()['epochs'] == [{'epoch': 0, 'views': 1, 'counts': False}]


def test_a_view_that_came_out_otherwise_is_not_asked_for_again():
    """A wrong mount turns the same request into the same other view, epoch by epoch."""
    plan, home = started()
    first = plan.propose(np.eye(4), SPREAD, home, home, 1)[0]
    plan.add_view(seen(replace(first.view, tilt_rad=first.view.tilt_rad + 0.1)), 0, first)
    assert first.view not in [
        c.view for c in plan.propose(np.eye(4), SPREAD, home, home, 100000)]
    plan.add_view(seen(view(0.32, 0.0, 0.0, 0.0)), 1)
    assert first.view in [c.view for c in plan.propose(np.eye(4), SPREAD, home, home, 100000)]


def test_an_attempt_is_one_round_of_proposals_that_was_tried():
    """Refusals of one list and the view after them are one attempt; a look without is none."""
    plan, home = started(max_attempts=2)
    assert plan.attempts == 0
    for candidate in plan.propose(np.eye(4), SPREAD, home, home, 3):
        plan.add_refusal(candidate, 'out of reach', tried=False)
    assert plan.attempts == 0
    for expected in (1, 2):
        assert not plan.exhausted
        found = plan.propose(np.eye(4), SPREAD, home, home, 3)
        plan.add_refusal(found[0], 'refused')
        plan.add_refusal(found[1], 'refused')
        plan.add_view(seen(found[2].view))
        assert plan.attempts == expected
    assert plan.exhausted


def test_running_out_of_views_is_the_end():
    """A belief too uncertain for any view gives no candidates and exhausts the planner."""
    plan, home = started()
    assert plan.propose(np.eye(4), (1.0, 1.0), home, home, 5) == []
    assert plan.exhausted and not plan.done


def test_a_board_that_can_never_be_seen_is_an_error():
    """Squares too small to detect from where the fingertips are clear raise ValueError."""
    with pytest.raises(ValueError, match='another board'):
        ViewPlanner(BoardSpec(8, 5, 0.002), *CAMERAS['left'], PlannerConfig())


def test_a_board_seen_too_far_off_for_any_view_ends_without_an_error():
    """The small board 1.6 m away is too small from everywhere the arm gets."""
    plan = planner('left')
    plan.add_view(seen(view(1.6, 0.0, 0.0, 0.0)))
    home = np.linalg.inv(pose_of(view(1.6, 0.0, 0.0, 0.0)))
    assert plan.propose(np.eye(4), SPREAD, home, home, 5) == [] and plan.exhausted


@pytest.mark.parametrize('config', [
    {'sides': 5}, {'fingertip_x': (0.1, 0.0)}, {'roll_step_deg': 0.0}, {'tilts_deg': ()},
    {'max_attempts': 0}, {'min_square_px': math.nan}])
def test_unusable_settings_are_refused(config):
    """A setting outside its range raises ValueError."""
    with pytest.raises(ValueError):
        PlannerConfig(**config)


@pytest.mark.parametrize('board', BOARDS)
@pytest.mark.parametrize('name', CAMERAS)
@pytest.mark.parametrize('refused', [0.0, 0.7])
def test_coverage_completes_through_a_wrong_mount(name, board, refused):
    """With no refusals and with 70 %, runs complete and seldom lose the board."""
    for seed in range(3):
        plan, lost = collect(name, seed, lambda _, rng: rng.random() >= refused, board=board)
        assert plan.done, (seed, plan.gaps())
        assert lost <= 5, seed


@pytest.mark.parametrize('board', BOARDS)
def test_laying_the_grid_and_proposing_are_quick(board):
    """The heartbeat's callback shares the interpreter with both."""
    plan, spec = planner('left', board), BOARDS[board][0]
    start = view(BOARDS[board][1], 10.0, 0.0, 0.0)
    home, began = np.linalg.inv(pose_of(start)), time.perf_counter()
    plan.add_view(seen(start))
    laid = time.perf_counter()
    assert plan.propose(np.eye(4), SPREAD, home, home, 12) and spec
    assert laid - began < 2.0 and time.perf_counter() - laid < 1.0


def test_one_view_at_a_time_ends_at_the_attempt_limit():
    """When every refusal is its own round, 70 % of them leave gaps after 40 attempts."""
    plan, _ = collect('left', 0, lambda _, rng: rng.random() >= 0.7, count=1)
    assert plan.exhausted and plan.attempts == 40
    assert plan.gaps() and 'different views' in plan.gaps()[0]


def test_one_side_out_of_reach_is_worked_around():
    """Without the board's +X side the other three complete the coverage."""
    plan, _ = collect('left', 1, lambda v, _: v.tilt_rad < 0.3 or math.cos(v.azimuth_rad) < 0.6)
    assert plan.done
    assert plan.coverage()['sides']['+X'] == 0


def test_three_sides_out_of_reach_end_in_an_honest_gap():
    """With only the -X side in reach the run ends and names the others."""
    def reachable(v, _):
        """Return whether a view is face on or tilted towards -X."""
        return v.tilt_rad < 0.4 or math.cos(v.azimuth_rad) < -0.8

    plan, _ = collect('left', 2, reachable)
    assert plan.exhausted and not plan.done
    gap = [text for text in plan.gaps() if 'sides' in text]
    assert gap and all(f'{side} (0)' in gap[0] for side in ('+X', '+Y', '-Y'))


# -- epochs ---------------------------------------------------------------------------


def around(count, start=0):
    """Return `count` different views, 40 deg apart about the board."""
    return [seen(view(0.3, 40.0, 40.0 * i, 0.0)) for i in range(start, start + count)]


def test_only_epochs_of_several_views_count():
    """Each epoch has its own board pose to find, so a lone view adds nothing to a solve."""
    plan = planner()
    least = plan.config.epoch_views
    for epoch, count in enumerate((1, least, least - 1)):
        for detection in around(count):
            plan.add_view(detection, epoch)
    have = plan.coverage()
    assert have['epochs'] == [{'epoch': 0, 'views': 1, 'counts': False},
                              {'epoch': 1, 'views': least, 'counts': True},
                              {'epoch': 2, 'views': least - 1, 'counts': False}]
    assert have['views'] == least == sum(have['sides'].values())
    assert f'{least} more in epochs of fewer than {least}' in plan.gaps()[0]


def test_the_same_view_in_two_epochs_is_two_views():
    """They say how the camera sees two board poses, which is not a repeat."""
    plan = planner()
    least = plan.config.epoch_views
    for epoch in (0, 1):
        for detection in around(least):
            plan.add_view(detection, epoch)
    assert plan.coverage()['views'] == 2 * least

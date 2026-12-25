"""Test the hand-camera look poses: the closed form, the cube's box, the ladder and the sweep."""

import itertools
import math
import os

import numpy as np
import pytest
import yaml

from golem_skills.look_aim import (
    AIM_XY, aim_pose, aimed_poses, arm_order, cube_box, look_from_pose, look_rotation,
    min_area_px, project,
    support_height, sweep_design, sweep_steps, visible_u)
from golem_skills.perception_utils import quat_to_rot
from golem_skills.robots import H12

# the RoboCasa hand camera: 256 px, fx 231 px
K = [230.918, 0.0, 127.5, 0.0, 230.918, 127.5, 0.0, 0.0, 1.0]
SIZE = (256, 256)
# <arm>_grasp_frame -> <arm>_hand_color_optical_frame, as TF has it in the sim
T_PINCH_CAM = np.eye(4)
T_PINCH_CAM[:3, :3] = quat_to_rot(0.7071068, 0.0, 0.7071068, 0.0)
T_PINCH_CAM[:3, 3] = (-0.103, 0.0, -0.004)
CAMS = {arm: (T_PINCH_CAM, K, SIZE) for arm in ('left', 'right')}
HALF = 0.025
MIN_DEPTH = 0.16
# the standing pelvis: 0.98 m up, pitched 2.5 deg forward
PELVIS_Z, PELVIS_PITCH = 0.9817, math.radians(2.51)


def direction(u, v, k=K):
    """Return the (x/z, y/z) direction of a pixel in the camera's optical frame."""
    return (u - k[2]) / k[0], (v - k[5]) / k[4]


def blocks(table, edge, dy=0.0, yaw_deg=0.0):
    """
    Return the Blocks task's six cube centres (pelvis frame) for a stance.

    `table`: the table's height, m; `edge`: m from the pelvis to the table's edge;
    `dy`: m the pelvis stands off the columns' middle; `yaw_deg`: its turn.
    Cubes 5 cm, rows 0.07 and 0.17 m past the edge, columns at y 0.20, 0, -0.20.
    """
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(PELVIS_PITCH), math.sin(PELVIS_PITCH)
    out = {}
    for row, col in itertools.product((0.07, 0.17), (0.20, 0.0, -0.20)):
        x, y = edge + row, col - dy
        w = np.array([c * x + s * y, -s * x + c * y, table + HALF - PELVIS_Z])
        # world -> pelvis: undo the pelvis pitch about y
        out[(row, col)] = np.array([cp * w[0] - sp * w[2], w[1], sp * w[0] + cp * w[2]])
    return out


def side_arms(col):
    """Return the arms that may find a cube of column `col`: its side's, both for the middle."""
    return ('left', 'right') if col == 0.0 else (('left',) if col > 0 else ('right',))


def test_straight_down_points_the_approach_down_and_keeps_the_closing_axis_level():
    """At pitch 90 deg the pinch +X points down; at any pitch and yaw its +Y stays level."""
    R = look_rotation(math.pi / 2, 0.0)
    assert R[:, 0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    for pitch, yaw in itertools.product((0.6, 0.8, 1.3), (-0.5, 0.0, 0.7)):
        R = look_rotation(pitch, yaw)
        assert R[2, 1] == pytest.approx(0.0, abs=1e-12)
        assert -R[2, 0] == pytest.approx(math.sin(pitch))


@pytest.mark.parametrize('pitch, yaw, depth', [(35, 30, 0.48), (60, -45, 0.26), (90, 0, 0.3)])
def test_the_aimed_pose_puts_the_point_in_the_aim_direction_and_depth(pitch, yaw, depth):
    """aim_pose's closed form lands the point exactly at AIM_XY, `depth` along the axis."""
    point = (0.45, -0.18, -0.11)
    R = look_rotation(math.radians(pitch), math.radians(yaw))
    pose = aim_pose(point, R, depth, T_PINCH_CAM)
    u, v, d = project(point, pose[:3], quat_to_rot(*pose[3:]), T_PINCH_CAM, K)
    assert direction(u, v) == pytest.approx(AIM_XY, abs=1e-6)
    assert d == pytest.approx(depth, abs=1e-6)
    assert quat_to_rot(*pose[3:]) == pytest.approx(R, abs=1e-6)


def test_a_cube_behind_the_fingers_or_at_the_edge_is_not_whole():
    """The cube aimed at is whole; moved toward the fingers or past the image's edge it is not."""
    R = look_rotation(math.radians(45), 0.0)
    point = np.array([0.45, 0.0, -0.11])
    pose = aim_pose(point, R, 0.32, T_PINCH_CAM)
    box, whole = cube_box(point, HALF, pose, T_PINCH_CAM, K, SIZE, MIN_DEPTH)
    assert whole and box[0] > visible_u(K)[0]
    # toward the robot the image's u falls, into the fingers
    assert not cube_box(point - (0.06, 0, 0), HALF, pose, T_PINCH_CAM, K, SIZE, MIN_DEPTH)[1]
    assert not cube_box(point + (0, 0.2, 0), HALF, pose, T_PINCH_CAM, K, SIZE, MIN_DEPTH)[1]


# (3x3 intrinsics, (width, height)) of the hand camera as RoboCasa renders it at 256x256 and
# 848x480, and of the real H1-2's left D405 (from a recording of its camera_info)
HAND_CAMERAS = [
    (K, SIZE),
    ([433.0, 0.0, 423.5, 0.0, 433.0, 239.5, 0.0, 0.0, 1.0], (848, 480)),
    ([434.2, 0.0, 421.1, 0.0, 433.7, 241.5, 0.0, 0.0, 1.0], (848, 480))]


@pytest.mark.parametrize('k, size, columns', [
    (*cam, cols) for cam, cols in zip(HAND_CAMERAS, [(128, 220), (424, 597), (421, 595)])])
def test_the_free_band_is_the_same_directions_in_every_picture(k, size, columns):
    """The band lies between the finger links' columns, whatever the picture's size and field."""
    assert visible_u(k) == pytest.approx(columns, abs=1.0)
    assert 0 < visible_u(k)[0] < visible_u(k)[1] < size[0]


@pytest.mark.parametrize('k, size', HAND_CAMERAS)
@pytest.mark.parametrize('shift, whole', [(0.0, True), (0.02, True), (-0.02, True),
                                          (0.06, False), (-0.06, False)])
def test_a_wider_picture_sees_no_cube_behind_the_far_finger(k, size, shift, whole):
    """The same cubes are whole in every picture, however far past the fingers it reaches."""
    point = np.array([0.45, 0.0, -0.11])
    pose = aim_pose(point, look_rotation(math.radians(45), 0.0), 0.32, T_PINCH_CAM)
    cube = point + (shift, 0.0, 0.0)
    assert cube_box(cube, HALF, pose, T_PINCH_CAM, k, size, MIN_DEPTH)[1] is whole


@pytest.mark.parametrize('k, size', HAND_CAMERAS)
@pytest.mark.parametrize('pitch', [60, 75, 90])
def test_the_placement_check_frames_the_cube_whole_in_every_picture(k, size, pitch):
    """A cube whose top face lies at VERIFY_AIM, VERIFY_DEPTH_M away, lies whole in the band."""
    from golem_skills.skills.place import VERIFY_AIM, VERIFY_DEPTH_M
    top = np.array([0.40, -0.20, -0.06])
    pose = aim_pose(top, look_rotation(math.radians(pitch), 0.0), VERIFY_DEPTH_M, T_PINCH_CAM,
                    VERIFY_AIM)
    assert cube_box(top - (0, 0, HALF), HALF, pose, T_PINCH_CAM, k, size, MIN_DEPTH)[1]


def test_a_picture_narrower_than_the_band_ends_it():
    """Where the picture ends before the far finger link, its edge is the limit."""
    k, size = [700.0, 0.0, 128.0, 0.0, 700.0, 128.0, 0.0, 0.0, 1.0], (256, 256)
    point = np.array([0.45, 0.0, -0.11])
    pose = aim_pose(point, look_rotation(math.radians(45), 0.0), 0.48, T_PINCH_CAM, (0.09, 0.0))
    assert visible_u(k)[1] > size[0]
    assert cube_box(point, 0.02, pose, T_PINCH_CAM, k, size, MIN_DEPTH)[1]
    box, whole = cube_box(point + (0.05, 0, 0), 0.02, pose, T_PINCH_CAM, k, size, MIN_DEPTH)
    assert not whole and size[0] < box[2] < visible_u(k)[1]


def test_the_least_area_covers_the_same_directions_in_every_picture():
    """300 px in the 256 px wide picture, and as wide an angle at the wide one's finer pixels."""
    assert [round(min_area_px(k)) for k, _ in HAND_CAMERAS] == [299, 1050, 1055]


def test_the_arm_on_the_point_side_aims_first():
    """A point right of the midline aims the right arm first."""
    assert arm_order((0.3, -0.2, 0.0)) == ['right', 'left']
    assert arm_order((0.3, 0.05, 0.0)) == ['left', 'right']


def test_aimed_poses_go_by_arm_then_ladder_and_frame_the_cube_whole():
    """The point's side arm comes first, rungs in ladder order, each pose framing the cube."""
    point = (0.47, 0.20, -0.107)
    tries = aimed_poses(point, HALF, H12.look_aim_ladder, CAMS, MIN_DEPTH)
    arms = [a for a, _, _ in tries]
    assert arms[0] == 'left' and arms == sorted(arms, key=lambda a: a != 'left')
    left = [r[:3] for a, _, r in tries if a == 'left']
    assert left == [r for r in H12.look_aim_ladder if r in left]
    for arm, pose, _ in tries:
        assert cube_box(point, HALF, pose, T_PINCH_CAM, K, SIZE, MIN_DEPTH)[1]


@pytest.mark.parametrize('table, edges', [(0.85, (0.28, 0.32, 0.36, 0.40)),
                                          (0.75, (0.17, 0.21, 0.25, 0.27))])
def test_every_block_in_the_stance_band_has_an_aimed_pose_on_its_arm(table, edges):
    """At every stance of the band, each cube has a ladder pose of its side's arm framing it."""
    for edge, dy, yaw in itertools.product(edges, (-0.06, 0.0, 0.06), (-10, 0, 10)):
        for (row, col), c in blocks(table, edge, dy, yaw).items():
            cams = {a: CAMS[a] for a in side_arms(col)}
            assert aimed_poses(c, HALF, H12.look_aim_ladder, cams, MIN_DEPTH), (
                table, edge, dy, yaw, row, col)


def test_the_sweep_design_follows_the_support_height():
    """At a design's support height its values; between two, interpolated; outside, the nearest."""
    lo, hi = H12.look_sweep_designs
    assert sweep_design(H12.look_sweep_designs, lo[0]) == lo[1:]
    assert sweep_design(H12.look_sweep_designs, hi[0] + 0.1) == hi[1:]
    xs, y, pitch, _, _ = sweep_design(H12.look_sweep_designs, (lo[0] + hi[0]) / 2)
    assert xs[0] == pytest.approx((lo[1][0] + hi[1][0]) / 2)
    assert pitch == pytest.approx((lo[3] + hi[3]) / 2)


def test_the_sweep_goes_from_near_to_far_with_each_arm_on_its_side():
    """Each step aims further ahead; the left hand looks left of the midline, the right right."""
    steps = sweep_steps(H12.look_sweep_designs, -0.132, HALF, CAMS)
    assert len(steps) == 3
    aims = []
    for step in steps:
        for arm, pose in step.items():
            R = quat_to_rot(*pose[3:])
            cam = np.asarray(pose[:3]) + R @ T_PINCH_CAM[:3, 3]
            axis = R @ T_PINCH_CAM[:3, :3] @ np.array([0.0, 0.0, 1.0])
            hit = cam + axis * ((-0.107 - cam[2]) / axis[2])
            assert hit[1] * (1 if arm == 'left' else -1) > 0.0
            aims.append(hit[0])
    assert aims[0] < aims[2] < aims[4]


@pytest.mark.parametrize('table, support_z, edges', [
    (0.85, -0.132, (0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40)),
    (0.75, -0.232, (0.17, 0.19, 0.21, 0.23, 0.25, 0.27))])
def test_the_sweep_frames_nearly_every_block_in_the_stance_band(table, support_z, edges):
    """
    The sweep frames each cube whole in its side's camera at almost every stance of the band.

    By cube_box it misses 5 of the 378 block-stances at 0.85 m and 5 of the 324 at
    0.75 m, each at the band's edge; these bounds keep the design from regressing.
    """
    steps = sweep_steps(H12.look_sweep_designs, support_z, HALF, CAMS)
    missed = total = 0
    for edge, dy, yaw in itertools.product(edges, (-0.06, 0.0, 0.06), (-10, 0, 10)):
        for (row, col), c in blocks(table, edge, dy, yaw).items():
            total += 1
            missed += not any(
                cube_box(c, HALF, step[a], T_PINCH_CAM, K, SIZE, MIN_DEPTH)[1]
                for step in steps for a in side_arms(col))
    assert missed <= 5, f'{missed} of {total}'


def test_the_support_is_the_most_populated_layer_not_the_objects_on_it():
    """A table top under a few standing cubes gives the table's height."""
    rng = np.random.default_rng(1)
    table = np.c_[rng.uniform(0.3, 0.7, 3000), rng.uniform(-0.3, 0.3, 3000),
                  rng.normal(-0.132, 0.002, 3000)]
    cubes = np.c_[rng.uniform(0.4, 0.45, 900), rng.uniform(0.0, 0.05, 900),
                  rng.uniform(-0.132, -0.082, 900)]
    z = support_height(np.vstack([table, cubes]), (0.25, 0.75), (-0.4, 0.4), (-0.4, 0.0))
    assert z == pytest.approx(-0.132, abs=0.005)
    assert support_height(cubes[:50], (0.25, 0.75), (-0.4, 0.4), (-0.4, 0.0)) is None
    assert support_height(None, (0, 1), (0, 1), (0, 1)) is None


@pytest.mark.parametrize('roll', [90.0, -90.0, 180.0])
def test_a_roll_keeps_the_optical_axis_and_turns_the_image(roll):
    """Rolled about the pinch +X, the approach (the optical axis) stays; the closing axis turns."""
    R0 = look_rotation(math.radians(45), math.radians(20))
    R = look_rotation(math.radians(45), math.radians(20), math.radians(roll))
    assert R[:, 0] == pytest.approx(R0[:, 0], abs=1e-12)
    assert float(R[:, 1] @ R0[:, 1]) == pytest.approx(math.cos(math.radians(roll)), abs=1e-12)


def test_the_no_turn_look_keeps_the_hand_orientation_and_aims_the_point():
    """look_from_pose shifts the hand only, and puts the point at AIM_XY."""
    hand = (0.30, -0.20, 0.05) + tuple(
        float(v) for v in __import__('golem_skills.look_aim', fromlist=['rot_to_quat'])
        .rot_to_quat(look_rotation(math.radians(60), 0.3)))
    point = (0.46, -0.22, -0.107)
    for depth in (None, 0.32):
        pose = look_from_pose(hand, point, CAMS['right'], depth)
        assert pose[3:] == pytest.approx(hand[3:], abs=1e-9)
        u, v, d = project(point, pose[:3], quat_to_rot(*pose[3:]), T_PINCH_CAM, K)
        assert direction(u, v) == pytest.approx(AIM_XY, abs=1e-6)
        assert 0.26 <= d <= 0.48


def test_aimed_poses_add_the_rolls_and_the_no_turn_tries():
    """With rolls and the hand's pose, the tries hold rolled rungs and 'here' tries."""
    point = (0.47, 0.20, -0.107)
    hand = (0.30, 0.25, 0.03) + tuple(
        __import__('golem_skills.look_aim', fromlist=['rot_to_quat'])
        .rot_to_quat(look_rotation(math.radians(55), -0.3)))
    tries = aimed_poses(point, HALF, H12.look_aim_ladder, CAMS, MIN_DEPTH,
                        rolls=(0.0, 90.0, -90.0, 180.0), hands={'left': hand})
    rungs = {r for _, _, r in tries}
    assert any(r[0] == 'here' for r in rungs)
    assert {r[3] for r in rungs if r[0] != 'here'} - {0.0}


def test_the_near_steps_go_first_and_cross_the_midline_only_for_one_arm():
    """Near steps precede the design's; one aimed across the midline is left out for two arms."""
    from golem_skills.look_aim import sweep_targets
    near = ((0.30, 0.20, 60.0, 30.0, 0.24, 90.0), (0.31, -0.10, 60.0, 30.0, 0.24, 0.0))
    both = sweep_targets(H12.look_sweep_designs, -0.132, HALF, ['left', 'right'], near)
    one = sweep_targets(H12.look_sweep_designs, -0.132, HALF, ['right'], near)
    assert len(both) == 1 + 3 and len(one) == 2 + 3
    assert both[0]['left'][0][0] == pytest.approx(0.30) and both[1]['left'][3] == 0.0
    # mirrored: the right arm's point on its side, its roll negated
    assert both[0]['right'][0][1] == pytest.approx(-0.20)
    assert both[0]['right'][3] == pytest.approx(-both[0]['left'][3])
    # across the midline: the right hand aims left of it
    assert one[1]['right'][0][1] == pytest.approx(0.10)


@pytest.mark.parametrize('arms', [('left', 'right'), ('left',), ('right',)])
def test_the_near_steps_frame_the_near_row_from_close_stances(arms):
    """
    From 0.21-0.28 m, the near steps frame every near-row cube its looking arm may find.

    Both arms: each its own column and the middle; one arm (the other holds): every
    column, the far one across the body.
    """
    from golem_skills.look_aim import sweep_steps
    cams = {a: CAMS[a] for a in arms}
    steps = sweep_steps(H12.look_sweep_designs, -0.132, HALF, cams, H12.look_near_steps)
    near_steps = steps[:len([n for n in H12.look_near_steps if len(arms) == 1 or n[1] >= 0])]
    missed = []
    for edge, dy, yaw in itertools.product((0.21, 0.23, 0.25, 0.27), (-0.04, 0.0, 0.04),
                                           (-8, 0, 8)):
        for (row, col), c in blocks(0.85, edge, dy, yaw).items():
            if row != 0.07:
                continue
            seers = list(arms) if len(arms) == 1 else [a for a in side_arms(col) if a in arms]
            if not seers:
                continue
            if not any(cube_box(c, HALF, step[a], T_PINCH_CAM, K, SIZE, MIN_DEPTH)[1]
                       for step in near_steps for a in seers):
                missed.append((edge, dy, yaw, col))
    assert not missed


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_the_near_steps_keep_the_wrist_off_the_pelvis(arm):
    """At every near step the hand is over 40 mm from the pelvis by the arm guard's own spheres."""
    share = pytest.importorskip('ament_index_python.packages').get_package_share_directory
    with open(os.path.join(share('lmg_deploy'), 'config', 'arm_guard_spheres.yaml')) as f:
        spheres = {link: np.array(rows) for link, rows in yaml.safe_load(f).items()}
    wrist, pelvis = spheres[f'{arm}_wrist_yaw_link'], spheres['pelvis']
    steps = sweep_steps(H12.look_sweep_designs, -0.132, HALF, {arm: CAMS[arm]},
                        H12.look_near_steps)[:len(H12.look_near_steps)]
    for i, step in enumerate(steps, 1):
        R = quat_to_rot(*step[arm][3:])
        # <arm>_wrist_yaw_link -> <arm>_grasp_frame in the URDF: 0.232 m along +X
        centres = np.asarray(step[arm][:3]) + (wrist[:, :3] - (0.231991, 0.0, 0.000625)) @ R.T
        gaps = (np.linalg.norm(centres[:, None] - pelvis[None, :, :3], axis=2)
                - wrist[:, None, 3] - pelvis[None, :, 3])
        assert gaps.min() > 0.04, f'near step {i}: {1000 * gaps.min():.0f} mm'

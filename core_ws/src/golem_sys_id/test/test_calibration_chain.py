"""
Test the saved data end to end: from a swaying robot and rendered images to the board's place.

SAFETY: calibration_robot sets the ROS domain to 61, localhost only.
"""

import math

from calibration_robot import CAMERAS, Rig, T_FEET, World  # sets the ROS domain; keep it first
from golem_sys_id.hand_calibration.belief import BoardBelief
from golem_sys_id.hand_calibration.board import BoardSpec, detect, project
from golem_sys_id.hand_calibration.dataset import Dataset
from golem_sys_id.hand_calibration.session import Session
from golem_sys_id.hand_calibration.view_planner import PlannerConfig, ViewPlanner
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_calibration_board import look
import yaml

SPEC = BoardSpec(8, 5, 0.01)


def matrix(saved):
    """Return the 4x4 pose of a yaml's {translation, rotation_xyzw}, written independently."""
    x, y, z, w = saved['rotation_xyzw']
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = saved['translation']
    return T


def apart(A, B):
    """Return (mm, deg) between two 4x4 poses."""
    gap = np.linalg.inv(A) @ B
    return (1e3 * float(np.linalg.norm(gap[:3, 3])),
            math.degrees(Rotation.from_matrix(gap[:3, :3]).magnitude()))


@pytest.fixture(scope='module')
def taken(tmp_path_factory):
    """Return (the run's folder, view 0's yaml, the board's truth, the fake robot, the run)."""
    monkeypatch = pytest.MonkeyPatch()
    world = World()
    T_foot_board = world.foot_pelvis(0.0) @ world.pelvis_optical() @ look(
        0.28, 30, 50, 100, ray=(0.15, 0.02))
    rig = Rig(monkeypatch, T_foot_board=T_foot_board, odometry=True)
    try:
        rig.robot.prepare()
        # this robot sways far more than a look allows; its stamps are exact
        vars(rig.robot.settings.sway).update(limit_m=1.0, limit_rad=1.0)
        dataset = Dataset(tmp_path_factory.mktemp('run'), {})
        session = Session(
            rig.robot, None, None, dataset, rig.robot.settings, SPEC, ('left',), detect=detect,
            make_belief=BoardBelief, say=lambda text: None,
            make_planner=lambda camera: ViewPlanner(SPEC, camera.K, camera.D, camera.size,
                                                    PlannerConfig()))
        session._prepare()
        run = session.runs['left']
        seen, why = session._look(run, 'home', None, None, None)
        assert seen, why
        view = yaml.safe_load((dataset.root / 'left' / 'view_000.yaml').read_text())
        yield dataset.root, view, T_foot_board, rig.fake, run
    finally:
        rig.close()
        monkeypatch.undo()


def frames(view):
    """Return [(frame, its stamp in s)] of a view's frames that show the board."""
    good = [(f, f['stamp']['sec'] + f['stamp']['nanosec'] * 1e-9) for f in view['frames']
            if f['corners'] is not None]
    assert len(good) >= 3
    return good


def test_the_board_is_recovered_through_the_foot(taken):
    """The yaml's poses alone, chained by way of the pelvis and the mount, give the true board."""
    _, view, T_foot_board, _, _ = taken
    for frame, _ in frames(view):
        T = np.linalg.inv(matrix(frame['T_pelvis_feet']['left'])) \
            @ matrix(frame['T_pelvis_mount']) @ matrix(frame['T_mount_optical']) \
            @ matrix(frame['T_cam_board'])
        mm, deg = apart(T_foot_board, T)
        assert mm < 2.0 and deg < 1.0


def test_the_board_is_recovered_through_the_odometry(taken):
    """The same chain from the odometry frame gives the true board there."""
    _, view, T_foot_board, fake, _ = taken
    for frame, _ in frames(view):
        T = matrix(frame['T_odom_pelvis']) @ matrix(frame['T_pelvis_mount']) \
            @ matrix(frame['T_mount_optical']) @ matrix(frame['T_cam_board'])
        mm, deg = apart(fake.world.T_odom_foot @ T_foot_board, T)
        assert mm < 2.0 and deg < 1.0


def test_every_pose_is_the_true_one_at_its_images_stamp(taken):
    """Each saved pose on its own is right, so no two errors cancel in the chains."""
    _, view, _, fake, _ = taken
    world = fake.world
    for frame, t in frames(view):
        T_pelvis_foot = np.linalg.inv(world.foot_pelvis(t))
        for saved, truth in ((frame['T_pelvis_mount'], world.pelvis_mount()),
                             (frame['T_pelvis_feet']['left'], T_pelvis_foot),
                             (frame['T_pelvis_feet']['right'], T_pelvis_foot @ T_FEET),
                             (frame['T_odom_pelvis'], world.T_odom_foot @ world.foot_pelvis(t))):
            mm, deg = apart(truth, matrix(saved))
            assert mm < 0.5 and deg < 0.05


def test_the_joints_are_those_at_the_images_stamp(taken):
    """The knee moves at 0.5 rad/s all the time, so 10 ms are 5 mrad."""
    _, view, _, fake, _ = taken
    for frame, t in frames(view):
        assert frame['joints_rad']['left_knee_joint'] == pytest.approx(
            fake.world.knee(t), abs=1e-3)


def test_the_corners_are_raw_pixels_in_the_documented_order(taken):
    """They are where the lens puts object_points(), distortion included."""
    _, view, _, fake, _ = taken
    K, D, _ = CAMERAS['left']
    for frame, t in frames(view):
        truth = project(SPEC.object_points(), fake.cam_board(t), K, D)
        assert np.abs(np.array(frame['corners']) - truth).max() < 1.0


def test_the_belief_is_the_true_board_in_the_foot_frame(taken):
    """What the clearances are computed from is right as well."""
    _, _, T_foot_board, _, run = taken
    mm, deg = apart(T_foot_board, run.belief.pose)
    assert mm < 2.0 and deg < 1.0


def test_the_images_are_the_cameras_own(taken):
    """Each saved image decodes to the camera's size, and the yaml names it."""
    import cv2
    root, view, _, _, _ = taken
    for frame, _ in frames(view):
        assert cv2.imread(str(root / frame['image'])).shape[:2] == (480, 848)

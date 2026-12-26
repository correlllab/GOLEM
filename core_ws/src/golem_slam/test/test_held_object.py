"""
Test which points about the H1-2's grippers self_filter's boxes take out.

The model's own meshes and finger hinges stand in for the gripper at every opening, and a cube's
faces for a held or a foreign object. Everything is in the left or right gripper's mount frame:
x and y across the palm, y the way the fingers close, z out of it (m).
"""
import os

from golem_slam import robot_geometry
import numpy as np
import pytest
from urdf_chain import link_transform

# the checkout's ros_assets, as in test_mid360_frames.py
URDFS = os.path.dirname(os.environ.get('H12_URDF', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'CL_Assets',
    'ros_assets', 'h1_2_magpie_ros.urdf')))
# rad of the finger hinges: open as in the ROS copy, at both ends of a 5 cm block's grasp, closed
OPENINGS = (0.0, 1.0, 1.4, 2.05)
PADDING = 0.05
# m, the edge of the Blocks task's cubes
BLOCK = 0.05


def _read(name):
    """Return a URDF of the checkout's CL_Assets, skipping when it has none."""
    path = os.path.join(URDFS, name)
    if not os.path.isfile(path):
        pytest.skip(f'no URDF at {path}')
    with open(path) as source:
        return source.read()


def _mesh_path(name):
    """Return the file in CL_Assets/meshes of a mesh either URDF names."""
    part = 'magpie' if '/magpie/' in name else 'h1_2'
    return os.path.join(URDFS, '..', 'meshes', part, os.path.basename(name))


@pytest.fixture(scope='module')
def gripper():
    """Return (URDF with moving hinges, link boxes before and after the gap is closed)."""
    ros, moving = _read('h1_2_magpie_ros.urdf'), _read('h1_2_magpie.urdf')
    patch = pytest.MonkeyPatch()
    patch.setattr(robot_geometry, 'resolve_mesh_path', _mesh_path)
    try:
        before = robot_geometry.link_boxes(ros, PADDING)
        points = robot_geometry.link_collision_points(moving)
    finally:
        patch.undo()
    after = dict(before)
    for side in 'lr':
        robot_geometry.close_gap(after, ros, f'{side}g_left_finger', f'{side}g_right_finger')
    return moving, points, before, after


def _taken(points, urdf, boxes, side):
    """Return the mask of points (mount frame) inside any box, the fingers wide open as in TF."""
    mask = np.zeros(len(points), dtype=bool)
    arm = {'l': 'left', 'r': 'right'}[side]
    for link, (lo, hi) in boxes.items():
        if link.startswith((f'{side}g_', f'{arm}_wrist')):
            pose = link_transform(urdf, f'{side}g_mount', link)
            mask |= robot_geometry.points_in_box(points, pose[:3, :3], pose[:3, 3], lo, hi)
    return mask


def _cube(centre, edge=BLOCK):
    """Return points 1 mm apart on the faces of an upright cube."""
    line = np.arange(-edge / 2, edge / 2 + 5e-4, 1e-3)
    u, v = (a.ravel() for a in np.meshgrid(line, line))
    faces = []
    for axis in range(3):
        for end in (-edge / 2, edge / 2):
            faces.append(np.insert(np.stack([u, v], axis=1), axis, end, axis=1))
    return np.vstack(faces) + centre


def _pinch(urdf, side):
    """Return the pinch point in the mount frame."""
    arm = {'l': 'left', 'r': 'right'}[side]
    return link_transform(urdf, f'{side}g_mount', f'{arm}_grasp_frame')[:3, 3]


@pytest.mark.parametrize('side', 'lr')
@pytest.mark.parametrize('opening', OPENINGS)
def test_the_fingers_and_a_held_block_leave_no_point(gripper, side, opening):
    """At every opening the fingers are taken out whole, and so is a 5 cm block between them."""
    urdf, points, _, boxes = gripper
    hinges = {f'{side}g_{finger}_hinge_{n}': sign * turn * opening
              for finger, sign in (('left', 1.0), ('right', -1.0))
              for n, turn in ((1, 1.0), (2, -1.0))}
    for link in (f'{side}g_left_finger', f'{side}g_right_finger'):
        pose = link_transform(urdf, f'{side}g_mount', link, hinges)
        at = points[link] @ pose[:3, :3].T + pose[:3, 3]
        # edges too: the mesh's vertices alone miss a slot between them
        at = np.vstack([at, 0.5 * (at + np.roll(at, 1, axis=0))])
        assert _taken(at, urdf, boxes, side).all(), link
    for deeper in (0.0, 0.01, 0.02):
        block = _cube(_pinch(urdf, side) + [0.0, 0.0, deeper])
        assert _taken(block, urdf, boxes, side).all(), deeper


@pytest.mark.parametrize('side', 'lr')
def test_without_the_gap_closed_a_held_block_leaves_points(gripper, side):
    """The links' own boxes let part of a held block through: what finger_pairs is for."""
    urdf, _, boxes, _ = gripper
    assert not _taken(_cube(_pinch(urdf, side)), urdf, boxes, side).all()


@pytest.mark.parametrize('side', 'lr')
def test_only_the_gap_between_the_fingers_is_taken_out_more(gripper, side):
    """Closing the gap hides nothing outside the slot, under 1 cm wide, between the fingers."""
    urdf, _, before, after = gripper
    axis = [np.arange(-0.2, 0.2005, 0.01), np.arange(-0.25, 0.2505, 0.001),
            np.arange(-0.1, 0.35, 0.01)]
    grid = np.stack([a.ravel() for a in np.meshgrid(*axis, indexing='ij')], axis=1)
    more = _taken(grid, urdf, after, side) & ~_taken(grid, urdf, before, side)
    assert more.any()
    assert np.ptp(grid[more, 1]) < 0.01
    assert np.abs(grid[more, 1]).max() < 0.005
    changed = {name for name in before if not np.array_equal(before[name], after[name])}
    assert changed == {'lg_left_finger', 'rg_left_finger'}


@pytest.mark.parametrize('side', 'lr')
@pytest.mark.parametrize('way', (-1.0, 1.0))
def test_an_object_beside_the_gripper_stays_visible(gripper, side, way):
    """A 5 cm cube 5 cm beside the gripper, its fingers closed or open, still leaves points."""
    urdf, points, _, boxes = gripper
    pinch = _pinch(urdf, side)
    # half the closed gripper is its palm's width, half the open one its fingers'
    palm = np.abs(points[f'{side}g_base_bot'][:, 1]).max()
    finger = f'{side}g_left_finger'
    pose = link_transform(urdf, f'{side}g_mount', finger)
    open_half = np.abs((points[finger] @ pose[:3, :3].T + pose[:3, 3])[:, 1]).max()
    for half, least in ((palm, 0.1), (open_half, 0.99)):
        cube = _cube(pinch + [0.0, way * (half + 0.05 + 1e-3 + BLOCK / 2), 0.0])
        assert (~_taken(cube, urdf, boxes, side)).mean() > least
    # across the fingers' closing
    thick = max(np.abs(points[finger][:, 0]).max(), 0.02)
    cube = _cube(pinch + [way * (thick + 0.05 + 0.01 + BLOCK / 2), 0.0, 0.0])
    assert (~_taken(cube, urdf, boxes, side)).mean() > 0.5

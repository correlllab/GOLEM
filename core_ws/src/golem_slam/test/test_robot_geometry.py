"""Test robot_geometry's link boxes and rotation helpers."""
import numpy as np
import pytest

from golem_slam.robot_geometry import (
    close_gap, link_boxes, matrix_to_quat, points_in_box, quat_to_matrix, rotation_aligning,
    rpy_to_matrix)

URDF = """<robot name="t">
  <link name="a"><collision><origin xyz="1 0 0" rpy="0 0 1.5707963"/>
    <geometry><box size="0.2 0.4 0.6"/></geometry></collision></link>
  <link name="b"><collision><geometry><cylinder radius="0.1" length="1"/></geometry>
  </collision></link>
  <link name="c"/>
</robot>"""


def test_link_boxes_apply_origin_and_padding():
    """Each link's box follows its collision origin and grows by the padding on every side."""
    boxes = link_boxes(URDF, 0.01)
    assert set(boxes) == {'a', 'b'}
    lo, hi = boxes['a']
    # 0.2 x 0.4 box yawed 90 deg: extents swap in x and y.
    np.testing.assert_allclose(lo, [0.79, -0.11, -0.31], atol=1e-6)
    np.testing.assert_allclose(hi, [1.21, 0.11, 0.31], atol=1e-6)
    np.testing.assert_allclose(boxes['b'][1], [0.11, 0.11, 0.51], atol=1e-6)


def test_points_in_posed_box():
    """points_in_box tests points against a box posed by a rotation and translation."""
    lo, hi = np.array([-0.1, -0.1, -0.1]), np.array([0.1, 0.1, 0.1])
    rot = rpy_to_matrix(0.0, 0.0, np.pi / 4)
    trans = np.array([2.0, 0.0, 0.0])
    pts = np.array([[2.0, 0.0, 0.0], [2.12, 0.0, 0.0], [2.0, 0.13, 0.0], [0.0, 0.0, 0.0]])
    # A 45 deg yawed 0.2 m cube reaches 0.141 m along the frame axes.
    assert points_in_box(pts, rot, trans, lo, hi).tolist() == [True, True, True, False]


def test_rotation_aligning():
    """rotation_aligning returns a proper rotation taking each direction, even -z, onto +z."""
    for a in ([0.0, 0.0, 1.0], [0.24, 0.0, 0.97], [0.0, 0.0, -1.0], [1.0, 2.0, 3.0]):
        a = np.array(a) / np.linalg.norm(a)
        r = rotation_aligning(a, np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(r @ a, [0.0, 0.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(r), 1.0)


def test_quaternion_round_trip():
    """matrix_to_quat and quat_to_matrix invert each other, including near 180 deg."""
    for rpy in ((0.1, -0.24, 2.0), (3.1, 0.0, -3.1), (0.0, 1.5, 0.0)):
        r = rpy_to_matrix(*rpy)
        np.testing.assert_allclose(quat_to_matrix(*matrix_to_quat(r)), r, atol=1e-9)


FINGERS = """<robot name="t">
  <link name="palm"/>
  <link name="a"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="b"><collision><geometry><box size="0.2 0.1 0.1"/></geometry></collision></link>
  <joint name="ja" type="fixed"><origin xyz="0 0.2 0"/><parent link="palm"/><child link="a"/>
  </joint>
  <joint name="jb" type="{kind}"><origin xyz="{xyz}" rpy="0 0 1.5707963"/><parent link="palm"/>
    <child link="b"/></joint>
</robot>"""


def test_close_gap_lengthens_one_box_to_the_other():
    """The first box grows along the gap alone, up to the turned second box; that one stays."""
    urdf = FINGERS.format(kind='fixed', xyz='0 -0.2 0')
    boxes = link_boxes(urdf, 0.0)
    other = boxes['b']
    close_gap(boxes, urdf, 'a', 'b')
    # b reaches 0.1 m along y after its turn: to y = -0.1, 0.3 m from a's origin
    np.testing.assert_allclose(boxes['a'][0], [-0.05, -0.30, -0.05], atol=1e-6)
    np.testing.assert_allclose(boxes['a'][1], [0.05, 0.05, 0.05], atol=1e-6)
    assert boxes['b'] is other
    before = boxes['a']
    close_gap(boxes, urdf, 'a', 'b')
    np.testing.assert_allclose(boxes['a'], before, atol=1e-9)


@pytest.mark.parametrize('kind, xyz, link, why', (
    ('revolute', '0 -0.2 0', 'b', 'fixed joints'),
    ('fixed', '0.5 -0.2 0', 'b', 'face each other'),
    ('fixed', '0 -0.2 0', 'palm', 'no collision geometry')))
def test_close_gap_refuses_what_it_cannot_join(kind, xyz, link, why):
    """A joint that moves, boxes apart on two axes and a link without a box are refused."""
    urdf = FINGERS.format(kind=kind, xyz=xyz)
    with pytest.raises(ValueError, match=why):
        close_gap(link_boxes(urdf, 0.0), urdf, 'a', link)

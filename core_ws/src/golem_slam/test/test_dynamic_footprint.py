"""Test the footprint geometry and the arm-goal check of golem_slam.dynamic_footprint."""
from types import SimpleNamespace

from geometry_msgs.msg import TransformStamped
from golem_slam.dynamic_footprint import (
    box_corners, circle, convex_hull, DynamicFootprint, footprint, moved, parse_polygon)
import numpy as np
import pytest
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from visualization_msgs.msg import Marker

BODY = parse_polygon('[[0.45, 0.275], [0.45, -0.275], [-0.20, -0.275], [-0.20, 0.275]]')


def as_set(polygon):
    """Return a polygon's vertices as a set of rounded tuples."""
    return {tuple(np.round(p, 6)) for p in polygon}


def test_parse_polygon_reads_nav2s_string():
    """Nav2's footprint string becomes an (n, 2) array."""
    assert BODY.shape == (4, 2)
    assert BODY[0].tolist() == [0.45, 0.275]


@pytest.mark.parametrize(
    'text', ['[[0, 0], [1, 1]]', '[0, 1, 2]', '[[0, 0, 0], [1, 1, 1], [2, 0, 0]]'])
def test_parse_polygon_refuses_a_bad_polygon(text):
    """Fewer than three points, or points that are not [x, y], are refused."""
    with pytest.raises(ValueError):
        parse_polygon(text)


def test_convex_hull_drops_inner_points():
    """Points inside the square are not hull vertices."""
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    hull = convex_hull(square + [[0.5, 0.5], [0.2, 0.8]])
    assert as_set(hull) == as_set(np.array(square, dtype=float))


def test_arms_inside_the_body_keep_the_body():
    """Arm points inside the body polygon leave it unchanged."""
    arms = np.array([[0.1, 0.2, 1.0], [-0.1, -0.2, 0.5]])
    assert as_set(footprint(BODY, arms)) == as_set(BODY)


def test_an_arm_ahead_widens_the_footprint_forward():
    """An arm point ahead of the body becomes a vertex; the body's back stays."""
    arms = np.array([[0.8, 0.0, 1.0]])
    hull = footprint(BODY, arms)
    assert (0.8, 0.0) in as_set(hull)
    assert hull[:, 0].max() == pytest.approx(0.8)
    assert hull[:, 0].min() == pytest.approx(-0.20)


def test_no_arm_points_is_the_body():
    """With no arm points the footprint is the body polygon."""
    assert as_set(footprint(BODY, np.empty((0, 3)))) == as_set(BODY)


def test_box_corners_spans_the_box():
    """The 8 corners are every combination of the box's bounds."""
    corners = box_corners(np.array([0, 0, 0]), np.array([1, 2, 3]))
    assert corners.shape == (8, 3)
    assert corners.min(axis=0).tolist() == [0, 0, 0]
    assert corners.max(axis=0).tolist() == [1, 2, 3]


def test_moved_by_tolerance():
    """A vertex moved past the tolerance is a change; a smaller move is not."""
    shifted = BODY + [0.02, 0.0]
    assert not moved(BODY, shifted, 0.03)
    assert moved(BODY, BODY + [0.05, 0.0], 0.03)
    assert moved(None, BODY, 0.03)
    assert moved(BODY, BODY[:3], 0.03)


def test_a_circle_is_never_cut():
    """SAFETY: the polygon round a hand has the whole circle inside it."""
    points = circle((0.4, -0.2), 0.3)
    middle = (points + np.roll(points, 1, axis=0)) / 2.0 - (0.4, -0.2)
    assert np.linalg.norm(middle, axis=1).min() >= 0.3 - 1e-9


@pytest.fixture
def node():
    """Yield the node with one arm link and a TF tree the test fills."""
    rclpy.init()
    made = DynamicFootprint(parameter_overrides=[
        Parameter('arm_links', value=['hand']),
        Parameter('body_footprint', value='[[0.2, 0.2], [0.2, -0.2], [-0.2, -0.2], [-0.2, 0.2]]')])
    made.boxes = {'hand': (np.full(3, -0.05), np.full(3, 0.05))}
    made.sent = []
    made.pub = SimpleNamespace(publish=lambda msg: made.sent.append(
        np.array([(p.x, p.y) for p in msg.points])))

    def place(frame, x, y, age=0.0):
        """Put `frame` at (x, y) in base_footprint, `age` s ago."""
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = 'base_footprint', frame
        t.header.stamp = (made.get_clock().now() - Duration(seconds=age)).to_msg()
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.w = 1.0
        made.tf_buffer.set_transform(t, 'test')
    made.place = place
    yield made
    made.destroy_node()
    rclpy.shutdown()


def _hold(node, reach):
    """Say that the left hand reaches `reach` m from its frame, and the right one nothing."""
    for topic, size in zip(node.hand_topics, (reach, 0.0)):
        ball = Marker()
        ball.header.frame_id, ball.scale.x = 'grasp', 2.0 * size
        node.hands[topic] = ball


def test_a_held_object_widens_the_outline(node):
    """The outline reaches as far past the hand's frame as the skills say."""
    node.place('hand', 0.4, 0.0)
    node.place('grasp', 0.5, 0.0)
    _hold(node, 0.3)
    node._tick()
    assert node.sent[-1][:, 0].max() == pytest.approx(0.8, abs=0.02)


def test_hands_nobody_speaks_for_count_as_full(node):
    """SAFETY: without the skills' word every arm box is unknown_padding wider."""
    node.place('hand', 0.4, 0.0)
    node._tick()
    assert node.sent[-1][:, 0].max() == pytest.approx(0.4 + 0.05 + 0.15)


@pytest.mark.parametrize('lost', ['old', 'none', 'hand frame'])
def test_an_arm_nobody_can_place_gives_no_outline(node, lost):
    """SAFETY: without the place of an arm nothing goes out, and so Nav2 is not let through."""
    _hold(node, 0.1)
    if lost != 'none':
        node.place('hand', 0.4, 0.0, age=2.0 if lost == 'old' else 0.0)
    if lost != 'hand frame':
        node.place('grasp', 0.5, 0.0)
    node._tick()
    assert not node.sent

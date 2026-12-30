"""Test the footprint geometry and the arm-goal check of golem_slam.dynamic_footprint."""
from pathlib import Path
from types import SimpleNamespace

from geometry_msgs.msg import TransformStamped
from golem_slam.dynamic_footprint import (
    box_corners, circle, convex_hull, differs, DynamicFootprint, footprint, GREET_SEC,
    parse_polygon, reaches_past, STILL_SEC)
import numpy as np
import pytest
import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from visualization_msgs.msg import Marker
import yaml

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


def test_how_far_one_outline_reaches_past_another():
    """Growth and shrinking are told apart, and one corner more on an edge is no change."""
    assert reaches_past(BODY + [0.05, 0.0], BODY) == pytest.approx(0.05)
    assert reaches_past(BODY * 0.9, BODY) == 0.0
    assert reaches_past(BODY, BODY[::-1]) == 0.0
    assert not differs(BODY, BODY + [0.02, 0.0], 0.03)
    assert differs(BODY, BODY * 0.9, 0.03) and differs(BODY, BODY[:3], 0.03)
    assert not differs(BODY, np.vstack([[0.451, 0.0], BODY]), 0.03)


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
    made.listening, made.said, made.at = 1, [], 0.0
    made.pub = SimpleNamespace(
        publish=lambda msg: made.sent.append(np.array([(p.x, p.y) for p in msg.points])),
        get_subscription_count=lambda: made.listening)
    made.outline_pub = SimpleNamespace(
        publish=lambda msg: made.said.append(np.array([(p.x, p.y) for p in msg.points])))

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
    # and min_change more, which it may move before the costmap hears of it
    assert node.sent[-1][:, 0].max() == pytest.approx(0.84, abs=0.02)


def test_hands_nobody_speaks_for_count_as_full(node):
    """SAFETY: without the skills' word every arm box is unknown_padding wider."""
    node.place('hand', 0.4, 0.0)
    node._tick()
    assert node.sent[-1][:, 0].max() == pytest.approx(0.4 + 0.05 + 0.15)


@pytest.mark.parametrize('robot', ['h12', 'g1'])
def test_the_padding_covers_what_the_costmap_does_not_hear(node, robot):
    """SAFETY: an arm may reach min_change past the costmap's footprint, so padding is more."""
    config = Path(__file__).parents[1] / 'config' / robot / 'pipeline.yaml'
    assert node.min_change < yaml.safe_load(config.read_text())['footprint']['padding']


@pytest.mark.parametrize('lost', ['old', 'none', 'hand frame'])
def test_an_arm_nobody_can_place_gives_no_outline(node, lost):
    """SAFETY: without the place of an arm nothing goes out, and so Nav2 is not let through."""
    _hold(node, 0.1)
    if lost != 'none':
        node.place('hand', 0.4, 0.0, age=2.0 if lost == 'old' else 0.0)
    if lost != 'hand frame':
        node.place('grasp', 0.5, 0.0)
    node._tick()
    assert not node.sent and not node.said


def _tick_at(node, x, seconds, y=0.0):
    """Tick `seconds` (s) after the first tick, the hand at x, y (m); return what went out."""
    clock = node.get_clock()
    if not node.at:
        node.at = clock.now()
    now, count = node.at + Duration(seconds=seconds), len(node.sent)
    node.get_clock = lambda: SimpleNamespace(now=lambda: now)
    node.place('hand', x, y)
    node.place('grasp', x, y)
    node._tick()
    node.get_clock = lambda: clock
    return len(node.sent) - count


def test_the_sway_of_a_walk_sends_the_costmap_nothing(node):
    """SAFETY: each footprint can make MPPI's commands NaN; the guard still hears it is known."""
    _hold(node, 0.1)
    assert _tick_at(node, 0.40, 0.0) == 1
    said = GREET_SEC + 1.0
    _tick_at(node, 0.40, said)
    ticks = [_tick_at(node, 0.40 + 0.024 * np.sin(k), said + 0.2 * k) for k in range(1, 60)]
    assert sum(ticks) == 0
    assert len(node.said) == 61 and np.allclose(node.said[-1], node.sent[-1])


def test_an_arm_that_reaches_farther_is_sent_at_once(node):
    """SAFETY: past min_change the costmap's footprint no longer covers the arm."""
    _hold(node, 0.1)
    _tick_at(node, 0.40, 0.0)
    _tick_at(node, 0.40, GREET_SEC + 1.0)
    assert _tick_at(node, 0.45, GREET_SEC + 1.2) == 1
    assert node.sent[-1][:, 0].max() == pytest.approx(node.said[-1][:, 0].max())


def test_a_sway_from_side_to_side_changes_it_once_each_way(node):
    """What the last footprint covered stays covered, or every step of a walk would change it."""
    _hold(node, 0.1)
    _tick_at(node, 0.40, 0.0, y=0.35)
    at = GREET_SEC + 1.0
    _tick_at(node, 0.40, at, y=0.35)
    # the arm swings 5 cm to either side of where it stood
    ticks = [_tick_at(node, 0.40, at + 0.2 * k, y=0.35 + 0.05 * (-1) ** k) for k in range(1, 40)]
    assert sum(ticks) <= 2 and sum(ticks[2:]) == 0


def test_a_smaller_outline_waits_until_the_arms_are_still(node):
    """While they move the costmap keeps the larger footprint; then it gets theirs, once."""
    _hold(node, 0.1)
    _tick_at(node, 0.60, 0.0)
    at = GREET_SEC + 1.0
    _tick_at(node, 0.60, at)
    for k in range(1, 11):
        assert _tick_at(node, 0.60 - 0.02 * k, at + 0.2 * k) == 0
    assert _tick_at(node, 0.40, at + 2.2) == 0
    assert _tick_at(node, 0.40, at + 2.2 + STILL_SEC) == 1
    assert _tick_at(node, 0.40, at + 2.4 + STILL_SEC) == 0


def test_a_costmap_that_comes_up_late_hears_it(node):
    """SAFETY: without it the costmap keeps the body's footprint, narrower than the arms."""
    _hold(node, 0.1)
    _tick_at(node, 0.40, 0.0)
    at = GREET_SEC + 1.0
    assert _tick_at(node, 0.40, at) == 0
    node.listening = 2
    assert _tick_at(node, 0.40, at + 0.2) == 1 and _tick_at(node, 0.40, at + 0.4) == 1
    assert _tick_at(node, 0.40, at + 0.4 + GREET_SEC) == 0

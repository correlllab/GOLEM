"""The step skill's heights over the measured floor (_step_on_floor, _step_over_floor)."""
import math
import os
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from golem_skills.robots import H12
from golem_skills.skills.step import (
    ARM_CLEAR_M, corridor_room, FLOOR_MAX_AGE_SEC, OBSTACLE_MIN_Z, STEP_PARAMS, StepSkill)
from golem_skills.step_way import (
    arm_balls, arms_outline, cell_in_the_way, CELL_HALF_M, Outline)
from golem_slam.floor_map import ASSUMED, DROP, FLOOR, LOADED
import numpy as np
import pytest
from sensor_msgs.msg import PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformException
import yaml

# the robot's place in the map
X, Y, YAW = 2.3, -1.8, -1.5
FIELDS = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, name in enumerate(('x', 'y', 'z', 'kind'))]
CFG = SimpleNamespace(**{name[len('step_'):]: value[0] for name, value in STEP_PARAMS.items()})


def level(height):
    """Return the floor's height (m) by place for a level floor."""
    return lambda x, y: np.full(np.shape(x), height)


def tilted(height, slope=0.035):
    """Return a floor `height` m high at the robot that rises by `slope` along the map's x."""
    return lambda x, y: height + slope * (np.asarray(x) - X)


class Node:
    """What the two methods read, with the robot at (X, Y, YAW) in the map."""

    _step_over_floor = StepSkill._step_over_floor

    def __init__(self):
        """Start without a floor."""
        self.now, self.lost, self._step_floor = 100.0, False, None
        self.tf_buffer = SimpleNamespace(lookup_transform=self._lookup)

    def _lookup(self, _to, _frame, _time):
        """Return the base's place in the map."""
        if self.lost:
            raise TransformException('unknown')
        t = TransformStamped()
        t.transform.translation.x, t.transform.translation.y = X, Y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(YAW / 2), math.cos(YAW / 2)
        return t

    def robot_now(self):
        """Return the test's time."""
        return self.now

    def _step_base_pose(self, _parent):
        """Return the base's place, as the skill has it."""
        return (None, 'unknown') if self.lost else (((X, Y, YAW), 0.0), None)

    def floor(self, height, kind=FLOOR, hole=None):
        """Send the floor `height`(x, y) for 3 m round the robot, but for `hole`(x, y)."""
        side = (np.arange(-30, 30) + 0.5) * 0.1
        x, y = (a.ravel() for a in np.meshgrid(side + round(X, 1), side + round(Y, 1)))
        keep = np.ones(len(x), bool) if hole is None else ~hole(x, y)
        x, y = x[keep], y[keep]
        cells = np.column_stack([x, y, height(x, y), np.full(len(x), kind)]).astype(np.float32)
        StepSkill._step_on_floor(self, point_cloud2.create_cloud(
            Header(frame_id='map'), FIELDS, cells))

    def over(self, points):
        """Return the skill's heights over the floor of points in the base's frame."""
        return StepSkill._step_over_floor(self, np.asarray(points, dtype=float))


def to_map(x, y):
    """Return the map's (x, y) of places in the base's frame."""
    c, s = math.cos(YAW), math.sin(YAW)
    return X + c * np.asarray(x) - s * np.asarray(y), Y + s * np.asarray(x) + c * np.asarray(y)


def voxels(x, y, bottom, top, floor):
    """Return the map's cell centres of what stands `bottom` to `top` m over the floor."""
    out = []
    for a, b, h in zip(x, y, floor(*to_map(x, y))):
        first, last = math.floor((h + bottom) / 0.1 + 1e-6), math.floor((h + top) / 0.1 - 1e-6)
        out.extend((a, b, 0.1 * k + 0.05) for k in range(first, max(first, last) + 1))
    return np.array(out)


def patch(x0, x1, y0, y1):
    """Return the places every 0.05 m in a rectangle of the base's frame."""
    x, y = np.meshgrid(np.arange(x0, x1, 0.05), np.arange(y0, y1, 0.05))
    return x.ravel(), y.ravel()


FLOORS = [level(h / 100.0) for h in range(-14, 15)] + [
    tilted(0.14), tilted(-0.14), tilted(0.0), tilted(0.12, -0.035)]


@pytest.mark.parametrize('floor', FLOORS)
def test_the_floor_is_no_obstacle_and_a_low_box_and_a_table_are(floor):
    """The floor's own cells never count; a box 0.15 m high and a table's edge always do."""
    node = Node()
    node.floor(floor)
    ground = voxels(*patch(-1.5, 1.5, -1.0, 1.0), 0.0, 0.0, floor)
    assert set(corridor_room(node.over(ground), CFG).values()) == {None}
    for bottom, top in ((0.0, 0.15), (0.70, 0.75)):
        thing = voxels(*patch(0.6, 0.8, -0.2, 0.2), bottom, top, floor)
        room = corridor_room(node.over(np.concatenate([ground, thing])), CFG)
        assert room['+x'] == pytest.approx(0.6, abs=0.06)
        assert room['-x'] is None and room['+y'] is None and room['-y'] is None


def test_a_floor_mapped_too_high_was_an_obstacle_on_every_side():
    """Without the measured floor the cells of a floor 0.14 m too high shut the robot in."""
    ground = voxels(*patch(-1.5, 1.5, -1.0, 1.0), 0.0, 0.0, level(0.14))
    room = corridor_room(Node().over(ground), CFG)
    assert all(value is not None and value < 0.1 for value in room.values())


def test_a_box_stands_on_the_floor_beside_it():
    """SAFETY: where a box hides the floor, the floor beside it counts and not the box's top."""
    node = Node()
    at = to_map(0.7, 0.0)
    node.floor(level(0.14), hole=lambda x, y: np.hypot(x - at[0], y - at[1]) < 0.4)
    box = voxels(*patch(0.6, 0.8, -0.1, 0.1), 0.0, 0.15, level(0.14))
    assert corridor_room(node.over(box), CFG)['+x'] == pytest.approx(0.6, abs=0.06)


@pytest.mark.parametrize('height', [-0.14, 0.0, 0.14])
def test_what_lies_below_a_drop_stays_below(height):
    """SAFETY: a drop's cells carry the floor beside it and never make its ground the floor."""
    node = Node()
    node.floor(level(height), hole=lambda x, y: y < Y - 1.0)
    points = np.array([[1.4, 0.0, height - 0.3]])
    assert node.over(points)[0, 2] == pytest.approx(-0.3, abs=0.02)
    node.floor(level(height), kind=DROP)
    assert node._step_floor is None and node.over(points)[0, 2] == points[0, 2]


@pytest.mark.parametrize('seen', [-0.05, 0.0, 0.05, 0.14])
@pytest.mark.parametrize('fallen', [0.0, 0.07, 0.10])
def test_the_camera_sees_a_box_as_without_the_measured_floor(seen, fallen):
    """
    SAFETY: the camera's scene stays over base_footprint, also after the floor has seemed to sink.

    With the floor seen at `seen` and lower by `fallen` since, a box 0.15 m high reaches
    0.15 - fallen over the seen floor and is lost there from 0.06 m on; over base_footprint it is
    kept wherever it was kept before.
    """
    node = Node()
    node.floor(level(seen))
    x, y = patch(0.6, 0.7, -0.2, 0.2)
    x, y = np.repeat(x, 9), np.repeat(y, 9)
    top = seen - fallen + 0.15
    node.scene = np.column_stack([x, y, np.full(len(x), top)])
    node.scene_to_cloud = lambda _frame: node.scene
    node._step_balls, node._step_arms = None, lambda: None
    edge = StepSkill._step_edge_ahead(node, 0.0, CFG)
    assert (edge is not None) == (top > OBSTACLE_MIN_Z)
    assert (node.over(node.scene)[0, 2] > OBSTACLE_MIN_Z) == (fallen < 0.07)


@pytest.mark.parametrize('camera_first', [False, True])
def test_a_hand_is_held_against_each_source_in_its_own_heights(camera_first):
    """
    SAFETY: over the measured floor against the map, over base_footprint against the camera.

    With the floor 0.14 m too high a hand passes 0.02 m over an edge and not 0.02 m under that
    height, whichever source is asked first; mixed heights would be 0.14 m off.
    """
    node = Node()
    node.floor(level(0.14))
    node._step_elbows, node._step_leaves = lambda: ((-0.21, 0.32), (-0.21, -0.32)), False
    x, y = patch(0.75, 0.95, -0.4, 0.0)
    shelf = np.column_stack([x, y, np.full(len(x), 1.09)])
    node._step_map_cells = lambda: (node.over(shelf), shelf)
    node.scene_to_cloud = lambda _frame: np.tile([0.45, -0.25, 1.09], (9, 1))

    def answers(over_map, over_camera):
        """Return (map way free, camera's edge) with the hand's middle so far over the shelf."""
        def hold(z):
            """Return what _step_arms does: keep the hand as TF has it."""
            node._step_balls = np.array([[0.45, -0.25, z, H12.hand_size, 0.0]])

        def ask_map():
            """Return whether the way ahead is free by the map."""
            node._step_arms = lambda: hold(1.09 + over_map)
            return StepSkill._step_way(node, CFG, 0.0)((0.3, 0.0, 0.0)) is None

        def ask_camera():
            """Return the edge the camera sees below the hand."""
            node._step_arms = lambda: hold(1.09 + over_camera)
            return StepSkill._step_edge_ahead(node, 0.0, CFG)
        if camera_first:
            edge = ask_camera()
            return ask_map(), edge
        return ask_map(), ask_camera()
    of_map, of_camera = H12.hand_size + CELL_HALF_M, H12.hand_size + ARM_CLEAR_M
    assert answers(of_map + 0.02, of_camera + 0.02) == (True, pytest.approx(0.45))
    assert answers(of_map - 0.02, of_camera - 0.02) == (False, None)


def test_hands_and_cells_stay_in_one_frame():
    """SAFETY: a hand's height over a thing is the same before and after."""
    node = Node()
    node.floor(tilted(0.14), hole=lambda x, y: np.hypot(x - X, y - Y) < 1.0)
    pair = np.array([[0.5, 0.2, 1.10], [0.5, 0.2, 0.95]])
    out = node.over(pair)
    assert out[0, 2] - out[1, 2] == pytest.approx(0.15) and out[0, 2] < 1.0
    assert out[:, :2] == pytest.approx(pair[:, :2])


def uneven(height, slope=0.0):
    """Return a floor whose cells scatter by 0.03 m round tilted(height, slope)."""
    plane, noise = tilted(height, slope), np.random.default_rng(1).uniform(-0.03, 0.03, (99, 99))
    return lambda x, y: plane(x, y) + noise[np.floor(np.asarray(x) * 10).astype(int) % 99,
                                            np.floor(np.asarray(y) * 10).astype(int) % 99]


def falling(slope):
    """Return a floor 0.12 m too high at the robot that falls by `slope` ahead of it."""
    return lambda x, y: 0.12 - slope * (
        (np.asarray(x) - X) * math.cos(YAW) + (np.asarray(y) - Y) * math.sin(YAW))


@pytest.mark.parametrize('floor', [
    uneven(0.14), uneven(-0.14), uneven(0.0), uneven(0.12, 0.035), falling(0.07), falling(-0.07)])
@pytest.mark.parametrize('over', [0.12, 0.17, 0.25])
def test_a_hand_low_over_a_table_goes_on_as_over_a_level_floor(floor, over):
    """The table top under a hand is no obstacle to it, and a block on that table stays one."""
    node = Node()
    node.floor(floor)
    legs = Outline(0.08, 0.15, 0.25, 0.25)
    arms = arms_outline(0.11, 0.28, 0.55, ((-0.21, 0.32), (-0.21, -0.32)), 0.07)
    x, y = patch(0.30, 0.9, -0.6, 0.6)
    table = np.column_stack([x, y, np.full(len(x), 0.75)])
    x, y = patch(0.70, 0.75, -0.3, -0.2)
    block = np.column_stack([x, y, np.full(len(x), 0.85)])
    balls = arm_balls([(0.0, -0.2, 1.4), (0.05, -0.3, 1.15), (0.27, -0.25, 0.75 + over),
                       (0.45, -0.25, 0.75 + over)], H12.arm_size, H12.hand_size)

    def answers(shift):
        """Return which ways are blocked with the scene through `shift`."""
        cells = [shift(c) for c in (table, np.concatenate([table, block]))]
        hands = np.column_stack([shift(balls[:, :3]), balls[:, 3:]])
        return [cell_in_the_way(c, [way], legs, arms, 1.0, balls=hands, leaves=leaves) is None
                for c in cells
                for way, leaves in (((0.1, 0.0, 0.0), False), ((0.0, 0.1, 0.0), False),
                                    ((-0.3, 0.0, 0.0), True))]
    assert answers(node.over) == answers(lambda points: points)


@pytest.mark.parametrize('floor', [uneven(0.14), uneven(-0.14), uneven(0.0)])
def test_an_uneven_floor_is_no_obstacle(floor):
    """Cells that scatter by 0.03 m do not count, and a box 0.2 m high on them does."""
    node = Node()
    node.floor(floor)
    ground = voxels(*patch(-1.0, 1.0, -0.6, 0.6), 0.0, 0.0, floor)
    assert set(corridor_room(node.over(ground), CFG).values()) == {None}
    box = voxels(*patch(0.6, 0.8, -0.1, 0.1), 0.0, 0.2, floor)
    assert corridor_room(node.over(box), CFG)['+x'] == pytest.approx(0.6, abs=0.06)


def test_where_the_floor_is_not_known_heights_stay_as_they_are():
    """SAFETY: no floor, one of a saved place, an old one, one far off, no transform."""
    points = np.array([[0.5, 0.0, 0.15], [np.nan, 0.0, 0.15]])
    node = Node()
    np.testing.assert_array_equal(node.over(points), points)
    node.floor(level(0.14), kind=LOADED)
    np.testing.assert_array_equal(node.over(points), points)
    node.floor(level(0.14))
    assert node.over(points)[0, 2] == pytest.approx(0.01)
    assert math.isnan(node.over(points)[1, 0]) and node.over(points)[1, 2] == 0.15
    for far in (7.0, 100.0):
        assert node.over([[far, 0.0, 0.15]])[0, 2] == 0.15
    node.now += FLOOR_MAX_AGE_SEC + 0.1
    np.testing.assert_array_equal(node.over(points), points)
    node.floor(level(0.14), kind=ASSUMED)
    assert node.over(points)[0, 2] == pytest.approx(0.01)
    node.lost = True
    np.testing.assert_array_equal(node.over(points), points)
    node.floor(level(0.14))
    assert node._step_floor is None


@pytest.mark.parametrize('robot', ['h12', 'g1'])
def test_an_obstacle_begins_where_golem_slam_has_it(robot):
    """The step and Nav2's map take the same height over the floor for an obstacle."""
    path = os.path.join(get_package_share_directory('golem_slam'), 'config', robot,
                        'pipeline.yaml')
    with open(path, encoding='utf-8') as file:
        assert yaml.safe_load(file)['floor_map']['obstacle_min'] == OBSTACLE_MIN_Z

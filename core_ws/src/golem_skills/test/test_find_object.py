"""Test the search for an object, step by step, without ROS communication."""

import math
from types import SimpleNamespace
import threading

from builtin_interfaces.msg import Time
from golem_slam.workspace import Workspace
import numpy as np
import pytest

from golem_skills.perception import Boxed
from golem_skills.skills.find_object import (_Search, FindObject, first_obstacle,
                                             look_from_inside)
from golem_skills.skills.frontier_explore import Grid
from golem_skills.skills.navigate import NavigateSkill, RememberedFrame
from golem_skills.workspace_bounds import ARRIVAL_RESERVE, plannable

FOOTPRINT = [(0.45, 0.275), (0.45, -0.275), (-0.2, -0.275), (-0.2, 0.275)]
ROOM = Workspace([(0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0)], FOOTPRINT, 0.3)
RES = 0.1


def frame(x, y, yaw, score, memory_id='m'):
    """Return a frame the memory gives for the object."""
    return RememberedFrame((x, y, yaw), score, memory_id)


class Skill(NavigateSkill, FindObject):
    """
    Stand in for SkillsNode in an 8 x 6 m room, all of it mapped.

    The object is at `place` ((x, y) or None for nowhere) and in view from within 2.5 m,
    0.5 rad either side. Walks take 1 s/m, looks 1 s.
    """

    def __init__(self, place=None, frames=(), workspace=ROOM, why='no polygon', hint=None,
                 enabled=True, explore=600.0):
        """`workspace`: None for one not confirmed, `why` the reason."""
        self.place, self.frames, self.pose = place, list(frames), (2.0, 3.0, 0.0)
        self.clock, self.goal_end, self.halt = 0.0, 1e9, None
        self.walked, self.looks, self.stale, self.blocked = [], [], [], ()
        self.recording, self.held, self.prep = True, {}, 0
        self.arms, self.sent = None, 0
        self.silent = False
        self.params = {'memory_navigate': enabled, 'memory_min_score': 0.025,
                       'memory_max_views': 3, 'explore_timeout': explore}
        self.robot = SimpleNamespace(prep_posture={'left': 'l', 'right': 'r'})
        self.object_memory = SimpleNamespace(hint=lambda *_: (hint, 'none'),
                                             held_by=lambda arm: self.held.get(arm))
        self.workspace_bounds = SimpleNamespace(ready=lambda: (
            (workspace, None) if workspace is not None else (None, why)),
            arms_block=lambda: self.arms)
        self._frontier_lock = threading.Lock()
        free = np.full((60, 80), 0, dtype=np.int16)
        free[[0, -1]] = free[:, [0, -1]] = 100
        self._frontier_grids = {'map': Grid(free, RES, (0.0, 0.0), 0.0),
                                'costmap': Grid(free, RES, (0.0, 0.0), 0.0)}
        self.seen = np.zeros((60, 80), dtype=np.int16)
        self._observed, self._arrived = Grid(self.seen, RES, (0.0, 0.0), 0.0), 0.0
        self.gh = SimpleNamespace(is_cancel_requested=False, request=SimpleNamespace(
            explore_timeout=SimpleNamespace(sec=0, nanosec=0)))
        self.said = []
        self.run = SimpleNamespace(remaining=lambda: max(0.0, self.goal_end - self.clock),
                                   say=self.said.append)

    def get_parameter(self, name):
        """Return a scripted parameter."""
        return SimpleNamespace(value=self.params[name])

    def get_logger(self):
        """Return a silent logger."""
        return SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)

    def get_clock(self):
        """Return the scripted clock."""
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=self.clock * 1e9))

    def robot_now(self):
        """Return the scripted time."""
        return self.clock

    def pelvis_in_world(self):
        """Return no pose."""
        return None

    def latest_image(self):
        """Return a picture, or None while the camera is silent."""
        return None if self.silent else object()

    def latest_caminfo(self):
        """Return no camera_info yet."""
        return None

    def arm_halt_reason(self):
        """Return the scripted halt."""
        return self.halt

    def others_posture(self, looks):
        """Return the posture that moves the arms of `looks` alone."""
        return looks

    def goto_posture(self, _name, posture, outer_gh=None):
        """Reach every posture."""
        self.prep += 1
        self.moved = sorted(posture)
        return True

    def _step_base_pose(self, _frame=None):
        """Return where the robot stands."""
        return (self.pose, 0.0), None

    def _sleep_robot(self, seconds, _stop):
        """Pass time; the memory records a frame each 2 s."""
        self.clock += seconds
        self._record()

    def _settle_after_walk(self, *_a):
        """Stand still."""
        self.clock += 2.0

    def _ahead(self, x, y, reach, half):
        """Return whether points are within `reach` m and `half` rad of the view's middle."""
        dx, dy = x - self.pose[0], y - self.pose[1]
        off = np.angle(np.exp(1j * (np.arctan2(dy, dx) - self.pose[2])))
        return (np.hypot(dx, dy) <= reach) & (np.abs(off) <= half)

    def _record(self):
        """Mark what the camera shows as observed."""
        if self.recording:
            y, x = (np.indices(self.seen.shape) + 0.5) * RES
            self.seen[self._ahead(x, y, 3.0, 0.6)] = 100
            self._observed = self._observed._replace(stamp=self.clock)

    def _head_look(self, *_a):
        """Find the object when it is in view."""
        self.clock += 1.0
        self.looks.append(self.pose)
        self._record()
        if self.place is None or not self._ahead(*self.place, 2.5, 0.5):
            return None
        return SimpleNamespace(entry=SimpleNamespace(
            point=(*self.place, 1.0), frame='map', stamp=self.clock))

    def _retrieve_frames(self, *_a):
        """Give the scripted frames that are not marked stale."""
        return [f for f in self.frames if f.memory_id not in self.stale], None

    def _mark_stale(self, _obj, memory_ids):
        """Keep the marks."""
        self.stale.extend(memory_ids)

    def _walk_to(self, x, y, yaw, run, gh, feedback_cb=None, limit=math.inf):
        """Get there, unless the place is blocked or more than `limit` s away."""
        assert ROOM.fits(x, y, yaw)[0]
        self.sent += 1
        if self.arms:
            return self.arms
        if any(math.dist((x, y), b) < 0.6 for b in self.blocked):
            return 'the Nav2 goal ended with status 6'
        if math.dist(self.pose[:2], (x, y)) > limit:
            self.clock += limit
            return 'the Nav2 goal was rejected or did not finish'
        self.clock += math.dist(self.pose[:2], (x, y))
        for px, py in (self.pose[:2], (x, y)):
            feedback_cb(SimpleNamespace(feedback=SimpleNamespace(current_pose=SimpleNamespace(
                pose=SimpleNamespace(position=SimpleNamespace(x=px, y=py))))))
        self.walked.append((x, y, yaw))
        self.pose = (x, y, yaw)
        return None

    def find(self, **kwargs):
        """Search for the mug."""
        return self.find_object('mug', self.run, self.gh, **kwargs)


def test_an_object_in_view_needs_no_walk_and_no_polygon():
    """The first look finds it, also with no workspace confirmed."""
    s = Skill(place=(4.0, 3.0), workspace=None)
    sighting, why = s.find()
    assert why is None and sighting.how == 'view' and not s.walked and not s.prep
    assert sighting.point == (4.0, 3.0, 1.0) and sighting.robot_pose == (2.0, 3.0, 0.0)


def test_a_hint_is_returned_without_a_look_unless_the_caller_has_looked():
    """What the skills' memory can aim a hand camera at needs no walk; a failed look does."""
    hint = SimpleNamespace(point=(2.5, 3.0, 0.8), frame='world', stamp=5.0)
    s = Skill(hint=hint)
    sighting, _ = s.find()
    assert sighting.how == 'hint' and sighting.found is None and not s.looks and not s.walked
    s = Skill(hint=hint, place=(6.0, 3.0))
    sighting, _ = s.find(looked=True)
    assert sighting.how == 'explore' and s.looks[0] != (2.0, 3.0, 0.0)


def test_a_remembered_object_is_walked_to():
    """The best frame's pose is visited first, and the object found from it."""
    s = Skill(place=(6.5, 5.0), frames=[frame(5.0, 4.5, 0.3, 0.05), frame(2, 3, 0, 0.01)])
    sighting, _ = s.find()
    assert sighting.how == 'memory' and s.walked == [(5.0, 4.5, 0.3)]
    assert not s.stale


def test_a_moved_object_marks_its_old_place_stale_and_is_explored_for():
    """Where it no longer is, is marked; the search goes on and finds it elsewhere."""
    s = Skill(place=(1.0, 5.0), frames=[
        frame(5.0, 3.0, 0.0, 0.05, 'old'), frame(5.1, 3.0, 0.0, 0.04, 'old2'),
        frame(3.0, 3.0, 0.0, 0.01, 'other')])
    sighting, _ = s.find()
    assert sighting.how == 'explore' and s.walked[0][:2] == (5.0, 3.0)
    assert sorted(s.stale) == ['old', 'old2']


def test_an_object_never_seen_is_found_by_exploring():
    """With an empty memory the search explores until it is in view."""
    s = Skill(place=(7.0, 1.0))
    sighting, _ = s.find()
    assert sighting.how == 'explore' and s.walked
    assert s.said[-1].startswith('searching: ') and 'm walked' in s.said[-1]


def test_an_absent_object_ends_with_everything_observed():
    """The failure says the space was all observed, how much, and that only the head looked."""
    s = Skill()
    sighting, why = s.find()
    assert sighting is None and 'everything reachable in the workspace has been observed' in why
    share = int(why.split('viewpoint(s), ')[1].split('%')[0])
    assert share >= 90 and 'm walked' in why and 'head camera only' in why


def test_what_the_memory_saw_on_the_way_is_gone_back_to():
    """A frame recorded while exploring that shows the object is visited next."""
    s = Skill(place=(1.0, 5.2))
    walk = s._walk_to

    def record(*args, **kwargs):
        """After the first viewpoint the memory holds a frame of the object."""
        if len(s.walked) == 1:
            s.frames = [frame(2.0, 4.0, 2.2, 0.06)]
        return walk(*args, **kwargs)

    s._walk_to = record
    s._head_look, look = (lambda *a: look(*a) if s.pose[2] == 2.2 else None), s._head_look
    sighting, _ = s.find()
    assert sighting.how == 'memory' and s.pose == (2.0, 4.0, 2.2)


@pytest.mark.parametrize('kwargs, said', [
    ({'workspace': None}, 'no polygon'),
    ({'workspace': Workspace([(4, 0), (8, 0), (8, 6), (4, 6)], FOOTPRINT, 0.3)},
     'not inside the workspace')])
def test_without_a_workspace_round_the_robot_nothing_walks(kwargs, said):
    """No confirmed polygon, or a robot outside it: the look is made, and no walk."""
    s = Skill(frames=[frame(5.0, 3.0, 0.0, 0.05)], **kwargs)
    sighting, why = s.find()
    assert sighting is None and said in why and len(s.looks) == 1
    assert not s.walked and not s.prep


def test_remembered_places_outside_the_workspace_are_named_not_visited():
    """The best frame lies outside: it is skipped and named, and the next one visited."""
    s = Skill(frames=[frame(12.0, 3.0, 0.0, 0.06), frame(5.0, 3.0, 0.0, 0.05)])
    why = s.find()[1]
    assert s.walked[0] == (5.0, 3.0, 0.0)
    assert 'outside the workspace or too near its edge: (12.00, 3.00)' in why


def test_what_a_place_outside_showed_is_looked_at_from_inside():
    """All inside is observed and the frame was taken outside: the robot looks from the edge."""
    small = Workspace([(0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (0.0, 6.0)], FOOTPRINT, 0.3)
    s = Skill(place=(5.7, 3.4), frames=[frame(5.2, 4.5, -1.1, 0.06)], workspace=small)
    s.seen[:] = 100
    sighting, why = s.find()
    assert why is None and sighting.how == 'memory' and len(s.walked) == 1
    assert plannable(small, *s.walked[0][:2], ARRIVAL_RESERVE)


def test_a_look_from_inside_marks_no_frame():
    """The object may be hidden from there: the frame taken outside stays for later searches."""
    small = Workspace([(0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (0.0, 6.0)], FOOTPRINT, 0.3)
    s = Skill(frames=[frame(5.2, 4.5, -1.1, 0.06)], workspace=small)
    s.seen[:] = 100
    assert s.find()[0] is None
    assert len(s.walked) == 1 and not s.stale


def test_a_look_from_inside_keeps_the_frames_view():
    """The stand-in is 1 to 3 m from what the frame showed and turned at most 60 deg from it."""
    for pose in ((8.5, 3.0, 2.2), (7.6, 5.0, -1.0), (4.0, 6.4, -0.3), (-0.2, 3.0, 1.2)):
        inside = look_from_inside(ROOM, pose)
        assert inside is not None, pose
        x, y, yaw = inside
        shown = pose[0] + 1.5 * math.cos(pose[2]), pose[1] + 1.5 * math.sin(pose[2])
        assert 1.0 <= math.dist((x, y), shown) <= 3.0
        assert abs(math.remainder(yaw - pose[2], 2 * math.pi)) <= math.radians(60.0) + 1e-9
        off = math.atan2(shown[1] - y, shown[0] - x) - yaw
        assert abs(math.remainder(off, 2 * math.pi)) < 1e-6
        assert ROOM.fits(*inside)[0]
        assert plannable(ROOM, x, y, ARRIVAL_RESERVE + 0.099), 'exploring could not go on there'


def test_no_look_from_inside_without_a_similar_view():
    """What is too far, or shown from the edge straight inwards, is left to exploring."""
    assert look_from_inside(ROOM, (12.0, 3.0, 0.0)) is None
    assert look_from_inside(ROOM, (8.0, 3.0, math.pi)) is None
    assert look_from_inside(ROOM, (8.5, 3.0, math.pi)) is None


def test_a_look_from_inside_avoids_obstacles():
    """The nearest place inside is under a table: the robot looks from beside it, or not at all."""
    small = Workspace([(0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (0.0, 6.0)], FOOTPRINT, 0.3)
    s = Skill(frames=[frame(5.2, 4.5, -1.1, 0.06)], workspace=small)
    nearest = look_from_inside(small, s.frames[0].pose)
    costmap = s._frontier_grids['costmap'].data
    rows, cols = np.indices(costmap.shape)
    x, y = (cols + 0.5) * RES, (rows + 0.5) * RES
    near = np.hypot(x - nearest[0], y - nearest[1]) < 0.3
    costmap[near] = 100
    other = look_from_inside(small, s.frames[0].pose, s._standable(small)[1])
    assert other is not None and math.dist(other[:2], nearest[:2]) > 0.3
    costmap[:] = 100
    assert s._standable(small) == (None, None)


@pytest.mark.parametrize('x', [5.3, 5.4, 5.5, 5.8])
def test_no_look_from_inside_at_the_wall_of_the_next_room(x):
    """Behind a wall, however near it, the frame's place is not looked at; a table's is."""
    small = Workspace([(0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (0.0, 6.0)], FOOTPRINT, 0.3)
    s = Skill(frames=[frame(x, 3.0, math.pi / 2, 0.06)], workspace=small)
    grid = s._frontier_grids['map'].data
    assert s._remembered_view(s.frames, [], []) is not None
    grid[40:48, 48:64] = 100
    assert s._remembered_view(s.frames, [], []) is not None, 'the table ends both views'
    grid[42:46, 50:62] = -1
    assert s._remembered_view(s.frames, [], []) is not None, 'nor does its unseen middle matter'
    grid[40:48, 48:64] = 0
    grid[:, 50] = 100
    assert s._remembered_view(s.frames, [], []) is None


@pytest.mark.parametrize('degrees', [10, 20, 30, 45, 60, 80])
def test_a_thin_slanted_wall_has_no_gaps(degrees):
    """No view crosses a wall one cell thick whose cells touch only at corners in places."""
    grid = Skill()._frontier_grids['map']
    along = np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])
    across, middle = np.array([-along[1], along[0]]), np.array([4.03, 3.04])
    # one cell for each step along the wall's longer axis
    for i in range(-20, 21):
        x, y = middle + i * RES / max(along) * along
        grid.data[int(y / RES), int(x / RES)] = 100
    for offset in np.arange(-1.0, 1.0, 0.013):
        start, end = (middle + offset * along + side * across for side in (0.5, -0.5))
        assert math.dist(first_obstacle(grid, start, end), end) > 0.2, offset


def test_the_view_starts_past_the_noise_the_robot_stood_on():
    """An occupied cell under the remembered pose does not end its view; one further on does."""
    grid = Skill()._frontier_grids['map']
    grid.data[30, 20:22] = 100
    assert first_obstacle(grid, (2.05, 3.05), (4.0, 3.05)) == pytest.approx((4.0, 3.05))
    grid.data[30, 30] = 100
    assert first_obstacle(grid, (2.05, 3.05), (4.0, 3.05))[0] == pytest.approx(3.05, abs=0.06)


def test_no_viewpoint_is_where_nav2_could_not_plan_from_again():
    """The footprint fits there, but the robot might stop past the planner's limit: skipped."""
    near = 8.0 - ROOM.centre_margin
    for x in (near + 0.1, near - 0.2):
        assert ROOM.fits(x, 3.0, 0.0)[0]
        s = Skill(frames=[frame(x, 3.0, 0.0, 0.06)])
        assert f'({x:.2f}, 3.00)' in s.find()[1]
        assert s.walked and all(plannable(ROOM, *w[:2], ARRIVAL_RESERVE) for w in s.walked)


def test_past_the_planners_limit_the_search_ends_at_once_and_says_so():
    """The guard lets the robot stand there, but Nav2 plans no way out: no goal is sent."""
    s = Skill(frames=[frame(5.0, 3.0, 0.0, 0.05)])
    s.pose = (8.0 - ROOM.centre_margin + 0.1, 3.0, math.pi)
    assert ROOM.fits(*s.pose)[0]
    assert "past the planner's limit" in s.find()[1] and not s.walked


def test_sway_is_not_walked():
    """Only moves the robot makes on its way count."""
    search = _Search(lambda: 0.0)

    def at(x):
        search.on_walk(SimpleNamespace(feedback=SimpleNamespace(current_pose=SimpleNamespace(
            pose=SimpleNamespace(position=SimpleNamespace(x=x, y=0.0))))))
    for i in range(500):
        at(0.03 * (i % 2))
    assert search.walked == 0.0
    for i in range(101):
        at(0.01 * i)
    assert search.walked == pytest.approx(1.0, abs=0.11)


def test_each_limit_ends_the_search_and_is_named():
    """The explore limit and the goal's own timeout are told apart."""
    why = Skill().find(explore_timeout=20.0)[1]
    assert 'the 20 s explore limit was reached' in why
    s = Skill()
    s.goal_end = 20.0
    why = s.find(explore_timeout=600.0)[1]
    assert "the goal's own timeout ended the search" in why
    assert '600 s' not in why


def test_the_explore_limit_ends_a_walk_too():
    """A walk still under way at the limit is cut there and not counted as a place not reached."""
    s = Skill(explore=20.0)

    def no_progress(*_a, limit, **_k):
        """Walk on the spot for as long as it may take."""
        s.clock += min(120.0, limit)
        return 'the Nav2 goal was rejected or did not finish'
    s._walk_to = no_progress
    sighting, why = s.find()
    assert sighting is None and 'the 20 s explore limit was reached' in why
    assert 'did not reach' not in why and s.clock <= 25.0


@pytest.mark.parametrize('stop, said', [
    (lambda s: setattr(s, 'halt', 'no heartbeat'), 'no heartbeat'),
    (lambda s: setattr(s, 'silent', True), 'the head camera sends no picture'),
    (lambda s: setattr(s.gh, 'is_cancel_requested', True), 'canceled'),
    (lambda s: setattr(s.workspace_bounds, 'ready', lambda: (None, 'the map moved')),
     'the map moved')])
def test_a_halt_a_cancel_or_a_lost_workspace_stops_it_where_it_is(stop, said):
    """After the walk in which it happens there is no other."""
    s = Skill(frames=[frame(5.0, 3.0, 0.0, 0.05, 'here')])
    walk = s._walk_to
    s._walk_to = lambda *a, **k: (walk(*a, **k), stop(s))[0]
    sighting, why = s.find()
    assert sighting is None and said in why and len(s.walked) == 1
    assert not s.stale


def test_nothing_walks_while_the_head_camera_is_silent():
    """An object not found without a picture is no reason to walk to where it was seen."""
    s = Skill(frames=[frame(5.0, 3.0, 0.0, 0.05, 'here')])
    s.silent = True
    sighting, why = s.find()
    assert sighting is None and 'the head camera sends no picture' in why
    assert not s.walked and not s.stale


def test_a_place_nav2_does_not_reach_is_not_called_empty():
    """Failing to get to a remembered place marks nothing stale, and is not tried again."""
    s = Skill(frames=[frame(5.0, 3.0, 0.0, 0.05, 'far')])
    s.blocked = ((5.0, 3.0),)
    why = s.find()[1]
    assert not s.stale and (5.0, 3.0, 0.0) not in s.walked
    assert 'Nav2 did not reach' in why


@pytest.mark.parametrize('frames', [(), [frame(5.0, 3.0, 0.0, 0.05, 'far')]])
def test_an_arm_over_a_table_ends_the_search_at_the_first_walk(frames):
    """No other place can be walked to either: the search says to step away and tries no more."""
    s = Skill(frames=frames)
    s.arms = 'an arm is over something mapped: step away from it first'
    sighting, why = s.find()
    assert sighting is None and s.arms in why
    assert s.sent == 1 and not s.walked and not s.stale


def test_a_memory_that_records_nothing_ends_it():
    """Without recorded frames nothing would ever count as observed."""
    s = Skill()
    s.recording = False
    assert 'recorded nothing at 3 viewpoints' in s.find()[1] and len(s.walked) == 3


@pytest.mark.parametrize('held, moved', [(['left'], ['right']), (['left', 'right'], None)])
def test_a_search_walks_with_what_the_hands_hold(held, moved):
    """Only an empty hand goes to 'prep'; one that holds something stays where it is."""
    s = Skill()
    s.held, s.moved = dict.fromkeys(held, 'bottle'), None
    s.find()
    assert s.walked and s.moved == moved


def test_the_goals_explore_timeout_wins_over_the_default():
    """0 means the node's default."""
    s = Skill()
    assert s.explore_limit(s.gh.request) is None
    s.gh.request.explore_timeout.sec = 45
    assert s.explore_limit(s.gh.request) == 45.0


@pytest.mark.parametrize('limit, left, timeout', [(12.0, 600.0, 12.0), (500.0, 30.0, 30.0)])
def test_a_walk_is_canceled_at_the_first_limit(limit, left, timeout):
    """The Nav2 goal gets the caller's limit as its timeout, or the skill's deadline if sooner."""
    s = Skill()
    s.goal_end, sent = left, []
    s.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))
    s.arm_halt_reason = lambda: None
    s._navigate_cli = SimpleNamespace(wait_for_server=lambda timeout_sec: True)
    s.drive_sign = SimpleNamespace(sign=None)
    s._send_action = lambda *_a, result_timeout, **_k: sent.append(result_timeout)
    assert NavigateSkill._walk_to(s, 1.0, 2.0, 0.0, s.run, s.gh, limit=limit) is not None
    assert sent == [timeout]


@pytest.mark.parametrize('boxed, by_name', [
    (Boxed([0, 0, 9, 9]), None), (Boxed([0, 0, 9, 9], True), True),
    (Boxed([0, 0, 9, 9], True, True), True)])
def test_a_head_look_remembers_the_object_and_how_it_was_picked(boxed, by_name):
    """Any object of the name ends the search; the best of several does not say which is meant."""
    cloud, scene, seen_from, written = object(), object(), object(), []
    asked = []
    node = SimpleNamespace(
        head_frame=lambda: 'frame',
        find_box=lambda *a, **k: asked.append((a, k)) or (boxed, None),
        head_sighting=lambda *_a: (cloud, scene, None, seen_from, ['left']),
        remember_seen=lambda *a, **k: written.append((a, k)) or 'entry')
    found = FindObject._head_look(node, 'cube', None, None)
    assert asked == [(('cube', 'frame', None), {'any_one': True})]
    assert written == [(('cube', cloud, 'head', scene, seen_from),
                        {'by_name': by_name, 'doubted': boxed.several, 'cut': True})]
    assert found.obj_cloud is cloud and found.seen_from is seen_from and found.entry == 'entry'


def test_a_head_look_without_a_frame_or_a_box_sees_nothing():
    """Nothing is remembered then."""
    node = SimpleNamespace(
        head_frame=lambda: None, find_box=lambda *_a, **_k: (None, 'no cube'),
        get_logger=lambda: SimpleNamespace(info=lambda _m: None))
    assert FindObject._head_look(node, 'cube', None, None) is None
    node.head_frame = lambda: 'frame'
    assert FindObject._head_look(node, 'cube', None, None) is None

"""
Find a named object: look, go where it was seen before, else explore until it is seen.

FindObject is a mixin of SkillsNode. find_object() is the one search every skill uses:

1. look from here (unless the caller has): the head camera, or the skills' own memory when
   it can aim a hand camera at the object;
2. walk to where golem_object_memory's frames resemble the object and look there. Frames of
   a place where it was not found are marked stale for it;
3. explore (golem_skills.exploration): walk from viewpoint to viewpoint until the head camera
   has seen all reachable space, looking at each, and asking the memory again after each for
   what it recorded on the way.

It ends with the object in the head camera's view, or with why not: everything reachable was
observed, or what stopped it. Only the head camera looks after a walk; the caller's own look
uses the hands. The arms go to 'prep' before the first walk and stay where the search ends.

SAFETY: it drives only inside a workspace polygon the operator has confirmed (golem_slam's
workspace node), checked before each walk; without one it does not walk. Each walk is one Nav2
goal, canceled on the server when the skill is canceled, its deadline passes or the safety
heartbeat is lost. The step skill's slot is held during each walk, so no /skill/step drives
the base at the same time. A hand that holds something is not walked around: it refuses.
"""

from dataclasses import dataclass
import math
import threading
from typing import Optional

from custom_ros_messages.srv import MarkMemoryStale
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.qos import DurabilityPolicy, QoSProfile

from .frontier_explore import Grid, grid_of
from .hand_look import Found
from .navigate import LOOK_AGAIN_SEC, ARRIVAL_LOOKS, same_view, viewpoints
from .step import MAP_FRAME
from ..exploration import Explorer
from ..robots import ARMS
from ..workspace_bounds import WorkspaceBounds

OBSERVED_TOPIC = '/object_memory/observed'
STALE_SERVICE = '/object_memory/mark_stale'
# s of robot time for a frame taken at a viewpoint to be indexed and published: the memory
# captures every 2 s
OBSERVED_WAIT_SEC = 8.0
# s of robot time to wait for the marks
STALE_WAIT_SEC = 2.0
# viewpoints in a row the memory may record nothing at
MAX_UNRECORDED = 3
# rad, half the head image's width, until its camera_info has come
HALF_VIEW = 0.6


@dataclass
class ObjectSighting:
    """Hold where an object was found and how."""

    # (x, y, z) m in `frame`, and the s of robot time it was seen
    point: tuple
    frame: str
    stamp: float
    # (x, y, yaw) in map the robot looks from, or None when it is not known
    robot_pose: Optional[tuple]
    # 'view' from where the robot stood, 'hint' for a hand camera to aim at (not looked
    # yet), 'memory' or 'explore' after a walk
    how: str
    # hand_look.Found with the head camera's clouds; None for a 'hint'
    found: Optional[Found]


class _Search:
    """Count what one search did, for its result and the log."""

    def __init__(self, now):
        """Start the clock (`now`: a callable, s of robot time)."""
        self._now, self._start = now, now()
        self.walked, self.explored, self.remembered = 0.0, 0, 0
        self._last = None

    def on_walk(self, feedback_msg):
        """Add the way since the last Nav2 feedback of this walk."""
        p = feedback_msg.feedback.current_pose.pose.position
        if self._last is not None:
            self.walked += math.hypot(p.x - self._last[0], p.y - self._last[1])
        self._last = (p.x, p.y)

    def new_walk(self):
        """Begin another walk."""
        self._last = None

    def seconds(self):
        """Return the s of robot time since the start."""
        return self._now() - self._start

    def text(self, share=None):
        """Return what was done in one phrase; `share`: of the reachable space observed."""
        seen = '' if share is None else f', {100 * share:.0f}% of the reachable space observed'
        return (f'{self.seconds():.0f} s, {self.walked:.1f} m walked, {self.remembered} '
                f'remembered and {self.explored} new viewpoint(s){seen}')


class FindObject:
    """Provide find_object() to the skills that need an object in view."""

    def _find_init(self):
        """Declare the parameter; subscribe to the workspace and the observed cells."""
        self.declare_parameter('explore_timeout', 600.0, ParameterDescriptor(
            description=('s of robot time a search explores at most when the goal sets no '
                         'explore_timeout; read per goal')))
        self.workspace_bounds = WorkspaceBounds(self, self._cb_group)
        self._observed = None
        self.create_subscription(
            OccupancyGrid, OBSERVED_TOPIC, self._on_observed,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self._cb_group)
        self._stale_cli = self.create_client(MarkMemoryStale, STALE_SERVICE,
                                             callback_group=self._cb_group)

    def _on_observed(self, msg):
        """Keep the memory's newest grid of observed cells."""
        self._observed = grid_of(msg)

    def inside_workspace(self, x, y, yaw, start=None):
        """Return (ok, why): see WorkspaceBounds.inside_workspace."""
        return self.workspace_bounds.inside_workspace(x, y, yaw, start)

    def explore_limit(self, request):
        """Return the goal's explore_timeout in s, or None for the node's default."""
        given = request.explore_timeout.sec + request.explore_timeout.nanosec * 1e-9
        return given if given > 0.0 else None

    def find_object(self, obj, run, gh, explore_timeout=None, looked=False):
        """
        Search for `obj`; return (ObjectSighting, None), or (None, why it was not found).

        `explore_timeout`: s spent exploring at most, None for the parameter; the goal's
        own deadline ends it sooner. `looked`: the caller has just looked from here with
        every camera, so walking comes first and a hint does not count.
        """
        if not looked:
            hint, _ = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
            if hint is not None:
                return self._sighting(hint, 'hint', None), None
            found = self._head_look(obj, run, gh)
            if found is not None:
                return self._sighting(found.entry, 'view', found), None
        for arm in ARMS:
            held = self.object_memory.held_by(arm)
            if held is not None:
                return None, f'not searching: the {arm} hand holds {held!r}'
        why = self._search_refusal()
        if why:
            return None, f'not searching: {why}'
        if explore_timeout is None:
            explore_timeout = float(self.get_parameter('explore_timeout').value)
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return None, "move to 'prep' before the search failed"
        search = _Search(self.robot_now)
        sighting, why = self._search(obj, run, gh, explore_timeout, search)
        self.get_logger().info(f'find: {obj!r} '
                               + (f'found ({sighting.how})' if sighting else 'NOT found')
                               + f' after {search.text()}')
        if sighting is None:
            why = f'{obj!r} not found: {why} (the head camera only looked)'
        return sighting, why

    def _search_refusal(self):
        """Return why the robot may not walk now, or None."""
        halt = self.arm_halt_reason()
        if halt is not None:
            return halt
        workspace, why = self.workspace_bounds.ready()
        if workspace is None:
            return why
        here, why = self._step_base_pose(MAP_FRAME)
        if here is None:
            return f'no map pose: {why}'
        ok, why = workspace.fits(*here[0])
        return None if ok else f'the robot is not inside the workspace: {why}'

    def _stopped(self, run, gh):
        """Return why the search must end now, or None."""
        if gh.is_cancel_requested:
            return 'canceled'
        if run.remaining() <= 0.0:
            return "the goal's own timeout ended the search"
        return self._search_refusal()

    def _search(self, obj, run, gh, explore_timeout, search):
        """Run steps 2 and 3; return (ObjectSighting, None) or (None, why)."""
        looked = [self._step_base_pose(MAP_FRAME)[0][0]]
        budget = max(1, int(self.get_parameter('memory_max_views').value))
        left, skipped, explorer, end, unrecorded = budget, [], None, None, 0
        while True:
            why = self._stopped(run, gh)
            if why is None and end is not None and self.robot_now() >= end:
                why = f'the {explore_timeout:.0f} s explore limit was reached'
            if why:
                return None, self._ended(why, search, explorer, skipped)
            frames, why = self._retrieve_frames(obj, run, gh)
            if why:
                return None, self._ended(why, search, explorer, skipped)
            view = self._remembered_view(frames, looked, skipped) if left > 0 else None
            if view is not None:
                left -= 1
                search.remembered += 1
                sighting = self._look_from(view, 'memory', obj, run, gh, search)
                if sighting is not None:
                    return sighting, None
                if self._stopped(run, gh) is None:
                    self._mark_stale(obj, [f.memory_id for f in frames
                                           if same_view(f.pose, view)])
                looked.append(view)
                continue
            if explorer is None:
                explorer = Explorer(self.workspace_bounds.ready()[0] or self._no_workspace(),
                                    self._half_view())
                end = self.robot_now() + explore_timeout
                self.get_logger().info(
                    f'find: exploring for {obj!r}, at most {explore_timeout:.0f} s'
                    + (f'; the goal has only {run.remaining():.0f} s left'
                       if run.remaining() < explore_timeout else ''))
            point, why = self._next_viewpoint(explorer, frames)
            if why:
                return None, self._ended(why, search, explorer, skipped)
            search.explored += 1
            pose = (point.x, point.y, point.yaw)
            self.get_logger().info(
                f'find: viewpoint {search.explored} at ({point.x:.2f}, {point.y:.2f}, '
                f'{math.degrees(point.yaw):.0f} deg) should show {point.gain:.1f} m2 more; '
                + search.text(explorer.share))
            arrived = self.robot_now()
            sighting = self._look_from(pose, 'explore', obj, run, gh, search,
                                       failed=lambda: explorer.failed(point))
            if sighting is not None:
                return sighting, None
            looked.append(pose)
            if explorer.failures and explorer._failed[-1] == (point.x, point.y):
                continue
            if self._wait_observed(arrived, run, gh):
                unrecorded = 0
            else:
                unrecorded += 1
                if unrecorded >= MAX_UNRECORDED:
                    return None, self._ended(
                        f'the memory recorded nothing at {unrecorded} viewpoints in a row',
                        search, explorer, skipped)
            explorer.tried(point, self._observed_grid())
            # a frame recorded on the way may show it: allow one more remembered view
            left = min(budget, left + 1)

    @staticmethod
    def _no_workspace():
        """Refuse to explore when the workspace went away since it was checked."""
        raise RuntimeError('the workspace is no longer confirmed')

    def _ended(self, why, search, explorer, skipped):
        """Return the failure's text: why the search ended, what it did and left out."""
        text = f'{why}; {search.text(None if explorer is None else explorer.share)}'
        if explorer is not None and explorer.given_up >= 0.1:
            text += f'; {explorer.given_up:.1f} m2 could not be seen'
        if explorer is not None and explorer.failures:
            text += f'; Nav2 did not reach {explorer.failures} viewpoint(s)'
        if skipped:
            text += '; remembered but outside the workspace: ' + ', '.join(
                f'({x:.2f}, {y:.2f})' for x, y, _ in skipped)
        return text

    def _remembered_view(self, frames, looked, skipped):
        """Return the best remembered pose to look from, or None; `skipped` gains those outside."""
        workspace, _ = self.workspace_bounds.ready()
        if workspace is None:
            return None
        hits = [(f.pose, f.score) for f in frames]
        least = float(self.get_parameter('memory_min_score').value)
        for pose, _ in viewpoints(hits, looked + skipped, least, len(hits) or 1):
            if workspace.fits(*pose)[0]:
                return pose
            skipped.append(pose)
        return None

    def _look_from(self, pose, how, obj, run, gh, search, failed=None):
        """
        Walk to `pose` (x, y, yaw in map), settle and look; return an ObjectSighting or None.

        `failed` is called when Nav2 did not get there. The step slot is held meanwhile.
        """
        if not self._step_slot.acquire(False):
            self.get_logger().warn('find: a /skill/step is running; not walking')
            if failed:
                failed()
            return None
        try:
            search.new_walk()
            why = self._walk_to(*pose, run, gh, feedback_cb=search.on_walk)
            if why is not None:
                self.get_logger().warn(f'find: ({pose[0]:.2f}, {pose[1]:.2f}) not reached: {why}')
                if failed:
                    failed()
                return None
            self._settle_after_walk(run, gh)
        finally:
            self._step_slot.release()
        for look in range(ARRIVAL_LOOKS):
            if look:
                self._sleep_robot(LOOK_AGAIN_SEC, threading.Event())
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None
            found = self._head_look(obj, run, gh)
            if found is not None:
                return self._sighting(found.entry, how, found)
        return None

    def _head_look(self, obj, run, gh):
        """Look for `obj` with the head camera; remember and return it as Found, or None."""
        cloud, scene, err = self.detect_object_cloud(obj, run, gh)
        if err is not None:
            self.get_logger().info(f'find: {obj!r} not in view: {err}')
            return None
        return Found(cloud, scene, 'head', None, self.remember_seen(obj, cloud, 'head', scene))

    def _sighting(self, entry, how, found):
        """Return the ObjectSighting of a target_memory Entry, seen from where the robot is."""
        here, _ = self._step_base_pose(MAP_FRAME)
        return ObjectSighting(entry.point, entry.frame, entry.stamp,
                              None if here is None else here[0], how, found)

    def _half_view(self):
        """Return half the head image's width as an angle (rad)."""
        info = self.latest_caminfo()
        if info is None or not info.k[0]:
            return HALF_VIEW
        return math.atan(0.5 * info.width / info.k[0])

    def _observed_grid(self):
        """Return the observed cells, or a grid of none."""
        import numpy as np
        return self._observed or Grid(np.zeros((0, 0), dtype=np.int16), 0.1, (0.0, 0.0), 0.0)

    def _next_viewpoint(self, explorer, frames):
        """Return (Viewpoint, None), or (None, why exploring ends)."""
        with self._frontier_lock:
            grid, costmap = self._frontier_grids['map'], self._frontier_grids['costmap']
        here, why = self._step_base_pose(MAP_FRAME)
        if grid is None or costmap is None or here is None:
            return None, f'no {"map pose: " + str(why) if here is None else "/map or costmap"}'
        try:
            point = explorer.next_viewpoint(grid, costmap, self._observed_grid(), here[0],
                                            [(f.pose, f.score) for f in frames])
        except ValueError as error:
            return None, str(error)
        if point is not None:
            return point, None
        return None, ('no viewpoint is left that Nav2 reaches' if explorer.failures else
                      'everything reachable in the workspace has been observed')

    def _wait_observed(self, since, run, gh):
        """Wait for a recorded frame newer than `since` (s of robot time); return if it came."""
        end = self.robot_now() + OBSERVED_WAIT_SEC
        while self.robot_now() < end and run.remaining() > 0.0 and not gh.is_cancel_requested:
            if self._observed is not None and self._observed.stamp > since:
                return True
            self._sleep_robot(0.1, threading.Event())
        return False

    def _mark_stale(self, obj, memory_ids):
        """Tell the memory that `obj` is no longer where these frames were taken."""
        if not memory_ids or not self._stale_cli.service_is_ready():
            return
        done = threading.Event()
        future = self._stale_cli.call_async(
            MarkMemoryStale.Request(query=obj, memory_ids=list(memory_ids)))
        future.add_done_callback(lambda _: done.set())
        self._sleep_robot(STALE_WAIT_SEC, done)
        if done.is_set():
            self.get_logger().info(f'find: {future.result().message}')

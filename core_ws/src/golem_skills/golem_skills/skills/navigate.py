"""
Walk to where a named object was seen (/skill/navigate), and bring it into view for a pick.

NavigateSkill is a mixin of SkillsNode. An object the head camera sees needs no walk.
Otherwise golem_object_memory's /skill/retrieve_memory ranks the remembered head-camera
frames against the object's name; a hit is the pose the robot stood at when it took the
frame (map frame), not the object's. The robot goes to the best of them through Nav2 and
looks again: only a detection on arrival counts as found, because the retrieval always
has a best frame, whether or not the object is in it, and the object may have moved.

Grasp and pick_place walk the same way when the object is not found where the robot stands
and the node's `memory_navigate` parameter is true (default false: neither walks).

SAFETY: the walk is one Nav2 goal at a time, canceled on the server when the skill is
canceled, its deadline passes or the safety heartbeat is lost (_send_action's halt_check).
It holds the step skill's slot, so no /skill/step drives the base at the same time.
"""

import math
import threading

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionClient

from custom_ros_messages.action import SkillNavigate, SkillRetrieveMemory

from ..actions.execution import MotionRun
from .step import MAP_FRAME, NAV_ACCEPT_SEC, NAVIGATE_ACTION, is_still, wrap_angle


RETRIEVE_ACTION = '/skill/retrieve_memory'
# s of steady time to wait for the memory's and Nav2's action servers
SERVER_WAIT_SEC = 2.0
# s of robot time one retrieval may take (one text embedding and an index search)
RETRIEVE_TIMEOUT_SEC = 20.0
# frames asked of the memory: consecutive captures from one spot fill the first ranks,
# so many more than the poses visited
RETRIEVE_TOP_K = 50
# m and rad: hits this close to a pose already looked from show the same view
SAME_VIEW_M = 0.5
SAME_VIEW_RAD = 0.6
# s of robot time one walk may take
WALK_TIMEOUT_SEC = 120.0
# looks on arrival: the box and the mask come from two frames, so a swaying base can lose one
ARRIVAL_LOOKS = 2
# s of robot time between two looks from one pose
LOOK_AGAIN_SEC = 0.5
# s of robot time between the poses the settle is judged on
SETTLE_POLL_SEC = 0.1


def view_distance(a, b):
    """Return how far apart two poses (x, y, yaw) look from: 1 at the edge of 'the same view'."""
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) / SAME_VIEW_M,
               abs(wrap_angle(a[2] - b[2])) / SAME_VIEW_RAD)


def same_view(a, b):
    """Return whether two poses (x, y, yaw) show the same view."""
    return view_distance(a, b) < 1.0


def viewpoints(hits, looked_from, min_score, limit):
    """
    Return the poses to visit, best first: [((x, y, yaw), score), ...].

    `hits`: ((x, y, yaw), score) in rank order; `looked_from`: the poses (x, y, yaw) the
    object was already looked for from. A hit under `min_score`, or showing the same view
    (SAME_VIEW_M and SAME_VIEW_RAD) as one of those or as a better hit, is dropped. The
    pose returned for a view is its hits' most central one, not its best-scored one: a frame
    taken in a turn can show the object at the image's edge, which Nav2's goal tolerance loses.
    """
    hits = [(p, s) for p, s in hits if s >= min_score and all(math.isfinite(v) for v in p)]
    seen, out = list(looked_from), []
    for pose, score in hits:
        if len(out) >= limit:
            break
        if any(same_view(pose, p) for p in seen):
            continue
        group = [p for p, _ in hits if same_view(p, pose)
                 and not any(same_view(p, q) for q in seen)]
        seen.append(pose)
        # rounded, so that a tie goes to the better hit
        middle = min(group, key=lambda p: round(sum(view_distance(p, q) for q in group), 6))
        out.append((middle, score))
    return out


class NavigateSkill:
    """Provide /skill/navigate's execute callback, and the walk to a remembered object."""

    def _navigate_init(self):
        """Declare the parameters and create the memory's and Nav2's action clients."""
        self.declare_parameter('memory_navigate', False, ParameterDescriptor(
            description=('true: /skill/grasp and /skill/pick_place walk to where '
                         'golem_object_memory saw an object they do not find where the robot '
                         'stands; read per goal')))
        self.declare_parameter('memory_min_score', 0.025, ParameterDescriptor(
            description=('the least retrieval score (SigLIP cosine) of a frame worth walking '
                         'to; read per goal (in the Blocks sim frames showing the named block '
                         'scored 0.037-0.054, the others at most 0.017)')))
        self.declare_parameter('memory_max_views', 3, ParameterDescriptor(
            description='remembered poses one goal visits at most; read per goal'))
        self._retrieve_cli = ActionClient(self, SkillRetrieveMemory, RETRIEVE_ACTION,
                                          callback_group=self._cb_group)
        self._navigate_cli = ActionClient(self, NavigateToPose, NAVIGATE_ACTION,
                                          callback_group=self._cb_group)

    def memory_navigate_on(self):
        """Return whether grasp and pick_place may walk to a remembered object."""
        return bool(self.get_parameter('memory_navigate').value)

    def _exec_navigate(self, gh):
        """Walk until the head camera sees goal.target_object; succeed only once it does."""
        from .grasp_detection import perception_name
        run = MotionRun(self, gh, SkillNavigate, 'navigate')
        if not gh.request.target_object.strip():
            return run.abort('empty target_object')
        obj = perception_name(gh.request.target_object)
        if not run.phase('planning', 0.0):
            return run.result
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return run.abort("move to 'prep' before looking failed")
        if self._head_sees(obj, run, gh):
            return run.succeed(f'{obj!r} is in view; no walk needed')
        where, err = self.walk_to_remembered(obj, run, gh)
        if err:
            return run.abort(err)
        return run.succeed(f'{obj!r} is in view from the remembered pose {where}')

    def _head_sees(self, obj, run, gh):
        """Look for `obj` with the head camera; remember it and return True when it is there."""
        cloud, scene, err = self.detect_object_cloud(obj, run, gh)
        if err is not None:
            self.get_logger().info(f'navigate: {obj!r} not in view: {err}')
            return False
        self.remember_seen(obj, cloud, 'head', scene)
        return True

    def bring_into_view(self, obj, run, gh):
        """
        Walk to a remembered view of `obj` unless it is at hand; return None or why it failed.

        At hand: the skills' own memory can aim a hand camera at it from here, or the head
        camera sees it. Does nothing with `memory_navigate` off.
        """
        if not self.memory_navigate_on():
            return None
        hint, _ = self.object_memory.hint(obj, self.robot_now(), self.pelvis_in_world())
        if hint is not None or self._head_sees(obj, run, gh):
            return None
        return self.walk_to_remembered(obj, run, gh)[1]

    def walk_to_remembered(self, obj, run, gh):
        """
        Walk to the poses `obj` was seen from until the head camera sees it.

        Return (text of the pose, None), or (None, why). The caller has looked for it
        from where the robot stands. The arms go to 'prep' before the first walk.
        """
        if not self._step_slot.acquire(False):
            return None, 'a /skill/step is running: it drives the base'
        try:
            return self._walk_to_remembered(obj, run, gh)
        finally:
            self._step_slot.release()

    def _walk_to_remembered(self, obj, run, gh):
        """Run walk_to_remembered's body, the step slot held."""
        here, why = self._step_base_pose(MAP_FRAME)
        if here is None:
            return None, f'no map pose: {why}'
        hits, err = self._retrieve(obj, run, gh)
        if err:
            return None, err
        min_score = float(self.get_parameter('memory_min_score').value)
        views = viewpoints(hits, [here[0]], min_score,
                           max(1, int(self.get_parameter('memory_max_views').value)))
        if not views:
            best = max((s for _, s in hits), default=float('nan'))
            return None, (f'the memory has no other view of {obj!r} worth a walk '
                          f'({len(hits)} frames, best score {best:.3f}, least '
                          f'{min_score:.3f})')
        if not self.goto_posture('prep', self.robot.prep_posture, outer_gh=gh):
            return None, "move to 'prep' before the walk failed"
        failed = []
        for (x, y, yaw), score in views:
            where = f'({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)'
            if gh.is_cancel_requested or run.remaining() <= 0.0:
                return None, 'canceled or timed out on the way to a remembered view'
            self.get_logger().info(
                f'navigate: {obj!r} may have been seen from map {where}, score {score:.3f}')
            err = self._walk_to(x, y, yaw, run, gh)
            if err is None:
                self._settle_after_walk(run, gh)
                for look in range(ARRIVAL_LOOKS):
                    if look:
                        self._sleep_robot(LOOK_AGAIN_SEC, threading.Event())
                    if self._head_sees(obj, run, gh):
                        return where, None
            halt = self.arm_halt_reason()
            if halt is not None:
                return None, halt
            failed.append(f'{where}: {err or "not in view there"}')
        return None, (f'{obj!r} not found from {len(views)} remembered view(s): '
                      + '; '.join(failed))

    def _settle_after_walk(self, run, gh):
        """
        Wait until the base is still, by the step skill's still test, or its longest wait.

        Nav2 succeeds while the legs still carry the base on; a detection boxes the object
        in one frame and masks it in a later one, which a moving base puts elsewhere.
        """
        cfg = self._step_config()
        start, samples = self.robot_now(), []
        while (self.robot_now() - start < cfg.still_max_wait and run.remaining() > 0.0
               and not gh.is_cancel_requested):
            got, _ = self._step_base_pose()
            if got is not None:
                samples.append((self.robot_now(), *got[0]))
                if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                    return
            self._sleep_robot(SETTLE_POLL_SEC, threading.Event())

    def _retrieve(self, obj, run, gh):
        """Ask the memory for frames of `obj`: (((x, y, yaw), score) best first, None or why)."""
        if not self._retrieve_cli.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            return None, f'{RETRIEVE_ACTION} is not available (is golem_object_memory running?)'
        response = self._send_action(
            self._retrieve_cli, SkillRetrieveMemory.Goal(query=obj, top_k=RETRIEVE_TOP_K),
            result_timeout=min(RETRIEVE_TIMEOUT_SEC, run.remaining()), outer_gh=gh)
        if response is None:
            return None, 'the memory retrieval was rejected or did not finish'
        r = response.result
        if not r.success:
            return None, f'memory: {r.message}'
        return [((p.x, p.y, p.theta), float(s)) for p, s in zip(r.robot_poses, r.scores)], None

    def _walk_to(self, x, y, yaw, run, gh):
        """Send one Nav2 goal to (x m, y m, yaw rad) in map; return None once there, else why."""
        if not self._navigate_cli.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            return f'Nav2 {NAVIGATE_ACTION} is not available'
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        response = self._send_action(
            self._navigate_cli, goal, accept_timeout=NAV_ACCEPT_SEC,
            result_timeout=min(WALK_TIMEOUT_SEC, run.remaining()), outer_gh=gh,
            halt_check=self.arm_halt_reason)
        if response is None:
            return 'the Nav2 goal was rejected or did not finish'
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            return f'the Nav2 goal ended with status {response.status}'
        return None

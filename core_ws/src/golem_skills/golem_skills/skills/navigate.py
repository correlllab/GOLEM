"""
Walk until a named object is in view (/skill/navigate), and the walks of a search.

NavigateSkill is a mixin of SkillsNode. An object the head camera sees needs no walk;
otherwise find_object (find_object.py) searches for it, and this module gives it its parts:
golem_object_memory's /skill/retrieve_memory ranks the remembered head-camera frames against
the object's name, a hit being the pose the robot stood at when it took the frame (map
frame), not the object's; viewpoints() picks the poses worth a walk, and _walk_to() goes
there through Nav2. Only a detection on arrival counts as found, because the retrieval
always has a best frame, whether or not the object is in it, and the object may have moved.

Grasp searches the same way when the object is not found where the robot stands and the
node's `memory_navigate` parameter is true (default false: it does not walk).

SAFETY: a walk is one Nav2 goal at a time, canceled on the server when the skill is
canceled, its deadline passes or the safety heartbeat is lost (_send_action's halt_check).
"""

from collections import namedtuple
import math
import threading

from action_msgs.msg import GoalStatus
from golem_slam.drive_sign import DriveSign
from nav2_msgs.action import NavigateToPose
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionClient

from custom_ros_messages.action import SkillNavigate, SkillRetrieveMemory
from golem_control.model.profile import load_profile

from ..actions.execution import MotionRun
from ..base import GRASP_POSE_WAIT_SEC
from ..grasp_synthesis.common import robust_extents
from ..robots import ARMS
from .step import MAP_FRAME, is_still, wrap_angle


RETRIEVE_ACTION = '/skill/retrieve_memory'
NAVIGATE_ACTION = '/navigate_to_pose'
# s of steady time a Nav2 goal may take to be accepted
NAV_ACCEPT_SEC = 10.0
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

# rad: how far each arm joint may be from golem_control's 'home' for a walk. With the hands at
# home as arms_at judges them, no link from the shoulder to the wrist then stands more than
# 1 mm outside the H1-2's outline (golem_slam's nav2.yaml), which leaves the elbow 41 mm; at
# 0.15 rad it is 10 mm. Sag and tracking error have to fit in too: unmeasured on the real H1-2.
HOME_JOINT_TOL = 0.12
# rad: the farthest a joint may be off 'home' for the arms to go by walk_unwind. A grasp leaves
# up to 1.3; past this the elbow is bent the other way, and the posture can end at a joint limit
UNWIND_MAX = 2.0

# one frame of the visual memory: where the robot stood (x m, y m, yaw rad, map), how well it
# matches the query, and its id
RememberedFrame = namedtuple('RememberedFrame', 'pose score memory_id')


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


def place_text(cloud):
    """Return where an object's `cloud` ((N, 3) m, pelvis frame) lies and its size, in words."""
    x, y, z = cloud.mean(axis=0)
    lo, hi = robust_extents(cloud)
    size = ' x '.join(f'{100 * v:.0f}' for v in hi - lo)
    return (f'detected at pelvis ({x:.2f}, {y:.2f}, {z:.2f}) m, {size} cm large as seen: '
            'if that does not fit it, something else was taken for it')


class NavigateSkill:
    """Provide /skill/navigate's execute callback, and the parts of a search that walk."""

    def _navigate_init(self):
        """Declare the parameters and create the memory's and Nav2's action clients."""
        self.declare_parameter('memory_navigate', False, ParameterDescriptor(
            description=('true: /skill/grasp searches for an object it does '
                         'not find where the robot stands: it walks to where '
                         'golem_object_memory saw it, then explores; read per goal')))
        self.declare_parameter('memory_min_score', 0.025, ParameterDescriptor(
            description=('the least retrieval score (SigLIP cosine) of a frame worth walking '
                         'to; read per goal (in the Blocks sim frames showing the named block '
                         'scored 0.037-0.054, the others at most 0.017)')))
        self.declare_parameter('memory_max_views', 3, ParameterDescriptor(
            description='remembered poses one search visits before it explores; read per goal'))
        self._retrieve_cli = ActionClient(self, SkillRetrieveMemory, RETRIEVE_ACTION,
                                          callback_group=self._cb_group)
        self._navigate_cli = ActionClient(self, NavigateToPose, NAVIGATE_ACTION,
                                          callback_group=self._cb_group)
        self.drive_sign = DriveSign(self)

    def memory_navigate_on(self):
        """Return whether a grasp may walk to search for an object."""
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
        found = self._head_look(obj, run, gh)
        if found is not None:
            return run.succeed(f'{obj!r} is in view, {place_text(found.obj_cloud)}; '
                               'no walk needed')
        if not run.phase('navigating', 0.2):
            return run.result
        sighting, err = self.find_object(obj, run, gh, self.explore_limit(gh.request),
                                         looked=True)
        if err:
            return run.abort(err)
        x, y, yaw = sighting.robot_pose or (math.nan,) * 3
        return run.succeed(
            f'{obj!r} is in view from map ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg), '
            + ('where it was remembered' if sighting.how == 'memory' else 'found by exploring')
            + f', {place_text(sighting.found.obj_cloud)}')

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

    def _retrieve_frames(self, obj, run, gh):
        """
        Ask the memory for frames of `obj`; return ([RememberedFrame, ...] best first, None).

        (None, why) when the memory cannot be asked. No frames, as in a memory that is
        still empty, is an empty list.
        """
        if not self._retrieve_cli.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            return None, f'{RETRIEVE_ACTION} is not available (is golem_object_memory running?)'
        response = self._send_action(
            self._retrieve_cli, SkillRetrieveMemory.Goal(query=obj, top_k=RETRIEVE_TOP_K),
            result_timeout=min(RETRIEVE_TIMEOUT_SEC, run.remaining()), outer_gh=gh)
        if response is None:
            return None, 'the memory retrieval was rejected or did not finish'
        r = response.result
        if not r.success:
            self.get_logger().info(f'find: the memory gives no frames of {obj!r}: {r.message}')
            return [], None
        return [RememberedFrame((p.x, p.y, p.theta), float(s), i) for p, s, i in zip(
            r.robot_poses, r.scores, r.memory_ids)], None

    def arms_ready_to_walk(self, gh):
        """
        Bring the arms to the robot's walk_posture; return None, or why Nav2 may not drive.

        SAFETY: Nav2 keeps only its outline away from obstacles, and the outline covers the
        arms in this posture alone. A hand that holds something, or may (a silent gripper,
        or one neither open nor shut), is not moved: what it holds would stick out too.

        The arm controllers take hand poses only, so the hands can arrive with an elbow out;
        they then go by walk_unwind once, and the joints are measured again.
        """
        posture = self.robot.walk_posture
        if posture is None:
            return None
        halt = self.arm_halt_reason()
        if halt is not None:
            return halt
        for arm in ARMS:
            held = self.object_memory.held_by(arm)
            if held is not None:
                return f'the {arm} hand holds {held!r}'
            if not self._hand_empty(arm):
                return (f'the {arm} hand may hold something: its gripper reads neither open '
                        'nor shut; open it first')
        missed = "the arms did not reach 'home', where Nav2's outline covers them"
        if not self.arms_at(posture) and not self.goto_posture('home', posture, outer_gh=gh):
            return missed
        off, most = self._joints_off_home()
        if off and most <= UNWIND_MAX:
            self.get_logger().warn(f"the hands are at 'home', but not the joints ({off}); "
                                   'unwinding the arms')
            if not (self.goto_posture('unwind', self.robot.walk_unwind, outer_gh=gh)
                    and self.goto_posture('home', posture, outer_gh=gh)):
                return f'{missed}: the joints were off ({off}) and unwinding the arms failed'
            off, _ = self._joints_off_home()
        if off is None:
            return f'{missed}: the arm joints are not measured (/joint_states)'
        if off:
            return (f'{missed}: the hands are there, but not the joints ({off}), so an elbow '
                    'may stand outside it')
        return None

    def _joints_off_home(self):
        """
        Return which measured arm joints are off golem_control's 'home', and the most (rad).

        The joints are '' when all are home and None when they are not measured.

        SAFETY: the hands' poses leave each elbow free to stand out, past Nav2's outline. Only
        readings that arrive after this call count, so a silent /joint_states refuses the walk.
        """
        profile = load_profile(self.robot.name)
        names = profile.enabled_joints
        q = self.joint_positions_since(names, self.robot_now(), GRASP_POSE_WAIT_SEC)
        if q is None:
            return None, math.nan
        # not <=, so that a NaN reading counts as off
        off = {name: q[name] - home for name, home in zip(names, profile.named_configs['home'])
               if not abs(q[name] - home) <= HOME_JOINT_TOL}
        most = math.inf if any(map(math.isnan, off.values())) else max(map(abs, off.values()),
                                                                       default=0.0)
        return ', '.join(f'{name} by {rad:+.2f} rad' for name, rad in off.items()), most

    def _walk_to(self, x, y, yaw, run, gh, feedback_cb=None, limit=math.inf):
        """
        Send one Nav2 goal to (x m, y m, yaw rad) in map; return None once there, else why.

        It is canceled after `limit` s of robot time, if WALK_TIMEOUT_SEC or the skill's own
        deadline has not ended it before.
        """
        if not self._navigate_cli.wait_for_server(timeout_sec=SERVER_WAIT_SEC):
            return f'Nav2 {NAVIGATE_ACTION} is not available'
        why = self.arms_ready_to_walk(gh)
        if why is not None:
            return why
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        response = self._send_action(
            self._navigate_cli, goal, accept_timeout=NAV_ACCEPT_SEC,
            result_timeout=min(WALK_TIMEOUT_SEC, run.remaining(), limit), outer_gh=gh,
            halt_check=self.arm_halt_reason, feedback_cb=feedback_cb, sign=self.drive_sign.sign)
        if response is None:
            return 'the Nav2 goal was rejected or did not finish'
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            return (self.workspace_bounds.stopped()
                    or f'the Nav2 goal ended with status {response.status}')
        return None

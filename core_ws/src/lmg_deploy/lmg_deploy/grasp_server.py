"""Serve /grasp_frame_target for marl_deploy_node and publish /{left,right}_grasp_frame_pose.

The action and the topics are the interface every arm controller of the robot serves alike (golem_upper_ik's
frame_task_server when it runs, this node in the loco-manipulation game, never both); GraspFrameTarget.action's
comments are the contract.

Threads: the action server runs on a node and a multi-threaded executor of its own, on threads of their own, so a
goal's execute callback (which resolves its targets through TF, then waits for its end) never blocks the control
loop, nor, with at most GOALS_IN_FLIGHT of them, the cancels and goals that come in meanwhile: a further goal is refused.
marl_deploy_node's control tick owns the goals: step() starts the goal at the head of the queue, steps it, and ends
it; the execute callback publishes its feedback and ends its handle with the outcome. The queue and each goal's
outcome and errors are shared under one lock.

A goal's targets are each arm's grasp frame (grasp_goal.GRASP_FRAMES) in the pelvis frame, or in a world frame
resolved into the pelvis frame through TF once, when the goal is accepted; an arm whose header.frame_id is empty keeps
its command. STANCE_FRAME is one such frame, which publish_stance() broadcasts: a target given in it keeps its height
over the ground whatever the pelvis's height when it arrives, where one in the pelvis frame sinks with a crouched
pelvis. The goals run one at a time, in the order they came. A running goal moves the targeted arms' wrist goals
to put the grasp frames on their targets (grasp_goal.GraspFrames), succeeds once every targeted grasp frame has stayed
within the tolerance of its target as the controller keeps it for settle_s (robot time; the controller holds a goal's
height over the ground, so a target accepted in the pelvis frame moves in it as the pelvis rises and lowers), and
aborts at its timeout (robot time from its start; 0: the default); a cancel or the timeout stops the torso and both arms
where they are (MarlController.hold_joints). abort_all() aborts the running and the queued goals (a fault, a stale
/lowstate, the episode's restart). Without a planner ``plan`` is ignored and the policy moves directly, unchecked. The result's outcome
is REACHED on success, NOT_REACHED at the timeout, CANCELED on a cancel (running or queued) and FAILED for every other
abort (a goal refused or that cannot run, abort_all()).

With a planner (goal_planner.GoalPlanner) a goal gets its motion checked before it starts, on its own thread, once the
goals before it have ended: ``plan`` true asks for a planned path, false for a straight joint motion. A goal without a
clear motion fails with GoalPlanner's reason and the arms stay still; a cancel ends the wait. Its timeout runs from the
start of the motion. A direct goal out of reach goes as near as the planner found safe (Motion.aims) and ends
REACHED_APPROXIMATE once the arms have settled there; its feedback and message give the errors left to the goal itself, so
a caller sees whether only the hand's turn is off. A goal whose target depends on where the robot stands (planned, or in
a world frame and over TF_MAX_AGE_S old) is refused if the robot walked since the target was resolved or the search began.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from lmg_deploy.goal_planner import ANSWER_TIMEOUT_S, REFUSED_RETRY, GoalRefused, Motion, Snapshot
from lmg_deploy.grasp_goal import ARMS, GRASP_FRAMES, GoalJudge, GraspFrames, pose_error
from lmg_deploy.rotations import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    quat_unique,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

Result = GraspFrameTarget.Result  # every end sets its outcome: REACHED, NOT_REACHED, CANCELED or FAILED
GRASP_ACTION = "/grasp_frame_target"
GRASP_POSE_TOPICS = ("/left_grasp_frame_pose", "/right_grasp_frame_pose")
POSE_FRAME = "pelvis"      # the frame every target is held in and every pose is published in
# The TF frame of the controller's stance frame (MarlController.stance_frame), a child of the pelvis: where a goal is
# kept, so a target given in it keeps its height over the ground whatever the pelvis's height when it arrives.
STANCE_FRAME = "stance"
# goals that may run or wait at once; every one holds a thread of the server's until it ends
GOALS_IN_FLIGHT = 3
FEEDBACK_PERIOD_S = 0.04   # s of steady time between a waiting goal's feedback messages (25 Hz)
TF_WAIT_S = 1.0            # s of steady time a goal with a world-frame target listens to TF for its transforms
TF_MAX_AGE_S = 0.5         # s of robot time: a world-frame target whose newest transform is older is refused
START_TOL_RAD = 0.10       # rad: a motion whose start the arms have left by more is planned
MOTIONS_TRIED = 3          # again, this many times in all
WALKING = 0.03             # norm of (m/s, m/s, rad/s) over which the filtered velocity command counts as walking
MOTION_POLL_S = 0.005      # s of steady time between a waiting goal's looks at whether its motion may be found now
TF_POLL_S = 0.02           # s of steady time between TF lookups while waiting


class GoalError(Exception):
    """Signal a /grasp_frame_target goal that cannot run; its message says why."""


@dataclass
class _Goal:
    """Hold one accepted goal: its handle, its pelvis-frame grasp targets and what the control tick wrote back."""

    handle: object
    targets: dict                    # arm index -> (position m, quaternion wxyz), pelvis frame
    timeout_s: float                 # s of robot time from its start
    plan: bool = False               # a planned path, not a straight motion
    motion: Motion | None = None     # its checked motion, once it has one
    motions_tried: int = 0
    search_until: float | None = None   # monotonic s, when the search for its motion gives up; set as it begins
    # monotonic s, since when the robot must not have walked: the target's resolving from a world frame, else the start
    # of a planned goal's search; None: walking does not matter
    stands_since: float | None = None
    # arm index -> the goal's wrist pose in the frame of the nearer one the motion goes to (Motion.aims)
    beyond: dict = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    outcome: tuple | None = None     # (GraspFrameTarget.Result outcome constant, message)
    errors: list | None = None       # per arm (m, rad); (0, 0) for an arm without a target
    deadline: float | None = None    # s of robot time, set when it starts
    judge: GoalJudge | None = None
    near: GoalJudge | None = None    # judges the nearer pose of a goal with beyond


class GraspGoalServer:
    """Run /grasp_frame_target's action server on a thread of its own and its goals on the control tick."""

    def __init__(self, node: Node, kin, tolerance_m: float, tolerance_rad: float, settle_s: float,
                 default_timeout_s: float, ready, planner=None):
        """Start the action server on a node and executor of its own, beside node (the control node).

        kin: the control node's kinematics.ArmKinematics, GRASP_FRAMES among its extra frames, already updated.
        ready(): None when a goal may start, else why not (the node not engaged yet, latched, ...); called on the
        action server's thread, so it reads flags only. planner: the goal_planner.GoalPlanner every goal's motion comes
        from, or None. Raises ValueError when kin lacks the grasp frames.
        """
        self._node = node
        self._kin = kin
        self.frames = GraspFrames(kin)
        self._tolerance = (float(tolerance_m), float(tolerance_rad), float(settle_s))
        self._default_timeout_s = float(default_timeout_s)
        self._ready = ready
        self._planner = planner
        self._snapshot: Snapshot | None = None   # the control tick's last, for the goal at the head of the queue
        self._lock = threading.Lock()
        self._queue: deque[_Goal] = deque()
        self._active: _Goal | None = None
        self._in_flight = 0                      # execute callbacks under way
        self._walked_at = -np.inf                # monotonic s of the last control tick with a velocity command
        self._pose_pubs = tuple(node.create_publisher(PoseStamped, topic, 10) for topic in GRASP_POSE_TOPICS)
        self._tf_broadcaster = TransformBroadcaster(node)
        self._server_node = Node(f"{node.get_name()}_grasp", context=node.context, use_global_arguments=False,
                                 start_parameter_services=False)
        # reentrant on several threads: a goal's execute callback waits for its end while cancels and other goals
        # come in
        self._server = ActionServer(self._server_node, GraspFrameTarget, GRASP_ACTION,
                                    execute_callback=self._execute, goal_callback=lambda _: GoalResponse.ACCEPT,
                                    cancel_callback=lambda _: CancelResponse.ACCEPT,
                                    callback_group=ReentrantCallbackGroup())
        # SAFETY: one thread more than goals may hold, or no cancel is taken until one of them ends
        self._executor = MultiThreadedExecutor(num_threads=GOALS_IN_FLIGHT + 1, context=node.context)
        self._executor.add_node(self._server_node)
        self._thread = threading.Thread(target=self._executor.spin, name="grasp_frame_target", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        """Abort the goals, stop the action server's executor and destroy its node."""
        self.abort_all("marl_deploy_node is shutting down")
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self._server.destroy()
        self._server_node.destroy_node()

    # -- the action server's thread ---------------------------------------------

    def _execute(self, goal_handle):
        """Run one goal (_run), or refuse it when GOALS_IN_FLIGHT others run or wait; return its result."""
        with self._lock:
            self._in_flight += 1
            full = self._in_flight > GOALS_IN_FLIGHT
        try:
            if full:
                return self._end(goal_handle, Result.FAILED, f"{GOALS_IN_FLIGHT} goals already run or wait: cancel "
                                 "them, or send this one when they have ended")
            return self._run(goal_handle)
        finally:
            with self._lock:
                self._in_flight -= 1

    def _run(self, goal_handle):
        """Run one goal: refuse it or resolve its targets, queue it for the control tick, publish its feedback until
        the tick ends it, then end its handle; return its result."""
        try:
            refusal = self._ready()
            if refusal is not None:
                raise GoalError(refusal)
            resolving = time.monotonic()
            targets = self._targets(goal_handle.request)
        except GoalError as error:
            return self._end(goal_handle, Result.FAILED, str(error))
        timeout = goal_handle.request.timeout.sec + 1e-9 * goal_handle.request.timeout.nanosec
        goal = _Goal(goal_handle, targets, timeout if timeout > 0.0 else self._default_timeout_s,
                     plan=bool(goal_handle.request.plan))
        if {goal_handle.request.left.header.frame_id, goal_handle.request.right.header.frame_id} - {"", POSE_FRAME, STANCE_FRAME}:
            goal.stands_since = resolving
        self._node.get_logger().info("grasp frame target: " + "; ".join(
            f"{ARMS[arm]} to {np.round(pos, 3).tolist()} m" for arm, (pos, _) in targets.items())
            + f", timeout {goal.timeout_s:.1f} s")
        with self._lock:
            self._queue.append(goal)
        while not goal.done.wait(MOTION_POLL_S if self._planner is not None and goal.motion is None
                                 else FEEDBACK_PERIOD_S):
            self._find_motion(goal)
            with self._lock:
                errors = goal.errors
            if errors is not None:
                feedback = GraspFrameTarget.Feedback()
                (feedback.left_error_m, feedback.left_error_rad), (feedback.right_error_m, feedback.right_error_rad) \
                    = errors
                goal_handle.publish_feedback(feedback)
        return self._end(goal_handle, *goal.outcome)

    def _find_motion(self, goal: _Goal) -> None:
        """Get goal its checked motion if it is the next to start and has none; end it when it is refused."""
        with self._lock:
            snapshot, self_next = self._snapshot, bool(self._queue) and self._queue[0] is goal
            if self._planner is None or not self_next or goal.motion is not None or snapshot is None:
                return
        poses = snapshot.believed.copy()
        for arm, (pos, quat) in goal.targets.items():
            poses[arm] = self.frames.wrist_goal(arm, pos, quat)
        try:
            if goal.motions_tried >= MOTIONS_TRIED:
                raise GoalRefused("the arms kept moving while the motion was planned", retry=True)
            goal.motions_tried += 1
            if goal.search_until is None:
                now = time.monotonic()
                goal.search_until = now + ANSWER_TIMEOUT_S[goal.plan]
                if goal.plan and goal.stands_since is None:
                    goal.stands_since = now
            motion = self._planner.motion(poses, snapshot, goal.plan, goal.search_until, goal.done)
        except GoalRefused as error:
            with self._lock:
                if goal in self._queue:   # not canceled or aborted meanwhile
                    self._queue.remove(goal)
                    self._finish(goal, Result.FAILED, str(error))
            return
        with self._lock:
            goal.motion = motion

    def _end(self, goal_handle, outcome: int, message: str):
        """End goal_handle with outcome (a Result constant) and message; return its result.

        REACHED succeeds the goal, CANCELED marks it canceled, NOT_REACHED and FAILED abort it.
        """
        how = {Result.REACHED: "succeed", Result.CANCELED: "canceled"}.get(outcome, "abort")
        # one call site per severity: rclpy refuses a call site whose severity changes
        if outcome == Result.REACHED:
            self._node.get_logger().info(f"grasp frame target {how}: {message}")
        else:
            self._node.get_logger().warn(f"grasp frame target {how}: {message}")
        getattr(goal_handle, how)()
        result = Result()
        result.outcome = outcome
        result.success = outcome == Result.REACHED
        result.message = message
        return result

    def _targets(self, goal) -> dict:
        """Return {arm index: (position, quaternion wxyz)}, each targeted arm's grasp-frame target in the pelvis frame.

        A target in another frame is resolved through TF now (_pelvis_transforms). GoalError for a goal without a
        target, a non-finite value, a zero quaternion or a transform TF does not give.
        """
        stamped = {arm: getattr(goal, name) for arm, name in enumerate(ARMS)}
        targeted = {arm: pose for arm, pose in stamped.items() if pose.header.frame_id}
        if not targeted:
            raise GoalError("neither arm has a target: give left or right a header.frame_id "
                            f"({POSE_FRAME} or a world frame)")
        targets = {}
        for arm, pose in targeted.items():
            p, o = pose.pose.position, pose.pose.orientation
            pos, quat = np.array([p.x, p.y, p.z]), xyzw_to_wxyz(np.array([o.x, o.y, o.z, o.w]))
            if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
                raise GoalError(f"the {ARMS[arm]} target is not finite: {pos.tolist()} {quat.tolist()}")
            if np.linalg.norm(quat) < 1e-6:
                raise GoalError(f"the {ARMS[arm]} target has no orientation (a zero quaternion)")
            targets[arm] = (pos, quat / np.linalg.norm(quat))
        frames = sorted({pose.header.frame_id for pose in targeted.values()} - {POSE_FRAME})
        transforms = self._pelvis_transforms(frames) if frames else {}
        for arm, pose in targeted.items():
            if pose.header.frame_id != POSE_FRAME:
                t_pos, t_quat = transforms[pose.header.frame_id]
                pos, quat = targets[arm]
                targets[arm] = (t_pos + quat_apply(t_quat, pos), quat_unique(quat_mul(t_quat, quat)))
        return targets

    def _pelvis_transforms(self, frames: list[str]) -> dict:
        """Return {frame: (position, quaternion wxyz) of it in the pelvis frame}, from TF's newest transforms.

        Listens to TF (/tf, /tf_static) for up to TF_WAIT_S s of steady time, then stops. A transform older than
        TF_MAX_AGE_S s of robot time is not taken; one of static transforms only (stamp 0) is. GoalError, naming
        each frame, when a transform is missing or too old by then.

        The listener runs on a node and executor of its own, shut down before the node is destroyed: subscriptions
        destroyed on a node while its executor waits on them stop that executor (InvalidHandle).
        """
        context = self._node.context
        tf_node = Node(f"{self._node.get_name()}_grasp_tf", context=context, use_global_arguments=False,
                       start_parameter_services=False)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(tf_node)
        tf_buffer = Buffer()
        TransformListener(tf_buffer, tf_node)
        spinner = threading.Thread(target=executor.spin, name="grasp_tf", daemon=True)
        spinner.start()
        try:
            found, problems = {}, {}
            deadline = time.monotonic() + TF_WAIT_S
            while True:
                now = self._node.get_clock().now()
                for frame in frames:
                    if frame in found:
                        continue
                    try:
                        transform = tf_buffer.lookup_transform(POSE_FRAME, frame, Time())
                    except TransformException as error:
                        problems[frame] = f"no transform from {frame} to {POSE_FRAME} ({error})"
                        continue
                    stamp = Time.from_msg(transform.header.stamp, clock_type=now.clock_type)
                    age = (now - stamp).nanoseconds * 1e-9
                    if stamp.nanoseconds > 0 and age > TF_MAX_AGE_S:
                        problems[frame] = (f"the newest transform from {frame} to {POSE_FRAME} is {age:.2f} s old "
                                           f"(> {TF_MAX_AGE_S} s)")
                        continue
                    t, r = transform.transform.translation, transform.transform.rotation
                    found[frame] = (np.array([t.x, t.y, t.z]), xyzw_to_wxyz(np.array([r.x, r.y, r.z, r.w])))
                if len(found) == len(frames):
                    return found
                if time.monotonic() >= deadline:
                    raise GoalError("; ".join(problems[frame] for frame in frames if frame not in found)
                                    + f", after {TF_WAIT_S:.1f} s of listening to TF")
                time.sleep(TF_POLL_S)
        finally:
            executor.shutdown()
            spinner.join()
            tf_node.destroy_node()

    # -- the control tick ----------------------------------------------------------

    def step(self, now: float, controller, q: np.ndarray, may_start: bool = True) -> None:
        """Run the goals for one control tick, after controller.step() at the measured joints q (rad).

        now: s of robot time. may_start: False keeps the queued goals waiting (the arm guard's hold is still stopping
        the arms). Ends a queued goal that was canceled, starts the next goal when none runs, and steps
        the running one: its errors, its cancel, its success, its timeout.
        """
        with self._lock:
            for goal in [g for g in self._queue if g.handle.is_cancel_requested]:
                self._queue.remove(goal)
                self._finish(goal, Result.CANCELED, "canceled before it started; the arms did not move for it")
            walking = bool(np.linalg.norm(controller.observed_command()) > WALKING)
            if walking:
                self._walked_at = time.monotonic()
            if self._planner is not None and self._active is None and self._queue:
                goal = self._queue[0]
                if goal.motion is not None and self._walked_off(goal):
                    self._queue.popleft()
                    self._finish(goal, Result.FAILED, REFUSED_RETRY + "the robot walked before the arms could start")
            # the snapshot a waiting goal's motion is found from: nothing else moves the arms until it starts
            waiting = self._planner is not None and self._active is None and bool(self._queue) and may_start
            self._snapshot = (Snapshot(controller.ik_q.copy(), controller.believed.copy(),
                                       controller.stance_frame(controller.last_state), q.copy(),
                                       walking)
                              if waiting else None)
            if self._active is None and self._queue and may_start and self._may_run(self._queue[0], controller):
                self._start(self._queue.popleft(), now, controller)
                # SAFETY: it moves the arms now, so the next goal must not be planned from where they were
                self._snapshot = None
            goal = self._active
        if goal is None:
            return
        errors = self.errors(goal.targets, controller.believed, goal.beyond)
        with self._lock:
            goal.errors = errors
        text = self._error_text(goal, errors)
        if goal.handle.is_cancel_requested:
            controller.hold_joints(q, list(goal.targets))
            self._end_active(Result.CANCELED, f"canceled; the arms hold where they are ({text})")
        elif goal.judge.reached(now, [errors[arm] for arm in goal.targets]):
            self._end_active(Result.REACHED, f"reached ({text})")
        elif goal.beyond and goal.near.reached(now, [self.errors(goal.targets, controller.believed, {})[arm]
                                                     for arm in goal.targets]):
            self._end_active(Result.REACHED_APPROXIMATE,
                             f"the goal is out of reach; the arms are as near as is safe ({text} from it)")
        elif now >= goal.deadline:
            controller.hold_joints(q, list(goal.targets))
            near = "; the goal is out of reach, the arms went as near as is safe" if goal.beyond else ""
            self._end_active(Result.NOT_REACHED,
                             f"timed out after {goal.timeout_s:.1f} s; the arms hold where they are ({text}){near}")

    def _walked_off(self, goal: _Goal) -> bool:
        """Return whether the robot walked since goal's target was tied to where it stood; a direct goal may be
        TF_MAX_AGE_S old, as the transform it came from may."""
        return (goal.stands_since is not None and self._walked_at >= goal.stands_since
                and (goal.plan or time.monotonic() - goal.stands_since > TF_MAX_AGE_S))

    def _may_run(self, goal: _Goal, controller) -> bool:
        """Return whether goal has what it needs to start; a motion the arms have left the start of is dropped."""
        if self._planner is None:
            return True
        if goal.motion is not None and np.abs(goal.motion.path[0] - controller.ik_q).max() > START_TOL_RAD:
            goal.motion = None
        return goal.motion is not None

    def _start(self, goal: _Goal, now: float, controller) -> None:
        """Start goal (the lock held): the targeted arms' wrist goals to put their grasp frames on the targets."""
        poses = controller.believed.copy()
        for arm, (pos, quat) in goal.targets.items():
            poses[arm] = self.frames.wrist_goal(arm, pos, quat)
        if goal.motion is None:
            controller.request_arm_goal(poses, arms=list(goal.targets))
        else:
            if goal.motion.aims is not None:
                for arm in goal.targets:
                    aim = goal.motion.aims[arm]
                    goal.beyond[arm] = np.concatenate([
                        quat_apply_inverse(aim[3:], poses[arm, :3] - aim[:3]),
                        quat_mul(quat_conjugate(aim[3:]), poses[arm, 3:])])
                    poses[arm] = aim
            controller.request_motion(poses, list(goal.targets), goal.motion.path, goal.motion.dt,
                                      center_torso=goal.motion.aims is None)
        goal.deadline = now + goal.timeout_s
        goal.judge, goal.near = GoalJudge(*self._tolerance), GoalJudge(*self._tolerance)
        self._active = goal

    def errors(self, targets: dict, believed: np.ndarray, beyond: dict) -> list[tuple[float, float]]:
        """Return each targeted arm's grasp-frame error (m, rad) at the kinematics' last update (the measured joints
        after controller.step()) from its target as the controller commands it now (believed: (arms, 7) wrist goals,
        pelvis frame), or from beyond[arm] (_Goal.beyond) on from there; (0, 0) for an arm without a target."""
        out = []
        for arm in range(len(ARMS)):
            if arm not in targets:
                out.append((0.0, 0.0))
                continue
            pos, quat = self.frames.grasp_pose(arm, *self._kin.wrist_pose(arm))
            at, turn = believed[arm, :3], believed[arm, 3:]
            if arm in beyond:
                at, turn = at + quat_apply(turn, beyond[arm][:3]), quat_mul(turn, beyond[arm][3:])
            out.append(pose_error(pos, quat, *self.frames.grasp_pose(arm, at, turn)))
        return out

    @staticmethod
    def _error_text(goal: _Goal, errors) -> str:
        """Return the targeted arms' errors as text: mm and rad per arm."""
        return ", ".join(f"{ARMS[arm]} {errors[arm][0] * 1000.0:.1f} mm {errors[arm][1]:.3f} rad"
                         for arm in goal.targets)

    def _end_active(self, outcome: int, message: str) -> None:
        """End the running goal with outcome (a Result constant) and message."""
        with self._lock:
            goal, self._active = self._active, None
            if goal is not None:
                self._finish(goal, outcome, message)

    @staticmethod
    def _finish(goal: _Goal, outcome: int, message: str) -> None:
        """Give goal its outcome (a Result constant) and message and wake its execute callback (the lock held)."""
        goal.outcome = (outcome, message)
        goal.done.set()

    def abort_all(self, message: str) -> None:
        """Abort the running and the queued goals as FAILED with message; the arms keep their commands."""
        with self._lock:
            goals = ([self._active] if self._active is not None else []) + list(self._queue)
            self._active = None
            self._snapshot = None   # a guard stop has moved the arms' command since
            self._queue.clear()
            for goal in goals:
                self._finish(goal, Result.FAILED, message)

    @property
    def busy(self) -> bool:
        """Return whether a goal runs or waits."""
        with self._lock:
            return self._active is not None or bool(self._queue)

    def publish_stance(self, pos: np.ndarray, quat: np.ndarray, stamp) -> None:
        """Broadcast the stance frame on TF: STANCE_FRAME at (pos m, quat wxyz) in the pelvis frame, as
        MarlController.stance_frame gives it."""
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = POSE_FRAME
        msg.child_frame_id = STANCE_FRAME
        t, r = msg.transform.translation, msg.transform.rotation
        t.x, t.y, t.z = (float(v) for v in pos)
        r.x, r.y, r.z, r.w = (float(v) for v in wxyz_to_xyzw(quat))
        self._tf_broadcaster.sendTransform(msg)

    def publish_poses(self, q: np.ndarray, stamp) -> None:
        """Publish each grasp frame's pose in the pelvis frame at the measured joints q (rad, policy order)."""
        for (pos, quat), publisher in zip(self._kin.frame_poses(q, list(GRASP_FRAMES)), self._pose_pubs):
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = POSE_FRAME
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in pos)
            x, y, z, w = (float(v) for v in wxyz_to_xyzw(quat))
            msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = x, y, z, w
            publisher.publish(msg)

"""
Unified /grasp_frame_target action contract, TF resolution, settling judge, and pose publishers.

Shared identically by upper_control_node (split mode) and whole_body_control_node
(whole-body MARL) so golem_skills and operator tools drive both controllers identically.
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
import time

from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import PoseStamped, TransformStamped
import numpy as np
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from golem_control.model.profile import GraspTolerance
from golem_control.sensors.rotations import (
    quat_apply,
    quat_mul,
    quat_unique,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

__all__ = [
    'ARMS',
    'FEEDBACK_PERIOD_S',
    'GOALS_IN_FLIGHT',
    'GRASP_ACTION',
    'GRASP_POSE_TOPICS',
    'GoalError',
    'GoalJudge',
    'GoalTurns',
    'GraspPosePublisher',
    'GraspTargetServer',
    'POSE_FRAME',
    'REPLACED',
    'STANCE_FRAME',
    'TF_MAX_AGE_S',
    'TF_POLL_S',
    'TF_WAIT_S',
    'covers',
    'lookup_pelvis_transforms',
    'pose_error',
    'resolve_grasp_targets',
]

Result = GraspFrameTarget.Result
ARMS = ('left', 'right')
GRASP_ACTION = '/grasp_frame_target'
GRASP_POSE_TOPICS = ('/left_grasp_frame_pose', '/right_grasp_frame_pose')
POSE_FRAME = 'pelvis'
STANCE_FRAME = 'stance'
# as many as may come while a far goal's search takes its longest
GOALS_IN_FLIGHT = 8
REPLACED = 'replaced by a newer goal'
FEEDBACK_PERIOD_S = 0.04
TF_WAIT_S = 1.0
TF_MAX_AGE_S = 0.5
TF_POLL_S = 0.02


class GoalError(Exception):
    """Signal a /grasp_frame_target goal that cannot run."""


def covers(newer, older) -> bool:
    """Return whether a goal for the arms newer replaces an earlier one for the arms older."""
    return set(older) <= set(newer)


class _Turn:
    """Hold one goal's arms while it waits or runs."""

    def __init__(self, arms):
        """Keep the arms."""
        self.arms = frozenset(arms)


class GoalTurns:
    """
    Let goals that each wait in their own thread move the arms one at a time.

    A newer goal for at least the same arms replaces a waiting one at once, and goes before the
    others once the running one, which asks replaced(), has given way to it.
    """

    def __init__(self):
        """Start with no goal."""
        self._changed = threading.Condition()
        self._waiting: list[_Turn] = []
        self._running: _Turn | None = None
        self._next: _Turn | None = None

    def begin(self, arms) -> bool:
        """Wait for the turn of a goal for arms; return False if a newer goal replaced it."""
        turn = _Turn(arms)
        with self._changed:
            self._waiting = [w for w in self._waiting if not covers(turn.arms, w.arms)] + [turn]
            if self._next not in self._waiting:
                self._next = None if self._next is None else turn
            self._changed.notify_all()
            self._changed.wait_for(lambda: turn not in self._waiting or self._may_run(turn))
            if turn not in self._waiting:
                return False
            self._waiting.remove(turn)
            self._running, self._next = turn, None
            return True

    def _may_run(self, turn: _Turn) -> bool:
        """Return whether it is turn's turn (lock held)."""
        return self._running is None and turn is (self._next or self._waiting[0])

    def _successor(self) -> _Turn | None:
        """Return the newest waiting goal that replaces the running one (lock held)."""
        newer = [w for w in self._waiting if covers(w.arms, self._running.arms)]
        return newer[-1] if newer else None

    def replaced(self) -> bool:
        """Return whether a newer goal waits to replace the running one."""
        with self._changed:
            return self._successor() is not None

    @contextmanager
    def between(self):
        """Yield whether no goal runs or waits, and let none begin inside the block."""
        with self._changed:
            yield self._running is None and not self._waiting

    def end(self) -> None:
        """End the running goal's turn."""
        with self._changed:
            self._next = self._successor()
            self._running = None
            self._changed.notify_all()


def pose_error(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    target_pos: np.ndarray,
    target_quat_wxyz: np.ndarray,
) -> tuple[float, float]:
    """Return (linear distance m, geodesic rotation angle rad) between two poses."""
    q1 = np.asarray(quat_wxyz, dtype=np.float64)
    q2 = np.asarray(target_quat_wxyz, dtype=np.float64)
    dot = abs(float(np.dot(q1, q2))) / (float(np.linalg.norm(q1)) * float(np.linalg.norm(q2)))
    return (
        float(np.linalg.norm(np.asarray(pos) - np.asarray(target_pos))),
        2.0 * float(np.arccos(min(1.0, dot))),
    )


class GoalJudge:
    """Decide a goal is reached once every targeted arm has stayed within the tolerance."""

    def __init__(self, tolerance: GraspTolerance):
        """Set the tolerance."""
        self.tolerance = tolerance
        self._within_since: float | None = None

    @property
    def within(self) -> bool:
        """Return whether the errors judged last were within the tolerance."""
        return self._within_since is not None

    def reached(self, now: float, errors: list[tuple[float, float]]) -> bool:
        """Return True once every (m, rad) error has stayed within the tolerance."""
        within = all(
            m < self.tolerance.position_m and rad < self.tolerance.rotation_rad
            for m, rad in errors
        )
        if not within:
            self._within_since = None
            return False
        if self._within_since is None:
            self._within_since = now
        return now - self._within_since >= self.tolerance.settle_s - 1e-9


def lookup_pelvis_transforms(node: Node, frames: list[str]) -> dict[str, tuple]:
    """
    Resolve {frame: (pos m, quat wxyz)} into POSE_FRAME using an isolated TF listener.

    Raises GoalError if any transform is missing or older than TF_MAX_AGE_S after TF_WAIT_S.
    """
    context = node.context
    tf_node = Node(
        f'{node.get_name()}_grasp_tf',
        context=context,
        use_global_arguments=False,
        start_parameter_services=False,
    )
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(tf_node)
    tf_buffer = Buffer()
    TransformListener(tf_buffer, tf_node)
    spinner = threading.Thread(target=executor.spin, name='grasp_tf', daemon=True)
    spinner.start()
    try:
        found: dict[str, tuple] = {}
        problems: dict[str, str] = {}
        deadline = time.monotonic() + TF_WAIT_S
        while True:
            now = node.get_clock().now()
            for frame in frames:
                if frame in found:
                    continue
                try:
                    transform = tf_buffer.lookup_transform(POSE_FRAME, frame, Time())
                except TransformException as error:
                    problems[frame] = f'no transform from {frame} to {POSE_FRAME} ({error})'
                    continue
                stamp = Time.from_msg(transform.header.stamp, clock_type=now.clock_type)
                age = (now - stamp).nanoseconds * 1e-9
                if stamp.nanoseconds > 0 and age > TF_MAX_AGE_S:
                    problems[frame] = (
                        f'the newest transform from {frame} to {POSE_FRAME} is '
                        f'{age:.2f} s old (> {TF_MAX_AGE_S} s)'
                    )
                    continue
                t, r = transform.transform.translation, transform.transform.rotation
                found[frame] = (
                    np.array([t.x, t.y, t.z], dtype=np.float64),
                    xyzw_to_wxyz(np.array([r.x, r.y, r.z, r.w], dtype=np.float64)),
                )
            if len(found) == len(frames):
                return found
            if time.monotonic() >= deadline:
                raise GoalError(
                    '; '.join(problems[f] for f in frames if f not in found)
                    + f', after {TF_WAIT_S:.1f} s of listening to TF'
                )
            time.sleep(TF_POLL_S)
    finally:
        executor.shutdown()
        spinner.join()
        tf_node.destroy_node()


def resolve_grasp_targets(
    node: Node, goal
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Validate a GraspFrameTarget goal and resolve targets into POSE_FRAME.

    Returns {arm_index: (pos m, quat wxyz)} where 0='left', 1='right'.
    """
    stamped = {arm: getattr(goal, name) for arm, name in enumerate(ARMS)}
    targeted = {arm: pose for arm, pose in stamped.items() if pose.header.frame_id}
    if not targeted:
        raise GoalError(
            'neither arm has a target: give left or right a header.frame_id '
            f'({POSE_FRAME} or a world frame)'
        )
    targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for arm, pose in targeted.items():
        p, o = pose.pose.position, pose.pose.orientation
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        quat = xyzw_to_wxyz(np.array([o.x, o.y, o.z, o.w], dtype=np.float64))
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
            raise GoalError(
                f'the {ARMS[arm]} target is not finite: {pos.tolist()} {quat.tolist()}'
            )
        norm = float(np.linalg.norm(quat))
        if norm < 1e-6:
            raise GoalError(f'the {ARMS[arm]} target has no orientation (a zero quaternion)')
        targets[arm] = (pos, quat_unique(quat / norm))

    frames = sorted({pose.header.frame_id for pose in targeted.values()} - {POSE_FRAME})
    transforms = lookup_pelvis_transforms(node, frames) if frames else {}
    for arm, pose in targeted.items():
        if pose.header.frame_id != POSE_FRAME:
            t_pos, t_quat = transforms[pose.header.frame_id]
            pos, quat = targets[arm]
            targets[arm] = (
                t_pos + quat_apply(t_quat, pos),
                quat_unique(quat_mul(t_quat, quat)),
            )
    return targets


class GraspPosePublisher:
    """Publish /{left,right}_grasp_frame_pose in pelvis frame and optional pelvis->stance TF."""

    def __init__(self, node: Node, broadcast_stance: bool = False):
        """Create left/right PoseStamped publishers and optional TF broadcaster."""
        self._pubs = tuple(
            node.create_publisher(PoseStamped, topic, 10) for topic in GRASP_POSE_TOPICS
        )
        self._tf = TransformBroadcaster(node) if broadcast_stance else None

    def publish_poses(
        self, poses: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]], stamp
    ) -> None:
        """Publish left and right (pos m, quat wxyz) grasp poses stamped with stamp."""
        for (pos, quat), pub in zip(poses, self._pubs):
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = POSE_FRAME
            msg.pose.position.x = float(pos[0])
            msg.pose.position.y = float(pos[1])
            msg.pose.position.z = float(pos[2])
            x, y, z, w = (float(v) for v in wxyz_to_xyzw(quat))
            msg.pose.orientation.x = x
            msg.pose.orientation.y = y
            msg.pose.orientation.z = z
            msg.pose.orientation.w = w
            pub.publish(msg)

    def publish_stance(self, pos: np.ndarray, quat_wxyz: np.ndarray, stamp) -> None:
        """Broadcast pelvis -> stance TF when enabled."""
        if self._tf is None:
            return
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = POSE_FRAME
        msg.child_frame_id = STANCE_FRAME
        t, r = msg.transform.translation, msg.transform.rotation
        t.x, t.y, t.z = (float(v) for v in pos)
        r.x, r.y, r.z, r.w = (float(v) for v in wxyz_to_xyzw(quat_wxyz))
        self._tf.sendTransform(msg)


@dataclass
class _QueuedGoal:
    """Hold one queued or active /grasp_frame_target goal."""

    handle: object
    targets: dict[int, tuple[np.ndarray, np.ndarray]]
    timeout_s: float
    number: int = 0   # in the order of arrival
    done: threading.Event = field(default_factory=threading.Event)
    outcome: tuple[int, str] | None = None
    errors: list[tuple[float, float]] | None = None
    deadline: float | None = None
    judge: GoalJudge | None = None

    def replaces(self, older: '_QueuedGoal') -> bool:
        """Return whether this goal, which came later, takes the arms of older."""
        return covers(self.targets, older.targets)


class GraspTargetServer:
    """
    Tick-driven /grasp_frame_target action server running on an isolated multi-threaded executor.

    The action callback validates/resolves targets and queues the goal; the control loop
    calls step(now, ...) on each tick to start, evaluate, cancel, succeed or time out goals.
    A newer goal for at least the running one's arms replaces it once the controller has found
    its joint solution. Until then, and if there is none, the running goal goes on.
    """

    def __init__(
        self,
        node: Node,
        tolerance: GraspTolerance,
        default_timeout_s: float,
        ready,
        broadcast_stance: bool = False,
    ):
        """Start /grasp_frame_target action server on an isolated node/executor."""
        self._node = node
        self._tolerance = tolerance
        self._default_timeout_s = float(default_timeout_s)
        self._ready = ready
        self._lock = threading.Lock()
        self._queue: deque[_QueuedGoal] = deque()
        self._active: _QueuedGoal | None = None
        # the goal whose joint solution is searched to replace the active one
        self._next: _QueuedGoal | None = None
        self._in_flight = 0
        self._arrived = 0
        self.poses = GraspPosePublisher(node, broadcast_stance=broadcast_stance)

        self._server_node = Node(
            f'{node.get_name()}_grasp',
            context=node.context,
            use_global_arguments=False,
            start_parameter_services=False,
        )
        self._server = ActionServer(
            self._server_node,
            GraspFrameTarget,
            GRASP_ACTION,
            execute_callback=self._execute,
            goal_callback=lambda _: GoalResponse.ACCEPT,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup(),
        )
        self._executor = MultiThreadedExecutor(
            num_threads=GOALS_IN_FLIGHT + 1, context=node.context
        )
        self._executor.add_node(self._server_node)
        self._thread = threading.Thread(
            target=self._executor.spin, name='grasp_frame_target', daemon=True
        )
        self._thread.start()

    def shutdown(self) -> None:
        """Abort all goals and stop the action server executor."""
        self.abort_all(f'{self._node.get_name()} is shutting down')
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self._server.destroy()
        self._server_node.destroy_node()

    def _execute(self, goal_handle):
        """Enforce GOALS_IN_FLIGHT cap and run one goal."""
        with self._lock:
            self._in_flight += 1
            full = self._in_flight > GOALS_IN_FLIGHT
        try:
            if full:
                return self._end(
                    goal_handle,
                    Result.FAILED,
                    f'{GOALS_IN_FLIGHT} goals already run or wait: cancel them first',
                )
            return self._run(goal_handle)
        finally:
            with self._lock:
                self._in_flight -= 1

    def _run(self, goal_handle):
        """Validate readiness & targets, enqueue goal, publish feedback, and return result."""
        try:
            refusal = self._ready()
            if refusal is not None:
                raise GoalError(refusal)
            targets = resolve_grasp_targets(self._node, goal_handle.request)
        except GoalError as error:
            return self._end(goal_handle, Result.FAILED, str(error))

        req_timeout = goal_handle.request.timeout
        timeout = req_timeout.sec + 1e-9 * req_timeout.nanosec
        goal = _QueuedGoal(
            goal_handle, targets, timeout if timeout > 0.0 else self._default_timeout_s
        )
        with self._lock:
            # goals that follow each other closely are one move, and get one line
            follows = self._active is not None and goal.replaces(self._active)
        logger = self._node.get_logger()
        (logger.debug if follows else logger.info)(
            'grasp frame target: '
            + '; '.join(
                f'{ARMS[arm]} to {np.round(pos, 3).tolist()} m'
                for arm, (pos, _) in targets.items()
            )
            + f', timeout {goal.timeout_s:.1f} s'
        )
        with self._lock:
            self._arrived += 1
            goal.number = self._arrived
            self._queue.append(goal)
        while not goal.done.wait(FEEDBACK_PERIOD_S):
            with self._lock:
                errors = goal.errors
            if errors is not None:
                feedback = GraspFrameTarget.Feedback()
                (feedback.left_error_m, feedback.left_error_rad), (
                    feedback.right_error_m,
                    feedback.right_error_rad,
                ) = errors
                goal_handle.publish_feedback(feedback)
        return self._end(goal_handle, *goal.outcome)

    def _end(self, goal_handle, outcome: int, message: str):
        """Finish goal_handle with outcome and return populated Result."""
        how = {Result.REACHED: 'succeed', Result.CANCELED: 'canceled'}.get(outcome, 'abort')
        if outcome == Result.REACHED:
            self._node.get_logger().info(f'grasp frame target {how}: {message}')
        elif outcome == Result.REPLACED:
            self._node.get_logger().debug(f'grasp frame target {how}: {message}')
        else:
            self._node.get_logger().warn(f'grasp frame target {how}: {message}')
        getattr(goal_handle, how)()
        result = Result()
        result.outcome = outcome
        result.success = outcome == Result.REACHED
        result.message = message
        return result

    def step(
        self,
        now: float,
        start_fn,
        errors_fn,
        hold_fn,
        may_start: bool = True,
        searching: bool = False,
    ) -> None:
        """
        Advance queued/active goals on one control tick.

        start_fn(targets, replaces): commands controller to start tracking targets
        ({arm: (pos, quat)}), replaces: while the arms still move to the active goal.
        errors_fn(targets): returns [(left_m, left_rad), (right_m, right_rad)].
        hold_fn(arm_indices): holds targeted arms on cancel or timeout.
        searching: whether the controller still searches the solution of the last start_fn().
        """
        with self._lock:
            if self._cancel_waiting(hold_fn):
                searching = False
            if self._next is not None and not searching:
                self._replace(self._next)
                self._active, self._next = self._next, None
            goal = self._to_start(searching) if may_start else None
            if goal is not None:
                self._queue.remove(goal)
                start_fn(goal.targets, self._active is not None)
                goal.deadline = now + goal.timeout_s
                goal.judge = GoalJudge(self._tolerance)
                if self._active is None:
                    self._active = goal
                else:
                    self._next = goal
                # judged from the next tick on: starting a goal costs this one enough
                return
            goal = self._active
        if goal is None:
            return

        errors = errors_fn(goal.targets)
        with self._lock:
            goal.errors = errors
        text = ', '.join(
            f'{ARMS[arm]} {errors[arm][0] * 1000.0:.1f} mm {errors[arm][1]:.3f} rad'
            for arm in goal.targets
        )
        if goal.handle.is_cancel_requested:
            hold_fn(list(goal.targets))
            self._end_active(Result.CANCELED, f'canceled; arms hold where they are ({text})')
        elif goal.judge.reached(now, [errors[arm] for arm in goal.targets]):
            self._end_active(Result.REACHED, f'reached ({text})', goes_on=True)
        elif now >= goal.deadline and self._next is None:
            hold_fn(list(goal.targets))
            self._end_active(
                Result.NOT_REACHED,
                f'timed out after {goal.timeout_s:.1f} s; arms hold where they are ({text})',
            )

    def _to_start(self, searching: bool) -> _QueuedGoal | None:
        """
        Return the waiting goal to start now, or None (lock held).

        One search ends before the next begins, so goals that come faster still move the arms.
        """
        if self._active is None:
            return self._queue[0] if self._queue else None
        if searching or self._next is not None or self._active.handle.is_cancel_requested:
            return None
        newer = [g for g in self._queue if g.replaces(self._active)]
        return newer[-1] if newer else None

    def _replace(self, newer: _QueuedGoal) -> None:
        """End the goals that newer replaces: the active one and those before it (lock held)."""
        for goal in [g for g in self._queue if g.number < newer.number and newer.replaces(g)]:
            self._queue.remove(goal)
            self._finish(goal, Result.REPLACED, REPLACED)
        if self._active is not None:
            self._finish(self._active, Result.REPLACED, REPLACED)
            self._active = None

    def _cancel_waiting(self, hold_fn) -> bool:
        """
        End the waiting goals to be canceled; return whether the search is void (lock held).

        SAFETY: canceling the newest goal for the arms that move stops them, also while the
        active one has not been replaced yet.
        """
        void = False
        waiting = list(self._queue) + ([] if self._next is None else [self._next])
        for goal in (g for g in waiting if g.handle.is_cancel_requested):
            if self._active is None or not goal.replaces(self._active) or any(
                g.number > goal.number and g.replaces(self._active)
                and not g.handle.is_cancel_requested for g in waiting
            ):
                message = 'canceled before it started; arms did not move'
            else:
                if self._next is not None and self._next is not goal:
                    self._queue.appendleft(self._next)
                    self._next = None
                self._replace(goal)
                hold_fn(list(goal.targets))
                message = 'canceled; arms hold where they are'
            if goal is self._next:
                self._next, void = None, True
            elif goal in self._queue:
                self._queue.remove(goal)
            self._finish(goal, Result.CANCELED, message)
        return void

    def refuse_replacement(self, message: str, refused: bool) -> bool:
        """
        End the goal that was to replace the active one; return False if there is none.

        refused: whether its pose is the reason (REFUSED), not a fault (FAILED).
        """
        with self._lock:
            goal, self._next = self._next, None
            if goal is not None:
                self._finish(goal, Result.REFUSED if refused else Result.FAILED, message)
        return goal is not None

    def _end_active(self, outcome: int, message: str, goes_on: bool = False) -> None:
        """
        Complete active goal under lock.

        goes_on: whether the search for the goal to replace it does; else that one starts anew.
        """
        with self._lock:
            goal, self._active = self._active, None
            if goal is not None:
                self._finish(goal, outcome, message)
            newer, self._next = self._next, None
            if goes_on:
                self._active = newer
            elif newer is not None:
                self._queue.appendleft(newer)

    @staticmethod
    def _finish(goal: _QueuedGoal, outcome: int, message: str) -> None:
        """Store outcome and wake execute thread (lock held)."""
        goal.outcome = (outcome, message)
        goal.done.set()

    def fail_active(self, message: str, refused: bool = False) -> None:
        """
        End the running goal, if any, as FAILED with message; a queued goal starts next.

        refused: whether the goal's pose is the reason; it ends REFUSED then.
        """
        self._end_active(Result.REFUSED if refused else Result.FAILED, message)

    def abort_all(self, message: str) -> None:
        """Abort running and queued goals as FAILED with message."""
        with self._lock:
            goals = [g for g in (self._active, self._next, *self._queue) if g is not None]
            self._active = self._next = None
            self._queue.clear()
            for goal in goals:
                self._finish(goal, Result.FAILED, message)

    @property
    def replacing(self) -> bool:
        """Return whether a goal is searched while the arms still go to the active one."""
        with self._lock:
            return self._next is not None

    @property
    def busy(self) -> bool:
        """Return whether any goal is active or queued."""
        with self._lock:
            return self._active is not None or bool(self._queue)

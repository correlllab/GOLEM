"""
Serve the split upper-body Pink IK controller as upper_control_node.

    ros2 run golem_control upper_control_node --ros-args -p robot:=h12 -p config:=safety_split

Interfaces:
- act /grasp_frame_target (custom_ros_messages/GraspFrameTarget): pure pose tracking, of the
  goal's pose or, for a goal in STREAM_FRAME, of the poses streamed while it runs
- sub /{left,right}_grasp_frame_stream (geometry_msgs/PoseStamped, about 30 Hz, pelvis frame)
- pub /{left,right}_grasp_frame_pose (geometry_msgs/PoseStamped, 25 Hz, pelvis frame)
- pub /safety/lowcmd_upper_in (unitree_hg/LowCmd, 500 Hz via LowCmdHandler)
- sub /lowstate (unitree_hg/LowState) and /lowcmd (FollowGate verification)
"""

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import threading  # noqa: E402
from typing import NamedTuple  # noqa: E402

from custom_ros_messages.action import GraspFrameTarget  # noqa: E402
import numpy as np  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.node import Node  # noqa: E402

from golem_control.controllers.upper_ik import UpperController  # noqa: E402
from golem_control.lifecycle.ik_config import load_ik_config  # noqa: E402
from golem_control.lifecycle.pairing import safety_torque_limits  # noqa: E402
from golem_control.lifecycle.timing import robot_timer  # noqa: E402
from golem_control.model.profile import load_profile  # noqa: E402
from golem_control.ros.grasp_server import (  # noqa: E402
    ARMS,
    GRASP_ACTION,
    GRASP_SETTLE_S,
    GoalError,
    GoalJudge,
    GraspPosePublisher,
    resolve_grasp_targets,
)
from golem_control.ros.pose_stream import (  # noqa: E402
    PoseStreams,
    streamed_goal,
    StreamFault,
    StreamFollower,
    StreamStalled,
)
from golem_control.ros.ros_io import StaleStateError  # noqa: E402
from golem_control.ros.utility import robot_parameter, run  # noqa: E402
from golem_control.sensors.rotations import quat_apply, quat_from_matrix, quat_unique  # noqa: E402

__all__ = ['CATCH_UP_STEPS', 'UpperControlNode', 'main']

CATCH_UP_STEPS = 3
PUBLISH_HZ = 25.0
PUBLISH_ERROR_LOG_PERIOD = 1.0
Result = GraspFrameTarget.Result


class _DriveOutcome(NamedTuple):
    """Hold how one direct Pink IK goal loop ended."""

    canceled: bool
    ik_converged: bool
    reached: bool
    blocked: str | None


def _pose_to_se3_matrix(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert (pos m, quat wxyz) into a 4x4 homogeneous transform matrix."""
    tf = np.eye(4, dtype=np.float64)
    tf[:3, 0] = quat_apply(quat_wxyz, np.array([1.0, 0.0, 0.0]))
    tf[:3, 1] = quat_apply(quat_wxyz, np.array([0.0, 1.0, 0.0]))
    tf[:3, 2] = quat_apply(quat_wxyz, np.array([0.0, 0.0, 1.0]))
    tf[:3, 3] = pos
    return tf


class UpperControlNode(Node):
    """Split upper-body Pink IK node serving /grasp_frame_target."""

    def __init__(self, *, robot_model=None, init: bool = True, **node_kwargs):
        """Read parameters and IK config; start() initializes controller and ROS interfaces."""
        super().__init__('upper_control_node', **node_kwargs)
        self.robot = robot_parameter(self)
        self.profile = load_profile(self.robot)
        self.config_name = self.declare_parameter('config', '').value
        if not self.config_name:
            raise ValueError(
                f'robot {self.robot}: the config parameter is required '
                '(e.g. config:=safety_split or config:=sim_split)'
            )
        self.summary = f'robot {self.robot}, config {self.config_name}'
        self.config = load_ik_config(self.robot, self.config_name)
        safety_config = self.declare_parameter('safety_config', '').value
        self.tau_limit = None
        if safety_config:
            self.tau_limit = safety_torque_limits(self.robot, safety_config)
            self.summary += f', safety config {safety_config}'
        controller = self.config['controller']
        self.timeout = controller['timeout']
        self.threshold_ik = controller['threshold_ik']
        self.threshold_linear = controller['threshold_linear']
        self.threshold_angular = controller['threshold_angular']
        self.controller: UpperController | None = None
        self._robot_model = robot_model
        self._init = init
        self._controller_lock = threading.Lock()
        self._pose_pub: GraspPosePublisher | None = None
        self._streams: PoseStreams | None = None

    def start(self) -> None:
        """Build UpperController (including startup moves), pose publisher and action server."""
        self.controller = UpperController(
            self,
            self.profile,
            self.config,
            robot_model=self._robot_model,
            init=self._init,
            tau_limit=self.tau_limit,
        )
        self._pose_pub = GraspPosePublisher(self, broadcast_stance=False)
        self._streams = PoseStreams(self, self.controller.clock)
        self.publisher_timer = robot_timer(self, 1.0 / PUBLISH_HZ, self.publisher_callback)
        self.grasp_frame_target_server = ActionServer(
            self,
            GraspFrameTarget,
            GRASP_ACTION,
            execute_callback=self.grasp_frame_target_callback,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
        )
        self.get_logger().info(f'upper_control_node ready ({self.summary})')

    def shutdown(self) -> None:
        """Shut down UpperController (zero-gain or G1 waist hold, then silence)."""
        if self.controller is not None:
            self.controller.shutdown()

    def publisher_callback(self) -> None:
        """Publish /{left,right}_grasp_frame_pose at 25 Hz in pelvis frame."""
        try:
            stamp = self.get_clock().now().to_msg()
            poses = []
            for gf in self.profile.grasp_frames:
                tf = self.controller.get_frame_transformation(gf.name)
                poses.append((tf[:3, 3].copy(), quat_unique(quat_from_matrix(tf[:3, :3]))))
            self._pose_pub.publish_poses(tuple(poses), stamp)
        except Exception as error:
            self.get_logger().error(
                f'publishing grasp poses failed: {error!r}',
                throttle_duration_sec=PUBLISH_ERROR_LOG_PERIOD,
            )

    def _goal_timeout(self, duration) -> float:
        """Return goal timeout in seconds (default self.timeout when 0)."""
        seconds = duration.sec + duration.nanosec * 1e-9
        return seconds if seconds > 0.0 else self.timeout

    def _judge(self) -> GoalJudge:
        """Return a judge of a goal's settling that has seen nothing yet."""
        return GoalJudge(self.threshold_linear, self.threshold_angular, GRASP_SETTLE_S)

    def _end_grasp(self, goal_handle, outcome: int, message: str):
        """Finish goal_handle with GraspFrameTarget.Result outcome constant."""
        if outcome == Result.REACHED:
            self.get_logger().info(f'grasp frame target reached: {message}')
            goal_handle.succeed()
        elif outcome == Result.CANCELED:
            self.get_logger().warning(f'grasp frame target canceled: {message}')
            goal_handle.canceled()
        else:
            self.get_logger().warning(f'grasp frame target abort: {message}')
            goal_handle.abort()
        result = Result()
        result.outcome = outcome
        result.success = outcome == Result.REACHED
        result.message = message
        return result

    def grasp_frame_target_callback(self, goal_handle):
        """Execute one direct or streamed /grasp_frame_target goal via Pink QP IK."""
        try:
            streamed = streamed_goal(goal_handle.request)
            targets_pq = resolve_grasp_targets(self, streamed or goal_handle.request)
            targets = {
                ARMS[arm]: _pose_to_se3_matrix(pos, quat)
                for arm, (pos, quat) in targets_pq.items()
            }
            with self._controller_lock:
                stream = None if streamed is None else StreamFollower(
                    self._streams, targets_pq, self.controller.clock.now()
                )
                return self._execute_grasp(goal_handle, targets, stream)
        except (GoalError, StaleStateError) as error:
            return self._end_grasp(goal_handle, Result.FAILED, str(error))

    def _execute_grasp(self, goal_handle, targets: dict[str, np.ndarray], stream=None):
        """
        Drive targeted grasp frames via Pink IK then settle in steady-state hold.

        With a StreamFollower as stream, follow its poses and settle once it rests at targets.
        """
        ctrl = self.controller
        frames = dict(zip(ARMS, (gf.name for gf in self.profile.grasp_frames)))
        joint_ids = ctrl.arm_joint_ids(targets)
        ctrl.bias_joints = joint_ids
        try:
            return self._move_grasp_frames(goal_handle, targets, frames, joint_ids, stream)
        finally:
            ctrl.clear_frame_tasks()
            ctrl.bias_joints = None
            if stream is not None:
                self.get_logger().info(f'grasp frame target {stream.ages_text()}')

    def _aim_at_stream(self, stream, frames) -> bool:
        """Aim the IK at stream's newest poses; return False while it has not begun."""
        ctrl = self.controller
        hands = {}
        for arm, name in enumerate(ARMS):
            tf = ctrl.get_frame_transformation(frames[name])
            hands[arm] = (tf[:3, 3], quat_from_matrix(tf[:3, :3]))
        aims = stream.follow(ctrl.clock.now(), hands)
        for arm, (pos, quat) in aims.items():
            ctrl.add_frame_task(
                f'{ARMS[arm]}_grasp', frames[ARMS[arm]], _pose_to_se3_matrix(pos, quat)
            )
        return bool(aims)

    def _move_grasp_frames(self, goal_handle, targets, frames, joint_ids, stream=None):
        """Run _execute_grasp's goal on the targeted arms' joints and end it."""
        ctrl = self.controller
        ctrl.clear_frame_tasks()
        for arm, mat in targets.items():
            ctrl.add_frame_task(f'{arm}_grasp', frames[arm], mat)
        ctrl.update_ik_solver()
        # SAFETY: only after update_ik_solver(), which may change the torque bias a cancel's stop
        # measures from: with the bias before it the stopped arms would step
        stop_ref = ctrl.stop_reference(joint_ids)

        timeout = self._goal_timeout(goal_handle.request.timeout)
        judge = self._judge()
        clock = ctrl.clock
        start_time = clock.now()
        ik_converged = False
        reached = False
        blocked = None
        steps_owed = 1
        errors = {arm: (0.0, 0.0) for arm in ARMS}
        while clock.now() - start_time < timeout:
            step_start = clock.now()
            following = False
            # SAFETY: until a streamed goal's first pose the arms take no step at all
            may_step = True
            if stream is not None:
                try:
                    may_step = self._aim_at_stream(stream, frames)
                except (StreamFault, StreamStalled) as error:
                    ctrl.stop_joints(joint_ids, stop_ref)
                    stalled = isinstance(error, StreamStalled)
                    return self._end_grasp(
                        goal_handle,
                        Result.NOT_REACHED if stalled else Result.FAILED,
                        f'stream ended early: {error}',
                    )
                following = not stream.delivered
                if following and ik_converged:
                    ik_converged = False
                    judge = self._judge()
            if not may_step:
                vel_err = np.inf
            elif not ik_converged:
                for _ in range(steps_owed):
                    vel_err = float(np.max(np.abs(ctrl.control_step_reduced())))
                    if vel_err < self.threshold_ik:
                        break
            else:
                ctrl.steady_state_step()

            if goal_handle.is_cancel_requested:
                ctrl.stop_joints(joint_ids, stop_ref)
                return self._end_grasp(goal_handle, Result.CANCELED, 'canceled')

            for arm in ARMS:
                if arm in targets:
                    errors[arm] = ctrl.frame_pose_error(frames[arm], targets[arm])
            fb = GraspFrameTarget.Feedback()
            fb.left_error_m, fb.left_error_rad = errors['left']
            fb.right_error_m, fb.right_error_rad = errors['right']
            goal_handle.publish_feedback(fb)

            if not ik_converged:
                # a waiting sender's pose is not the end: only the goal's own pose is held
                if vel_err < self.threshold_ik and not following:
                    ik_converged = True
                    ctrl.init_steady_state()
            else:
                limited = ctrl.steady_state_limited_joints
                if limited:
                    blocked = ', '.join(
                        f'{n} q={q:+.3f} (limit {lim:+.3f})' for n, q, lim in limited
                    )
                    break
                if judge.reached(clock.now(), [errors[arm] for arm in targets]):
                    reached = True
                    break

            dt = ctrl.dt
            clock.sleep(max(0.0, dt - (clock.now() - step_start)))
            steps_owed = min(
                CATCH_UP_STEPS, max(1, round((clock.now() - step_start) / dt))
            )

        summary = ', '.join(
            f'{arm} {errors[arm][0] * 1000.0:.1f} mm {errors[arm][1]:.3f} rad'
            for arm in targets
        )
        if reached:
            return self._end_grasp(goal_handle, Result.REACHED, f'reached ({summary})')
        if blocked is not None:
            return self._end_grasp(
                goal_handle, Result.NOT_REACHED, f'pinned at limit ({blocked}; {summary})'
            )
        ctrl.stop_joints(joint_ids, stop_ref)
        return self._end_grasp(
            goal_handle,
            Result.NOT_REACHED,
            f'timed out after {timeout:.1f} s ({summary})',
        )


def main(args=None) -> None:
    """Run upper_control_node until SIGINT/SIGTERM."""
    run('upper_control_node', UpperControlNode, args=args)


if __name__ == '__main__':
    main()

"""
Serve the split upper-body Pink IK controller as upper_control_node.

    ros2 run golem_control upper_control_node --ros-args -p robot:=h12 -p config:=safety_split

Interfaces:
- act /grasp_frame_target (custom_ros_messages/GraspFrameTarget): pure direct pose tracking
- pub /{left,right}_grasp_frame_pose (geometry_msgs/PoseStamped, 25 Hz, pelvis frame)
- pub /safety/lowcmd_upper_in (unitree_hg/LowCmd, 500 Hz via LowCmdHandler)
- sub /lowstate (unitree_hg/LowState) and /lowcmd (FollowGate verification)
"""

import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from dataclasses import dataclass  # noqa: E402

from custom_ros_messages.action import GraspFrameTarget  # noqa: E402
import numpy as np  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # noqa: E402
from rclpy.node import Node  # noqa: E402

from golem_control.controllers.upper_ik import UpperController  # noqa: E402
from golem_control.lifecycle.ik_config import load_ik_config  # noqa: E402
from golem_control.lifecycle.pairing import safety_torque_limits  # noqa: E402
from golem_control.lifecycle.timing import robot_timer  # noqa: E402
from golem_control.model.profile import load_profile  # noqa: E402
from golem_control.ros.grasp_server import (  # noqa: E402
    ARMS,
    GRASP_ACTION,
    GoalError,
    GoalJudge,
    GoalTurns,
    GraspPosePublisher,
    REPLACED,
    resolve_grasp_targets,
)
from golem_control.ros.ros_io import StaleStateError  # noqa: E402
from golem_control.ros.utility import robot_parameter, run  # noqa: E402
from golem_control.sensors.rotations import quat_apply, quat_from_matrix, quat_unique  # noqa: E402

__all__ = ['CATCH_UP_STEPS', 'UpperControlNode', 'main']

CATCH_UP_STEPS = 3
PUBLISH_HZ = 25.0
PUBLISH_ERROR_LOG_PERIOD = 1.0
Result = GraspFrameTarget.Result


@dataclass
class _Motion:
    """
    Hold what moves the arms to a goal, also after it was reached or replaced.

    targets: arm -> 4x4 grasp frame in the pelvis frame. stop_ref: stop_reference() of joint_ids.
    converged: whether the joints have stopped and only their sag is still corrected.
    """

    targets: dict[str, np.ndarray]
    joint_ids: list[int]
    stop_ref: tuple | None = None
    converged: bool = False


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
        self.controller: UpperController | None = None
        self._robot_model = robot_model
        self._init = init
        self._turns = GoalTurns()
        self._frames = dict(zip(ARMS, (gf.name for gf in self.profile.grasp_frames)))
        self._motion: _Motion | None = None   # of the last goal, if it was reached or replaced
        self._pose_pub: GraspPosePublisher | None = None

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
        self.publisher_timer = robot_timer(self, 1.0 / PUBLISH_HZ, self.publisher_callback)
        self._go_on_timer = robot_timer(
            self, self.controller.dt, self._go_on, MutuallyExclusiveCallbackGroup()
        )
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
            # SAFETY: no step of the last goal may follow the final command
            with self._turns.between():
                self._motion = None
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

    def _end_grasp(self, goal_handle, outcome: int, message: str):
        """Finish goal_handle with GraspFrameTarget.Result outcome constant."""
        if outcome == Result.REACHED:
            self.get_logger().info(f'grasp frame target reached: {message}')
            goal_handle.succeed()
        elif outcome == Result.CANCELED:
            self.get_logger().warning(f'grasp frame target canceled: {message}')
            goal_handle.canceled()
        else:
            logger = self.get_logger()
            (logger.debug if outcome == Result.REPLACED else logger.warning)(
                f'grasp frame target abort: {message}'
            )
            goal_handle.abort()
        result = Result()
        result.outcome = outcome
        result.success = outcome == Result.REACHED
        result.message = message
        return result

    def grasp_frame_target_callback(self, goal_handle):
        """
        Execute one direct /grasp_frame_target goal via Pink QP IK.

        A newer valid goal for at least the same arms replaces it, and the arms do not stop.
        """
        try:
            targets_pq = resolve_grasp_targets(self, goal_handle.request)
            targets = {
                ARMS[arm]: _pose_to_se3_matrix(pos, quat)
                for arm, (pos, quat) in targets_pq.items()
            }
            result = None
            if self._turns.begin(targets):
                try:
                    result = self._execute_grasp(goal_handle, targets)
                finally:
                    self._turns.end()
            # the newer goal moves the arms already while this one ends
            return result or self._end_grasp(goal_handle, Result.REPLACED, REPLACED)
        except (GoalError, StaleStateError) as error:
            return self._end_grasp(goal_handle, Result.FAILED, str(error))

    def _execute_grasp(self, goal_handle, targets: dict[str, np.ndarray]):
        """
        Drive targeted grasp frames via Pink IK until they are within the grasp tolerance.

        Return the goal's result, or None once a newer goal waits to replace it.
        """
        ctrl = self.controller
        motion = None
        try:
            motion = self._begin_motion(targets)
            return self._drive(goal_handle, motion, targets)
        finally:
            # a goal that was reached or replaced leaves its motion to _go_on() or the next goal
            if self._motion is None:
                ctrl.clear_frame_tasks()
                ctrl.bias_joints = None

    def _begin_motion(self, targets: dict[str, np.ndarray]) -> _Motion:
        """
        Set the solver to targets and return their motion.

        If the last goal's motion still moves joints, the solver goes on from their speed, and an
        arm without a target now goes on to its last one.
        """
        ctrl = self.controller
        last, self._motion = self._motion, None
        moving = last is not None and not last.converged
        if moving:
            targets = {**last.targets, **targets}
        motion = _Motion(targets, ctrl.arm_joint_ids(targets))
        ctrl.bias_joints = motion.joint_ids
        ctrl.clear_frame_tasks()
        for arm, mat in targets.items():
            ctrl.add_frame_task(f'{arm}_grasp', self._frames[arm], mat)
        if not moving:
            ctrl.update_ik_solver()
        # SAFETY: only after update_ik_solver(), which may change the torque bias a cancel's stop
        # measures from: with the bias before it the stopped arms would step. Joints that move
        # keep what was measured while they rested
        motion.stop_ref = ctrl.stop_reference(
            motion.joint_ids, (last.joint_ids, last.stop_ref) if moving else None
        )
        return motion

    def _step_motion(self, motion: _Motion, steps: int = 1) -> None:
        """Move the joints by up to steps IK steps, or correct the hold once they stopped."""
        ctrl = self.controller
        if motion.converged:
            ctrl.steady_state_step()
            return
        for _ in range(steps):
            if float(np.max(np.abs(ctrl.control_step_reduced()))) < self.threshold_ik:
                motion.converged = True
                ctrl.init_steady_state()
                return

    def _go_on(self) -> None:
        """
        Step the motion of the last goal, if it was reached, while no other goal runs or waits.

        A goal is reached some way off its pose: the arms go on to it, and hold there.
        """
        with self._turns.between() as free:
            if not free or self._motion is None:
                return
            try:
                self._step_motion(self._motion)
            except Exception as error:
                # SAFETY: the last command holds; the next goal starts from the measured joints
                self._drop_motion()
                self.get_logger().error(f'the arms stop short of their goal: {error}')

    def _drop_motion(self) -> None:
        """Forget the last goal's motion."""
        self._motion = None
        self.controller.clear_frame_tasks()
        self.controller.bias_joints = None

    def _drive(self, goal_handle, motion: _Motion, targets: dict[str, np.ndarray]):
        """Step motion until targets are reached or the goal ends; None if it was replaced."""
        ctrl = self.controller
        timeout = self._goal_timeout(goal_handle.request.timeout)
        judge = GoalJudge(self.profile.grasp_tolerance)
        clock = ctrl.clock
        start_time = clock.now()
        reached = False
        blocked = None
        steps_owed = 1
        errors = {arm: (0.0, 0.0) for arm in ARMS}
        while clock.now() - start_time < timeout:
            step_start = clock.now()
            if self._turns.replaced():
                self._motion = motion
                return None
            self._step_motion(motion, steps_owed)

            if goal_handle.is_cancel_requested:
                ctrl.stop_joints(motion.joint_ids, motion.stop_ref)
                return self._end_grasp(goal_handle, Result.CANCELED, 'canceled')

            for arm in targets:
                errors[arm] = ctrl.frame_pose_error(self._frames[arm], targets[arm])
            fb = GraspFrameTarget.Feedback()
            fb.left_error_m, fb.left_error_rad = errors['left']
            fb.right_error_m, fb.right_error_rad = errors['right']
            goal_handle.publish_feedback(fb)

            if judge.reached(clock.now(), [errors[arm] for arm in targets]):
                reached = True
                break
            if (motion.converged and ctrl.steady_state_limited_joints
                    and not judge.within):
                blocked = ', '.join(
                    f'{n} q={q:+.3f} (limit {lim:+.3f})'
                    for n, q, lim in ctrl.steady_state_limited_joints
                )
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
            self._motion = motion
            return self._end_grasp(goal_handle, Result.REACHED, f'reached ({summary})')
        if blocked is not None:
            return self._end_grasp(
                goal_handle, Result.NOT_REACHED, f'pinned at limit ({blocked}; {summary})'
            )
        ctrl.stop_joints(motion.joint_ids, motion.stop_ref)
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

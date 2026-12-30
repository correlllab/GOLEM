#!/usr/bin/env python3
"""
Serve the /skill/<name> actions (both robots) from one node.

SkillsNode serves the Skill* actions of custom_ros_messages listed in
base.SKILL_ACTIONS. SkillsBase (base.py) holds the clients, camera caches,
perception pipeline and motion primitives; each skill's execute callback is a
mixin under skills/.

Skills run inside action-server execute callbacks and block there on inner
service and action futures, so the node spins on a MultiThreadedExecutor with
one reentrant callback group: the other threads keep the futures completing.

SAFETY: one skill runs at a time (actions/slot.py). A goal that comes while another skill
runs is aborted at once with 'busy: <skill> is running', before any of its code runs.
"""

import os

# One BLAS thread before numpy loads, as frame_task_server; the grasp reach process
# (skills/grasp_reach.py) inherits it. More make the reach check no faster and keep
# cores busy that the leg policy may share.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import time  # noqa: E402

import rclpy  # noqa: E402
from rclpy.action import ActionServer  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from custom_ros_messages.srv import PointObject as PointObjectSrv  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from .actions.slot import SkillSlot  # noqa: E402
from .base import SkillsBase, SKILL_ACTIONS  # noqa: E402
from .run_telemetry import describe_goal  # noqa: E402
from model_server.model_logging import ModelLogger, declare_logging_params  # noqa: E402
from .skills import (  # noqa: E402
    NavigateSkill, GraspSkill, PlaceSkill,
    FrontierExploreSkill, StepSkill, LocateSkill, FindObject,
    PointObject, ApplyWrenchSkill, TuckArmsSkill,
)
from .skills.step import is_still  # noqa: E402

# s of steady time: the longest an ended skill waits for the robot to stop before the next may run
STOP_WAIT_SEC = 10.0
STOP_POLL_SEC = 0.05


class SkillsNode(SkillsBase, NavigateSkill, GraspSkill, PlaceSkill,
                 FrontierExploreSkill, StepSkill, LocateSkill,
                 FindObject, PointObject, ApplyWrenchSkill, TuckArmsSkill):
    """Serve every /skill/<name> action on top of SkillsBase."""

    def __init__(self):
        """Declare the logging toggles and create one action server per SKILL_ACTIONS entry."""
        super().__init__()

        log, viz, clear = declare_logging_params(self)
        self.logger = ModelLogger(self, 'skills', 'golem_skills', __file__,
                                  log=log, visualize=viz, clear=clear)
        self._skill_slot = SkillSlot()
        self._frontier_init()
        self._step_init()
        self._navigate_init()
        self._find_init()
        self._wrench_init()
        self._tuck_init()

        executors = {
            'navigate':   self._exec_navigate,
            'grasp':      self._exec_grasp,
            'place':      self._exec_place,
            'frontier_explore': self._exec_frontier_explore,
            'step':       self._exec_step,
            'locate':     self._exec_locate,
            'apply_wrench': self._exec_apply_wrench,
            'tuck_arms':  self._exec_tuck_arms,
        }
        goal_callbacks = {'frontier_explore': self._on_frontier_goal}
        self.skill_servers = {
            name: ActionServer(
                self, SKILL_ACTIONS[name][0], SKILL_ACTIONS[name][1],
                execute_callback=self._safe_exec(
                    name, SKILL_ACTIONS[name][0], executors[name]),
                cancel_callback=self._on_skill_cancel,
                callback_group=self._cb_group,
                **({'goal_callback': goal_callbacks[name]}
                   if name in goal_callbacks else {}),
            )
            for name in SKILL_ACTIONS
        }

        self.reset_memory_srv = self.create_service(
            Trigger, '~/reset_memory', self._on_reset_memory, callback_group=self._cb_group)
        self.point_object_srv = self.create_service(
            PointObjectSrv, '~/point_object', self._on_point_object,
            callback_group=self._cb_group)

        self.get_logger().info(
            f'golem_skills ready: serving {sorted(self.skill_servers)} on /skill/<name>')

    def _wait_stopped(self, succeeded):
        """
        Wait until the ended skill's motion is over, at most STOP_WAIT_SEC.

        Waits for the results of the goals the skill canceled, which come when the arms or
        Nav2 have ended them, and, unless it succeeded, for the base to stand still by the
        step skill's test: the legs carry the base on after a canceled walk.
        """
        end = time.monotonic() + STOP_WAIT_SEC
        while self._open_results:
            result = self._open_results.pop()
            self._wait_future(result, end - time.monotonic())
            if not result.done():
                self.get_logger().error('the robot may still be moving: a canceled goal did '
                                        'not end; the next skill may start')
                return
        if succeeded:
            return
        cfg, samples = self._step_config(), []
        while time.monotonic() < end and self.context.ok():
            got, _ = self._step_base_pose()
            if got is None or got[1] > cfg.odom_timeout:
                self.get_logger().warn('the robot may still be moving: no fresh odometry to '
                                       'tell; the next skill may start')
                return
            samples.append((self.robot_now(), *got[0]))
            if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                return
            time.sleep(STOP_POLL_SEC)
        self.get_logger().error(
            f'the robot may still be moving: its base is not still {STOP_WAIT_SEC:.0f} s after '
            'the skill; the next skill may start')

    def _safe_exec(self, label, action_type, fn):
        """
        Wrap a skill execute callback: one skill at a time, and an exception aborts the goal.

        SAFETY: the slot is taken before anything of the skill runs, since starting one
        clears the running one's halt reasons, and it is left only once the robot has
        stopped, however the skill ended.

        The wrapper logs the call (ModelLogger) and the run's telemetry, and any
        escaping exception aborts the goal with 'internal error: ...' instead
        of leaving it stuck in EXECUTING.
        """
        def _refuse(goal_handle, why):
            """Abort a goal that may not run now; nothing of its skill has run."""
            result = action_type.Result()
            result.success, result.message = False, why
            if hasattr(result, 'outcome'):
                result.outcome = action_type.Result.REFUSED
            self.get_logger().warn(f'[{label}] refused a goal: {why}')
            goal_handle.abort()
            return result

        def execute(goal_handle):
            """Run the goal in the slot, or refuse it."""
            refusal = self._skill_slot.enter(label)
            if refusal is not None:
                return _refuse(goal_handle, refusal)
            succeeded = False
            try:
                result = _cb(goal_handle)
                succeeded = bool(getattr(result, 'success', False))
                return result
            finally:
                try:
                    self._wait_stopped(succeeded)
                finally:
                    self._skill_slot.leave()

        def _cb(goal_handle):
            """Run `fn` on the goal and record its outcome."""
            rec = self.logger.start()
            rec.set(skill=label, request=describe_goal(goal_handle.request))
            self._log_head_frame(rec, f'{label}_start')
            # None unless recording is on, the skill is recorded and no
            # recorder is active
            run_rec = self._start_run_telemetry(label, goal_handle)
            try:
                result = fn(goal_handle)
                success = bool(getattr(result, 'success', False))
                message = getattr(result, 'message', '')
                rec.finish(success=success, message=message)
                self._finish_run_telemetry(run_rec, success=success, message=message)
                return result
            except Exception as e:
                self.get_logger().error(f'[{label}] internal error: {e}')
                result = action_type.Result()
                result.success = False
                result.message = f'internal error: {e}'
                goal_handle.abort()
                rec.finish(success=False, message=result.message)
                self._finish_run_telemetry(run_rec, success=False,
                                           message=result.message)
                return result

        return execute

    def _on_reset_memory(self, request, response):
        """
        Forget every remembered object, hold and last grasp outcome; refuse while a skill runs.

        For a new episode, or after objects were moved by hand: the object memory
        (target_memory.ObjectMemory) and the outcome /skill/place reads
        (_last_grasp_outcome) start empty. The grippers are not touched.
        """
        refusal = self._skill_slot.enter('reset_memory')
        if refusal is not None:
            response.success = False
            response.message = f'refused: {refusal}; reset when it has ended'
            return response
        try:
            objects, holds = self.object_memory.clear()
            outcome = self._last_grasp_outcome
            self._last_grasp_outcome = None
        finally:
            self._skill_slot.leave()
        response.success = True
        response.message = (
            f'cleared {objects} remembered object(s), {holds} hold(s) and '
            + ('the last grasp outcome' if outcome is not None else 'no grasp outcome'))
        self.get_logger().info(f'reset_memory: {response.message}')
        return response

    def _log_head_frame(self, rec, tag):
        """Save the latest head-camera frame captioned with `tag`, when visualization is on."""
        if not self.logger.visualize:
            return
        img = self.latest_image()
        if img is None:
            return
        try:
            import cv2
            import numpy as np
            buf = np.frombuffer(bytes(img.data), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                return
            cv2.putText(bgr, tag, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2, cv2.LINE_AA)
            rec.save_overlay(tag, bgr)
        except Exception as e:
            self.get_logger().warn(f'head-frame viz failed: {e}')


def main():
    """Spin SkillsNode on an 8-thread MultiThreadedExecutor until interrupted."""
    rclpy.init()
    node = SkillsNode()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

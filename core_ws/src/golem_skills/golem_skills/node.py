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
"""

import os

# One BLAS thread before numpy loads, as frame_task_server; the grasp reach process
# (skills/grasp_reach.py) inherits it. More make the reach check no faster and keep
# cores busy that the leg policy may share.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import threading  # noqa: E402

import rclpy  # noqa: E402
from rclpy.action import ActionServer, GoalResponse  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from .base import SkillsBase, SKILL_ACTIONS  # noqa: E402
from .run_telemetry import describe_goal  # noqa: E402
from model_server.model_logging import ModelLogger, declare_logging_params  # noqa: E402
from .skills import (  # noqa: E402
    OpenDoorSkill, CloseDoorSkill, OpenLidSkill, CloseLidSkill, NavigateSkill,
    GraspSkill, PickPlaceSkill, PlaceSkill, PressSkill, SlideRackSkill, TurnSkill,
    FrontierExploreSkill, StepSkill, LocateSkill, FindObject,
)


class SkillsNode(SkillsBase, OpenDoorSkill, CloseDoorSkill, OpenLidSkill,
                 CloseLidSkill, NavigateSkill, GraspSkill, PickPlaceSkill, PlaceSkill,
                 PressSkill, SlideRackSkill, TurnSkill, FrontierExploreSkill,
                 StepSkill, LocateSkill, FindObject):
    """Serve every /skill/<name> action on top of SkillsBase."""

    def __init__(self):
        """Declare the logging toggles and create one action server per SKILL_ACTIONS entry."""
        super().__init__()

        log, viz, clear = declare_logging_params(self)
        self.logger = ModelLogger(self, 'skills', 'golem_skills', __file__,
                                  log=log, visualize=viz, clear=clear)
        self._frontier_init()
        self._step_init()
        self._navigate_init()
        self._find_init()

        executors = {
            'open_door':  self._exec_open_door,
            'close_door': self._exec_close_door,
            'open_lid':   self._exec_open_lid,
            'close_lid':  self._exec_close_lid,
            'navigate':   self._exec_navigate,
            'grasp':      self._exec_grasp,
            'pick_place': self._exec_pick_place,
            'place':      self._exec_place,
            'press':      self._exec_press,
            'slide_rack': self._exec_slide_rack,
            'turn_lever': self._exec_turn,
            'twist_knob': self._exec_turn,
            'frontier_explore': self._exec_frontier_explore,
            'step':       self._exec_step,
            'locate':     self._exec_locate,
        }
        # Reserve the shared step state before accepting a goal on the reentrant executor.
        self._step_slot = threading.Lock()
        goal_callbacks = {
            'frontier_explore': self._on_frontier_goal,
            'step': self._on_step_goal,
        }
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

        # skill goals executing now (pick_place's inner grasp counts too), which
        # reset_memory refuses to run under
        self._active_goals = 0
        self._active_lock = threading.Lock()
        self.reset_memory_srv = self.create_service(
            Trigger, '~/reset_memory', self._on_reset_memory, callback_group=self._cb_group)

        self.get_logger().info(
            f'golem_skills ready: serving {sorted(self.skill_servers)} on /skill/<name>')

    def _on_step_goal(self, _request):
        """Reject concurrent steps before they can change the active walk or publish zeros."""
        return GoalResponse.ACCEPT if self._step_slot.acquire(False) else GoalResponse.REJECT

    def _safe_exec(self, label, action_type, fn):
        """
        Wrap a skill execute callback so an escaping exception aborts the goal.

        The wrapper logs the call (ModelLogger) and the run's telemetry, and an
        exception (including a stub's NotImplementedError) aborts the goal with
        'internal error: ...' instead of leaving it stuck in EXECUTING.
        """
        def _cb(goal_handle):
            """Run `fn` on the goal and record its outcome."""
            rec = self.logger.start()
            rec.set(skill=label, request=describe_goal(goal_handle.request))
            self._log_head_frame(rec, f'{label}_start')
            # None unless recording is on, the skill is recorded and no
            # recorder is active (pick_place's inner grasp shares the outer one)
            run_rec = self._start_run_telemetry(label, goal_handle)
            with self._active_lock:
                self._active_goals += 1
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
            finally:
                with self._active_lock:
                    self._active_goals -= 1
        if label != 'step':
            return _cb

        def execute_step(goal_handle):
            """Release the slot after the final stop commands, even on a telemetry error."""
            try:
                return _cb(goal_handle)
            finally:
                self._step_slot.release()

        return execute_step

    def _on_reset_memory(self, request, response):
        """
        Forget every remembered object, hold and last grasp outcome; refuse while a goal runs.

        For a new episode, or after objects were moved by hand: the object memory
        (target_memory.ObjectMemory) and the outcome /skill/place reads
        (_last_grasp_outcome) start empty. The grippers are not touched.
        """
        with self._active_lock:
            if self._active_goals > 0:
                response.success = False
                response.message = (f'refused: {self._active_goals} skill goal(s) executing; '
                                    'reset when they have ended')
                return response
            objects, holds = self.object_memory.clear()
            outcome = self._last_grasp_outcome
            self._last_grasp_outcome = None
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

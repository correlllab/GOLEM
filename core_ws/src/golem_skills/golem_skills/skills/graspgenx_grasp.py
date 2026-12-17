"""
Execute /skill/graspgenx_grasp: 6-DOF grasps from graspgen_server with reach filtering.

Flow:
  1. Verify the robot has a GraspGenX gripper model and warm the IK reach checker.
  2. Move arms to 'prep' (out of the head camera's view).
  3. Detect the object with yolo_server, then segment it with sam_server.
  4. Open the gripper and call graspgen_server (grasp_synthesis.graspgenx).
  5. Reach-check and approach candidates, close, verify grip, and lift 10 cm.
"""

from ..grasp_synthesis import graspgenx
from .grasp import OPEN_PERCENT
from .grasp_markers import TARGET_FRAME


class GraspGenXGraspSkill:
    """Provide /skill/graspgenx_grasp's execute callback to SkillsNode."""

    def _exec_graspgenx_grasp(self, gh):
        """Grasp goal.target_object with filtered, reach-checked GraspGenX 6-DOF poses."""
        try:
            return self._graspgenx_grasp(gh)
        finally:
            self.drop_tf(TARGET_FRAME)

    def _graspgenx_grasp(self, gh):
        """Run the GraspGenX grasp pipeline."""
        goal = gh.request
        run, arm, obj, err = self._start_grasp_run(
            gh, 'graspgenx_grasp', needs_graspgen=True)
        if err:
            return run.abort(err)
        # Warm the IK reach-check child process in the background while perception runs.
        self._reach_model_start()

        if not run.phase('detect_object', 0.0):
            return run.result
        if not self.goto_posture('prep', self.postures.prep, outer_gh=gh):
            return run.abort("move to 'prep' before detection failed")

        def fail(message):
            """Lift the hand clear, then abort with `message`."""
            self._retreat_after_failure(arm, gh)
            return run.abort(message)

        box, image = self.detect_object_yolo(obj, run, gh, arm)
        if gh.is_cancel_requested or run.remaining() <= 0.0:
            return fail('detection canceled or timed out')
        obj_cloud, scene, err = self.segment_object(obj, box, gh, image=image)
        if err:
            return fail(err)

        if arm is None:
            arm = self._closest_arm(obj_cloud.mean(axis=0))
        self._note_run_arm(arm)
        if not self.open_gripper(arm, OPEN_PERCENT):
            return fail('gripper pre-open failed')

        if not run.phase('approach_grasp', 0.4):
            return run.result
        inp = self._build_synthesis_input(goal, obj, arm, obj_cloud, scene)
        cands, err = graspgenx.synthesize_filtered(inp)
        if err or not cands.grasps:
            return fail(err or f'graspgenx_grasp produced no grasp for {obj!r}')

        return self._execute_grasp(
            run, gh, goal, 'graspgenx_grasp', obj, arm, cands,
            obj_cloud, scene, reset=('prep', self.postures.prep),
            reach_check=True)

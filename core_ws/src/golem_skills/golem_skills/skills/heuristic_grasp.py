"""
Execute /skill/heuristic_grasp: fixed level-wrist grasps at the object centroid.

Flow:
  1. Move arms to 'prep' (out of the head camera's view).
  2. Detect the object with yolo_server, then segment it with sam_server.
  3. Open the gripper and generate level-wrist grasps (grasp_synthesis.heuristic).
  4. Approach the first reachable candidate, close, verify grip, and lift 10 cm.
"""

from ..grasp_synthesis import heuristic
from .grasp import OPEN_PERCENT
from .grasp_markers import TARGET_FRAME


class HeuristicGraspSkill:
    """Provide /skill/heuristic_grasp's execute callback to SkillsNode."""

    def _exec_heuristic_grasp(self, gh):
        """Grasp goal.target_object with fixed level-wrist centroid grasps."""
        try:
            return self._heuristic_grasp(gh)
        finally:
            self.drop_tf(TARGET_FRAME)

    def _heuristic_grasp(self, gh):
        """Run the heuristic grasp pipeline."""
        goal = gh.request
        run, arm, obj, err = self._start_grasp_run(gh, 'heuristic_grasp')
        if err:
            return run.abort(err)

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
        cands, err = heuristic.synthesize(inp)
        if err or not cands.grasps:
            return fail(err or f'heuristic_grasp produced no grasp for {obj!r}')

        return self._execute_grasp(
            run, gh, goal, 'heuristic_grasp', obj, arm, cands,
            obj_cloud, scene, reset=('prep', self.postures.prep))

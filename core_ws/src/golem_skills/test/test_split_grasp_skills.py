"""
Test the five split grasp skills and the YOLO + SAM detection helpers.

No ROS graph is needed; importing the skills needs the workspace's messages.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from geometry_msgs.msg import Point, PoseStamped
from custom_ros_messages.action import SkillGrasp
from custom_ros_messages.msg import Detection

from golem_skills.base import GRASP_SKILLS, RECORDED_SKILLS, SKILL_ACTIONS
from golem_skills.grasp_synthesis.common import approach_from_az_pitch, level_pose
from golem_skills.robots import postures, robot_profile
from golem_skills.skills.antipodal_grasp import AntipodalGraspSkill
from golem_skills.skills.centroid_grasp import CentroidGraspSkill
from golem_skills.skills.grasp import GraspSkill
from golem_skills.skills.grasp_detection import (
    select_closest_yolo_box, yolo_label_matches)
from golem_skills.skills.graspgenx_grasp import GraspGenXGraspSkill
from golem_skills.skills.heuristic_grasp import HeuristicGraspSkill
from golem_skills.skills.top_down_grasp import TopDownGraspSkill


def _det(cls_name, box, prob=0.9):
    """Build a custom_ros_messages Detection from class name, [x1,y1,x2,y2], and prob."""
    d = Detection()
    d.cls = cls_name
    d.bbox_min = Point(x=float(box[0]), y=float(box[1]), z=0.0)
    d.bbox_max = Point(x=float(box[2]), y=float(box[3]), z=0.0)
    d.prob = float(prob)
    return d


def test_five_grasp_skills_are_registered_and_generic_grasp_is_removed():
    """SKILL_ACTIONS serves the five grasp skills (all SkillGrasp) and no /skill/grasp."""
    expected = {
        'heuristic_grasp': '/skill/heuristic_grasp',
        'top_down_grasp': '/skill/top_down_grasp',
        'centroid_grasp': '/skill/centroid_grasp',
        'antipodal_grasp': '/skill/antipodal_grasp',
        'graspgenx_grasp': '/skill/graspgenx_grasp',
    }
    assert 'grasp' not in SKILL_ACTIONS
    assert GRASP_SKILLS == set(expected)
    assert GRASP_SKILLS <= RECORDED_SKILLS
    for name, action_name in expected.items():
        assert SKILL_ACTIONS[name] == (SkillGrasp, action_name)


@pytest.mark.parametrize('det_cls,target,expected', [
    ('mug', 'mug', True),
    ('Mug', '  mug ', True),
    ('BusBar', 'bus bar', True),
    ('bus_bar', 'BusBar', True),
    ('OrageCover', 'orange cover', True),
    ('ScrewHole', 'screw hole', True),
    ('bolt', 'nut', False),
    ('', 'mug', False),
])
def test_yolo_label_matches_handles_case_spacing_and_aliases(det_cls, target, expected):
    """YOLO class names match case-insensitively and across known battery-workcell aliases."""
    assert yolo_label_matches(det_cls, target) is expected


def test_select_closest_yolo_box_picks_nearest_instance_to_arm():
    """Among multiple matching YOLO boxes, the one closest in pelvis coordinates wins."""
    far = _det('Screw', [10, 10, 30, 30], prob=0.99)
    near = _det('Screw', [50, 50, 70, 70], prob=0.80)
    other = _det('Nut', [60, 60, 80, 80], prob=0.99)
    pts = {10.0: np.array([0.8, 0.2, 0.0]), 50.0: np.array([0.4, -0.2, 0.0])}

    chosen = select_closest_yolo_box(
        [far, near, other], 'screw', lambda b: pts[b[0]], np.array([0.3, -0.2, 0.0]))
    assert chosen == [50.0, 50.0, 70.0, 70.0]


def test_select_closest_yolo_box_falls_back_to_confidence_without_depth():
    """Without usable depth for any box, the highest-confidence matching YOLO box wins."""
    low = _det('mug', [10, 10, 30, 30], prob=0.7)
    high = _det('mug', [40, 40, 60, 60], prob=0.95)
    assert select_closest_yolo_box(
        [low, high], 'mug', lambda _: None, np.zeros(3)) == [40.0, 40.0, 60.0, 60.0]
    assert select_closest_yolo_box([low], 'bottle', lambda _: None, np.zeros(3)) is None


class _FakeSkillNode(
    GraspSkill, HeuristicGraspSkill, TopDownGraspSkill,
    CentroidGraspSkill, AntipodalGraspSkill, GraspGenXGraspSkill,
):
    """Minimal stand-in node to test each grasp skill's pipeline without ROS."""

    def __init__(self, robot_name='h12'):
        """Wire fake robot profile, postures, perception and execution recorders."""
        self.robot = robot_profile(robot_name)
        self.postures = postures(self.robot, 'golem_upper_ik')
        self._last_grasp_outcome = None
        self.calls = []
        self.executed = None

    def get_logger(self):
        """Return a no-op logger."""
        return SimpleNamespace(info=lambda *_: None, warn=lambda *_: None,
                               error=lambda *_: None)

    def robot_now(self):
        """Return fixed robot time."""
        return 10.0

    def _validated_arm(self, goal):
        """Validate arm as SkillsBase does."""
        arm = goal.arm.strip().lower()
        return arm if arm in ('left', 'right') else None

    def _timeout_sec(self, goal):
        """Return no deadline."""
        return float('inf')

    def drop_tf(self, frame):
        """Record TARGET_FRAME cleanup."""
        self.calls.append(('drop_tf', frame))

    def _reach_model_start(self):
        """Record reach-model startup."""
        self.calls.append(('reach_model_start',))

    def goto_posture(self, name, posture, outer_gh=None):
        """Record posture move and succeed."""
        self.calls.append(('goto_posture', name))
        return True

    def detect_object_yolo(self, obj, run, gh, arm=None):
        """Record YOLO call and return a fake box and image."""
        self.calls.append(('yolo', obj, arm))
        return [10.0, 20.0, 40.0, 50.0], 'fake_img'

    def segment_object(self, obj, box, gh, image=None):
        """Record SAM call and return a synthetic box cloud."""
        self.calls.append(('sam', obj, box, image))
        rng = np.random.default_rng(0)
        cloud = (np.array([0.45, -0.2, 0.05])
                 + (rng.random((200, 3)) - 0.5) * np.array([0.04, 0.08, 0.05]))
        return cloud.astype(np.float32), None, None

    def _closest_arm(self, centroid_p):
        """Pick right arm for negative Y."""
        return 'right'

    def _note_run_arm(self, arm):
        """Record chosen arm."""
        self.calls.append(('note_arm', arm))

    def open_gripper(self, arm, amount):
        """Record gripper pre-open."""
        self.calls.append(('open_gripper', arm, amount))
        return True

    def plan_grasp(self, cloud, gripper_name, frame, scene_cloud=None, arm=''):
        """Return one valid GraspGenX pose."""
        self.calls.append(('graspgen', gripper_name, arm))
        ps = PoseStamped()
        ps.header.frame_id = frame
        ps.pose = level_pose(cloud.mean(axis=0), approach_from_az_pitch(0.0, 30.0))
        return SimpleNamespace(grasps=[ps], scores=[0.9], gripper_width=0.04)

    def _execute_grasp(self, run, gh, goal, skill_name, obj, arm, cands,
                       obj_cloud, scene, reset, reach_check=False):
        """Record the final execution call and succeed."""
        self.executed = dict(
            skill=skill_name, obj=obj, arm=arm, n_cands=len(cands.grasps),
            reset_name=reset[0], reach_check=reach_check)
        return run.succeed('ok')

    def _retreat_after_failure(self, arm, gh):
        """Record failure retreat."""
        self.calls.append(('retreat', arm))


def _fake_gh(target='mug', arm='right', visual_servo=False):
    """Build a minimal ServerGoalHandle stand-in."""
    goal = SimpleNamespace(
        target_object=target, arm=arm, top_down=False,
        min_downward_pitch_deg=0.0, visual_servo=visual_servo,
        timeout=SimpleNamespace(sec=0, nanosec=0))
    return SimpleNamespace(
        request=goal, is_cancel_requested=False,
        publish_feedback=lambda *_: None,
        succeed=lambda: None, abort=lambda: None, canceled=lambda: None)


@pytest.mark.parametrize('method_attr,skill_name,expected_reset,expected_reach', [
    ('_exec_heuristic_grasp', 'heuristic_grasp', 'prep', False),
    ('_exec_top_down_grasp', 'top_down_grasp', 'prep', False),
    ('_exec_centroid_grasp', 'centroid_grasp', 'prep', False),
    ('_exec_antipodal_grasp', 'antipodal_grasp', 'prep', False),
    ('_exec_graspgenx_grasp', 'graspgenx_grasp', 'prep', True),
])
def test_each_grasp_skill_calls_yolo_then_sam_then_executes(
        method_attr, skill_name, expected_reset, expected_reach):
    """Every grasp skill runs prep -> YOLO -> SAM -> synthesis -> execute with its own settings."""
    node = _FakeSkillNode('h12')
    res = getattr(node, method_attr)(_fake_gh())
    assert res.success is True
    assert node.executed['skill'] == skill_name
    assert node.executed['reset_name'] == expected_reset
    assert node.executed['reach_check'] is expected_reach
    assert node.executed['n_cands'] >= 1
    posture_calls = [c[1] for c in node.calls if c[0] == 'goto_posture']
    assert posture_calls == ['prep']
    names = [c[0] for c in node.calls]
    assert names.index('goto_posture') < names.index('yolo') < names.index('sam')
    assert ('drop_tf', 'graspgenx_target_frame') in node.calls
    if expected_reach:
        assert ('reach_model_start',) in node.calls
        assert any(c[0] == 'graspgen' for c in node.calls)


def test_graspgenx_grasp_refuses_g1_before_moving():
    """/skill/graspgenx_grasp refuses robots with no GraspGenX gripper before moving the arm."""
    node = _FakeSkillNode('g1')
    res = node._exec_graspgenx_grasp(_fake_gh())
    assert res.success is False
    assert 'GraspGenX' in res.message
    assert not any(c[0] == 'goto_posture' for c in node.calls)


def test_grasp_approach_uses_ompl_planning():
    """_approach_pregrasp calls servo_frame_to_world with do_plan=True."""
    seen = []
    node = _FakeSkillNode('h12')
    node.servo_frame_to_world = lambda *a, **kw: (seen.append(kw), True)[1]
    pregrasp = level_pose(np.array([0.45, -0.2, 0.05]), approach_from_az_pitch(0.0, 30.0))
    run = SimpleNamespace(remaining=lambda: 60.0)
    gh = _fake_gh()
    assert GraspSkill._approach_pregrasp(
        node, 'right_graspgenx_frame', pregrasp, run, gh, pregrasp_w=pregrasp)
    assert len(seen) == 1
    assert seen[0]['do_plan'] is True

"""
Test the lift after a grasp: a ladder of absolute rungs straight up from the grasp pose.

The lift runs on a stand-in node (frames, the servo, a log); no ROS graph is needed.
Importing the skill needs the workspace's messages.
"""

from types import SimpleNamespace

from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import pytest

from golem_skills.robots import robot_profile, SLAM_FRAME
from golem_skills.skills.grasp import GraspOutcome, GraspSkill, LIFT_HEIGHT, LIFT_STEP

GRASP_POSE = Pose(position=Point(x=0.5, y=0.2, z=-0.1), orientation=Quaternion(w=1.0))


class _Node:
    """Stand in for the skills node: the profile, a pinch offset, and a servo that records."""

    def __init__(self, fail_at=None, offset=np.eye(4)):
        """fail_at: the rung (from 1) whose servo move fails, or None; offset: 4x4 or None."""
        self.robot = robot_profile('h12')
        self.world_frame = SLAM_FRAME
        self.offset = offset
        self.fail_at = fail_at
        self.moves = []

    def _pinch_frame_offset(self, arm):
        """Return the stand-in's GraspGenX -> pinch offset."""
        return self.offset

    def _servo_pose(self, frame, pose, world_ok, gh, do_plan, **kwargs):
        """Record the move and say whether it reached."""
        self.moves.append((frame, pose.position.z, world_ok, do_plan))
        return len(self.moves) != self.fail_at

    def _transform_pose(self, pose, source_frame, target_frame):
        """Return `pose` unchanged: the stand-in's world frame is the pelvis frame."""
        return pose

    def get_logger(self):
        """Return a logger that drops what it is told."""
        return SimpleNamespace(info=lambda text: None, warn=lambda text: None)


def _lift(node, frame=SLAM_FRAME, remaining=60.0, cancel=False):
    """Lift the left hand of a grasp anchored in frame; return _lift_grasped's reason."""
    outcome = GraspOutcome(arm='left', pose=GRASP_POSE, frame=frame, score=1.0)
    run = SimpleNamespace(remaining=lambda: remaining)
    gh = SimpleNamespace(is_cancel_requested=cancel)
    return GraspSkill._lift_grasped(node, outcome, run, gh)


def test_the_lift_is_absolute_rungs_up_from_the_grasp_pose_on_the_pinch_frame():
    """Each rung is LIFT_STEP more above the grasp pose, unplanned, on the hand's pinch frame."""
    node = _Node()
    assert _lift(node) is None
    rungs = int(round(LIFT_HEIGHT / LIFT_STEP))
    assert [frame for frame, _, _, _ in node.moves] == ['left_grasp_frame'] * rungs
    np.testing.assert_allclose([z for _, z, _, _ in node.moves],
                               [GRASP_POSE.position.z + (k + 1) * LIFT_STEP for k in range(rungs)])
    assert all(world_ok and not do_plan for _, _, world_ok, do_plan in node.moves)


def test_a_grasp_without_a_world_anchor_lifts_in_the_pelvis_frame():
    """A grasp pose in the pelvis frame is lifted there, without the world servo."""
    node = _Node()
    assert _lift(node, frame='pelvis') is None
    assert not any(world_ok for _, _, world_ok, _ in node.moves)


def test_a_rung_that_fails_ends_the_lift_with_how_far_it_got():
    """The first rung the arm does not reach ends the lift, naming its height."""
    node = _Node(fail_at=2)
    assert '10cm of 10cm' in _lift(node)
    assert len(node.moves) == 2


def test_no_pinch_offset_a_cancel_or_the_timeout_moves_nothing():
    """Without the frames' offset, on a cancel or past the deadline the arm is not moved."""
    for node, kwargs in ((_Node(offset=None), {}), (_Node(), {'cancel': True}),
                         (_Node(), {'remaining': 0.0})):
        assert _lift(node, **kwargs)
        assert node.moves == []


def test_an_outcome_starts_without_a_lift_error():
    """A GraspOutcome's lift_error is None until a lift sets it."""
    assert GraspOutcome(arm='left', pose=GRASP_POSE, frame='pelvis', score=1.0).lift_error is None


def test_the_lift_goes_up_the_pelvis_in_an_upside_down_world_frame():
    """With the world frame upside down (the raw MID-360's camera_init), up is world -Z."""
    from golem_skills.skills.grasp import lift_up
    from golem_skills.perception_utils import matrix_to_pose, pose_to_matrix

    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    def transform_pose(pose, src, dst):
        """Map a pelvis pose into a world frame turned 180 deg about x."""
        return matrix_to_pose(flip @ pose_to_matrix(pose))

    assert lift_up(transform_pose, 'camera_init') == pytest.approx([0.0, 0.0, -1.0])
    assert lift_up(lambda *a: None, 'camera_init') is None

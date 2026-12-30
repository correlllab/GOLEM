"""Test that a grasp is planned and frozen into the world with one pelvis pose."""

import math
from types import SimpleNamespace

from golem_skills.grasp_synthesis.common import pose_at
from golem_skills.perception_utils import matrix_to_pose, pose_to_matrix
from golem_skills.skills.grasp import GraspSkill
import numpy as np
import pytest


def _pelvis(x, yaw):
    """Return a pelvis world pose `x` m forward and turned `yaw` rad."""
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[0, 3] = x
    return T


class SwayingNode:
    """Stand in for the skills node on a swaying base."""

    world_frame = 'camera_init'
    _follow_pelvis = GraspSkill._follow_pelvis
    _snapshot_targets = GraspSkill._snapshot_targets

    def __init__(self, pelvis):
        """Start with the pelvis at world pose `pelvis`, or without the world TF (None)."""
        self.pelvis = pelvis

    def _pelvis_in_world(self):
        """Return the pelvis's world pose now."""
        return self.pelvis

    def _transform_pose(self, pose, _source, _target):
        """Return a pelvis-frame pose in the world as the pelvis stands now."""
        if self.pelvis is None:
            return None
        return matrix_to_pose(self.pelvis @ pose_to_matrix(pose))

    def get_logger(self):
        """Return a logger that drops its lines."""
        return SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)


def _freeze(node, seen_from, centre, sway_to):
    """Plan a grasp at `centre` (pelvis frame of the sighting), sway, and freeze it."""
    cloud = np.asarray([centre], dtype=float)
    cloud, _, _, centroid, planned_from = node._follow_pelvis(
        seen_from, cloud, None, None, cloud[0])
    grasp = SimpleNamespace(pose=pose_at(centroid), header=SimpleNamespace(frame_id='pelvis'))
    node.pelvis = sway_to
    return node._snapshot_targets(SimpleNamespace(grasps=[grasp]), centroid, planned_from)


def test_a_sway_between_planning_and_freezing_does_not_move_the_target():
    """The frozen centre and grasp are where the object was seen, whatever the base did since."""
    seen_from, centre = _pelvis(0.0, 0.0), (0.4, 0.2, -0.1)
    targets = _freeze(SwayingNode(_pelvis(0.02, 0.05)), seen_from, centre, _pelvis(0.06, -0.04))
    assert targets.have_world
    c = targets.centroid_w.position
    assert (c.x, c.y, c.z) == pytest.approx(centre, abs=1e-9)
    want = pose_to_matrix(matrix_to_pose(
        _pelvis(0.02, 0.05) @ pose_to_matrix(targets.grasps_p[0])))
    assert pose_to_matrix(targets.grasps_w[0]) == pytest.approx(want, abs=1e-9)


def test_a_world_tf_lost_after_the_sighting_freezes_with_the_sightings_pose():
    """Clouds left where they were seen are frozen with that pose, not with a later one."""
    seen_from, centre = _pelvis(0.0, 0.0), (0.4, 0.2, -0.1)
    targets = _freeze(SwayingNode(None), seen_from, centre, _pelvis(0.06, -0.04))
    c = targets.centroid_w.position
    assert (c.x, c.y, c.z) == pytest.approx(centre, abs=1e-9)


def test_without_the_world_tf_the_raw_poses_are_driven():
    """No pelvis pose gives no world targets, as before."""
    targets = _freeze(SwayingNode(None), None, (0.4, 0.2, -0.1), None)
    assert not targets.have_world and targets.centroid_w is None
    assert targets.grasps_w == [None]


def test_a_held_look_keeps_the_cloud_with_the_hand():
    """What the hand holds sways with the base, so its cloud is asked for as held."""
    asked = []

    def head_sighting(*_a, **kwargs):
        """Record how the cloud is asked for; see nothing."""
        asked.append(kwargs)
        return None, None, 'nothing seen', None, []

    def find_box(*_a, **kwargs):
        """Record where the object is looked for."""
        asked.append(kwargs)
        return 'box', None

    node = SimpleNamespace(
        goto_posture=lambda *_a, **_k: True, head_frame=lambda: 'frame', find_box=find_box,
        head_sighting=head_sighting,
        _frame_pose_in_pelvis=lambda f: (
            matrix_to_pose(_pelvis(0.3, 0.1)) if f == 'pinch' else None),
        robot=SimpleNamespace(prep_posture={}, grasp_frames={'left': 'hand'},
                              pinch_frames={'left': 'pinch'}),
        get_logger=lambda: SimpleNamespace(info=lambda _m: None, warn=lambda _m: None))
    GraspSkill._held_look(node, None, None, 'left', 'cube', None)
    p = matrix_to_pose(_pelvis(0.3, 0.1)).position
    assert asked == [{'held_at': (p.x, p.y, p.z)}, {'held': True}]

"""Test the reach model's joint margin from an arm controller's target clip."""

import types

from golem_skills.goal_pool import load_target_limits
from golem_skills.reach_model import ReachModel
import numpy as np
import pytest


def _model(clip):
    """Return a ReachModel stand-in: one left wrist pitch at 0.40, limits +-0.49."""
    m = ReachModel.__new__(ReachModel)
    m.clip_limits = clip
    body = types.SimpleNamespace(
        names=['universe', 'left_wrist_pitch_joint'],
        joints=[None, types.SimpleNamespace(idx_q=0)],
        lowerPositionLimit=np.array([-0.49]), upperPositionLimit=np.array([0.49]))
    m.model = types.SimpleNamespace(model_body_reduced=body)
    m.ik = types.SimpleNamespace(q_reduced=np.array([0.40]))
    return m


def test_the_margin_is_from_the_clip_where_it_is_nearer():
    """A wrist at 0.40 has 0.09 rad to its limit but is past a 0.387 clip: margin < 0."""
    assert _model({}).joint_margin('left')[0] == pytest.approx(0.09)
    m, name = _model({'left_wrist_pitch_joint': (-0.387, 0.387)}).joint_margin('left')
    assert name == 'left_wrist_pitch_joint' and m == pytest.approx(-0.013)


def test_a_clip_wider_than_the_limit_changes_nothing():
    """The nearer bound counts: a clip outside the model's limit leaves the margin as it was."""
    assert _model({'left_wrist_pitch_joint': (-1.0, 1.0)}).joint_margin('left')[0] == \
        pytest.approx(0.09)


def test_the_target_limits_are_read_from_the_installed_export(tmp_path):
    """load_target_limits reads export.yaml's target_limits of the robot's policy folder."""
    folder = tmp_path / 'policies' / 'h12'
    folder.mkdir(parents=True)
    (folder / 'export.yaml').write_text(
        'target_limits:\n  left_wrist_pitch_joint:\n  - -0.387\n  - 0.3872\n')
    assert load_target_limits(str(tmp_path), 'h12') == {
        'left_wrist_pitch_joint': (-0.387, 0.3872)}

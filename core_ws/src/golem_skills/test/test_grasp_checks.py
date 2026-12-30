"""
Test the grasp skill's decisions after an approach: whether to close, and whether the grip holds.

No ROS graph is needed; importing the skill needs the workspace's messages.
"""

import pytest

from golem_skills.skills.grasp import (AXIS_APPROACH_MIN_FRACTION, EMPTY_GRIP_MAX_MM,
                                       OPEN_GRIP_MIN_MM, axis_approach_closes, grip_failure)


def test_an_axis_move_that_stops_at_its_first_step_does_not_close():
    """Nothing covered of a 7.5 cm move is a missed candidate, not a close in the air."""
    assert not axis_approach_closes(0.0, 0.075)


def test_an_axis_move_that_stops_near_the_part_closes():
    """A move stopped on its last step (5 of 7.5 cm covered) closes where it stopped."""
    assert axis_approach_closes(0.05, 0.075)
    assert axis_approach_closes(0.075, 0.075)


def test_the_close_threshold_is_the_minimum_fraction():
    """Exactly AXIS_APPROACH_MIN_FRACTION of the move closes; just under it does not."""
    depth = 0.08
    assert axis_approach_closes(AXIS_APPROACH_MIN_FRACTION * depth, depth)
    assert not axis_approach_closes(AXIS_APPROACH_MIN_FRACTION * depth - 1e-6, depth)


def test_a_move_with_no_depth_closes():
    """A grasp whose pre-grasp is already at the contact closes without an axis move."""
    assert axis_approach_closes(0.0, 0.0)


@pytest.mark.parametrize('aperture_mm', [0.0, 0.1, EMPTY_GRIP_MAX_MM])
def test_pads_together_is_an_empty_grip(aperture_mm):
    """An aperture at or below EMPTY_GRIP_MAX_MM after the close means nothing is held."""
    assert 'closed on nothing' in grip_failure(aperture_mm)


@pytest.mark.parametrize('aperture_mm', [EMPTY_GRIP_MAX_MM + 0.5, 21.4, 47.7, 89.9])
def test_an_aperture_on_a_part_is_a_grip(aperture_mm):
    """An aperture between the empty and the open bounds counts as holding the part."""
    assert grip_failure(aperture_mm) is None


@pytest.mark.parametrize('aperture_mm', [OPEN_GRIP_MIN_MM, 102.9, 108.1])
def test_jaws_left_open_are_no_grip(aperture_mm):
    """Fingers that stayed near fully open after the close hold nothing."""
    assert 'did not close' in grip_failure(aperture_mm)


def test_no_gripper_state_fails_the_grip():
    """Without a gripper state after the close the skill cannot claim a grasp."""
    assert 'no gripper state' in grip_failure(None)


@pytest.mark.parametrize('aperture_mm', [4.4, 8.4, 24.9])
def test_a_close_far_narrower_than_the_object_is_on_air(aperture_mm):
    """Against a 50 mm cube, an aperture under half its width is a close on nothing."""
    assert 'closed on nothing' in grip_failure(aperture_mm, 50.0)


@pytest.mark.parametrize('aperture_mm', [25.0, 49.7])
def test_a_close_near_the_object_width_holds_it(aperture_mm):
    """An aperture of at least half the object's width holds it."""
    assert grip_failure(aperture_mm, 50.0) is None


def test_the_width_across_the_jaws_follows_the_closing_axis():
    """A 50 x 20 mm box is 50 mm across jaws closing along x and 20 mm along y."""
    import numpy as np
    from golem_skills.grasp_synthesis.top_down import top_down_pose
    from golem_skills.skills.grasp import closing_width
    rng = np.random.default_rng(0)
    cloud = (rng.random((4000, 3)) - 0.5) * [0.05, 0.02, 0.03] + [0.35, -0.2, -0.2]
    along_y = top_down_pose((0.35, -0.2, -0.2))
    along_x = top_down_pose((0.35, -0.2, -0.2), 80.0, -90.0)
    assert closing_width(cloud, along_y) == pytest.approx(19.2, abs=1.0)
    assert closing_width(cloud, along_x) == pytest.approx(48.0, abs=1.5)
    assert closing_width(cloud[:2], along_x) is None


@pytest.mark.parametrize('yaw_deg', [-45.0, 0.0, 45.0])
def test_the_table_behind_a_held_block_does_not_make_the_grip_an_empty_one(yaw_deg):
    """The mask's strip of table beside and behind a 5 cm block does not count as its width."""
    import numpy as np
    from golem_skills.grasp_synthesis.top_down import top_down_pose
    from golem_skills.skills.grasp import closing_width
    rng = np.random.default_rng(0)
    top = rng.uniform((-0.025, -0.025, 0.05), (0.025, 0.025, 0.05), (2000, 3))
    front = rng.uniform((-0.025, -0.025, 0.0), (-0.025, 0.025, 0.05), (1500, 3))
    table = rng.uniform((0.05, -0.06, 0.0), (0.09, 0.06, 0.0), (300, 3))
    pose = top_down_pose((0.0, 0.0, 0.025), 60.0, yaw_deg)
    cloud = np.concatenate([top, front, table])
    width = closing_width(cloud, pose)
    assert width == pytest.approx(closing_width(np.concatenate([top, front]), pose), abs=2.0)
    assert grip_failure(49.1, width) is None
    assert 'closed on nothing' in grip_failure(8.4, width)


def test_a_held_object_reaches_to_its_farthest_end_without_the_table():
    """SAFETY: a pan gripped at its handle reaches to its far rim, the table's strip is not it."""
    import numpy as np
    from golem_skills.skills.grasp import held_reach
    rng = np.random.default_rng(0)
    pan = rng.uniform((0.0, -0.1, 0.03), (0.35, 0.1, 0.06), (4000, 3))
    table = rng.uniform((0.4, -0.2, 0.0), (0.6, 0.2, 0.0), (300, 3))
    pinch = (0.0, 0.0, 0.05)
    reach = held_reach(np.concatenate([pan, table]), None, pinch)
    assert 0.33 < reach < 0.37
    # a bottom no camera saw counts, and no cloud is no measure
    assert held_reach(pan, (0.0, 0.0, -0.45), pinch) == pytest.approx(0.5)
    assert held_reach(np.zeros((0, 3)), None, pinch) is None


def _candidates_of(name, size):
    """Return get_grasp_candidates' answer of method `name` for a box of `size` (m)."""
    from types import SimpleNamespace
    import numpy as np
    from golem_skills.grasp_synthesis import METHODS
    from golem_skills.skills.grasp import GraspSkill
    rng = np.random.default_rng(0)
    cloud = (rng.random((4000, 3)) - 0.5) * size + [0.45, 0.15, -0.2]
    skill = SimpleNamespace(
        plan_grasp=None, robot=SimpleNamespace(graspgen_gripper=None),
        get_logger=lambda: SimpleNamespace(info=lambda *_: None))
    goal = SimpleNamespace(min_downward_pitch_deg=0.0)
    return GraspSkill.get_grasp_candidates(
        skill, METHODS[name], goal, 'bar', 'left', cloud, None)


def test_a_bar_is_not_closed_on_along_its_length():
    """Of a 176 mm bar's grasps only those across it stay: the jaws open to 106 mm."""
    cands, err = _candidates_of('heuristic', [0.02, 0.18, 0.02])
    assert err is None
    assert cands.labels == ['heuristic-az90-pitch45', 'heuristic-az90-pitch10']
    assert len(cands.tiers) == len(cands.scores) == 2


def test_every_grasp_of_a_small_block_stays():
    """No grasp of a 5 cm block is left out."""
    cands, err = _candidates_of('heuristic', [0.05, 0.05, 0.05])
    assert err is None and len(cands.grasps) == 6


def test_an_object_too_wide_every_way_is_refused_with_its_width():
    """A 30 cm box gives no candidate, and the reason names its width and the jaws'."""
    cands, err = _candidates_of('heuristic', [0.30, 0.30, 0.10])
    assert cands is None
    assert 'too wide for the gripper' in err and '106 mm' in err

"""Check the random goals GraspFrameTargetGUI draws from the robot's kinematics."""
import numpy as np
import pytest

from golem_bringup.grasp_frame_target_gui import RANGES, position_bounds
from golem_bringup.random_arm_goals import ARMS, RandomArmGoals

pytest.importorskip('pinocchio')


@pytest.fixture(scope='module')
def goals():
    """Return the H1-2's sampler."""
    return RandomArmGoals('h12')


@pytest.mark.parametrize('arms', [('left',), ('right',), ARMS])
def test_goals_fit_the_sliders_and_spread(goals, arms):
    """A draw poses only its arms, within the sliders' ranges and all over the workspace."""
    rng = np.random.default_rng(0)
    draws = [goals.draw(arms, position_bounds(), rng) for _ in range(300)]
    assert all(set(goal) == set(arms) for goal in draws)
    for arm in arms:
        xyz = np.array([goal[arm][:3, 3] for goal in draws])
        for axis, column in zip('xyz', xyz.T):
            assert RANGES[axis][0] <= column.min() and column.max() <= RANGES[axis][1]
            assert np.ptp(column) > 0.5
        assert np.mean(xyz[:, 1] > 0) > 0.5 if arm == 'left' else np.mean(xyz[:, 1] < 0) > 0.5


def test_a_colliding_draw_is_never_a_goal(goals, monkeypatch):
    """Without a collision-free draw there is no goal."""
    monkeypatch.setattr(goals._pin, 'computeCollisions', lambda *args: True)
    assert goals.draw(ARMS, position_bounds(), np.random.default_rng(1)) is None


def test_the_collision_check_tells_clear_from_colliding(goals):
    """The model is clear with the arms at 0 and collides with both hands on one spot."""
    pin, model = goals._pin, goals._model

    def collides(q):
        """Return whether the robot collides with itself at q."""
        return pin.computeCollisions(
            model, goals._data, goals._geometry, goals._geometry_data, q, True)

    q = pin.neutral(model)
    assert not collides(q)
    for arm, sign in zip(ARMS, (-1, 1)):
        q[goals._joints[arm][2]] = sign * 1.5  # both forearms turned inward, across the body
    assert collides(q)


def test_the_poses_match_the_controllers_grasp_frames(goals, monkeypatch):
    """The sampler and golem_control agree on where a grasp frame is at the same joints."""
    from golem_control.model.profile import load_profile
    from golem_control.model.robot_model import RobotModel
    profile = load_profile('h12')
    model = RobotModel(profile)
    drawn = []
    monkeypatch.setattr(goals._pin, 'framesForwardKinematics',
                        lambda m, d, q, run=goals._pin.framesForwardKinematics:
                        (drawn.append(q.copy()), run(m, d, q)))
    goal = goals.draw(ARMS, position_bounds(), np.random.default_rng(2))
    arms = np.concatenate([drawn[-1][goals._joints[arm]] for arm in ARMS])
    for arm, frame in zip(ARMS, profile.grasp_frames):
        assert goal[arm] == pytest.approx(
            model.get_frame_transformation_reduced(frame.name, arms), abs=1e-6)


def test_a_robot_without_grasp_frames_in_its_model_is_refused():
    """The G1's model raises the error that the GUI turns into disabled buttons."""
    with pytest.raises(ValueError, match='grasp_frame'):
        RandomArmGoals('g1')

"""
Test the prediction of the arm guard's stops on moves recorded in the simulator.

data/calibration_moves.json has, for each move of an H1-2 calibration run, every body joint's
measured angle when the goal was sent, the goal and how it ended. The two that ended 'stopped'
were stopped by the arm guard and ended their runs.
"""

import json
import os

from golem_sys_id.hand_calibration.body_moves import BodyMoves
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

with open(os.path.join(os.path.dirname(__file__), 'data', 'calibration_moves.json')) as file:
    MOVES = json.load(file)
CLEAN = [name for name, move in MOVES.items() if move['ended'] == 'reached']


@pytest.fixture(scope='module')
def moves():
    """Return the H1-2's BodyMoves."""
    return BodyMoves('h12')


def goal_of(move):
    """Return a recorded move's goal as {arm: 4x4 pelvis pose}."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(move['goal']['rotation_xyzw']).as_matrix()
    T[:3, 3] = move['goal']['translation']
    return {move['arm']: T}


def grasp_of(moves, positions, arm):
    """Return `arm`'s grasp frame in the pelvis frame, 4x4, at the joints."""
    place, (w, x, y, z) = moves._control.grasp_poses(np.array(positions))[arm == 'right']
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), place
    return T


@pytest.mark.parametrize('name, links', [
    ('stop_0243', 'right_wrist_roll_link is closing on torso_link'),
    ('stop_0530', 'left_elbow_link is closing on torso_link')])
def test_the_recorded_stops_are_refused(moves, name, links):
    """SAFETY: both moves that the guard stopped are refused, for the links it named."""
    check = moves.check(moves.joints, MOVES[name]['joints_rad'], [goal_of(MOVES[name])])
    assert links in check.why


@pytest.mark.parametrize('name', CLEAN)
def test_clean_moves_are_still_allowed(moves, name):
    """Moves that ran without a stop pass, and end where they were sent."""
    move = MOVES[name]
    check = moves.check(moves.joints, move['joints_rad'], [goal_of(move)])
    assert check.why is None and check.distance_m > 0.0
    end = grasp_of(moves, check.positions, move['arm'])
    assert np.linalg.norm(end[:3, 3] - goal_of(move)[move['arm']][:3, 3]) < 0.02


def test_every_goal_starts_where_the_last_one_ended(moves):
    """A stop on the second move is found, and said to be there."""
    move = MOVES['stop_0530']
    here = {move['arm']: grasp_of(moves, move['joints_rad'], move['arm'])}
    check = moves.check(moves.joints, move['joints_rad'], [here, goal_of(move)])
    assert 'on move 2 of 2' in check.why


def test_an_arm_inside_the_reserve_can_leave_but_not_go_deeper(moves):
    """SAFETY: the way back out is open from where only the reserve is used up."""
    move = MOVES['stop_0530']
    guard, goal = moves._guard, goal_of(move)
    # along the refused way to where the plain guard still lets it stand
    inside = np.array(moves.check(moves.joints, move['joints_rad'], [goal]).positions)
    while guard.room(inside).min() > -0.003:
        step = np.array(moves.joints) == 'left_shoulder_roll_joint'
        inside = inside - 0.01 * step
    out = moves.check(moves.joints, inside, [
        {'left': grasp_of(moves, move['joints_rad'], 'left')}])
    assert out.why is None
    assert moves.check(moves.joints, inside, [goal]).why is not None


def test_a_missing_joint_is_an_error(moves):
    """SAFETY: a leg or torso angle that was not measured is never taken for zero."""
    with pytest.raises(ValueError, match='torso_joint'):
        keep = [i for i, joint in enumerate(moves.joints) if joint != 'torso_joint']
        moves.check([moves.joints[i] for i in keep], np.zeros(len(keep)), [])

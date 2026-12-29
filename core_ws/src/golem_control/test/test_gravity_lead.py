"""
Check the gravity lead: its formula, who may switch it on, and that only the actors read it.

    python -m pytest test/test_gravity_lead.py
"""

from dataclasses import replace

from golem_control.sensors.imu import (
    lead_gravity,
    projected_gravity,
    resolve_calibration,
    validate_calibration,
)
from golem_control.sensors.rotations import quat_from_rotvec
import numpy as np
import pytest

ROBOT = {'roll_deg': 1.29, 'pitch_deg': -1.53}
# gravity, gyro (rad/s) and the gravity 0.03 s on, from the policy's training code
EXAMPLES = [
    ([0, 0, -1], [0, 0.5, 0], [0.01499831, 0, -0.99988752]),
    ([0.04997917, 0, -0.99875026], [0, -0.5, 0], [0.03499398, 0, -0.99938752]),
    ([0, -0.03998933, -0.99920011], [0.8, 0, 0], [0, -0.06395172, -0.99795299]),
    ([0.09983342, 0.02984565, -0.99455645], [0.3, -1.2, 0.6],
     [0.06452229, 0.01908453, -0.99773376]),
    ([-0.04997917, -0.01997367, -0.99855052], [0, 0, 1],
     [-0.05057831, -0.01847427, -0.99854922]),
]


def export(**imu):
    """Return the part of an export.yaml that resolve_calibration reads."""
    return {'imu': {'source': 'lowstate', 'orientation': 'calibrated', **imu}}


@pytest.mark.parametrize('gravity, gyro, ahead', EXAMPLES)
def test_the_lead_is_the_one_the_policies_trained_with(gravity, gyro, ahead):
    """Five values of the training code come out the same."""
    got = lead_gravity(np.array(gravity, float), np.array(gyro, float), 0.03)
    np.testing.assert_allclose(got, ahead, atol=1e-6)


def test_no_lead_is_the_same_array():
    """lead_s 0 hands back the measured gravity itself, bit for bit."""
    gravity = np.array(EXAMPLES[3][0])
    assert lead_gravity(gravity, np.array([5.0, 5.0, 5.0]), 0.0) is gravity


def test_the_shipped_policy_gets_no_lead():
    """A calibrated export on a robot without the key has lead 0, and the note says so."""
    calibration, note = resolve_calibration(export(), dict(ROBOT))
    assert calibration['gravity_lead_s'] == 0.0 and 'gravity as measured' in note


def test_a_policy_trained_with_the_lead_brings_it():
    """calibrated_lead with its seconds switches the lead on, and the note names it."""
    calibration, note = resolve_calibration(
        export(orientation='calibrated_lead', gravity_lead_s=0.03), dict(ROBOT))
    assert calibration['gravity_lead_s'] == 0.03 and 'gravity 30 ms ahead' in note


def test_the_robots_own_lead_is_for_a_policy_without_one():
    """The robot's key alone switches the lead on for a calibrated export."""
    calibration, _ = resolve_calibration(export(), {**ROBOT, 'gravity_lead_s': 0.03})
    assert calibration['gravity_lead_s'] == 0.03


@pytest.mark.parametrize('imu, robot, told', [
    ({'orientation': 'calibrated_lead'}, 0.0, 'needs a gravity_lead_s'),
    ({'orientation': 'calibrated_lead', 'gravity_lead_s': 0.0}, 0.0, 'needs a gravity_lead_s'),
    ({'orientation': 'calibrated_lead', 'gravity_lead_s': 0.06}, 0.0, 'must be within'),
    ({'orientation': 'calibrated_lead', 'gravity_lead_s': float('nan')}, 0.0, 'must be within'),
    ({'gravity_lead_s': 0.03}, 0.0, 'needs imu.orientation calibrated_lead'),
    ({'orientation': 'calibrated_lead', 'gravity_lead_s': 0.03}, 0.03, 'take it out'),
])
def test_an_unclear_lead_is_refused(imu, robot, told):
    """SAFETY: a lead that is missing, out of range, unannounced or set twice stops the start."""
    with pytest.raises(ValueError, match=told):
        resolve_calibration(export(**imu), {**ROBOT, 'gravity_lead_s': robot})


@pytest.mark.parametrize('value', [-0.01, 0.051, float('inf'), True, '0.03', None])
def test_a_wrong_robot_lead_is_refused(value):
    """The robot's key takes a number from 0 to 0.05 s."""
    with pytest.raises(ValueError, match='gravity_lead_s must be within'):
        validate_calibration({**ROBOT, 'gravity_lead_s': value})


def test_only_the_actors_gravity_moves(torch_threads):
    """The lead changes projected_gravity alone, and a state without the raw gyro is refused."""
    pytest.importorskip('torch', reason='the harness builds the whole-body controller')
    from whole_body_harness import make_controller, state_at

    ctrl = make_controller()
    state = replace(
        state_at(ctrl.default, quat=quat_from_rotvec(np.array([0.05, -0.03, 0.0]))),
        gyro=np.array([0.1, 0.2, 0.0]), gyro_raw=np.array([0.4, -0.6, 0.2]))
    ctrl.reset(state)
    terms = ('base_ang_vel', 'projected_gravity', 'joint_pos')

    def observed(of):
        """Return these terms as an actor sees them."""
        return ctrl._build_obs(terms, ctrl.corrected_state(of), ctrl.rest_pose,
                               np.zeros((2, 6)), np.zeros(12), 0.5)

    plain, stance = observed(state), ctrl.stance_frame(state)
    ctrl.imu_calibration['gravity_lead_s'] = 0.03
    led = observed(state)
    np.testing.assert_array_equal(led[:3], plain[:3])
    np.testing.assert_array_equal(led[6:], plain[6:])
    np.testing.assert_allclose(
        led[3:6], lead_gravity(projected_gravity(state.quat), state.gyro_raw, 0.03), atol=1e-12)
    assert np.abs(led[3:6] - plain[3:6]).max() > 0.01
    ctrl._stance_of = None
    for before, after in zip(stance, ctrl.stance_frame(state)):
        np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError, match='unfiltered gyro'):
        observed(replace(state, gyro_raw=None))

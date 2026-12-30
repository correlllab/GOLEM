"""
Test the hand wrench estimate on the H1-2's own model: known loads in, known errors out.

    python -m pytest test/test_hand_wrench.py
"""

from pathlib import Path

from golem_safety.hand_wrench import along, HandWrenches
import numpy as np
import pinocchio as pin
import pytest
import yaml

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[3] / 'CL_Assets'
URDF = str(ASSETS / 'ros_assets' / 'h1_2_magpie_ros.urdf')
CONFIG = yaml.safe_load((HERE.parent / 'hand_wrench' / 'h12.yaml').read_text())
JOINTS = yaml.safe_load((HERE.parent / 'robots' / 'h12.yaml').read_text())['joints']
SLOTS = {joint['name']: joint['slot'] for joint in JOINTS}
DT = 0.02   # as the node feeds it
UPRIGHT = np.array([0.0, 0.0, 9.81])
# rad, the arm's joints from the torso out: both hands in front of the body, the elbows bent
ARM = {'left': [-0.4, 0.3, 0.2, 0.9, 0.1, -0.1, 0.2],
       'right': [-0.4, -0.3, -0.2, 0.9, -0.1, -0.1, -0.2]}
LOAD = np.array([12.0, -7.0, 15.0, 0.8, -1.5, 1.0])


def slots_of(side):
    """Return the /lowstate slots of an arm's joints."""
    return [SLOTS[name] for name in CONFIG['arms'][side]['joints']]


class Plant:
    """Give the torques the H1-2's motors need, computed on its whole model, legs and all."""

    def __init__(self):
        """Load the whole robot."""
        self.model = pin.buildModelFromUrdf(URDF)
        self.data = self.model.createData()
        self.index = [self.model.joints[self.model.getJointId(j['name'])].idx_v for j in JOINTS]

    def pose(self, arm=ARM):
        """Return the body's joints, slot order, with bent legs, a turned torso and these arms."""
        q = np.zeros(len(JOINTS))
        q[[1, 7]], q[[3, 9]], q[SLOTS['torso_joint']] = -0.4, 0.7, 0.3
        for side, values in arm.items():
            q[slots_of(side)] = values
        return q

    def torques(self, q, dq=None, ddq=None, loads=None, gravity=-UPRIGHT):
        """Return tau_est (N*m, slot order) without friction; loads: {side: wrench at the hand}."""
        full = [np.zeros(self.model.nv) for _ in range(3)]
        for whole, value in zip(full, (q, dq, ddq)):
            if value is not None:
                whole[self.index] = value
        torso = self.model.getFrameId('imu_link')
        pin.framesForwardKinematics(self.model, self.data, full[0])
        self.model.gravity.linear = self.data.oMf[torso].rotation @ gravity
        tau = pin.rnea(self.model, self.data, *full)
        for side, load in (loads or {}).items():
            frame = self.model.getFrameId(CONFIG['arms'][side]['frame'])
            tau = tau - pin.computeFrameJacobian(self.model, self.data, full[0], frame).T @ load
        return tau[self.index]


@pytest.fixture(scope='module')
def plant():
    """Return the robot the torques come from."""
    return Plant()


def settle(q, tau, dq=None, accelerometer=UPRIGHT, config=CONFIG):
    """Return the estimates after 1 s of the same /lowstate."""
    node = HandWrenches(URDF, JOINTS, config)
    for _ in range(50):
        node.add(DT, q, np.zeros(len(q)) if dq is None else dq, tau, accelerometer)
    return node.estimates()


@pytest.mark.parametrize('side,other', [('left', 'right'), ('right', 'left')])
def test_a_known_load_on_one_hand_is_read_on_that_hand_alone(plant, side, other):
    """A force and a torque on one hand come back whole; the other hand reads nothing."""
    q = plant.pose()
    got = settle(q, plant.torques(q, loads={side: LOAD}))
    assert got[side].reason == got[other].reason == ''
    np.testing.assert_allclose(got[side].wrench, LOAD, atol=1e-6)
    np.testing.assert_allclose(got[other].wrench, 0.0, atol=1e-6)


def test_a_leaning_and_accelerating_torso_reads_no_load(plant):
    """The accelerometer carries the lean and the sway, so neither looks like a load."""
    q = plant.pose()
    felt = np.array([1.5, -0.8, 9.9])
    got = settle(q, plant.torques(q, gravity=-felt), accelerometer=felt)
    np.testing.assert_allclose(got['left'].wrench, 0.0, atol=1e-6)


def test_a_moving_arm_reads_its_load_a_filter_delay_late(plant):
    """With friction, damping and rotors, a swinging hand reads the load within a small error."""
    node = HandWrenches(URDF, JOINTS, CONFIG)
    entry, slots = CONFIG['arms']['left'], slots_of('left')
    friction, damping, armature = (np.array(entry[k]) for k in ('friction', 'damping', 'armature'))
    errors, start = [], plant.pose()
    for i in range(1500):
        t, w = i * DT, 2.0 * np.pi * 0.4
        q, dq, ddq = start.copy(), np.zeros(len(start)), np.zeros(len(start))
        q[slots] += 0.06 * np.sin(w * t)
        dq[slots] = 0.06 * w * np.cos(w * t)
        ddq[slots] = -0.06 * w * w * np.sin(w * t)
        tau = plant.torques(q, dq, ddq, {'left': LOAD})
        tau[slots] += (friction * np.tanh(dq[slots] / 0.05) + damping * dq[slots]
                       + armature * ddq[slots])
        node.add(DT, q, dq, tau, UPRIGHT)
        if i > 250 and i % 10 == 0:
            got = node.estimates()['left']
            assert got.reason == ''
            errors.append(np.abs(got.wrench - LOAD))
    errors = np.array(errors)
    assert errors[:, :3].max() < 3.0 and errors[:, 3:].max() < 0.6, errors.max(axis=0)


def test_the_covariance_holds_the_friction_that_hides_a_load(plant):
    """Joint torques wrong by up to their friction leave errors the covariance foretells."""
    q, rng, errors = plant.pose(), np.random.default_rng(3), []
    scale = np.maximum(CONFIG['arms']['left']['friction'], CONFIG['torque_error'])
    clean = plant.torques(q, loads={'left': LOAD})
    for _ in range(60):
        tau = clean.copy()
        tau[slots_of('left')] += rng.normal(0.0, scale)
        got = settle(q, tau)['left']
        errors.append(got.wrench - LOAD)
    told = np.sqrt(np.diag(got.covariance))
    assert np.all(np.abs(np.std(errors, axis=0) / told - 1.0) < 0.35)


def test_one_known_direction_is_far_more_certain_than_the_whole(plant):
    """along() finds how much of a wrench is there, with a smaller error than its components."""
    q = plant.pose()
    got = settle(q, plant.torques(q, loads={'left': 0.6 * LOAD}))['left']
    size, error = along(got.wrench, got.covariance, LOAD)
    assert size == pytest.approx(0.6, abs=1e-6)
    push = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert along(got.wrench, got.covariance, push)[1] < 0.5 * np.sqrt(got.covariance[2, 2])
    assert 0.0 < error < 1.0


@pytest.mark.parametrize('case', ['stop', 'fast', 'straight', 'nan', 'gap'])
def test_what_cannot_be_told_is_nan_with_a_reason(plant, case):
    """A joint on its stop, a fast hand, a straight arm, a bad sample or a gap give no number."""
    arm = {side: list(values) for side, values in ARM.items()}
    dq = np.zeros(len(JOINTS))
    if case == 'stop':
        arm['left'][5] = JOINTS[SLOTS['left_wrist_pitch_joint']]['position'][1] - 0.01
    elif case == 'straight':
        arm['left'] = [0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0]
    elif case == 'fast':
        dq[SLOTS['left_shoulder_pitch_joint']] = 2.0
    q = plant.pose(arm)
    node = HandWrenches(URDF, JOINTS, CONFIG)
    for _ in range(50):
        node.add(DT, q, dq, plant.torques(q), UPRIGHT)
    if case == 'gap':
        node.add(1.0, q, dq, plant.torques(q), UPRIGHT)
    elif case == 'nan':
        node.add(DT, q, dq, np.full(len(q), np.nan), UPRIGHT)
    got = node.estimates()
    said = {'stop': 'left_wrist_pitch_joint may lean', 'fast': 'the hand moves at',
            'straight': 'cannot tell every direction', 'nan': 'not finite', 'gap': 'starting'}
    assert said[case] in got['left'].reason
    assert np.isnan(got['left'].wrench).all() and np.isnan(got['left'].covariance).all()
    if case in ('stop', 'fast', 'straight'):
        assert got['right'].reason == ''


def test_the_drives_are_the_measured_ones():
    """friction, damping and armature are CL_Assets' measured values, and the delay is as said."""
    table = yaml.safe_load(
        (ASSETS / 'robots' / 'h1_2' / 'joint_dynamics.yaml').read_text())['joints']
    for entry in CONFIG['arms'].values():
        for key, name in (('friction', 'frictionloss'), ('damping', 'damping'),
                          ('armature', 'armature')):
            assert entry[key] == [table[joint][name] for joint in entry['joints']], key
    delay = HandWrenches(URDF, JOINTS, CONFIG).delay
    assert delay == pytest.approx(0.205 / CONFIG['cutoff_hz'], rel=0.01)


def test_an_empty_accelerometer_gives_no_estimate(plant):
    """A simulator or robot that fills no accelerometer gives a reason, not the arm's weight."""
    q = plant.pose()
    got = settle(q, plant.torques(q), accelerometer=np.zeros(3))
    assert 'accelerometer reads 0.0' in got['left'].reason

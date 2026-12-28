"""Verify calibrate_imu recovers a known IMU offset from made-up standing recordings."""

import json

from golem_control import calibrate_imu
from golem_control.sensors.imu import FEET, IMU_FRAME, StillThresholds, bias_quat, load_calibration
from golem_control.sensors.rotations import (
    quat_conjugate,
    quat_from_matrix,
    quat_from_rotvec,
    quat_mul,
)
import numpy as np
import pytest
import yaml

OFFSET = {'roll_deg': 0.35, 'pitch_deg': -2.4, 'yaw_deg': 0.0}
RATE = 100.0  # Hz of the made-up recordings


@pytest.fixture(scope='module')
def kinematics():
    """Return the installed H1-2's leg kinematics."""
    return calibrate_imu.LegKinematics('h12')


def _frame_quat(kinematics, q, frame):
    """Return a frame's orientation in the pelvis frame at q, independent of gravity()."""
    pin, model = kinematics._pin, kinematics._model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pose = pin.updateFramePlacement(model, data, model.getFrameId(frame))
    return quat_from_matrix(pose.rotation)


def _standing(kinematics, seconds=4.0, left_pitch_deg=0.0, seed=1):
    """
    Return a recording as read_lowstate does, the right sole level and the IMU off by OFFSET.

    The stance leans and turns the torso; left_pitch_deg tilts the left sole.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    q = np.zeros((n, kinematics.num_motor))
    quat = np.zeros((n, 4))
    for i in range(n):
        hip, knee = -0.35 + rng.normal(0.0, 0.05), 0.7 + rng.normal(0.0, 0.05)
        for leg in (0, 6):
            q[i, leg + 1], q[i, leg + 3], q[i, leg + 4] = hip, knee, -hip - knee
        q[i, 4] += np.radians(left_pitch_deg)
        q[i, 12] = rng.normal(0.0, 0.1)
        foot = _frame_quat(kinematics, q[i], FEET[1])
        imu = _frame_quat(kinematics, q[i], IMU_FRAME)
        heading = quat_from_rotvec(np.array([0.0, 0.0, rng.uniform(-3.0, 3.0)]))
        true = quat_mul(heading, quat_mul(quat_conjugate(foot), imu))
        quat[i] = quat_mul(true, bias_quat(OFFSET))
    tau = np.zeros_like(q)
    tau[:, [3, 9]] = -20.0
    return {'t': np.arange(n) / RATE, 'q': q, 'dq': np.zeros_like(q), 'tau': tau,
            'quat': quat, 'gyro': np.zeros((n, 3))}


def _write_bag(path, data, topic='/lowstate'):
    """Write data to a new bag at path as unitree_hg/LowState on topic."""
    from rclpy.serialization import serialize_message
    import rosbag2_py
    from unitree_hg.msg import LowState

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'),
        rosbag2_py.ConverterOptions('cdr', 'cdr'),
    )
    writer.create_topic(rosbag2_py.TopicMetadata(
        name=topic, type='unitree_hg/msg/LowState', serialization_format='cdr'))
    for i, t in enumerate(data['t']):
        msg = LowState()
        for slot in range(data['q'].shape[1]):
            motor = msg.motor_state[slot]
            motor.q, motor.dq = float(data['q'][i, slot]), float(data['dq'][i, slot])
            motor.tau_est = float(data['tau'][i, slot])
        msg.imu_state.quaternion = data['quat'][i].astype(np.float32)
        msg.imu_state.gyroscope = data['gyro'][i].astype(np.float32)
        writer.write(topic, serialize_message(msg), int(1e18 + t * 1e9))
    del writer


def test_recovers_the_offset_from_a_bag(kinematics, tmp_path, capsys):
    """The command finds the offset in a bag, both feet agree, and it loads as a config."""
    _write_bag(tmp_path / 'stand', _standing(kinematics))
    out = tmp_path / 'result.json'
    assert calibrate_imu.main(['--robot', 'h12', str(tmp_path / 'stand'), '--json', str(out)]) == 0
    printed = capsys.readouterr().out
    assert 'roll +0.350 pitch -2.400' in printed and 'WARNING' not in printed
    (result,) = json.loads(out.read_text()).values()
    assert max(result['feet_disagreement']) < 0.01 and result['yaw_deg'] == 0.0
    entry = tmp_path / 'cal.yaml'
    entry.write_text(yaml.safe_dump({'h12': {k: result[k] for k in OFFSET}}))
    loaded = load_calibration(str(entry), 'h12')
    assert loaded['pitch_deg'] == pytest.approx(OFFSET['pitch_deg'], abs=0.01)


def test_warns_when_a_foot_is_not_flat(kinematics):
    """A left sole tilted 3 deg shows as 3 deg between the feet and a warning not to use it."""
    result = calibrate_imu.estimate(
        _standing(kinematics, left_pitch_deg=3.0), kinematics, StillThresholds())
    assert result['right'] == pytest.approx([OFFSET['roll_deg'], OFFSET['pitch_deg']], abs=0.01)
    assert result['feet_disagreement'][1] == pytest.approx(3.0, abs=0.05)
    assert "don't use this estimate" in calibrate_imu._report('stand', result)


def test_uses_only_still_loaded_samples(kinematics):
    """Samples while a leg moves are left out, however wrong their quaternion is."""
    data = _standing(kinematics, seconds=6.0)
    moving = data['t'] < 2.0
    data['dq'][moving, 2] = 1.0
    data['quat'][moving] = [1.0, 0.0, 0.0, 0.0]
    result = calibrate_imu.estimate(data, kinematics, StillThresholds())
    assert result['pitch_deg'] == pytest.approx(OFFSET['pitch_deg'], abs=0.01)
    assert len(result['windows_s']) == 1 and result['windows_s'][0][0] > 2.0


def test_says_why_a_bag_gives_no_estimate(kinematics, tmp_path, capsys):
    """A hanging robot, a bag without /lowstate and a missing folder each fail with a reason."""
    hanging = _standing(kinematics, seconds=2.0)
    hanging['tau'][:] = 0.0
    _write_bag(tmp_path / 'hanging', hanging)
    _write_bag(tmp_path / 'other', hanging, topic='/other')
    for name, reason in (('hanging', 'both feet loaded'), ('other', 'has no /lowstate'),
                         ('missing', 'is not a bag folder')):
        assert calibrate_imu.main(['--robot', 'h12', str(tmp_path / name)]) == 1
        assert reason in capsys.readouterr().err

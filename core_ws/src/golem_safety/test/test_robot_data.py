"""Check the installed robot profiles against the joint tables they were generated from."""
import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import pytest
import yaml

FIXTURES = Path(__file__).parent / 'fixtures'
# the H1-2's measured stops: test/ -> golem_safety -> src -> core_ws -> repo root
H12_JOINT_LIMITS = (Path(__file__).resolve().parents[4]
                    / 'CL_Assets' / 'robots' / 'h1_2' / 'joint_limits.yaml')

SCHEMA = {
    'h12': {
        'robot': 'h12', 'mode_machine': 6, 'mode_pr': 0, 'motor_slots': 35,
        'modes': ['full_body_mode', 'split_mode'],
        'lower_slots': [0, 11], 'upper_slots': [12, 26], 'joints': 27,
    },
    'g1': {
        'robot': 'g1', 'mode_machine': 5, 'mode_pr': 0, 'motor_slots': 35,
        'modes': ['split_mode', 'full_body_mode'],
        'lower_slots': [0, 11], 'upper_slots': [12, 28], 'joints': 29,
    },
}


def load_robot(robot):
    """Return the installed profile of `robot`."""
    share = Path(get_package_share_directory('golem_safety'))
    return yaml.safe_load((share / 'robots' / f'{robot}.yaml').read_text())


@pytest.mark.parametrize('robot', sorted(SCHEMA))
def test_robot_file_has_the_schema_and_robot_facts(robot):
    """Each profile has exactly the schema's keys, the robot's facts and well-formed joints."""
    data = load_robot(robot)
    expected = dict(SCHEMA[robot])
    joint_count = expected.pop('joints')
    assert set(data) == set(expected) | {'joints'}
    for key, value in expected.items():
        assert data[key] == value, key
    assert len(data['joints']) == joint_count
    assert len({joint['name'] for joint in data['joints']}) == joint_count
    for index, joint in enumerate(data['joints']):
        assert set(joint) == {'name', 'slot', 'position', 'velocity', 'effort'}
        assert joint['slot'] == index, joint['name']
        low, high = joint['position']
        assert low < high, joint['name']
        assert joint['velocity'] > 0 and joint['effort'] > 0, joint['name']


def check_against_table(robot, fixture, joint_count, positions=None):
    """Assert that the profile of `robot` holds the fixture table's joints, in slot order.

    positions: [low, high] per slot, in place of the fixture's position_limits.
    """
    table = json.loads((FIXTURES / fixture).read_text())
    if positions is None:
        positions = [[p['low'], p['high']] for p in table['position_limits']]
    data = load_robot(robot)

    names = table['joint_names']
    assert len(data['joints']) == len(names) == joint_count
    for index, entry in enumerate(data['joints']):
        name = names[index]
        assert entry['name'] == name
        assert entry['slot'] == index, name
        assert entry['position'] == positions[index], name
        assert entry['velocity'] == table['velocity_limits'][index], name
        assert entry['effort'] == table['torque_limits'][index], name


def h12_measured_stops():
    """Return CL_Assets' measured H1-2 stops as {joint name: [lower, upper]} (rad)."""
    joints = yaml.safe_load(H12_JOINT_LIMITS.read_text())['joints']
    return {name: [j['lower']['stop'], j['upper']['stop']] for name, j in joints.items()}


def test_h12_data_matches_todays_table():
    """The H1-2 profile holds the measured stops and the recorded velocities and torques."""
    names = json.loads((FIXTURES / 'h12_joint_limits.json').read_text())['joint_names']
    stops = h12_measured_stops()
    check_against_table('h12', 'h12_joint_limits.json', 27, [stops[name] for name in names])


def test_g1_data_matches_todays_table():
    """The G1 profile holds the recorded G1 joint table."""
    check_against_table('g1', 'g1_joint_limits.json', 29)


def test_g1_slot_groups_partition_the_body():
    """The G1's slots are legs 0-11, waist 12-14, left arm 15-21 and right arm 22-28."""
    names = [joint['name'] for joint in load_robot('g1')['joints']]
    legs, waist, left_arm, right_arm = names[0:12], names[12:15], names[15:22], names[22:29]
    assert all(name.split('_')[1] in ('hip', 'knee', 'ankle') for name in legs)
    assert [name.split('_')[0] for name in legs] == ['left'] * 6 + ['right'] * 6
    assert waist == ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
    assert all(name.startswith('left_') for name in left_arm)
    assert all(name.startswith('right_') for name in right_arm)
    assert [name.removeprefix('left_') for name in left_arm] == \
        [name.removeprefix('right_') for name in right_arm]
    assert all(name.startswith(('left_shoulder', 'right_shoulder')) for name in
               left_arm[:3] + right_arm[:3])


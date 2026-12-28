"""Check the spawn tests' copy of the controllers' start-up arm moves against golem_control's config."""
import ast
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
# The tests' copy, and each robot's name in it and its controller's robot.yaml.
POSES = ROOT / 'tests' / 'robocasa' / 'spawn_room.py'
ROBOTS = {
    'H12_STARTUP_ARM_STAGES': ROOT / 'core_ws' / 'src' / 'golem_control' / 'config' / 'h12' / 'robot.yaml',
    'G1_STARTUP_ARM_STAGES': ROOT / 'core_ws' / 'src' / 'golem_control' / 'config' / 'g1' / 'robot.yaml',
}


def copied_stages(name):
    """Return POSES' constant name, read from the source without importing it."""
    for node in ast.parse(POSES.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return [(stage, list(arms)) for stage, arms in ast.literal_eval(node.value)]
    raise AssertionError(f'{POSES} has no {name}')


class StartupPoseTests(unittest.TestCase):
    """The spawn tests check the arm moves the controller really makes."""

    def test_stages_are_the_controllers_startup_sequence(self):
        """Each robot's copy is its robot.yaml's startup_sequence with its named_configs' values."""
        for name, config in ROBOTS.items():
            with self.subTest(robot=name):
                robot = yaml.safe_load(config.read_text())
                expected = [(stage, [float(q) for q in robot['named_configs'][stage]])
                            for stage in robot['startup_sequence']]
                self.assertEqual([(n, [float(q) for q in a]) for n, a in copied_stages(name)], expected)


if __name__ == '__main__':
    unittest.main()

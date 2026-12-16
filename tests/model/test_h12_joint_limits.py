"""Check every copy of the H1-2's joint position limits against CL_Assets' measured table.

CL_Assets/robots/h1_2/joint_limits.yaml holds the measured stops and each joint's estop and
target-clip offsets. Every package that bounds an H1-2 joint position must agree with it: the
models (URDFs, MJCFs), golem_safety's joint table and presets, golem_upper_ik's clips,
lmg_deploy's target bounds and golem_lowerbody_rl's leg target clips. golem_ompl and
golem_skills' reach model take their limits from the URDF and golem_upper_ik, and the RoboCasa
sim from robosuite_assets' MJCF. The MJCFs' joint dynamics (armature, damping, friction) are
checked against CL_Assets/robots/h1_2/joint_dynamics.yaml by its apply tool, which needs mujoco;
that one test is skipped, saying so, without it. Otherwise PyYAML only (no ROS):

  python -m unittest discover -s tests/model -v
"""
import importlib.util
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / 'CL_Assets' / 'robots' / 'h1_2' / 'joint_limits.yaml'
SRC = ROOT / 'core_ws' / 'src'
SAFETY_CONFIGS = SRC / 'golem_safety' / 'config' / 'h12'
UPPER_IK_CONFIGS = SRC / 'golem_upper_ik' / 'config' / 'h12'
LEG_POLICIES = SRC / 'golem_lowerbody_rl' / 'config' / 'h12' / 'policies'
# rad: the precision the configs write the offsets and bounds to
TOL = 1e-6
DEG = 0.017453


def load_table():
    """Return the table's joints, in slot order."""
    joints = yaml.safe_load(TABLE.read_text())['joints']
    assert [j['slot'] for j in joints.values()] == list(range(len(joints)))
    return joints


def per_joint(value, count):
    """Return a config value (one number, or one per joint) as a list of `count` numbers."""
    if isinstance(value, list):
        assert len(value) == count, value
        return [float(v) for v in value]
    return [float(value)] * count


class TableTests(unittest.TestCase):
    """The table itself is consistent: every clip lies 1 deg inside its estop."""

    def test_every_clip_lies_one_degree_inside_its_estop(self):
        """Each joint's target clip offset is its estop offset plus 1 deg."""
        for name, joint in load_table().items():
            self.assertAlmostEqual(joint['target_clip_offset'] - joint['estop_offset'], DEG,
                                   delta=2 * TOL, msg=name)
            self.assertLess(joint['lower']['stop'] + joint['target_clip_offset'],
                            joint['upper']['stop'] - joint['target_clip_offset'], name)


class ModelTests(unittest.TestCase):
    """Every H1-2 URDF and MJCF in CL_Assets carries the measured stops."""

    def test_models_carry_the_measured_stops(self):
        """apply_joint_limits.py would change nothing in any model file."""
        spec = importlib.util.spec_from_file_location(
            'apply_joint_limits', TABLE.parent / 'apply_joint_limits.py')
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        stops = tool.load_stops()
        files = ([(f, 'urdf') for f in tool.URDFS]
                 + [(f, 'mjcf') for f in tool.MJCFS + tool.GENERATED_MJCFS])
        for rel, kind in files:
            _, changes = tool._apply((ROOT / 'CL_Assets' / rel).read_text(), stops, kind)
            self.assertEqual(changes, [], rel)


class DynamicsTests(unittest.TestCase):
    """Every H1-2 MJCF carries the measured joint dynamics, by mujoco_joint_dynamics.yaml's rule."""

    def test_mjcfs_carry_the_measured_dynamics(self):
        """apply_joint_dynamics.py would change no armature, damping or frictionloss in any MJCF."""
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest('mujoco is not installed: the rule needs the model\'s inertia')
        spec = importlib.util.spec_from_file_location(
            'apply_joint_dynamics', TABLE.parent / 'apply_joint_dynamics.py')
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        dynamics = tool.derived_dynamics()
        self.assertEqual(set(dynamics), set(load_table()))
        for rel in tool.MJCFS + tool.GENERATED_MJCFS:
            _, changes = tool._apply((ROOT / 'CL_Assets' / rel).read_text(), dynamics)
            self.assertEqual(changes, [], rel)


class SafetyTests(unittest.TestCase):
    """golem_safety's H1-2 joint table and every H1-2 preset follow the table."""

    def test_joint_table_positions_are_the_measured_stops(self):
        """robots/h12.yaml holds each joint's measured stops, in the table's slot order."""
        table = load_table()
        joints = yaml.safe_load((SRC / 'golem_safety' / 'robots' / 'h12.yaml').read_text())[
            'joints']
        self.assertEqual([j['name'] for j in joints], list(table))
        for joint in joints:
            entry = table[joint['name']]
            self.assertEqual(joint['position'], [entry['lower']['stop'], entry['upper']['stop']],
                             joint['name'])

    def test_every_preset_latches_at_the_estop_offset_and_clips_inside_the_target_clip(self):
        """Each H1-2 preset's estop offset is the table's; its clip is at least the table's."""
        table = load_table()
        offsets_e = [j['estop_offset'] for j in table.values()]
        offsets_c = [j['target_clip_offset'] for j in table.values()]
        presets = sorted(SAFETY_CONFIGS.glob('*.yaml'))
        self.assertEqual(len(presets), 7)
        for path in presets:
            limits = yaml.safe_load(path.read_text())['limits']
            estop = per_joint(limits['estop']['position_offset'], len(table))
            clip = per_joint(limits['clip']['position_offset'], len(table))
            for name, e, c, want_e, want_c in zip(table, estop, clip, offsets_e, offsets_c):
                self.assertAlmostEqual(e, want_e, delta=TOL, msg=f'{path.name} {name}')
                self.assertGreaterEqual(c, want_c - TOL, f'{path.name} {name}')
            if not path.name.startswith('tight'):
                for name, c, want_c in zip(table, clip, offsets_c):
                    self.assertAlmostEqual(c, want_c, delta=TOL, msg=f'{path.name} {name}')


class UpperIkTests(unittest.TestCase):
    """golem_upper_ik's H1-2 configs clip at the table's target clip."""

    def test_controller_clips_are_the_target_clip(self):
        """safety_split (torso and arms) and safety_full (every slot) clip at the table's."""
        table = load_table()
        offsets = [j['target_clip_offset'] for j in table.values()]
        for name, slots in (('safety_split', range(12, 27)), ('safety_full', range(27))):
            value = yaml.safe_load((UPPER_IK_CONFIGS / f'{name}.yaml').read_text())[
                'limits']['clip']['position_offset']
            clip = per_joint(value, len(slots))
            for slot, c in zip(slots, clip):
                self.assertAlmostEqual(c, offsets[slot], delta=TOL,
                                       msg=f'{name} {list(table)[slot]}')


class LmgDeployTests(unittest.TestCase):
    """lmg_deploy's H1-2 policy bounds its targets at the table's target clip."""

    def test_target_limits_are_the_target_clip(self):
        """export.yaml's target_limits are each stop less its target_clip_offset."""
        table = load_table()
        export = yaml.safe_load(
            (SRC / 'lmg_deploy' / 'policies' / 'h12' / 'export.yaml').read_text())
        self.assertEqual(list(export['target_limits']), list(table))
        for name, (low, high) in export['target_limits'].items():
            joint = table[name]
            self.assertAlmostEqual(low, joint['lower']['stop'] + joint['target_clip_offset'],
                                   delta=TOL, msg=name)
            self.assertAlmostEqual(high, joint['upper']['stop'] - joint['target_clip_offset'],
                                   delta=TOL, msg=name)


class LegPolicyTests(unittest.TestCase):
    """golem_lowerbody_rl's H1-2 leg policies keep their targets inside the target clip."""

    def test_leg_clip_targets_lie_inside_the_target_clip(self):
        """Every H1-2 policy's clip_targets lie within each leg joint's target clip."""
        table = load_table()
        legs = list(table)[:12]
        policies = sorted(LEG_POLICIES.glob('*.yaml'))
        self.assertTrue(policies)
        for path in policies:
            clip = yaml.safe_load(path.read_text())['action']['clip_targets']
            for name, low, high in zip(legs, clip['lower'], clip['upper']):
                joint = table[name]
                self.assertGreaterEqual(
                    low, joint['lower']['stop'] + joint['target_clip_offset'] - TOL,
                    f'{path.name} {name}')
                self.assertLessEqual(
                    high, joint['upper']['stop'] - joint['target_clip_offset'] + TOL,
                    f'{path.name} {name}')


if __name__ == '__main__':
    unittest.main()

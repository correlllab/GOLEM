"""Check H1-2 joint dynamics, drive model, and IMU calibration parity across GOLEM and CL_Assets.

Runs without ROS (needs PyYAML only):

  python -m unittest discover -s tests/model -v
"""
import importlib.util
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / 'CL_Assets' / 'robots' / 'h1_2' / 'joint_dynamics.yaml'
SRC = ROOT / 'core_ws' / 'src'


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ImuCalibrationParityTests(unittest.TestCase):
    """lmg_deploy and golem_lowerbody_rl agree on the real H1-2 torso IMU calibration."""

    def test_lmg_deploy_and_lowerbody_real_imu_calibration_agree(self):
        """h12 imu_calibration.yaml matches golem_lowerbody_rl h12 real.yaml imu_trim_deg."""
        lmg = yaml.safe_load(
            (SRC / 'lmg_deploy' / 'config' / 'imu_calibration.yaml').read_text()
        )['h12']
        lb = yaml.safe_load(
            (SRC / 'golem_lowerbody_rl' / 'config' / 'h12' / 'real.yaml').read_text()
        )['imu_trim_deg']
        self.assertAlmostEqual(float(lmg['roll_deg']), float(lb[0]), places=2)
        self.assertAlmostEqual(float(lmg['pitch_deg']), float(lb[1]), places=2)
        self.assertAlmostEqual(float(lmg['yaw_deg']), float(lb[2]), places=2)
        if TABLE.is_file():
            dyn = yaml.safe_load(TABLE.read_text())['sensors']['imu_feet_calibration_deg']
            self.assertAlmostEqual(float(lmg['roll_deg']), float(dyn['roll_deg']), places=2)
            self.assertAlmostEqual(float(lmg['pitch_deg']), float(dyn['pitch_deg']), places=2)


class DriveModelParityTests(unittest.TestCase):
    """golem_robocasa/h12_drive.py matches the 2026-12-16 measured bus and filter constants."""

    def test_h12_drive_constants(self):
        """LAG_HZ, DRIVE_SLOTS, LAG_SLOTS, and ARM_SLOTS match the measured H1-2 drive."""
        drive = _load_module('h12_drive', ROOT / 'golem_robocasa' / 'h12_drive.py')
        self.assertEqual(drive.DRIVE_SLOTS, (2, 8))
        self.assertEqual(drive.LAG_SLOTS, (0, 1, 2, 3, 6, 7, 8, 9, 12))
        self.assertEqual(drive.ARM_SLOTS, tuple(range(13, 27)))
        self.assertEqual(drive.DELAY_STEPS_RANGE, (2, 8))
        self.assertEqual(drive.ARM_HOLD_STEPS, 2)
        self.assertEqual(drive.ARM_EXTRA_DELAY_STEPS, 2)
        self.assertAlmostEqual(drive.LAG_HZ, 20.0, places=3)
        if TABLE.is_file():
            dyn = yaml.safe_load(TABLE.read_text())
            self.assertAlmostEqual(
                drive.LAG_HZ,
                float(dyn['sensors']['ls_dq_lowpass_butter2_hz']['nominal_hz']),
                places=3,
            )


class ClAssetsDynamicsTests(unittest.TestCase):
    """When CL_Assets carries joint_dynamics.yaml, every H1-2 MJCF matches it."""

    def test_mjcf_dynamics_and_gravcomp_match_table(self):
        """apply_joint_dynamics.py would change nothing in any H1-2 MJCF."""
        if not TABLE.is_file():
            self.skipTest('CL_Assets/robots/h1_2/joint_dynamics.yaml not present in this checkout')
        tool = _load_module('apply_joint_dynamics', TABLE.parent / 'apply_joint_dynamics.py')
        dynamics, gravcomp = tool.load_dynamics(str(TABLE))
        for rel in tool.MJCFS + tool.GENERATED_MJCFS:
            _, changes = tool._apply_joints((ROOT / 'CL_Assets' / rel).read_text(), dynamics)
            self.assertEqual(changes, [], rel)
        for rel in tool.GRIPPER_GRAVCOMP_FILES + tool.GENERATED_GRIPPER_FILES:
            _, changes = tool._apply_gravcomp((ROOT / 'CL_Assets' / rel).read_text(), gravcomp)
            self.assertEqual(changes, [], rel)


if __name__ == '__main__':
    unittest.main()

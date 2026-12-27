"""Verify lightweight imports: no torch, onnxruntime, pinocchio or unitree_sdk2py at import."""

import subprocess
import sys

LIGHTWEIGHT_MODULES = [
    'golem_control',
    'golem_control.checks',
    'golem_control.model',
    'golem_control.model.profile',
    'golem_control.sensors.rotations',
    'golem_control.sensors.imu',
    'golem_control.observations.registry',
    'golem_control.inference.runtime',
    'golem_control.inference.action_map',
    'golem_control.inputs.velocity',
    'golem_control.lifecycle.run_config',
    'golem_control.lifecycle.policy_spec',
    'golem_control.lifecycle.timing',
    'golem_control.lifecycle.band',
    'golem_control.lifecycle.prepose',
    'golem_control.lifecycle.follow_gate',
    'golem_control.lifecycle.pairing',
    'golem_control.lifecycle.supervisor',
]
FORBIDDEN = ('torch', 'onnxruntime', 'pinocchio', 'unitree_sdk2py')


def test_lightweight_modules_do_not_import_heavy_backends():
    """Importing core golem_control modules pulls in neither ML runtimes nor Pinocchio/SDK."""
    code = (
        'import sys\n'
        + ''.join(f'import {mod}\n' for mod in LIGHTWEIGHT_MODULES)
        + f'bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n'
        + 'assert not bad, f"unexpectedly imported: {bad}"\n'
    )
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

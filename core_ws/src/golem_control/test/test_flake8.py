"""Run ament_flake8 over golem_control (excluding vendored policies/)."""

from pathlib import Path

from ament_flake8.main import main_with_errors
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.flake8
@pytest.mark.linter
def test_flake8():
    """Verify PEP 8 and flake8 style compliance across golem_control."""
    rc, errors = main_with_errors(argv=[
        str(PACKAGE_ROOT / 'golem_control'),
        str(PACKAGE_ROOT / 'launch'),
        str(PACKAGE_ROOT / 'test'),
        str(PACKAGE_ROOT / 'setup.py'),
    ])
    assert rc == 0, f'Found {len(errors)} flake8 errors:\n' + '\n'.join(errors)

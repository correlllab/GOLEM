"""Run ament_pep257 over golem_control (excluding vendored policies/)."""

from pathlib import Path

from ament_pep257.main import main
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.pep257
@pytest.mark.linter
def test_pep257():
    """Verify docstring style compliance across golem_control."""
    rc = main(argv=[
        str(PACKAGE_ROOT / 'golem_control'),
        str(PACKAGE_ROOT / 'launch'),
        str(PACKAGE_ROOT / 'test'),
    ])
    assert rc == 0, 'Found pep257 errors'

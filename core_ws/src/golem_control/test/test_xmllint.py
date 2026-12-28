"""Run ament_xmllint over package.xml."""

from pathlib import Path

from ament_xmllint.main import main
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.xmllint
@pytest.mark.linter
def test_xmllint():
    """Verify package.xml conforms to ROS 2 package format 3 schema."""
    rc = main(argv=[str(PACKAGE_ROOT / 'package.xml')])
    assert rc == 0, 'Found XML lint errors'

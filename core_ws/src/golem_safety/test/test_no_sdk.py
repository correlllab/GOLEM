"""
Check that golem_safety's installed code talks ROS only: nothing imports the Unitree SDK.

tools/ and test/ are not scanned: they are not installed, and test/fixtures records the
SDK's CRCs.
"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ('src', 'include', 'launch', 'scripts', 'golem_safety')
SCANNED_FILES = ('CMakeLists.txt', 'package.xml')


def test_no_sdk_import():
    """No scanned file names unitree_sdk2py."""
    files = [PACKAGE / name for name in SCANNED_FILES]
    for directory in SCANNED_DIRS:
        found = sorted(p for p in (PACKAGE / directory).rglob('*') if p.is_file()
                       and p.suffix != '.pyc')
        assert found, f'nothing to scan in {directory}/'
        files += found
    hits = [str(p.relative_to(PACKAGE)) for p in files
            if 'unitree_sdk2py' in p.read_text(errors='ignore')]
    assert hits == []

"""Test that level_odom, which fits the floor in every scan, runs numpy on one BLAS thread."""

import os
import subprocess
import sys

import pytest

# %s: the import under test, or nothing. The matrices are large enough for every BLAS worker
SCRIPT = """%s
import os
import numpy as np
a = np.ones((800, 800))
a @ a
print('threads', len(os.listdir('/proc/self/task')))
"""


def threads(first_line):
    """Return the thread count after `first_line` and a product, with four threads asked for."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    out = subprocess.run([sys.executable, '-c', SCRIPT % first_line], env=env, timeout=120,
                         capture_output=True, text=True, check=True).stdout
    return int(out.split('threads ')[1].split()[0])


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2,
                    reason='numpy starts one BLAS thread anyway on a single core')
def test_level_odom_uses_one_blas_thread():
    """The node computes on one thread, not the shell's four, so the controller keeps its cores."""
    plain = threads('')
    assert plain > 1, 'numpy here ignores the thread settings, so this proves nothing'
    assert threads('import golem_slam.level_odom') <= plain - 3

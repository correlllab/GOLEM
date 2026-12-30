"""Test that the skills node and the processes it starts run numpy on one BLAS thread."""

import multiprocessing
import os
import subprocess
import sys

import pytest

# %s: the import under test, or nothing
SCRIPT = '%s\nimport test_blas_threads\ntest_blas_threads.main()'


def count_threads(conn):
    """Multiply matrices large enough for every BLAS worker, then send this process's threads."""
    import numpy as np
    a = np.ones((800, 800))
    a @ a
    conn.send(len(os.listdir('/proc/self/task')))


def main():
    """Print the thread count of a process started as skills/grasp_reach.py starts its own."""
    ctx = multiprocessing.get_context('spawn')
    here, child = ctx.Pipe()
    process = ctx.Process(target=count_threads, args=(child,))
    process.start()
    print('threads', here.recv())
    process.join()


def threads(first_line):
    """Return the thread count main() prints after `first_line`, with four threads asked for."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    env['PYTHONPATH'] = os.pathsep.join(
        [os.path.dirname(os.path.abspath(__file__)), env.get('PYTHONPATH', '')])
    out = subprocess.run([sys.executable, '-c', SCRIPT % first_line], env=env, timeout=120,
                         capture_output=True, text=True, check=True).stdout
    return int(out.split('threads ')[1].split()[0])


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2,
                    reason='numpy starts one BLAS thread anyway on a single core')
def test_reach_process_uses_one_blas_thread():
    """A process started after the node's import computes on one thread, not the shell's four."""
    assert threads('') > 1, 'numpy here ignores the thread settings, so this proves nothing'
    assert threads('import golem_skills.node') == 1

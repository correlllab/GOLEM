"""
Set up the tests: BLAS threads, the ROS domain, and the shared fixtures.

- ROS: the tests run on domain 92, never 0, the real robots' command bus.
- BLAS: the ROS tests run a 100 Hz control loop in this process. OpenBLAS starts one
  busy-waiting worker per core by default, whose spin stalls the loop by
  tens of ms, so its thread counts are pinned here, before any test module imports numpy.
"""

import os

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
os.environ['ROS_DOMAIN_ID'] = '92'

import pytest  # noqa: E402


@pytest.fixture
def torch_threads():
    """Restore torch's intra-op thread count after tests that load TorchScript models."""
    torch = pytest.importorskip('torch', reason='TorchScript policies run on torch')
    before = torch.get_num_threads()
    yield before
    torch.set_num_threads(before)


@pytest.fixture
def whole_body():
    """Yield start(controller=None, **parameters), which starts a Rig; close it after the test."""
    from whole_body_harness import Rig
    rigs = []

    def start(controller=None, **parameters):
        """Start and return a Rig."""
        rigs.append(Rig(controller, **parameters))
        return rigs[-1]

    try:
        yield start
    finally:
        for rig in rigs:
            rig.close()

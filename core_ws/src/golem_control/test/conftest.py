"""Share fixtures across golem_control policy tests."""

import pytest


@pytest.fixture
def torch_threads():
    """Restore torch's intra-op thread count after tests that load TorchScript models."""
    torch = pytest.importorskip('torch', reason='TorchScript policies run on torch')
    before = torch.get_num_threads()
    yield before
    torch.set_num_threads(before)

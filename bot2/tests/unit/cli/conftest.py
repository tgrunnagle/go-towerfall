"""Fixtures for the CLI tests."""

from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def _keep_torch_threads() -> Iterator[None]:
    """Undo the one-thread limit a CLI training run sets on the whole process."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)

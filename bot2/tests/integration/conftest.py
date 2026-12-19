"""Fixtures and hooks for the integration tests."""

from pathlib import Path

import pytest
from pytest_asyncio import is_async_test

INTEGRATION_DIR = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run every async integration test in one event loop for the session.

    Each event loop opens a socket pair for its self-pipe, which on Windows is
    a loopback TCP connection that lingers in TIME_WAIT once closed. A loop per
    test made the self-pipes about 40% of the sockets an integration run opens,
    and each new loop is another chance to fail at setup on a host already
    short of sockets (WinError 10055). The integration tests leave no tasks
    behind and use no async fixtures, so sharing the loop is safe.
    """
    session_loop = pytest.mark.asyncio(loop_scope="session")
    for item in items:
        if item.path.is_relative_to(INTEGRATION_DIR) and is_async_test(item):
            item.add_marker(session_loop, append=False)

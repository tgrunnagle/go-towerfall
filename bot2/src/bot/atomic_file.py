"""Read and replace whole files that several processes share.

A replaced file is written beside the old one and renamed over it, so a reader
sees one version or the other, never part of one. Windows refuses to replace a
file that another process has open, and to open one while it is being
replaced, so both operations are retried for a short time on PermissionError.
"""

import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

RETRY_TIMEOUT_SECONDS = 5.0
"""How long a PermissionError is retried before it is raised."""

RETRY_DELAY_SECONDS = 0.01

T = TypeVar("T")


def _retry_while_in_use(operation: Callable[[], T]) -> T:
    deadline = time.monotonic() + RETRY_TIMEOUT_SECONDS
    while True:
        try:
            return operation()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(RETRY_DELAY_SECONDS)


def read_text(path: Path) -> str:
    """The text of a file that another process may be replacing."""
    return _retry_while_in_use(lambda: path.read_text(encoding="utf-8"))


def replace_text(path: Path, text: str) -> None:
    """Replace a file's text whole, creating the file if it is not there.

    If this raises, the file keeps the text it had.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        _retry_while_in_use(lambda: os.replace(temporary, path))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

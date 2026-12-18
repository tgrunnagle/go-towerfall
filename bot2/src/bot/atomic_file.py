"""Read and replace whole files that several processes share.

A replaced file is written beside the old one and renamed over it, so a reader
sees one version or the other, never part of one. Windows refuses to replace a
file that another process has open, and to open one while it is being
replaced, so both operations are retried for a short time on PermissionError.
On Windows the name can also be missing for an instant during the rename, with
the new text still in the temporary file beside it, so a read that finds no file
but finds such a temporary file is retried too.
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


def _temporary_files(path: Path) -> list[Path]:
    """The files beside `path` that a replacement of it is writing."""
    return list(path.parent.glob(f".{path.name}.*.tmp"))


def _retry_while_busy(
    operation: Callable[[], T], is_busy: Callable[[OSError], bool]
) -> T:
    deadline = time.monotonic() + RETRY_TIMEOUT_SECONDS
    while True:
        try:
            return operation()
        except OSError as e:
            if not is_busy(e) or time.monotonic() >= deadline:
                raise
            time.sleep(RETRY_DELAY_SECONDS)


def _in_use(error: OSError) -> bool:
    return isinstance(error, PermissionError)


def read_text(path: Path) -> str:
    """The text of a file that another process may be replacing.

    Raises:
        FileNotFoundError: If there is no such file and none is being replaced
    """

    def replaced_just_now(error: OSError) -> bool:
        return isinstance(error, FileNotFoundError) and bool(_temporary_files(path))

    return _retry_while_busy(
        lambda: path.read_text(encoding="utf-8"),
        lambda error: _in_use(error) or replaced_just_now(error),
    )


def remove_file(path: Path) -> None:
    """Remove a file that another process may have open, if it is there."""
    _retry_while_busy(lambda: path.unlink(missing_ok=True), _in_use)


def move_into_place(temporary: Path, path: Path) -> None:
    """Rename a finished file over another, or to a name not yet taken.

    If this raises, both files are as they were.
    """
    _retry_while_busy(lambda: os.replace(temporary, path), _in_use)


def replace_text(path: Path, text: str) -> None:
    """Replace a file's text whole, creating the file if it is not there.

    If this raises, the file keeps the text it had.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        move_into_place(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

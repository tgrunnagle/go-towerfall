"""Which version of the code is running, for the models it trains."""

import shutil
import subprocess
from functools import cache
from pathlib import Path


def read_commit(directory: Path) -> str | None:
    """The commit checked out in a directory's git repository.

    Returns None when it cannot be read: git is not installed, or the
    directory is in no repository, as in the bot's container image.
    """
    git = shutil.which("git")
    if git is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [git, "rev-parse", "--verify", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


@cache
def checkout_commit() -> str | None:
    """The commit of the checkout this code runs from, or None.

    Read once per process. The process keeps running the code it started
    with, while the checkout can move on during a long training run.
    """
    return read_commit(Path(__file__).parent)

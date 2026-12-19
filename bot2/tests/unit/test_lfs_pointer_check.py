"""Tests for the session start check that stops on a Git LFS pointer."""

import zipfile
from pathlib import Path

import pytest

from tests import conftest
from tests.conftest import MODEL_DIRS, REPO_ROOT, check_lfs_pointers

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
    "size 12345\n"
)


def _write_zip(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", "{}")


def _write_models(repo_root: Path) -> list[Path]:
    """Write two zip archive models per model directory, and return their paths."""
    paths = [
        repo_root / model_dir / model_id / "model.zip"
        for model_dir in MODEL_DIRS
        for model_id in ("ppo_gen_000", "ppo_gen_001")
    ]
    for path in paths:
        _write_zip(path)
    return paths


class TestLfsPointerCheck:
    """check_lfs_pointers stops the session only when a model is not a zip archive."""

    def test_all_zip_archives_pass(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_models(tmp_path)

        check_lfs_pointers(tmp_path)

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_pointer_is_named(self, tmp_path: Path) -> None:
        paths = _write_models(tmp_path)
        paths[0].write_text(LFS_POINTER)

        with pytest.raises(pytest.exit.Exception) as exc_info:
            check_lfs_pointers(tmp_path)

        message = str(exc_info.value)
        assert "bot2/models/models/ppo_gen_000/model.zip" in message
        assert "ppo_gen_001" not in message
        assert "probably a Git LFS pointer" in message
        assert "git lfs pull" in message
        assert exc_info.value.returncode == pytest.ExitCode.USAGE_ERROR

    def test_every_pointer_is_named(self, tmp_path: Path) -> None:
        for path in _write_models(tmp_path):
            path.write_text(LFS_POINTER)

        with pytest.raises(pytest.exit.Exception) as exc_info:
            check_lfs_pointers(tmp_path)

        assert str(exc_info.value).startswith(
            "Not a zip archive, probably a Git LFS pointer: "
            "bot2/models/models/ppo_gen_000/model.zip, "
            "bot2/models/models/ppo_gen_001/model.zip. "
        )

    def test_no_models_passes(self, tmp_path: Path) -> None:
        check_lfs_pointers(tmp_path)


class TestLfsPointerSessionStart:
    """The session start hook runs the check against the repository root."""

    def test_repo_root_is_the_repository_root(self) -> None:
        assert (REPO_ROOT / "bot2" / "tests" / "conftest.py").is_file()
        # Each model directory is in a registry, whose index exists even when it
        # holds no model (and git keeps no empty models/ directory).
        for model_dir in MODEL_DIRS:
            assert (REPO_ROOT / model_dir).parent.joinpath("index.yaml").is_file()

    def test_hook_stops_the_session_on_a_pointer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest,
    ) -> None:
        pointer = tmp_path / MODEL_DIRS[0] / "ppo_gen_000" / "model.zip"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(LFS_POINTER)
        monkeypatch.setattr(conftest, "REPO_ROOT", tmp_path)

        with pytest.raises(pytest.exit.Exception) as exc_info:
            conftest.pytest_sessionstart(request.session)

        assert "bot2/models/models/ppo_gen_000/model.zip" in str(exc_info.value)
        assert exc_info.value.returncode == pytest.ExitCode.USAGE_ERROR

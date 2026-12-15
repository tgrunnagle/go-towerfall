"""Unit tests for the CLI run tracker."""

import multiprocessing
import os
import tempfile
from collections.abc import Generator
from multiprocessing.synchronize import Barrier, Event
from pathlib import Path

import pytest

from bot import atomic_file
from bot.cli.run_tracker import RunTracker, TrainingRun

SAVES = 200


def _save_repeatedly(runs_dir: str, run_id: str, barrier: Barrier) -> None:
    """Save one run over and over, as its training process does."""
    tracker = RunTracker(runs_dir)
    run = tracker.get_run(run_id)
    assert run is not None
    barrier.wait(timeout=60)
    for step in range(1, SAVES + 1):
        run.update_progress(timesteps=step, checkpoint=f"checkpoint_{step}.zip")
        tracker.save_run(run)


def _list_until(runs_dir: str, barrier: Barrier, done: Event) -> None:
    """List runs until the writers are done; a bad listing raises."""
    tracker = RunTracker(runs_dir)
    barrier.wait(timeout=60)
    while not done.is_set():
        count = len(tracker.list_runs())
        if count != 2:
            raise AssertionError(f"listed {count} runs, not 2")


class TestTrainingRun:
    """Tests for the TrainingRun dataclass."""

    def test_new_creates_unique_id(self) -> None:
        """Test that new() creates runs with unique IDs."""
        run1 = TrainingRun.new()
        run2 = TrainingRun.new()
        assert run1.run_id != run2.run_id

    def test_new_sets_defaults(self) -> None:
        """Test that new() sets sensible defaults."""
        run = TrainingRun.new(total_timesteps=100000)
        assert run.state == "pending"
        assert run.timesteps == 0
        assert run.total_timesteps == 100000
        assert run.generation is None
        assert run.start_time is None
        assert run.end_time is None

    def test_start_sets_running_state(self) -> None:
        """Test that start() transitions to running state."""
        run = TrainingRun.new()
        run.start(pid=12345)
        assert run.state == "running"
        assert run.start_time is not None
        assert run.pid == 12345

    def test_complete_sets_completed_state(self) -> None:
        """Test that complete() transitions to completed state."""
        run = TrainingRun.new()
        run.start()
        run.complete()
        assert run.state == "completed"
        assert run.end_time is not None
        assert run.pid is None

    def test_fail_sets_failed_state(self) -> None:
        """Test that fail() transitions to failed state."""
        run = TrainingRun.new()
        run.start()
        run.fail("Test error")
        assert run.state == "failed"
        assert run.error_message == "Test error"
        assert run.end_time is not None

    def test_stop_sets_stopped_state(self) -> None:
        """Test that stop() transitions to stopped state."""
        run = TrainingRun.new()
        run.start()
        run.stop()
        assert run.state == "stopped"
        assert run.end_time is not None

    def test_pause_and_resume(self) -> None:
        """Test pause and resume transitions."""
        run = TrainingRun.new()
        run.start()
        run.pause()
        assert run.state == "paused"
        run.resume()
        assert run.state == "running"

    def test_update_progress(self) -> None:
        """Test progress updates."""
        run = TrainingRun.new(total_timesteps=100000)
        run.update_progress(timesteps=50000, generation=1, checkpoint="ckpt.pt")
        assert run.timesteps == 50000
        assert run.generation == 1
        assert run.last_checkpoint == "ckpt.pt"

    def test_to_dict_and_from_dict(self) -> None:
        """Test serialization round-trip."""
        run = TrainingRun.new(
            config_path="config.yaml",
            total_timesteps=100000,
        )
        run.start()
        run.update_progress(timesteps=50000)

        data = run.to_dict()
        restored = TrainingRun.from_dict(data)

        assert restored.run_id == run.run_id
        assert restored.state == run.state
        assert restored.timesteps == run.timesteps
        assert restored.config_path == run.config_path


class TestRunTracker:
    """Tests for the RunTracker class."""

    @pytest.fixture
    def tracker(self) -> Generator[RunTracker, None, None]:
        """Create a tracker with a temporary directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield RunTracker(tmpdir)

    def test_create_run(self, tracker: RunTracker) -> None:
        """Test creating a new run."""
        run = tracker.create_run(
            config_path="config.yaml",
            total_timesteps=100000,
        )
        assert run.run_id is not None
        assert run.config_path == "config.yaml"
        assert run.total_timesteps == 100000

    def test_get_run(self, tracker: RunTracker) -> None:
        """Test retrieving a run by ID."""
        run = tracker.create_run()
        retrieved = tracker.get_run(run.run_id)
        assert retrieved is not None
        assert retrieved.run_id == run.run_id

    def test_get_run_not_found(self, tracker: RunTracker) -> None:
        """Test that get_run returns None for unknown IDs."""
        result = tracker.get_run("nonexistent")
        assert result is None

    def test_save_run_updates_existing(self, tracker: RunTracker) -> None:
        """Test that save_run updates existing runs."""
        run = tracker.create_run()
        run.start()
        run.update_progress(timesteps=50000)
        tracker.save_run(run)

        retrieved = tracker.get_run(run.run_id)
        assert retrieved is not None
        assert retrieved.state == "running"
        assert retrieved.timesteps == 50000

    def test_list_runs_empty(self, tracker: RunTracker) -> None:
        """Test listing runs when empty."""
        runs = tracker.list_runs()
        assert runs == []

    def test_list_runs(self, tracker: RunTracker) -> None:
        """Test listing all runs."""
        run1 = tracker.create_run()
        tracker.create_run()  # Second run created but not started
        run1.start()
        tracker.save_run(run1)

        runs = tracker.list_runs()
        assert len(runs) == 2

    def test_list_runs_filter_by_state(self, tracker: RunTracker) -> None:
        """Test filtering runs by state."""
        run1 = tracker.create_run()
        run2 = tracker.create_run()
        run1.start()
        run2.start()
        run2.complete()
        tracker.save_run(run1)
        tracker.save_run(run2)

        running = tracker.list_runs(state="running")
        completed = tracker.list_runs(state="completed")

        assert len(running) == 1
        assert len(completed) == 1
        assert running[0].run_id == run1.run_id
        assert completed[0].run_id == run2.run_id

    def test_list_runs_limit(self, tracker: RunTracker) -> None:
        """Test limiting the number of runs returned."""
        for _ in range(5):
            run = tracker.create_run()
            run.start()
            tracker.save_run(run)

        runs = tracker.list_runs(limit=3)
        assert len(runs) == 3

    def test_get_active_run(self, tracker: RunTracker) -> None:
        """Test getting the active run."""
        run = tracker.create_run()
        run.start()
        tracker.save_run(run)

        active = tracker.get_active_run()
        assert active is not None
        assert active.run_id == run.run_id

    def test_get_active_run_none_when_empty(self, tracker: RunTracker) -> None:
        """Test that get_active_run returns None when no runs."""
        active = tracker.get_active_run()
        assert active is None

    def test_delete_run(self, tracker: RunTracker) -> None:
        """Test deleting a run."""
        run = tracker.create_run()
        result = tracker.delete_run(run.run_id)
        assert result is True
        assert tracker.get_run(run.run_id) is None

    def test_delete_run_not_found(self, tracker: RunTracker) -> None:
        """Test deleting a nonexistent run."""
        result = tracker.delete_run("nonexistent")
        assert result is False

    def test_persistence_across_instances(self) -> None:
        """Test that data persists across tracker instances."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create run with first tracker
            tracker1 = RunTracker(tmpdir)
            run = tracker1.create_run(total_timesteps=100000)
            run_id = run.run_id

            # Load with second tracker
            tracker2 = RunTracker(tmpdir)
            loaded = tracker2.get_run(run_id)

            assert loaded is not None
            assert loaded.run_id == run_id
            assert loaded.total_timesteps == 100000

    def test_concurrent_runs_keep_their_records(self, tracker: RunTracker) -> None:
        """AC1.2 of #307: two processes save their runs while a third lists them."""
        runs = [tracker.create_run(), tracker.create_run()]
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(3)
        done = context.Event()
        runs_dir = str(tracker.runs_dir)
        writers = [
            context.Process(
                target=_save_repeatedly, args=(runs_dir, run.run_id, barrier)
            )
            for run in runs
        ]
        lister = context.Process(target=_list_until, args=(runs_dir, barrier, done))
        processes = [*writers, lister]
        for process in processes:
            process.start()
        try:
            for writer in writers:
                writer.join(timeout=120)
            done.set()
            lister.join(timeout=60)
            assert [p.exitcode for p in processes] == [0, 0, 0]
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()

        for run in runs:
            saved = tracker.get_run(run.run_id)
            assert saved is not None
            assert saved.timesteps == SAVES
            assert saved.last_checkpoint == f"checkpoint_{SAVES}.zip"

    @pytest.mark.parametrize("failing", ["write", "replace"])
    def test_failed_save_keeps_previous_record(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        """AC1.3 of #307: a save that fails leaves the record it was to replace."""
        run = tracker.create_run()
        run.update_progress(timesteps=100)
        tracker.save_run(run)

        def half_write(path: Path, text: str, **kwargs: object) -> None:
            path.write_bytes(text[: len(text) // 2].encode())
            raise OSError("disk full")

        def no_replace(source: Path, target: Path) -> None:
            raise OSError("disk full")

        run.update_progress(timesteps=200)
        with monkeypatch.context() as patch:
            if failing == "write":
                patch.setattr(Path, "write_text", half_write)
            else:
                patch.setattr(os, "replace", no_replace)
            with pytest.raises(OSError, match="disk full"):
                tracker.save_run(run)

        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.timesteps == 100
        # The half-written file is removed.
        assert [p.name for p in tracker.run_dir(run.run_id).iterdir()] == ["run.json"]

    def test_save_waits_for_a_file_in_use(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows refuses to replace a file another process has open."""
        run = tracker.create_run()
        replace = os.replace
        refusals = [PermissionError("in use")] * 3

        def busy_replace(source: Path, target: Path) -> None:
            if refusals:
                raise refusals.pop()
            replace(source, target)

        monkeypatch.setattr(os, "replace", busy_replace)
        run.update_progress(timesteps=7)
        tracker.save_run(run)

        assert refusals == []
        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.timesteps == 7

    def test_read_waits_for_a_file_in_use(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows refuses to open a file while another process replaces it."""
        run = tracker.create_run()
        read_text = Path.read_text
        refusals = [PermissionError("in use")] * 3

        def busy_read(path: Path, *args: object, **kwargs: object) -> str:
            if refusals:
                raise refusals.pop()
            return read_text(path, *args, **kwargs)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(Path, "read_text", busy_read)

        saved = tracker.get_run(run.run_id)

        assert refusals == []
        assert saved is not None
        assert saved.run_id == run.run_id

    def test_read_waits_for_a_record_being_replaced(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On Windows the name can be missing for an instant during the rename,
        with the new record still in the temporary file beside it."""
        run = tracker.create_run()
        (tracker.run_dir(run.run_id) / ".run.json.0123.tmp").write_text("{}")
        read_text = Path.read_text
        gaps = [FileNotFoundError("replaced")] * 3

        def gappy_read(path: Path, *args: object, **kwargs: object) -> str:
            if gaps:
                raise gaps.pop()
            return read_text(path, *args, **kwargs)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(Path, "read_text", gappy_read)

        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.run_id == run.run_id
        assert gaps == []

    def test_cleanup_fails_only_runs_whose_process_is_gone(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the dead process's run is failed; no real pid is probed."""
        gone, alive = tracker.create_run(), tracker.create_run()
        for run, pid in ((gone, 111), (alive, 222)):
            run.start(pid=pid)
            tracker.save_run(run)

        def kill(pid: int, signal: int) -> None:
            assert signal == 0
            if pid == 111:
                raise ProcessLookupError(pid)

        monkeypatch.setattr(os, "kill", kill)

        assert tracker.cleanup_stale_runs() == 1

        failed = tracker.get_run(gone.run_id)
        still_running = tracker.get_run(alive.run_id)
        assert failed is not None and still_running is not None
        assert failed.state == "failed"
        assert failed.error_message == "Process terminated unexpectedly"
        assert still_running.state == "running"

    def test_save_gives_up_on_a_file_that_stays_in_use(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = tracker.create_run()

        def busy_replace(source: Path, target: Path) -> None:
            raise PermissionError("in use")

        monkeypatch.setattr(os, "replace", busy_replace)
        monkeypatch.setattr(atomic_file, "RETRY_TIMEOUT_SECONDS", 0.05)

        with pytest.raises(PermissionError, match="in use"):
            tracker.save_run(run)

    def test_create_run_defaults_checkpoints_to_the_run_directory(
        self, tracker: RunTracker
    ) -> None:
        run = tracker.create_run(config_snapshot={"checkpoint_dir": None})

        expected = str(tracker.run_dir(run.run_id) / "checkpoints")
        assert run.checkpoint_dir == expected
        assert run.config_snapshot["checkpoint_dir"] == expected

    def test_delete_run_keeps_other_files(self, tracker: RunTracker) -> None:
        run = tracker.create_run()
        checkpoint = tracker.run_dir(run.run_id) / "checkpoints" / "checkpoint_1.zip"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"model")

        assert tracker.delete_run(run.run_id)

        assert tracker.get_run(run.run_id) is None
        assert checkpoint.is_file()

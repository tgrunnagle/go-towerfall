"""Training run tracking for the CLI.

This module provides persistent tracking of training runs, enabling
status queries, pause/resume, and run history.

Each run has a directory of its own, `<runs directory>/<run-id>/`, holding its
record (`run.json`) and, by default, its checkpoints and metrics, so that runs
going on side by side share no file.

The process that is training a run, its trainer, holds a lock on a file in the
run directory for as long as it lives. The operating system releases the lock
when the process ends, however it ends, so a run is alive if its lock is held.

A stop request is a file in the run directory that asks the trainer to stop.
While the trainer lives, nobody else writes the run's record.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import uuid
from collections.abc import Generator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import filelock

from bot.atomic_file import read_text, replace_text

RUN_FILENAME = "run.json"
"""A run's record, in its run directory."""

LOG_FILENAME = "train.log"
"""What a run's trainers logged, in its run directory."""

CHECKPOINTS_DIRNAME = "checkpoints"
"""Where a run directory keeps checkpoints when no other directory is set."""


TRAINER_LOCK_FILENAME = "trainer.lock"
"""Locked by a run's trainer while it lives, in its run directory."""

STOP_REQUEST_FILENAME = "stop.request"
"""Asks a run's trainer to stop, in its run directory."""

CHECKS_LOCK_FILENAME = "checks.lock"
"""Locked by whoever tests a trainer's lock, in the runs directory.

Testing a lock means taking it for a moment, so without this one, two checks at
once would each take the other for a trainer.
"""

START_TIMEOUT_SECONDS = 5.0
"""How long a starting trainer waits for its lock, which a check may have."""

KILL_TIMEOUT_SECONDS = 10.0
"""How long a killed trainer may take to end."""

CHECKS_TIMEOUT_SECONDS = 15.0
"""How long a check waits for the others to end."""

RESUMABLE_STATES = ("paused", "stopped", "failed")


class RunBusyError(Exception):
    """Another process has the run or curriculum, so this one left it alone."""


class NoTrainerError(Exception):
    """The run has no live trainer."""


@contextlib.contextmanager
def hold_lock(path: Path, timeout: float, refusal: str) -> Generator[None]:
    """Hold the lock on a file, which the system releases if the process dies.

    Raises:
        RunBusyError: On entry, with `refusal` as its message, if another holder
            keeps the lock for `timeout` seconds
    """
    # Without preserve_lock_file, Windows deletes the file on release, and
    # two processes could then lock two files of the same name.
    lock = filelock.FileLock(path, timeout=timeout, preserve_lock_file=True)
    try:
        lock.acquire()
    except filelock.Timeout as e:
        raise RunBusyError(refusal) from e
    try:
        yield
    finally:
        lock.release()


@dataclass
class TrainingRun:
    """Represents a training run with its metadata and state.

    Attributes:
        run_id: Unique identifier for this run
        state: Current state (pending, running, paused, completed, failed,
            stopped). A new or resumed run is pending until its first
            environment step
        config_path: Path to the configuration file used
        config_snapshot: Snapshot of configuration at run start
        checkpoint_dir: Directory where checkpoints are saved
        registry_path: Path to model registry
        start_time: When the run started
        end_time: When the run ended (if applicable)
        pid: Process ID of the run's trainer, from when it takes the run until
            it ends
        attempt: ID of the latest start or resume to queue the run for a
            trainer; None in a record of an earlier version
        generation: Generation the run's model is registered as; for
            self-play, the last generation it has registered. None until known
        timesteps: Current timesteps completed
        fps: Steps per second the trainer last reported; None until it does
        total_timesteps: Total timesteps to train
        last_checkpoint: Path to most recent checkpoint
        error_message: Error message if failed
    """

    run_id: str
    state: str = "pending"
    config_path: str | None = None
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    checkpoint_dir: str = "./checkpoints"
    registry_path: str = "./model_registry"
    start_time: str | None = None
    end_time: str | None = None
    pid: int | None = None
    attempt: str | None = None
    generation: int | None = None
    timesteps: int = 0
    fps: float | None = None
    total_timesteps: int = 0
    last_checkpoint: str | None = None
    error_message: str | None = None

    @classmethod
    def new(
        cls,
        config_path: str | None = None,
        config_snapshot: dict[str, Any] | None = None,
        checkpoint_dir: str = "./checkpoints",
        registry_path: str = "./model_registry",
        total_timesteps: int = 0,
    ) -> TrainingRun:
        """Create a new training run.

        Args:
            config_path: Path to configuration file
            config_snapshot: Configuration snapshot
            checkpoint_dir: Checkpoint directory
            registry_path: Model registry path
            total_timesteps: Total timesteps to train

        Returns:
            New TrainingRun instance
        """
        return cls(
            run_id=str(uuid.uuid4())[:8],
            attempt=uuid.uuid4().hex,
            config_path=config_path,
            config_snapshot=config_snapshot or {},
            checkpoint_dir=checkpoint_dir,
            registry_path=registry_path,
            total_timesteps=total_timesteps,
        )

    @property
    def resumable(self) -> bool:
        """Whether the run can be queued for another trainer.

        A pending run that no trainer has taken can: the one it waits for may
        have died first. If that one comes after all, only one takes the run.
        """
        return self.state in RESUMABLE_STATES or (
            self.state == "pending" and self.pid is None
        )

    @property
    def claims_trainer(self) -> bool:
        """Whether the record says that a trainer has the run.

        A running run without a process ID was recorded by an earlier version, in
        the foreground.
        """
        return self.pid is not None or self.state == "running"

    def take(self, pid: int | None) -> None:
        """Record the trainer that has taken the run."""
        self.pid = pid
        self.start_time = self.start_time or datetime.now(timezone.utc).isoformat()

    def start(self, pid: int | None = None) -> None:
        """Mark the run as running in a trainer."""
        self.take(pid)
        self.state = "running"

    def pause(self) -> None:
        """Mark the run as paused."""
        self.state = "paused"

    def resume(self) -> None:
        """Mark the run as waiting for a trainer to continue it."""
        self.state = "pending"
        self.attempt = uuid.uuid4().hex
        self.end_time = None
        self.error_message = None
        self.fps = None
        self.pid = None

    def complete(self) -> None:
        """Mark the run as completed."""
        self.state = "completed"
        self.end_time = datetime.now(timezone.utc).isoformat()
        self.pid = None

    def fail(self, error: str) -> None:
        """Mark the run as failed."""
        self.state = "failed"
        self.end_time = datetime.now(timezone.utc).isoformat()
        # A run can fail before a trainer has taken it.
        self.start_time = self.start_time or self.end_time
        self.error_message = error
        self.pid = None

    def stop(self) -> None:
        """Mark the run as stopped."""
        self.state = "stopped"
        self.end_time = datetime.now(timezone.utc).isoformat()
        self.pid = None

    def update_progress(
        self,
        timesteps: int,
        generation: int | None = None,
        checkpoint: str | None = None,
        fps: float | None = None,
    ) -> None:
        """Update training progress.

        Args:
            timesteps: Current timesteps
            generation: Current generation (optional)
            checkpoint: Latest checkpoint path (optional)
            fps: Steps per second (optional)
        """
        self.timesteps = timesteps
        if generation is not None:
            self.generation = generation
        if checkpoint is not None:
            self.last_checkpoint = checkpoint
        if fps is not None:
            self.fps = fps

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingRun:
        """Create from dictionary."""
        return cls(**data)


class RunTracker:
    """Manages persistent storage and retrieval of training runs.

    Each run's record is its own file, replaced whole on every save, so
    processes saving different runs never touch each other's and a reader
    never sees half a record.

    Example:
        tracker = RunTracker("./runs")
        run = tracker.create_run(config_path="config.yaml")
        with tracker.hold(run.run_id):
            run.start(pid=os.getpid())
            tracker.save_run(run)

        # Later
        run = tracker.get_run(run_id)
        print(f"Status: {run.state}")
    """

    def __init__(self, runs_dir: str | Path = "./.training_runs") -> None:
        """Initialize the run tracker.

        Args:
            runs_dir: Directory holding the run directories
        """
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        """The directory of one run."""
        return self.runs_dir / run_id

    def log_path(self, run_id: str) -> Path:
        """The log of one run, which every process that trains it appends to."""
        return self.run_dir(run_id) / LOG_FILENAME

    def _record_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / RUN_FILENAME

    def _read(self, path: Path) -> TrainingRun | None:
        """The run recorded in a file, or None if there is no such file."""
        try:
            text = read_text(path)
        except FileNotFoundError:
            return None
        return TrainingRun.from_dict(json.loads(text))

    def create_run(
        self,
        config_path: str | None = None,
        config_snapshot: dict[str, Any] | None = None,
        checkpoint_dir: str | None = None,
        registry_path: str = "./model_registry",
        total_timesteps: int = 0,
    ) -> TrainingRun:
        """Create a new training run.

        Args:
            config_path: Path to configuration file
            config_snapshot: Configuration snapshot
            checkpoint_dir: Checkpoint directory; None for the run directory's
                `checkpoints`, which the snapshot then names too
            registry_path: Model registry path
            total_timesteps: Total timesteps to train

        Returns:
            New TrainingRun instance
        """
        run = TrainingRun.new(
            config_path=config_path,
            config_snapshot=dict(config_snapshot or {}),
            registry_path=registry_path,
            total_timesteps=total_timesteps,
        )
        if checkpoint_dir is None:
            checkpoint_dir = str(self.run_dir(run.run_id) / CHECKPOINTS_DIRNAME)
            if run.config_snapshot:
                run.config_snapshot["checkpoint_dir"] = checkpoint_dir
        run.checkpoint_dir = checkpoint_dir
        self.save_run(run)
        return run

    def save_run(self, run: TrainingRun) -> None:
        """Save a training run.

        Args:
            run: TrainingRun to save
        """
        path = self._record_path(run.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_text(path, json.dumps(run.to_dict(), indent=2))

    def get_run(self, run_id: str) -> TrainingRun | None:
        """Get a training run by ID.

        Args:
            run_id: Run identifier

        Returns:
            TrainingRun or None if not found
        """
        return self._read(self._record_path(run_id))

    def list_runs(
        self,
        limit: int | None = None,
    ) -> list[TrainingRun]:
        """List training runs.

        Args:
            limit: Maximum number to return (optional)

        Returns:
            List of TrainingRun objects
        """
        records = (
            self._read(path / RUN_FILENAME)
            for path in self.runs_dir.iterdir()
            if path.is_dir()
        )
        result = [run for run in records if run is not None]

        # Sort by start time (most recent first)
        result.sort(
            key=lambda r: r.start_time or "0000-00-00",
            reverse=True,
        )

        # Apply limit if specified
        if limit is not None:
            result = result[:limit]

        return result

    def active_runs(self) -> list[TrainingRun]:
        """The runs recorded as having a trainer, the latest first."""
        return [run for run in self.list_runs() if run.claims_trainer]

    def get_active_run(self) -> TrainingRun | None:
        """Get the latest run recorded as having a trainer.

        Returns:
            Active TrainingRun or None if no run is active
        """
        return next(iter(self.active_runs()), None)

    def delete_run(self, run_id: str) -> bool:
        """Delete a training run's record.

        The trainer's lock file and any stop request go with it. The run
        directory's other files (log, checkpoints and metrics) are kept; the
        directory itself goes only if nothing else is in it.

        Args:
            run_id: Run identifier

        Returns:
            True if deleted, False if not found
        """
        path = self._record_path(run_id)
        if not path.is_file():
            return False
        path.unlink()
        for name in (TRAINER_LOCK_FILENAME, STOP_REQUEST_FILENAME):
            (self.run_dir(run_id) / name).unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            path.parent.rmdir()
        return True

    def _checks(self) -> contextlib.AbstractContextManager[None]:
        """Keep other processes from testing trainers' locks meanwhile.

        With this held, a trainer's lock that is held is held by a trainer.
        """
        return hold_lock(
            self.runs_dir / CHECKS_LOCK_FILENAME,
            CHECKS_TIMEOUT_SECONDS,
            "Another command is checking the training runs; try again",
        )

    def hold(
        self, run_id: str, timeout: float = START_TIMEOUT_SECONDS
    ) -> contextlib.AbstractContextManager[None]:
        """Hold a run's trainer lock, as its trainer does while it lives.

        Raises:
            RunBusyError: On entry, if the lock stays held by another process
        """
        return hold_lock(
            self.run_dir(run_id) / TRAINER_LOCK_FILENAME,
            timeout,
            f"Run '{run_id}' is being trained by another process",
        )

    def _stop_request_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / STOP_REQUEST_FILENAME

    def stop_requested(self, run_id: str) -> bool:
        """Whether the run directory holds a stop request."""
        return self._stop_request_path(run_id).exists()

    def clear_stop_request(self, run_id: str) -> None:
        """Remove a request left from an earlier trainer.

        Only for a trainer that holds the run's lock and has not recorded its
        process ID: no request to it has been accepted yet.
        """
        self._stop_request_path(run_id).unlink(missing_ok=True)

    def is_stopping(self, run: TrainingRun) -> bool:
        """Whether a run's trainer has been asked to stop and has not ended."""
        return run.pid is not None and self.stop_requested(run.run_id)

    def request_stop(self, run_id: str) -> None:
        """Ask a run's trainer to stop.

        Raises:
            NoTrainerError: If the run has no live trainer
            RunBusyError: If its trainer has not recorded its process ID yet
        """
        with self._checks():
            self._live_trainer(run_id)
            self._stop_request_path(run_id).touch()

    def kill_trainer(self, run_id: str) -> TrainingRun:
        """Kill a run's trainer and record the run as stopped.

        Returns:
            The run's record, with the final state that the trainer recorded
            if it ended by itself just before

        Raises:
            NoTrainerError: If the run has no live trainer
            RunBusyError: If its trainer has not recorded its process ID yet,
                or does not end
        """
        # The checks are kept out until the end, else one could record the
        # killed trainer's run as failed first.
        with self._checks():
            pid = self._live_trainer(run_id)
            # An error means that it has just ended, or that it will not let
            # itself be killed; waiting for its lock tells which.
            with contextlib.suppress(OSError):
                # Windows has no SIGKILL; there, SIGTERM ends a process at once.
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            with hold_lock(
                self.run_dir(run_id) / TRAINER_LOCK_FILENAME,
                KILL_TIMEOUT_SECONDS,
                f"The trainer of run '{run_id}' (process {pid}) did not end",
            ):
                run = self.get_run(run_id)
                if run is None:
                    raise NoTrainerError(f"Run '{run_id}' was deleted")
                if run.pid is not None:
                    run.stop()
                    self.save_run(run)
                return run

    def _live_trainer(self, run_id: str) -> int:
        """The process ID of a run's live trainer. Call it within `_checks`.

        The record is read before the lock is tested. Nobody can resume the run
        during a check, so if the lock is held then, it is this trainer's.
        """
        run = self.get_run(run_id)
        if run is None:
            raise NoTrainerError(f"Run '{run_id}' not found")
        if run.pid is None and run.state == "pending":
            raise RunBusyError(
                f"Run '{run_id}' is still starting; try again in a moment"
            )
        try:
            with self.hold(run_id, timeout=0):
                alive = False
        except RunBusyError:
            alive = True
        if run.pid is None or not alive:
            raise NoTrainerError(
                f"Run '{run_id}' has no live trainer (last state: {run.state})"
            )
        return run.pid

    def queue_resume(self, seen: TrainingRun, resumed: TrainingRun) -> None:
        """Record that a run without a trainer is to be continued by its next one.

        Args:
            seen: The run's record as the caller read it
            resumed: The record to continue with

        Raises:
            RunBusyError: If the run has a trainer, or is no longer as seen
                because another process resumed it
        """
        with self._checks(), self.hold(seen.run_id):
            if self.get_run(seen.run_id) != seen:
                raise RunBusyError(
                    f"Run '{seen.run_id}' was resumed by another process"
                )
            resumed.resume()
            self.save_run(resumed)

    def fail_dead_run(
        self, run_id: str, error: str, attempt: str | None = None
    ) -> bool:
        """Record a run as failed if its trainer ended without recording how.

        Args:
            run_id: Run identifier
            error: The error message to record
            attempt: The caller's attempt, if its trainer has ended or never
                was. A pending run that no trainer has taken is failed too,
                unless a later attempt has queued it again

        Returns:
            Whether the run was recorded as failed
        """
        try:
            with self._checks(), self.hold(run_id, timeout=0):
                # Read while holding the lock: the trainer may have recorded
                # its final state just before it let go.
                run = self.get_run(run_id)
                if run is None:
                    return False
                untaken = run.state == "pending" and run.pid is None
                given_up = untaken and attempt is not None and run.attempt == attempt
                if not (run.claims_trainer or given_up):
                    return False
                run.fail(error)
                self.save_run(run)
                return True
        except RunBusyError:
            return False

    def cleanup_stale_runs(self) -> int:
        """Record every run whose trainer is gone, but was not seen to end, as failed.

        Returns:
            Number of runs recorded as failed
        """
        return sum(
            self.fail_dead_run(run.run_id, "Process terminated unexpectedly")
            for run in self.active_runs()
        )

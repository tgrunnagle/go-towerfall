"""Training run tracking for the CLI.

This module provides persistent tracking of training runs, enabling
status queries, pause/resume, and run history.

Each run has a directory of its own, `<runs directory>/<run-id>/`, holding its
record (`run.json`) and, by default, its checkpoints and metrics, so that runs
going on side by side share no file.
"""

from __future__ import annotations

import contextlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bot.atomic_file import read_text, replace_text

RUN_FILENAME = "run.json"
"""A run's record, in its run directory."""

LOG_FILENAME = "train.log"
"""What a run's trainers logged, in its run directory."""

CHECKPOINTS_DIRNAME = "checkpoints"
"""Where a run directory keeps checkpoints when no other directory is set."""


@dataclass
class TrainingRun:
    """Represents a training run with its metadata and state.

    Attributes:
        run_id: Unique identifier for this run
        state: Current state (pending, running, paused, completed, failed, stopped)
        config_path: Path to the configuration file used
        config_snapshot: Snapshot of configuration at run start
        checkpoint_dir: Directory where checkpoints are saved
        registry_path: Path to model registry
        start_time: When the run started
        end_time: When the run ended (if applicable)
        pid: Process ID if running in background
        generation: Generation the run's model is registered as; for
            self-play, the last generation it has registered. None until known
        timesteps: Current timesteps completed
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
    generation: int | None = None
    timesteps: int = 0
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
            config_path=config_path,
            config_snapshot=config_snapshot or {},
            checkpoint_dir=checkpoint_dir,
            registry_path=registry_path,
            total_timesteps=total_timesteps,
        )

    def start(self, pid: int | None = None) -> None:
        """Mark the run as started."""
        self.state = "running"
        self.start_time = datetime.now(timezone.utc).isoformat()
        self.pid = pid

    def pause(self) -> None:
        """Mark the run as paused."""
        self.state = "paused"

    def resume(self) -> None:
        """Mark the run as resumed."""
        self.state = "running"

    def complete(self) -> None:
        """Mark the run as completed."""
        self.state = "completed"
        self.end_time = datetime.now(timezone.utc).isoformat()
        self.pid = None

    def fail(self, error: str) -> None:
        """Mark the run as failed."""
        self.state = "failed"
        self.end_time = datetime.now(timezone.utc).isoformat()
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
    ) -> None:
        """Update training progress.

        Args:
            timesteps: Current timesteps
            generation: Current generation (optional)
            checkpoint: Latest checkpoint path (optional)
        """
        self.timesteps = timesteps
        if generation is not None:
            self.generation = generation
        if checkpoint is not None:
            self.last_checkpoint = checkpoint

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
        run.start()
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
        state: str | None = None,
        limit: int | None = None,
    ) -> list[TrainingRun]:
        """List training runs.

        Args:
            state: Filter by state (optional)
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

        # Filter by state if specified
        if state is not None:
            result = [r for r in result if r.state == state]

        # Sort by start time (most recent first)
        result.sort(
            key=lambda r: r.start_time or "0000-00-00",
            reverse=True,
        )

        # Apply limit if specified
        if limit is not None:
            result = result[:limit]

        return result

    def get_active_run(self) -> TrainingRun | None:
        """Get the currently running training run.

        Returns:
            Active TrainingRun or None if no run is active
        """
        runs = self.list_runs(state="running")
        return runs[0] if runs else None

    def delete_run(self, run_id: str) -> bool:
        """Delete a training run's record.

        The run directory's other files (checkpoints and metrics) are kept;
        the directory itself goes only if nothing else is in it.

        Args:
            run_id: Run identifier

        Returns:
            True if deleted, False if not found
        """
        path = self._record_path(run_id)
        if not path.is_file():
            return False
        path.unlink()
        with contextlib.suppress(OSError):
            path.parent.rmdir()
        return True

    def cleanup_stale_runs(self) -> int:
        """Clean up stale runs (running but process not alive).

        Returns:
            Number of runs cleaned up
        """
        cleaned = 0

        for run in self.list_runs(state="running"):
            if run.pid is not None:
                # Check if process is still alive
                try:
                    os.kill(run.pid, 0)
                except (OSError, ProcessLookupError):
                    # Process not found - mark as failed
                    run.fail("Process terminated unexpectedly")
                    self.save_run(run)
                    cleaned += 1

        return cleaned

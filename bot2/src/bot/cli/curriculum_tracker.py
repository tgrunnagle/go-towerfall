"""Curriculum records: what each curriculum trains, and how far it has come.

Each curriculum has a directory of its own, `<curricula directory>/<id>/`,
apart from the run directories. It holds the record (`curriculum.json`), the
log of background processes and, unless another registry was named, the
registry its runs share.

The process that trains a curriculum holds a lock on a file in that directory
for as long as it lives, as a run's trainer does in the run's. While it lives,
nobody else writes the record.
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from bot.atomic_file import read_text, replace_text
from bot.cli.run_tracker import (
    CHECKS_LOCK_FILENAME,
    CHECKS_TIMEOUT_SECONDS,
    START_TIMEOUT_SECONDS,
    RunBusyError,
    hold_lock,
)
from bot.training.curriculum_config import CurriculumStep
from bot.training.orchestrator_config import OrchestratorConfig

RECORD_FILENAME = "curriculum.json"
"""A curriculum's record, in its directory."""

LOG_FILENAME = "curriculum.log"
"""What a curriculum's background processes logged, in its directory."""

LOCK_FILENAME = "curriculum.lock"
"""Locked by the process that trains a curriculum while it lives."""

REGISTRY_DIRNAME = "registry"
"""Where a curriculum's directory keeps its models if no registry is named."""

CurriculumState = Literal["pending", "running", "completed", "stopped", "failed"]


class CurriculumRefusedError(Exception):
    """The curriculum cannot be trained, or trained further."""


class StepRecord(BaseModel):
    """A curriculum step and what came of it.

    Attributes:
        step: The step as it was checked at the start
        run_id: The run that trains it; None until it is started
        model_id: The model that run registered last, once the run has
            completed. None too if a self-play run at the end took no snapshot
        passed: Whether the completed run's model passed the gate (True if
            there is none); None until that has been checked
    """

    model_config = ConfigDict(protected_namespaces=())

    step: CurriculumStep
    run_id: str | None = None
    model_id: str | None = None
    passed: bool | None = None


class Curriculum(BaseModel):
    """A curriculum's record.

    Attributes:
        curriculum_id: Its ID
        config_path: The base configuration's file, for display
        config: The whole base configuration its runs are trained with, so that
            later edits to the files do not change a curriculum under way
        registry_path: The registry its runs share
        steps: Its steps in order
        state: "pending" until a process takes it, "running" while one trains
            it, then how it ended
        attempt: ID that a command gave the background process which took the
            curriculum last; None if that ran in the foreground
        error_message: Why it failed
    """

    curriculum_id: str
    config_path: str
    config: dict[str, Any]
    registry_path: str
    steps: list[StepRecord]
    state: CurriculumState = "pending"
    attempt: str | None = None
    error_message: str | None = None

    @property
    def current(self) -> StepRecord | None:
        """The first step that has not passed yet, if any."""
        return next((step for step in self.steps if not step.passed), None)

    def refuse_if_over(self) -> None:
        """Refuse a curriculum that has nothing left to resume.

        Raises:
            CurriculumRefusedError: If it has completed or failed a gate
        """
        if self.state == "completed":
            raise CurriculumRefusedError(
                f"Curriculum '{self.curriculum_id}' has completed"
            )
        if any(step.passed is False for step in self.steps):
            raise CurriculumRefusedError(
                f"Curriculum '{self.curriculum_id}' cannot be resumed, because it "
                f"failed a gate. {self.error_message or ''}"
            )


class CurriculumTracker:
    """Stores the curricula's records and tells which are being trained."""

    def __init__(self, curricula_dir: str | Path = "./.training_curricula") -> None:
        """Initialize the tracker.

        Args:
            curricula_dir: Directory holding the curricula's directories
        """
        self.curricula_dir = Path(curricula_dir)

    def curriculum_dir(self, curriculum_id: str) -> Path:
        """The directory of one curriculum."""
        return self.curricula_dir / curriculum_id

    def log_path(self, curriculum_id: str) -> Path:
        """The log that a curriculum's background processes append to."""
        return self.curriculum_dir(curriculum_id) / LOG_FILENAME

    def create(
        self,
        steps: list[CurriculumStep],
        config: OrchestratorConfig,
        config_path: Path,
        registry_path: str | None = None,
    ) -> Curriculum:
        """Record a new curriculum.

        Args:
            steps: Its checked steps
            config: The base configuration
            config_path: The file that configuration was loaded from
            registry_path: The registry its runs share; None for a new one in
                the curriculum's directory
        """
        curriculum_id = uuid.uuid4().hex[:8]
        if registry_path is None:
            registry_path = str(self.curriculum_dir(curriculum_id) / REGISTRY_DIRNAME)
        curriculum = Curriculum(
            curriculum_id=curriculum_id,
            config_path=str(config_path),
            config=replace(config, registry_path=registry_path).to_dict(),
            registry_path=registry_path,
            steps=[StepRecord(step=step) for step in steps],
        )
        self.curriculum_dir(curriculum_id).mkdir(parents=True)
        self.save(curriculum)
        return curriculum

    def save(self, curriculum: Curriculum) -> None:
        """Save a curriculum's record whole."""
        replace_text(
            self.curriculum_dir(curriculum.curriculum_id) / RECORD_FILENAME,
            curriculum.model_dump_json(indent=2),
        )

    def get(self, curriculum_id: str) -> Curriculum | None:
        """The record of a curriculum, or None if there is none."""
        try:
            text = read_text(self.curriculum_dir(curriculum_id) / RECORD_FILENAME)
        except FileNotFoundError:
            return None
        return Curriculum.model_validate_json(text)

    def hold(
        self, curriculum_id: str, timeout: float = START_TIMEOUT_SECONDS
    ) -> contextlib.AbstractContextManager[None]:
        """Hold a curriculum's lock, as the process that trains it does.

        Raises:
            RunBusyError: On entry, if the lock stays held by another process
        """
        return hold_lock(
            self.curriculum_dir(curriculum_id) / LOCK_FILENAME,
            timeout,
            f"Curriculum '{curriculum_id}' is being trained by another process",
        )

    def is_alive(self, curriculum_id: str) -> bool:
        """Whether a process is training a curriculum.

        Testing the lock means taking it for a moment, so checks take turns.

        Raises:
            RunBusyError: If other checks do not end
        """
        with hold_lock(
            self.curricula_dir / CHECKS_LOCK_FILENAME,
            CHECKS_TIMEOUT_SECONDS,
            "Another command is checking the curricula; try again",
        ):
            try:
                with self.hold(curriculum_id, timeout=0):
                    return False
            except RunBusyError:
                return True

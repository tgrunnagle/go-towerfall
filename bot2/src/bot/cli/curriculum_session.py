"""Trains a curriculum's steps, one run after another, in one process."""

from __future__ import annotations

import logging
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

from rich.markup import escape

from bot.cli import run_session
from bot.cli.curriculum_tracker import (
    Curriculum,
    CurriculumRefusedError,
    CurriculumTracker,
    StepRecord,
)
from bot.cli.run_session import RunSession, log_bot_records, spawn_train_command
from bot.cli.run_tracker import RunBusyError, RunTracker, TrainingRun
from bot.cli.utils.output import console, print_plain_error
from bot.training.curriculum_config import step_config, step_name
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelMetadata, ModelRegistry

logger = logging.getLogger(__name__)


class CurriculumError(Exception):
    """A step ended in a way that ends the curriculum as failed."""


def registered_model(registry_path: str, run: TrainingRun) -> ModelMetadata | None:
    """The model a run registered last, or None if there is none."""
    if run.generation is None or not Path(registry_path).is_dir():
        return None
    return next(
        (
            model
            for model in ModelRegistry(registry_path).list_models()
            if model.generation == run.generation
        ),
        None,
    )


class CurriculumSession:
    """Trains a recorded curriculum in this process, new or resumed.

    It holds the curriculum's lock until it has recorded how the curriculum
    ended. Steps that have passed are skipped. For the first one that has not,
    a completed run only has its gate checked, an unfinished run is resumed
    from its checkpoint (from its start, if it has none), and a step without a
    run gets a new one, which starts from the model of the step before it.

    Stopping the current run, with a stop request or a signal, stops the
    curriculum, also when the request comes too late to stop the run itself.
    """

    def __init__(
        self,
        curricula: CurriculumTracker,
        runs: RunTracker,
        curriculum_id: str,
        background: bool = False,
        server_url: str | None = None,
        attempt: str | None = None,
    ) -> None:
        """Prepare to train a curriculum.

        Args:
            curricula: Where the curriculum is recorded
            runs: Where its runs are recorded
            curriculum_id: The curriculum to train
            background: Whether this process is a background one, whose output
                goes to the curriculum's log
            server_url: Game server to train against from now on, in place of
                the recorded one
            attempt: ID from the command that spawned this process
        """
        self._curricula = curricula
        self._runs = runs
        self._curriculum_id = curriculum_id
        self._background = background
        self._server_url = server_url
        self._attempt = attempt
        self._resume_command = f"train curriculum resume {curriculum_id}"
        self._stopping = False

    def run(self) -> Curriculum:
        """Train what is left and return the record in its final state.

        Raises:
            RunBusyError: If another process is training the curriculum
            CurriculumRefusedError: If there is no such curriculum, or it has
                nothing left to resume
        """
        self._read()
        with self._curricula.hold(self._curriculum_id):
            # Again: a process that had the lock until now may have ended it.
            curriculum = self._curriculum = self._read()
            curriculum.refuse_if_over()
            if self._server_url is not None:
                curriculum.config["game_server_url"] = self._server_url
            curriculum.attempt = self._attempt
            curriculum.error_message = None
            curriculum.state = "running"
            with self._logging(), self._signals_stop():
                self._save()
                self._train()
                self._save()
                self._report()
            return curriculum

    def _read(self) -> Curriculum:
        curriculum = self._curricula.get(self._curriculum_id)
        if curriculum is None:
            raise CurriculumRefusedError(
                f"Curriculum '{self._curriculum_id}' not found"
            )
        return curriculum

    def _save(self) -> None:
        self._curricula.save(self._curriculum)

    def _train(self) -> None:
        """Train the steps and set the state the curriculum ends in."""
        curriculum = self._curriculum
        try:
            completed = self._train_steps()
            curriculum.state = "completed" if completed else "stopped"
        except KeyboardInterrupt:
            curriculum.state = "stopped"
        except Exception as e:
            if not isinstance(e, CurriculumError | RunBusyError):
                logger.exception("The curriculum stopped on an error")
            curriculum.state = "failed"
            curriculum.error_message = str(e) or type(e).__name__

    def _logging(self) -> AbstractContextManager[None]:
        """In the background, log to this process's output, the curriculum's log.

        Each run appends to its own log too.
        """
        if not self._background:
            return nullcontext()
        return log_bot_records(logging.StreamHandler())

    @contextmanager
    def _signals_stop(self) -> Generator[None]:
        """Handle Ctrl-C and SIGTERM between runs; a run handles them itself."""
        signums = [signal.SIGINT]
        if sys.platform != "win32":
            signums.append(signal.SIGTERM)
        originals = {
            signum: signal.signal(signum, self._on_signal) for signum in signums
        }
        try:
            yield
        finally:
            for signum, original in originals.items():
                signal.signal(signum, original)

    def _on_signal(self, signum: int, frame: Any) -> None:
        self._stopping = True

    def _say(self, message: str) -> None:
        """Report progress, to the log or on the terminal."""
        if self._background:
            logger.info("%s", message)
        else:
            console.print(escape(message), soft_wrap=True)

    def _report(self) -> None:
        """Say how the curriculum ended."""
        curriculum = self._curriculum
        name = f"Curriculum {curriculum.curriculum_id}"
        if curriculum.state == "completed":
            self._say(f"{name} completed; its models are in {curriculum.registry_path}")
        elif curriculum.state == "stopped":
            self._say(f"{name} stopped; continue with `{self._resume_command}`")
        elif self._background:
            logger.error("%s failed: %s", name, curriculum.error_message)
        else:
            print_plain_error(f"{name} failed: {curriculum.error_message}")

    def _train_steps(self) -> bool:
        """Train the steps that have not passed yet.

        Returns:
            Whether all have passed now; False if the curriculum was stopped

        Raises:
            CurriculumError: If a run fails, a gate is not passed, or the recorded
                configuration cannot be used
        """
        try:
            base = OrchestratorConfig.from_record(self._curriculum.config)
        except (TypeError, ValueError) as e:
            raise CurriculumError(
                f"its recorded configuration is not valid here: {e}"
            ) from e
        init_model_id = base.init_model_id
        for index, record in enumerate(self._curriculum.steps):
            if not record.passed:
                run = self._recorded_run(record)
                if run is None or run.state != "completed":
                    if self._stopping:
                        return False
                    run = self._train_run(index, record, run, base, init_model_id)
                if run.state == "failed":
                    raise CurriculumError(
                        f"{step_name(index, record.step)}: run {run.run_id} failed: "
                        f"{run.error_message}"
                    )
                if run.state != "completed":
                    return False
                self._check_gate(index, record, run)
            init_model_id = record.model_id
        return True

    def _recorded_run(self, record: StepRecord) -> TrainingRun | None:
        """A step's run as it stands, or None if it has none.

        A run whose trainer died is recorded as failed. One whose directory was
        deleted is discarded, so the step has none.
        """
        if record.run_id is None or self._runs.get_run(record.run_id) is None:
            return None
        self._runs.fail_dead_run(record.run_id, "Process terminated unexpectedly")
        return self._runs.get_run(record.run_id)

    def _train_run(
        self,
        index: int,
        record: StepRecord,
        run: TrainingRun | None,
        base: OrchestratorConfig,
        init_model_id: str | None,
    ) -> TrainingRun:
        """Train a step's run to its end: a new run, or its unfinished one."""
        name = step_name(index, record.step)
        if run is None:
            config = step_config(base, record.step, init_model_id)
            run = self._runs.create_run(
                config_path=self._curriculum.config_path,
                config_snapshot=config.to_dict(),
                registry_path=config.registry_path,
                total_timesteps=config.total_timesteps,
            )
            record.run_id = run.run_id
            self._save()
            start = init_model_id or "a new network"
            self._say(f"Training {name} in run {run.run_id}, from {start}")
        else:
            self._queue_again(name, run, base.game_server_url)
        session = RunSession(
            self._runs,
            run.run_id,
            background=self._background,
            # This process's output is the curriculum's log, not the run's.
            output_is_log=False,
            stop_wanted=lambda: self._stopping,
            resume_command=self._resume_command,
        )
        ended = session.run()
        self._stopping = self._stopping or session.stop_asked
        return ended

    def _queue_again(self, name: str, run: TrainingRun, server_url: str) -> None:
        """Queue an unfinished run to go on from its checkpoint, or its start.

        Raises:
            CurriculumError: If the run has a trainer, or its checkpoint's file
                is missing
            RunBusyError: If another process has just resumed it
        """
        if not run.resumable:
            raise CurriculumError(
                f"{name}: run {run.run_id} cannot be resumed (state: {run.state}); "
                "another process may be training it"
            )
        resumed = replace(
            run,
            config_snapshot={**run.config_snapshot, "game_server_url": server_url},
        )
        if run.last_checkpoint is None:
            resumed.timesteps = 0
            resumed.generation = None
            self._say(f"Starting {name} again: run {run.run_id} has no checkpoint")
        elif not Path(run.last_checkpoint).is_file():
            raise CurriculumError(
                f"{name}: the checkpoint of run {run.run_id} is missing: "
                f"{run.last_checkpoint}"
            )
        else:
            self._say(f"Resuming {name}: run {run.run_id} from {run.last_checkpoint}")
        self._runs.queue_resume(run, resumed)

    def _check_gate(self, index: int, record: StepRecord, run: TrainingRun) -> None:
        """Record a completed run's model and whether it passes the step's gate.

        Raises:
            CurriculumError: If it does not, or if the model, which the gate or
                the next step needs, is missing
        """
        name = step_name(index, record.step)
        gate = record.step.min_win_rate
        registry_path = self._curriculum.registry_path
        model = registered_model(registry_path, run)
        is_last = index + 1 == len(self._curriculum.steps)
        if model is None and (gate is not None or not is_last):
            raise CurriculumError(
                f"{name}: the model of run {run.run_id} is not in the registry "
                f"{registry_path}"
            )
        if model is not None:
            record.model_id = model.model_id
        if model is None or gate is None:
            record.passed = True
            self._save()
            return
        if not model.evaluations:
            raise CurriculumError(f"{name}: {model.model_id} has no evaluation")
        result = model.evaluations[0]
        record.passed = result.win_rate_low >= gate
        measured = (
            f"{model.model_id} has a win rate of {result.win_rate:.3f} against "
            f"{result.opponent} (95% CI {result.win_rate_low:.3f} to "
            f"{result.win_rate_high:.3f}, {result.episodes} episodes)"
        )
        if not record.passed:
            # `_train` records the failure with the gate's result, in one save.
            raise CurriculumError(
                f"{name} did not pass its gate: {measured}, and the interval must "
                f"not go below min_win_rate {gate}. The model stays in the registry "
                f"{registry_path}. To train on from it, start a new curriculum whose "
                f"base config sets init_model_id: {model.model_id}, with "
                f"--registry {registry_path}"
            )
        self._save()
        self._say(f"Gate {gate} of {name} passed: {measured}")


def spawn_curriculum(
    curricula: CurriculumTracker,
    curriculum_id: str,
    attempt: str,
    server_url: str | None = None,
) -> subprocess.Popen[bytes]:
    """Spawn a detached process that trains a curriculum, as `spawn_trainer` does."""
    arguments = ["curriculum", "run-background", curriculum_id, "--attempt", attempt]
    if server_url is not None:
        arguments += ["--server", server_url]
    return spawn_train_command(arguments, curricula.log_path(curriculum_id))


def wait_for_training(
    curricula: CurriculumTracker,
    runs: RunTracker,
    curriculum_id: str,
    process: subprocess.Popen[bytes],
    attempt: str,
) -> tuple[Curriculum, TrainingRun | None]:
    """Wait until a spawned process trains a step's run, or has ended.

    Returns:
        The curriculum's record, and the current step's run if this attempt is
        training it. The run is None if the process has ended, or after
        FIRST_STEP_TIMEOUT_SECONDS

    Raises:
        CurriculumRefusedError: If the curriculum was deleted
    """
    deadline = time.monotonic() + run_session.FIRST_STEP_TIMEOUT_SECONDS
    while True:
        ended = process.poll() is not None
        curriculum = curricula.get(curriculum_id)
        if curriculum is None:
            raise CurriculumRefusedError(f"Curriculum '{curriculum_id}' was deleted")
        if ended or time.monotonic() >= deadline:
            return curriculum, None
        current = curriculum.current
        # A curriculum that has ended can have a run that another process trains.
        training = curriculum.attempt == attempt and curriculum.state == "running"
        if training and current is not None and current.run_id:
            run = runs.get_run(current.run_id)
            if run is not None and run.state == "running":
                return curriculum, run
        time.sleep(0.2)

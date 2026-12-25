"""One training run from start to final state.

`RunSession` trains a recorded run in this process: a new run or a resumed one,
in the foreground or as a background trainer. `spawn_trainer` starts such a
background trainer, and `wait_for_first_step` waits until it trains.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

import torch
from stable_baselines3.common.utils import get_device

from bot.cli.run_tracker import RunBusyError, RunTracker, TrainingRun
from bot.cli.utils.output import console, print_error, print_success, print_warning
from bot.cli.utils.progress import TrainingProgressDisplay
from bot.gym.opponents import SELF_PLAY
from bot.training.orchestrator import TrainingOrchestrator
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelMetadata
from bot.training.self_play import SelfPlayTrainer

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

STOP_CHECK_SECONDS = 1.0
"""The least time between two looks for a stop request."""

FIRST_STEP_TIMEOUT_SECONDS = 60.0
"""How long a command waits for a background trainer's first step."""

# PyTorch threads of a training process whose model is on the CPU. The default
# network is too small to gain from more: one 8,192-step iteration on a 24-thread
# machine took 9.8 s with 1 thread and 13.8 s with PyTorch's 24, and three runs at
# once took 9.7 s and 17.0 s each (issue #307). Revisit if the network grows: at
# 256x256, four threads were about 8% faster than one.
CPU_TRAINING_THREADS = 1


def make_orchestrator(config: OrchestratorConfig) -> TrainingOrchestrator:
    """The orchestrator a configuration calls for.

    Every CLI training run is made here, so this also limits PyTorch's threads
    when the run's model will be on the CPU.
    """
    if get_device(config.ppo_config.training.device).type == "cpu":
        torch.set_num_threads(CPU_TRAINING_THREADS)
    if config.opponent == SELF_PLAY:
        return SelfPlayTrainer(config)
    return TrainingOrchestrator(config)


@contextmanager
def log_bot_records(log: logging.Handler, *also: logging.Handler) -> Generator[None]:
    """Send the `bot` logger's INFO records to a log, and to other handlers.

    Not the root logger's: httpx logs every request, one per environment step.

    Args:
        log: Gets the log format, and is closed at the end
        also: Only attached for the while; they stay as they are
    """
    handlers = (log, *also)
    log.setFormatter(logging.Formatter(LOG_FORMAT))
    bot_logger = logging.getLogger("bot")
    level = bot_logger.level
    bot_logger.setLevel(logging.INFO)
    for handler in handlers:
        bot_logger.addHandler(handler)
    try:
        yield
    finally:
        for handler in handlers:
            bot_logger.removeHandler(handler)
        log.close()
        bot_logger.setLevel(level)


class RunSession:
    """Trains one recorded run in this process, from start to final state.

    It takes a pending run and holds its lock until it has recorded the run's
    final state, so until then nobody else writes the record. The record says
    what to train: the run's configuration, and the checkpoint to continue from
    if it names one. The session keeps the record up to date and leaves the run
    completed, stopped or failed.

    A stop request, SIGTERM or a first Ctrl-C stops the training after the step
    it is on, with a checkpoint there. A second Ctrl-C ends it at once, and
    leaves the run stopped at its last checkpoint.
    """

    def __init__(
        self,
        tracker: RunTracker,
        run_id: str,
        background: bool = False,
        clock: Callable[[], float] = time.monotonic,
        output_is_log: bool | None = None,
        stop_wanted: Callable[[], bool] = lambda: False,
        resume_command: str | None = None,
    ) -> None:
        """Prepare to train a run.

        Args:
            tracker: Where the run is recorded
            run_id: The run to train
            background: Whether this process is a background trainer, which
                has no terminal to show progress on
            clock: Seconds that limit how often a stop request is looked for
            output_is_log: Whether this process's output already goes to the
                run's log, as that of the run's own background trainer does
                (`background` if None)
            stop_wanted: Says whether the caller wants the run to stop, asked
                after each step
            resume_command: What a stopped run says to continue with
                (`train resume` with its ID if None)
        """
        self._tracker = tracker
        self._run_id = run_id
        self._background = background
        self._clock = clock
        self._output_is_log = background if output_is_log is None else output_is_log
        self._caller_wants_stop = stop_wanted
        self._resume_command = resume_command or f"train resume --run-id {run_id}"
        self._last_stop_check = float("-inf")
        self._orchestrator: TrainingOrchestrator | None = None
        self._interrupts = 0
        self._signalled = False
        self._ended = False

    def run(self) -> TrainingRun:
        """Train the run and return its record in its final state.

        Raises:
            RunBusyError: If another process has the run, or it is not waiting
                for a trainer
        """
        with self._tracker.hold(self._run_id):
            run = self._tracker.get_run(self._run_id)
            if run is None:
                raise RunBusyError(f"Run '{self._run_id}' not found")
            if run.state != "pending" or run.pid is not None:
                raise RunBusyError(
                    f"Run '{self._run_id}' is not waiting for a trainer "
                    f"(state: {run.state})"
                )
            self._run = run
            with self._logging(), self._signals_stop():
                self._tracker.clear_stop_request(self._run_id)
                run.take(os.getpid())
                self._save()
                self._train()
            return run

    @property
    def stop_asked(self) -> bool:
        """Whether the run was asked to stop, even if it completed all the same.

        A request made during the final evaluation comes too late for the run,
        but a caller that trains runs in turn must not start the next one.
        """
        return self._signalled or self._tracker.stop_requested(self._run_id)

    def _save(self) -> None:
        self._tracker.save_run(self._run)

    def _logging(self) -> AbstractContextManager[None]:
        """Append the `bot` logger's INFO records to the run's log.

        The stderr of the run's own background trainer is that log already, and
        it writes there: on Windows a second handle on the file would overwrite
        what the first one wrote. In the foreground, warnings and errors also
        go where Python sends those of a program that sets up no logging: to
        stderr, above the progress display.
        """
        log: logging.Handler
        if self._output_is_log:
            log = logging.StreamHandler()
        else:
            log_path = self._tracker.log_path(self._run_id)
            log = logging.FileHandler(log_path, encoding="utf-8")
        if not self._background and logging.lastResort is not None:
            return log_bot_records(log, logging.lastResort)
        return log_bot_records(log)

    @contextmanager
    def _signals_stop(self) -> Generator[None]:
        """Handle Ctrl-C, and SIGTERM where a process can be sent it."""
        originals = {signal.SIGINT: signal.signal(signal.SIGINT, self._on_interrupt)}
        if sys.platform != "win32":
            originals[signal.SIGTERM] = signal.signal(
                signal.SIGTERM, self._on_terminate
            )
        try:
            yield
        finally:
            for signum, original in originals.items():
                signal.signal(signum, original)

    def _on_terminate(self, signum: int, frame: Any) -> None:
        self._signalled = True

    def _on_interrupt(self, signum: int, frame: Any) -> None:
        if self._ended:
            # Too late for this run, not for a caller that goes on to another.
            self._signalled = True
            return
        self._interrupts += 1
        if self._interrupts > 1:
            raise KeyboardInterrupt
        self._signalled = True
        if not self._background:
            console.print(
                "\n[yellow]Stopping after the current step. Press Ctrl-C again to "
                "end at once, without a new checkpoint.[/yellow]"
            )

    def _stop_wanted(self) -> bool:
        """Whether to stop: signalled, or asked to by a request in a file."""
        if self._signalled or self._caller_wants_stop():
            return True
        now = self._clock()
        if now - self._last_stop_check < STOP_CHECK_SECONDS:
            return False
        self._last_stop_check = now
        return self._tracker.stop_requested(self._run_id)

    def _train(self) -> None:
        """Train, then record how the run ended and report it."""
        run = self._run
        try:
            config = OrchestratorConfig.from_record(run.config_snapshot)
            orchestrator = self._orchestrator = make_orchestrator(config)
            metadata = asyncio.run(self._learn(orchestrator))
            self._ended = True
        except KeyboardInterrupt:
            self._ended = True
            run.stop()
            self._save()
            logger.info("Training interrupted")
            if not self._background:
                _print_stopped(run, self._resume_command)
            return
        except Exception as e:
            self._ended = True
            run.fail(str(e))
            self._save()
            self._report_failure(e)
            return
        # The generation of the last model the run registered.
        if metadata is not None:
            run.generation = metadata.generation
        # A run with steps, or a self-play snapshot, still to come left a
        # checkpoint and no final model: it is stopped, and can be resumed.
        if orchestrator.finished:
            run.complete()
        else:
            run.stop()
        self._save()
        if not self._background:
            _print_completion(metadata, run, self._resume_command)

    async def _learn(self, orchestrator: TrainingOrchestrator) -> ModelMetadata | None:
        """Set the orchestrator up, load the run's checkpoint if any, and train."""
        run = self._run
        display = (
            None
            if self._background
            else TrainingProgressDisplay(orchestrator.config.total_timesteps, console)
        )
        async with orchestrator:
            orchestrator.register_callback(
                lambda event: self._on_event(event, orchestrator, display)
            )
            orchestrator.register_step_callback(lambda: self._on_step(orchestrator))
            if run.last_checkpoint is not None:
                self._load_checkpoint(orchestrator, run.last_checkpoint)
            with display or nullcontext():
                if display is not None:
                    display.update_progress(orchestrator.total_timesteps)
                return await orchestrator.train()

    def _load_checkpoint(
        self, orchestrator: TrainingOrchestrator, checkpoint: str
    ) -> None:
        run = self._run
        replaced = orchestrator.load_checkpoint(checkpoint)
        # Loading can drop a starting model that has been deleted.
        run.config_snapshot = orchestrator.config.to_dict()
        run.update_progress(timesteps=orchestrator.total_timesteps)
        self._save()
        if run.config_path and replaced:
            logger.warning(
                "Keeping the checkpoint's PPO hyperparameters, which differ from "
                "the configuration's: %s",
                "; ".join(replaced),
            )
        if not self._background:
            console.print(
                f"[green]Resumed at timestep {orchestrator.total_timesteps:,}[/green]"
            )

    def _on_step(self, orchestrator: TrainingOrchestrator) -> None:
        if self._run.state != "running":
            self._run.start(pid=os.getpid())
            self._save()
        if self._stop_wanted():
            orchestrator.stop()

    def _on_event(
        self,
        event: dict[str, Any],
        orchestrator: TrainingOrchestrator,
        display: TrainingProgressDisplay | None,
    ) -> None:
        """Record a training event on the run and show it.

        A self-play run's record takes its generation from each snapshot; any
        other run's gets it from the model registered at the end.
        """
        run = self._run
        event_type = event.get("type")
        metrics = event.get("metrics", {})

        if event_type == "progress":
            timesteps = metrics.get("timesteps", 0)
            if display is not None:
                display.update_progress(timesteps, metrics)
            run.update_progress(timesteps=timesteps, fps=metrics.get("fps"))
            self._save()

        elif event_type == "snapshot":
            run.update_progress(
                timesteps=metrics["timesteps"], generation=metrics["generation"]
            )
            self._save()

        elif event_type == "evaluation" and display is not None:
            display.show_evaluation(metrics)

        elif event_type == "checkpoint":
            run.update_progress(
                timesteps=orchestrator.total_timesteps, checkpoint=event["path"]
            )
            self._save()

    def _report_failure(self, error: Exception) -> None:
        """Report a failed run once: the orchestrator may have logged it already.

        The text is left out only when this very error is the one the
        orchestrator logged; a later error (a failed checkpoint save, a failure
        in cleanup) is logged in full.
        """
        if self._orchestrator is None or self._orchestrator.logged_error is not error:
            logger.error("Training failed: %s", error)
        elif not self._background:
            print_error("Training failed; the error is logged above")


def _print_completion(
    metadata: ModelMetadata | None, run: TrainingRun, resume_command: str
) -> None:
    """Report a finished run's last registered model and its evaluations."""
    console.print()
    if run.state == "stopped":
        _print_stopped(run, resume_command)
    if metadata is None:
        if run.config_snapshot["opponent"] == SELF_PLAY:
            print_warning("No snapshot was taken in this session")
        return
    if run.state == "stopped":
        console.print(f"Last snapshot: [cyan]{metadata.model_id}[/cyan]")
    else:
        print_success(f"Training completed! Model: [cyan]{metadata.model_id}[/cyan]")
    console.print(f"  Generation: {metadata.generation}")
    console.print(f"  K/D Ratio: {metadata.training_metrics.kills_deaths_ratio:.2f}")
    console.print(f"  Avg Reward: {metadata.training_metrics.average_reward:.2f}")
    for evaluation in metadata.evaluations:
        console.print(
            f"  Win rate vs {evaluation.opponent_label}: {evaluation.win_rate:.3f} "
            f"(95% CI {evaluation.win_rate_low:.3f} to "
            f"{evaluation.win_rate_high:.3f}; {evaluation.wins} wins, "
            f"{evaluation.losses} losses, {evaluation.draws} draws)"
        )
        if evaluation.play is not None:
            console.print(f"    {evaluation.play.describe()}")


def _print_stopped(run: TrainingRun, resume_command: str) -> None:
    """Say how to continue a stopped run."""
    if run.last_checkpoint is None:
        print_warning("Training stopped before its first checkpoint")
        return
    print_warning(f"Training stopped; continue with `{resume_command}`")
    console.print(f"Last checkpoint: {run.last_checkpoint}", soft_wrap=True)


def _open_to_append(path: Path) -> BinaryIO:
    """Open a file for child processes that each write to its end.

    On Windows, Python's append mode stays behind in this process: a child that
    inherits the file writes from where the file ended when it was opened, over
    what others have written since. A handle that may only append does not.
    """
    if sys.platform != "win32":
        return open(path, "ab")
    import _winapi
    import msvcrt

    file_append_data, file_read_attributes, synchronize = 0x4, 0x80, 0x100000
    share_read_write_delete = 0x7
    open_always = 4
    handle = _winapi.CreateFile(
        str(path),
        file_append_data | file_read_attributes | synchronize,
        share_read_write_delete,
        0,
        open_always,
        0,
        0,
    )
    return open(msvcrt.open_osfhandle(handle, os.O_APPEND), "ab")


def spawn_trainer(tracker: RunTracker, run_id: str) -> subprocess.Popen[bytes]:
    """Spawn a detached process that trains a pending run.

    Its output goes to the end of the run's log.
    """
    return spawn_train_command(
        ["run-background", "--run-id", run_id], tracker.log_path(run_id)
    )


def spawn_train_command(
    arguments: list[str], log_path: Path
) -> subprocess.Popen[bytes]:
    """Spawn a detached process for a `train` subcommand, logging to a file.

    The process returned ends when the one that runs the command does, but need
    not be that one: in a virtual environment on Windows it is a launcher, with
    an ID of its own.
    """
    command = [sys.executable, "-m", "bot.cli", "train", *arguments]
    creationflags = 0
    if sys.platform == "win32":
        # Not DETACHED_PROCESS: a virtual environment's launcher would then have no
        # console to pass on, and Windows would open a visible one for its child.
        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        )
    with _open_to_append(log_path) as log:
        return subprocess.Popen(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            # Else Windows encodes redirected output in the ANSI code page.
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=creationflags,
            start_new_session=sys.platform != "win32",
        )


def wait_for_first_step(
    tracker: RunTracker,
    run_id: str,
    trainer: subprocess.Popen[bytes],
    attempt: str | None,
) -> TrainingRun:
    """Wait until a spawned trainer has taken its first step, or has ended.

    Args:
        tracker: Where the run is recorded
        run_id: The run the trainer was spawned for
        trainer: The spawned process
        attempt: The attempt that spawned it; None if a trainer of an earlier
            attempt may still take the run

    Returns:
        The run's record: running, in a final state (failed, if the trainer
        died without recording one), or still pending, after
        FIRST_STEP_TIMEOUT_SECONDS or because the trainer has ended and one of
        another attempt may still take the run
    """
    deadline = time.monotonic() + FIRST_STEP_TIMEOUT_SECONDS
    while True:
        ended = trainer.poll() is not None
        if ended:
            tracker.fail_dead_run(
                run_id, "The trainer ended before its first step", attempt
            )
        run = tracker.get_run(run_id)
        if run is None:
            raise RunBusyError(f"Run '{run_id}' was deleted")
        if ended or run.state == "running" or time.monotonic() >= deadline:
            return run
        time.sleep(0.2)

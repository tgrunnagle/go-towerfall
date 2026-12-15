"""Unit tests for how the CLI starts, watches and continues runs (issue #308)."""

import re
import socket
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from typer.testing import CliRunner

from bot.cli.main import app
from bot.cli.run_session import RunSession, spawn_trainer, wait_for_first_step
from bot.cli.run_tracker import (
    STOP_REQUEST_FILENAME,
    NoTrainerError,
    RunBusyError,
    RunTracker,
    TrainingRun,
)
from bot.training.orchestrator import SB3_ARCHIVE_ENTRIES
from bot.training.orchestrator_config import OrchestratorConfig
from tests.unit.cli.session_runs import (
    CHILD_TIMEOUT_SECONDS,
    N_STEPS,
    ROLLOUT,
    child_trainer,
    create_run,
)

runner = CliRunner()


def invoke(*arguments: str) -> tuple[int, str]:
    """Run a train command; its exit code and its output on one line."""
    result = runner.invoke(app, ["train", *arguments])
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        result.output
    )
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return result.exit_code, " ".join(text.split())


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunTracker:
    """The runs the CLI sees, in its default directory under `tmp_path`."""
    monkeypatch.chdir(tmp_path)
    return RunTracker("./.training_runs")


def queued_run(tracker: RunTracker, tmp_path: Path) -> TrainingRun:
    """A run waiting for a trainer that is to resume it from a checkpoint.

    The checkpoint passes for one, but cannot be trained from.
    """
    checkpoint = tmp_path / "checkpoint_64.zip"
    with zipfile.ZipFile(checkpoint, "w") as archive:
        for name in SB3_ARCHIVE_ENTRIES:
            archive.writestr(name, "")
    run = create_run(tracker)
    run.last_checkpoint = str(checkpoint)
    tracker.save_run(run)
    return run


class TestRunLiveness:
    """A run is alive while its trainer holds its lock."""

    @pytest.mark.parametrize(
        ("hang_at", "state", "checkpoint"),
        [(1, "pending", None), (N_STEPS + 1, "running", f"checkpoint_{ROLLOUT}.zip")],
    )
    def test_killed_trainer_is_failed(
        self, tracker: RunTracker, hang_at: int, state: str, checkpoint: str | None
    ) -> None:
        """AC2.1: before or after its first step, with its last checkpoint named."""
        run = create_run(tracker, checkpoint_interval=ROLLOUT)
        with child_trainer(tracker, run.run_id, hang_at) as (process, hanging):
            assert hanging.wait(CHILD_TIMEOUT_SECONDS)
            exit_code, output = invoke("status")
            assert exit_code == 0
            assert f"State: {state.upper()}" in output
            alive = tracker.get_run(run.run_id)
            assert alive is not None
            assert (alive.state, alive.pid) == (state, process.pid)

            process.kill()
            process.join()
            exit_code, output = invoke("status")

        assert exit_code == 0
        assert "State: FAILED" in output
        assert "Process terminated unexpectedly" in output
        assert ("Last checkpoint:" in output) == (checkpoint is not None)
        dead = tracker.get_run(run.run_id)
        assert dead is not None
        assert (dead.state, dead.pid) == ("failed", None)
        if checkpoint is not None:
            assert checkpoint in output
            assert Path(dead.last_checkpoint or "").is_file()

    def test_live_run_is_not_resumed(self, tracker: RunTracker) -> None:
        """AC2.2: resuming a live run fails and leaves it as it is."""
        run = create_run(tracker, checkpoint_interval=ROLLOUT)
        with child_trainer(tracker, run.run_id, N_STEPS + 1) as (process, hanging):
            assert hanging.wait(CHILD_TIMEOUT_SECONDS)
            before = tracker.get_run(run.run_id)

            for mode in ([], ["--background"]):
                exit_code, output = invoke("resume", "--run-id", run.run_id, *mode)
                assert exit_code == 1
                assert "not resumable (state: running)" in output

            assert tracker.get_run(run.run_id) == before
            assert process.is_alive()

    def test_second_trainer_is_refused(self, tracker: RunTracker) -> None:
        """One that gets past the command's own check finds the lock held, and
        leaves a stop request to the trainer that holds it."""
        run = create_run(tracker)
        request = tracker.run_dir(run.run_id) / STOP_REQUEST_FILENAME
        with tracker.hold(run.run_id):
            request.touch()
            with pytest.raises(RunBusyError, match="being trained by another process"):
                RunSession(tracker, run.run_id).run()
        assert tracker.get_run(run.run_id) == run
        assert tracker.stop_requested(run.run_id)

    def test_check_does_not_turn_a_trainer_away(self, tracker: RunTracker) -> None:
        """A starting trainer waits for a check that has its lock."""
        run = create_run(tracker)
        held = threading.Event()

        def check() -> None:
            with tracker.hold(run.run_id):
                held.set()
                time.sleep(0.5)

        with ThreadPoolExecutor() as pool:
            checking = pool.submit(check)
            assert held.wait(CHILD_TIMEOUT_SECONDS)
            with tracker.hold(run.run_id):
                pass
            checking.result(CHILD_TIMEOUT_SECONDS)

    def test_checks_take_turns(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stop waits for a check that has a dead run's lock, rather than
        taking the check for the run's trainer."""
        run = create_run(tracker)
        run.start(pid=2**31 - 1)
        tracker.save_run(run)
        checking, go_on = threading.Event(), threading.Event()
        get_run = RunTracker.get_run

        def paused_get_run(self: RunTracker, run_id: str) -> TrainingRun | None:
            if not checking.is_set():
                # The check's own read, with the trainer's lock held.
                checking.set()
                assert go_on.wait(CHILD_TIMEOUT_SECONDS)
            return get_run(self, run_id)

        monkeypatch.setattr(RunTracker, "get_run", paused_get_run)
        with ThreadPoolExecutor() as pool:
            check = pool.submit(tracker.fail_dead_run, run.run_id, "died")
            assert checking.wait(CHILD_TIMEOUT_SECONDS)
            stop = pool.submit(tracker.request_stop, run.run_id)
            try:
                with pytest.raises(TimeoutError):
                    stop.result(timeout=0.5)
            finally:
                go_on.set()
            assert check.result(CHILD_TIMEOUT_SECONDS)
            with pytest.raises(NoTrainerError):
                stop.result(CHILD_TIMEOUT_SECONDS)
        assert not tracker.stop_requested(run.run_id)

    def test_only_one_of_two_resumes_is_queued(self, tracker: RunTracker) -> None:
        run = create_run(tracker)
        run.stop()
        tracker.save_run(run)
        first, second = (tracker.get_run(run.run_id) for _ in range(2))
        assert first is not None and second is not None
        tracker.queue_resume(run, first)
        with pytest.raises(RunBusyError, match="resumed by another process"):
            tracker.queue_resume(run, second)

    def test_check_does_not_overwrite_final_state(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.3: the trainer ends after the check has read the record as running
        and before it tests the lock."""
        run = create_run(tracker)
        run.start(pid=4242)
        tracker.save_run(run)
        hold = RunTracker.hold

        def hold_after_the_end(
            self: RunTracker, run_id: str, timeout: float = 0
        ) -> object:
            run.complete()
            self.save_run(run)
            return hold(self, run_id, timeout)

        monkeypatch.setattr(RunTracker, "hold", hold_after_the_end)

        assert tracker.cleanup_stale_runs() == 0

        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.state == "completed"
        assert saved.error_message is None

    def test_status_during_start(self, tracker: RunTracker) -> None:
        """AC2.4: a trainer that starts slowly goes from pending to running."""
        run = create_run(tracker)
        seen: list[str] = []
        with child_trainer(tracker, run.run_id, N_STEPS, start_delay=1.0):
            deadline = time.monotonic() + CHILD_TIMEOUT_SECONDS
            while "RUNNING" not in seen and time.monotonic() < deadline:
                exit_code, output = invoke("status", "--run-id", run.run_id)
                assert exit_code == 0
                match = re.search(r"State: (\w+)", output)
                assert match is not None, output
                seen.append(match[1])
        assert set(seen) == {"PENDING", "RUNNING"}


class TestTrainStatus:
    """What `train status` and `train running` show."""

    def test_resumed_run(self, tracker: RunTracker) -> None:
        """AC2.5: nothing of the earlier end, and the speed last reported."""
        run = create_run(tracker, total_timesteps=1_000_000)
        run.start(pid=1)
        run.start_time = "2026-01-01T00:00:00+00:00"
        run.update_progress(timesteps=900_000, fps=77.0)
        run.fail("the room was gone")
        tracker.save_run(run)
        assert "the room was gone" in invoke("status")[1]

        resumed = tracker.get_run(run.run_id)
        assert resumed is not None
        tracker.queue_resume(run, resumed)
        with tracker.hold(run.run_id):
            resumed.start(pid=2)
            tracker.save_run(resumed)
            assert "FPS: -" in invoke("status")[1]
            assert "Speed: -" in invoke("running")[1]

            for fps in (50.0, 345.6):
                resumed.update_progress(timesteps=910_000, fps=fps)
                tracker.save_run(resumed)
            status, running = invoke("status")[1], invoke("running")[1]

        assert "State: RUNNING" in status
        assert "FPS: 345.6" in status
        assert "Speed: 345.6 steps/sec" in running
        assert "the room was gone" not in status
        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert (saved.end_time, saved.error_message) == (None, None)

    def test_pending_run_with_a_trainer_is_listed(self, tracker: RunTracker) -> None:
        """`running` lists what `stop` acts on, and `list` filters on what it shows."""
        taken, untaken = create_run(tracker), create_run(tracker)
        taken.take(pid=1)
        tracker.save_run(taken)
        with tracker.hold(taken.run_id):
            running = invoke("running")[1]
            assert taken.run_id in running
            assert "State: PENDING" in running
            assert untaken.run_id not in running

            tracker.request_stop(taken.run_id)
            assert "State: STOPPING" in invoke("running")[1]
            stopping = invoke("list", "--status", "stopping")[1]
            # The limit applies to the pending runs, not to the latest run.
            pending = invoke("list", "--status", "pending", "--limit", "1")[1]
        assert taken.run_id in stopping and untaken.run_id not in stopping
        assert untaken.run_id in pending and taken.run_id not in pending


class TestBackgroundStart:
    """`--background` returns once the run trains, or says why it does not."""

    @pytest.mark.parametrize("cause", ["server", "model"])
    def test_early_failure_is_reported(
        self, tracker: RunTracker, tmp_path: Path, cause: str
    ) -> None:
        """AC3.2: the command prints the error that a real trainer stopped on."""
        config_file = tmp_path / "training.yaml"
        with socket.socket() as unserved:
            # Bound and not listening, so nothing else can serve this port.
            unserved.bind(("127.0.0.1", 0))
            OrchestratorConfig(
                num_envs=1,
                game_server_url=f"http://127.0.0.1:{unserved.getsockname()[1]}",
                opponent_model_id="ppo_gen_007" if cause == "model" else None,
            ).to_yaml(config_file)
            exit_code, output = invoke(
                "start", "--background", "--config", str(config_file)
            )

        assert exit_code == 1
        assert "failed to start" in output
        [run] = tracker.list_runs()
        assert run.state == "failed"
        assert run.error_message
        assert " ".join(run.error_message.split()) in output
        if cause == "model":
            assert "ppo_gen_007" in run.error_message

    def test_trainer_that_records_nothing_is_failed(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One that dies before it takes the run, as on a broken install."""
        monkeypatch.setenv("PYTHONHOME", str(tracker.runs_dir))
        run = create_run(tracker)
        trainer = spawn_trainer(tracker, run.run_id)
        ended = wait_for_first_step(tracker, run.run_id, trainer, run.attempt)
        assert ended.state == "failed"
        assert ended.error_message == "The trainer ended before its first step"
        assert tracker.log_path(run.run_id).read_text(errors="replace")

    def test_slow_start_is_left_to_itself(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After the wait the command returns and names the log."""

        class StartingPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def poll(self) -> None:
                return None

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", StartingPopen)
        monkeypatch.setattr("bot.cli.run_session.FIRST_STEP_TIMEOUT_SECONDS", 0.0)

        exit_code, output = invoke("start", "--background")

        assert exit_code == 0
        assert "still starting" in output
        [run] = tracker.list_runs()
        assert run.state == "pending"
        assert str(tracker.log_path(run.run_id)) in output

    def test_failed_resume_shows_only_its_own_log(
        self, tracker: RunTracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The log also holds the lines of the run's earlier trainers."""
        run = queued_run(tracker, tmp_path)
        run.stop()
        tracker.save_run(run)
        tracker.log_path(run.run_id).write_text("an earlier error\n")

        class FailingPopen:
            def __init__(self, *args: object, stdout: BinaryIO, **kwargs: object):
                stdout.write(b"the new error\n")
                started = tracker.get_run(run.run_id)
                assert started is not None
                started.fail("the new error")
                tracker.save_run(started)

            def poll(self) -> int:
                return 1

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", FailingPopen)
        exit_code, output = invoke("resume", "--background", "--run-id", run.run_id)

        assert exit_code == 1
        assert "the new error" in output
        assert "an earlier error" not in output

    def test_trainer_that_cannot_be_spawned_fails_the_run(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The run does not stay pending for a trainer that never comes."""

        def refuse(*args: object, **kwargs: object) -> None:
            raise OSError("no more processes")

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", refuse)
        exit_code, output = invoke("start", "--background")
        assert exit_code == 1
        assert "could not be started: no more processes" in output
        [run] = tracker.list_runs()
        assert run.state == "failed"

    @pytest.mark.parametrize("spawned", [True, False])
    def test_second_attempt_leaves_the_run_to_the_first(
        self,
        tracker: RunTracker,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        spawned: bool,
    ) -> None:
        """Its trainer dies or cannot be spawned, and the first's is on its way."""
        run = queued_run(tracker, tmp_path)

        class DeadPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                if not spawned:
                    raise OSError("no more processes")

            def poll(self) -> int:
                return 1

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", DeadPopen)
        exit_code, output = invoke("resume", "--background", "--run-id", run.run_id)

        assert exit_code == 1
        assert "is left pending" in output
        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert (saved.state, saved.error_message) == ("pending", None)

    def test_first_attempt_leaves_the_run_to_the_second(
        self, tracker: RunTracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first's trainer dies after the second has queued the run."""
        run = queued_run(tracker, tmp_path)
        run.stop()
        tracker.save_run(run)

        class OvertakenPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                seen, again = (tracker.get_run(run.run_id) for _ in range(2))
                assert seen is not None and again is not None
                assert seen.state == "pending"
                tracker.queue_resume(seen, again)

            def poll(self) -> int:
                return 1

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", OvertakenPopen)
        exit_code, output = invoke("resume", "--background", "--run-id", run.run_id)

        assert exit_code == 1
        assert "is left pending" in output
        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.state == "pending"

    def test_trainers_of_one_run_append_to_its_log(
        self, tracker: RunTracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Neither writes over the other's lines, though both open the log first."""
        writer = (
            "import pathlib, sys, time\n"
            "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
            "print('written by', sys.argv[1])\n"
        )
        names = iter(["first", "second"])
        popen = subprocess.Popen

        def spawn_writer(command: object, **kwargs: Any) -> object:
            return popen([sys.executable, "-c", writer, next(names)], **kwargs)

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", spawn_writer)
        run = create_run(tracker)
        tracker.log_path(run.run_id).write_bytes(b"earlier\n")
        writers = [spawn_trainer(tracker, run.run_id) for _ in range(2)]
        for name, process in zip(["first", "second"], writers, strict=True):
            (tmp_path / name).touch()
            assert process.wait(CHILD_TIMEOUT_SECONDS) == 0

        log = tracker.log_path(run.run_id).read_text()
        assert log.splitlines() == ["earlier", "written by first", "written by second"]

    def test_interrupted_wait_names_the_run(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl-C ends the command; the trainer is detached and goes on."""

        class InterruptedPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def poll(self) -> None:
                raise KeyboardInterrupt

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", InterruptedPopen)
        exit_code, output = invoke("start", "--background")
        assert exit_code == 130
        [run] = tracker.list_runs()
        assert run.state == "pending"
        assert "goes on in the background" in output
        assert f"train stop --run-id {run.run_id}" in output

    def test_run_that_completes_without_a_step_is_no_failure(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """As when a run whose checkpoint is at its total is resumed."""

        class FinishedPopen:
            def __init__(self, *args: object, **kwargs: object) -> None:
                [run] = tracker.list_runs()
                run.complete()
                tracker.save_run(run)

            def poll(self) -> int:
                return 0

        monkeypatch.setattr("bot.cli.run_session.subprocess.Popen", FinishedPopen)

        exit_code, output = invoke("start", "--background")

        assert exit_code == 0
        assert "already ended (state: completed)" in output
        [run] = tracker.list_runs()
        assert run.state == "completed"


class TestTrainStop:
    """`train stop` acts on a live trainer only."""

    @pytest.mark.parametrize("state", ["running", "stopped"])
    @pytest.mark.parametrize("mode", [[], ["--force"]])
    def test_stop_without_trainer(
        self, tracker: RunTracker, state: str, mode: list[str]
    ) -> None:
        """AC1.6: nothing changes, and the command says so."""
        run = create_run(tracker)
        # No process has this ID, and none may be sent a signal.
        run.start(pid=2**31 - 1)
        if state == "stopped":
            run.stop()
        tracker.save_run(run)

        exit_code, output = invoke("stop", "--run-id", run.run_id, *mode)

        assert exit_code == 0
        assert "Nothing to stop" in output
        assert f"no live trainer (last state: {state})" in output
        assert tracker.get_run(run.run_id) == run
        assert not tracker.stop_requested(run.run_id)

    def test_force_kills_only_the_trainer(self, tracker: RunTracker) -> None:
        """AC1.7: a live trainer is killed; a process that only has the ID of an
        earlier one, or a trainer with no ID recorded yet, is not."""
        run = create_run(tracker, checkpoint_interval=ROLLOUT)
        with child_trainer(tracker, run.run_id, N_STEPS + 1) as (process, hanging):
            assert hanging.wait(CHILD_TIMEOUT_SECONDS)
            exit_code, output = invoke("stop", "--force", "--run-id", run.run_id)
            assert exit_code == 0, output
            process.join(CHILD_TIMEOUT_SECONDS)
            assert process.exitcode not in (None, 0)
        killed = tracker.get_run(run.run_id)
        assert killed is not None
        assert (killed.state, killed.pid) == ("stopped", None)
        assert Path(killed.last_checkpoint or "").name == f"checkpoint_{ROLLOUT}.zip"

        bystander = subprocess.Popen(  # noqa: S603  argv is sys.executable plus a constant, no shell
            [sys.executable, "-c", "input()"], stdin=subprocess.PIPE
        )
        try:
            stale = create_run(tracker)
            stale.start(pid=bystander.pid)
            tracker.save_run(stale)
            exit_code, output = invoke("stop", "--force", "--run-id", stale.run_id)
            assert exit_code == 0
            assert "Nothing to stop" in output
            assert tracker.get_run(stale.run_id) == stale

            starting = create_run(tracker)
            with tracker.hold(starting.run_id):
                exit_code, output = invoke(
                    "stop", "--force", "--run-id", starting.run_id
                )
            assert exit_code == 1
            assert "still starting" in output
            assert tracker.get_run(starting.run_id) == starting

            assert bystander.poll() is None
        finally:
            bystander.kill()
            bystander.communicate()

    def test_force_keeps_the_end_a_trainer_recorded(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The trainer ends by itself just before it would be killed."""
        run = create_run(tracker)
        run.start(pid=2**31 - 1)
        tracker.save_run(run)
        trainer_lock = tracker.hold(run.run_id)

        def end_first(pid: int, signum: int) -> None:
            run.complete()
            tracker.save_run(run)
            trainer_lock.__exit__(None, None, None)
            raise ProcessLookupError

        monkeypatch.setattr("bot.cli.run_tracker.os.kill", end_first)
        trainer_lock.__enter__()
        exit_code, output = invoke("stop", "--force", "--run-id", run.run_id)

        assert exit_code == 0
        assert "ended (completed)" in output
        assert tracker.get_run(run.run_id) == run

    def test_stop_without_a_run_id(self, tracker: RunTracker) -> None:
        """It picks the live run, not a later one whose trainer has died."""
        live, dead = create_run(tracker), create_run(tracker)
        live.start(pid=1)
        dead.start(pid=2)
        tracker.save_run(live)
        tracker.save_run(dead)
        with tracker.hold(live.run_id):
            exit_code, output = invoke("stop")
            assert exit_code == 0
            assert f"Asked run {live.run_id} to stop" in output
            assert "State: STOPPING" in invoke("status", "--run-id", live.run_id)[1]
            assert "STOPPING" in invoke("running")[1]
            assert "STOPPING" in invoke("list")[1]
        assert not tracker.stop_requested(dead.run_id)

"""Unit tests for RunSession, on a fake env."""

import itertools
import logging
import signal
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
from stable_baselines3.common.vec_env import VecEnv
from typer.testing import CliRunner

from bot.cli.main import app
from bot.cli.run_session import RunSession
from bot.cli.run_tracker import RunBusyError, RunTracker, TrainingRun
from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelMetadata, ModelRegistry
from tests.unit.cli.session_runs import (
    N_STEPS,
    NUM_ENVS,
    REMOVED_REWARD_OFF,
    ROLLOUT,
    create_run,
    fake_env_factory,
)

runner = CliRunner()


def use_fake_envs(
    monkeypatch: pytest.MonkeyPatch, before_step: Callable[[int], None] | None = None
) -> None:
    """Train on fake envs; `before_step` is called before each training step."""
    monkeypatch.setattr(
        "bot.cli.run_session.TrainingOrchestrator",
        partial(TrainingOrchestrator, env_factory=fake_env_factory(before_step)),
    )


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunTracker:
    """The runs the CLI sees, whose training envs are fake."""
    monkeypatch.chdir(tmp_path)
    use_fake_envs(monkeypatch)
    return RunTracker("./.training_runs")


def saved_run(tracker: RunTracker, run: TrainingRun) -> TrainingRun:
    saved = tracker.get_run(run.run_id)
    assert saved is not None
    return saved


def registered_models(run: TrainingRun) -> list[ModelMetadata]:
    return ModelRegistry(run.registry_path).list_models()


class TestRunLog:
    """What a run leaves in its log."""

    def test_foreground_run_logs_to_its_directory(
        self, tracker: RunTracker, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bot_logger = logging.getLogger("bot")
        before = (bot_logger.level, list(bot_logger.handlers))
        run = create_run(tracker, eval_interval=2 * ROLLOUT)
        RunSession(tracker, run.run_id).run()

        log = tracker.log_path(run.run_id).read_text(encoding="utf-8")
        assert log.count("Timesteps: ") == 4
        assert "Evaluation vs stationary at 128 steps" in log
        assert "Timesteps: " not in capsys.readouterr().err
        assert (bot_logger.level, bot_logger.handlers) == before

    def test_background_run_logs_to_its_output(
        self, tracker: RunTracker, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The launcher points a background trainer's output at the log, so the
        trainer opens no second handle on it."""
        run = create_run(tracker)
        RunSession(tracker, run.run_id, background=True).run()
        output = capsys.readouterr()
        assert output.out == ""
        assert output.err.count("Timesteps: ") == 4
        assert not tracker.log_path(run.run_id).exists()


class TestRunSession:
    """How a run is stopped, and who records it."""

    def test_stop_request_leaves_record_to_trainer(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.4: `train status` shows the run as stopping while the trainer lives,
        and the record that remains is the trainer's."""
        run = create_run(tracker)
        stop_at = N_STEPS + 5
        outputs: list[str] = []

        def before_step(step: int) -> None:
            if step != stop_at:
                return
            before = saved_run(tracker, run)
            for command in ("stop", "status"):
                result = runner.invoke(app, ["train", command, "--run-id", run.run_id])
                assert result.exit_code == 0, result.output
                outputs.append(result.output)
            assert before.state == "running"
            assert saved_run(tracker, run) == before

        use_fake_envs(monkeypatch, before_step)
        seconds = itertools.count()
        session = RunSession(
            tracker, run.run_id, background=True, clock=lambda: float(next(seconds))
        )
        ended = session.run()

        assert f"Asked run {run.run_id} to stop" in outputs[0]
        assert "STOPPING" in outputs[1]
        steps = stop_at * NUM_ENVS
        assert (ended.state, ended.pid, ended.timesteps) == ("stopped", None, steps)
        assert Path(ended.last_checkpoint or "").name == f"checkpoint_{steps}.zip"
        assert saved_run(tracker, run) == ended
        assert "STOPPED" in runner.invoke(app, ["train", "status"]).output
        assert registered_models(run) == []

        # The request is still there, and does not stop the next trainer.
        assert tracker.stop_requested(run.run_id)
        use_fake_envs(monkeypatch)
        result = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])
        assert result.exit_code == 0, result.output
        assert saved_run(tracker, run).state == "completed"
        assert len(registered_models(run)) == 1

    def test_leftover_request_is_removed_before_stops_are_accepted(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With the run's lock held, and no process ID recorded yet."""
        run = create_run(tracker)
        clear = RunTracker.clear_stop_request
        calls: list[str] = []

        def checked_clear(self: RunTracker, run_id: str) -> None:
            calls.append(run_id)
            assert saved_run(tracker, run).pid is None
            with pytest.raises(RunBusyError):
                with tracker.hold(run_id, timeout=0):
                    pass
            clear(self, run_id)

        monkeypatch.setattr(RunTracker, "clear_stop_request", checked_clear)
        assert RunSession(tracker, run.run_id).run().state == "completed"
        assert calls == [run.run_id]

    def test_run_whose_trainer_never_came_is_resumed(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A resume that got no further than queueing the run does not strand it."""

        def before_step(step: int) -> None:
            if step == N_STEPS:
                signal.raise_signal(signal.SIGINT)

        use_fake_envs(monkeypatch, before_step)
        run = RunSession(tracker, create_run(tracker).run_id).run()
        tracker.queue_resume(run, saved_run(tracker, run))
        assert saved_run(tracker, run).state == "pending"

        use_fake_envs(monkeypatch)
        result = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])

        assert result.exit_code == 0, result.output
        assert saved_run(tracker, run).state == "completed"

    @pytest.mark.parametrize("reward", [0.0, 0.05])
    def test_run_from_before_the_pickup_reward_was_removed(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch, reward: float
    ) -> None:
        """#506: a stopped run whose record has the removed settings resumes
        if the reward was off; otherwise the message says why not."""

        def before_step(step: int) -> None:
            if step == N_STEPS:
                signal.raise_signal(signal.SIGINT)

        use_fake_envs(monkeypatch, before_step)
        run = RunSession(tracker, create_run(tracker).run_id).run()
        run.config_snapshot |= {**REMOVED_REWARD_OFF, "arrow_pickup_reward": reward}
        tracker.save_run(run)

        use_fake_envs(monkeypatch)
        result = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])

        output = " ".join(result.output.split())
        if reward:
            assert result.exit_code == 1
            assert "trained with arrow_pickup_reward 0.05" in output
            assert "has been removed" in output
        else:
            assert result.exit_code == 0, output
            assert saved_run(tracker, run).state == "completed"

    def test_queued_run_from_before_the_pickup_reward_was_removed(
        self, tracker: RunTracker
    ) -> None:
        """#506: the trainer itself reads the record too."""
        run = create_run(tracker)
        run.config_snapshot |= REMOVED_REWARD_OFF
        tracker.save_run(run)
        assert RunSession(tracker, run.run_id).run().state == "completed"

    def test_stop_check_is_throttled(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.5: 10,000 vector steps in a second look at most twice."""
        run = create_run(tracker, total_timesteps=10_000 * NUM_ENVS)
        now = 100.0
        looks: list[float] = []

        def before_step(step: int) -> None:
            nonlocal now
            now += 0.0001

        def stop_requested(self: RunTracker, run_id: str) -> bool:
            looks.append(now)
            return False

        use_fake_envs(monkeypatch, before_step)
        monkeypatch.setattr(RunTracker, "stop_requested", stop_requested)
        session = RunSession(tracker, run.run_id, background=True, clock=lambda: now)
        assert session.run().state == "completed"
        assert now == pytest.approx(101.0, abs=0.01)
        assert 1 <= len(looks) <= 2

    @pytest.mark.parametrize("interrupts", [1, 2])
    def test_first_and_second_interrupt(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch, interrupts: int
    ) -> None:
        """AC1.8: the first leaves a checkpoint at the current step; the second
        ends the run with the one it had. Neither registers a model."""
        interrupted_at = N_STEPS + 5

        def before_step(step: int) -> None:
            if step == interrupted_at:
                for _ in range(interrupts):
                    signal.raise_signal(signal.SIGINT)

        use_fake_envs(monkeypatch, before_step)
        run = create_run(tracker, checkpoint_interval=ROLLOUT)
        handler = signal.getsignal(signal.SIGINT)

        ended = RunSession(tracker, run.run_id).run()

        steps = [ROLLOUT, interrupted_at * NUM_ENVS][: 3 - interrupts]
        checkpoints = {f"checkpoint_{step}.zip" for step in steps}
        assert {p.name for p in Path(run.checkpoint_dir).iterdir()} == checkpoints
        assert Path(ended.last_checkpoint or "").name == f"checkpoint_{steps[-1]}.zip"
        assert (ended.state, ended.pid) == ("stopped", None)
        assert saved_run(tracker, run) == ended
        assert registered_models(run) == []
        assert signal.getsignal(signal.SIGINT) is handler

    def test_interrupt_during_setup_stops_after_one_step(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A first Ctrl-C before training has begun is not lost."""

        def interrupting_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            signal.raise_signal(signal.SIGINT)
            return fake_env_factory()(config, spec)

        monkeypatch.setattr(
            "bot.cli.run_session.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=interrupting_factory),
        )
        ended = RunSession(tracker, create_run(tracker).run_id).run()
        assert (ended.state, ended.timesteps) == ("stopped", NUM_ENVS)

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows sends no SIGTERM")
    def test_sigterm_is_a_stop_request(
        self, tracker: RunTracker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated, it is still one: only Ctrl-C ends a run at once."""

        def before_step(step: int) -> None:
            if step == N_STEPS:
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGTERM)

        use_fake_envs(monkeypatch, before_step)
        run = create_run(tracker)
        ended = RunSession(tracker, run.run_id, background=True).run()
        assert (ended.state, ended.timesteps) == ("stopped", ROLLOUT)
        assert Path(ended.last_checkpoint or "").name == f"checkpoint_{ROLLOUT}.zip"

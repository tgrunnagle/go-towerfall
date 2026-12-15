"""Unit tests for RunSession, on a fake env."""

import logging
from functools import partial
from pathlib import Path

import pytest

from bot.cli.run_session import RunSession
from bot.cli.run_tracker import RunTracker
from bot.training.orchestrator import TrainingOrchestrator
from tests.unit.cli.session_runs import ROLLOUT, create_run, fake_env_factory


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunTracker:
    """Runs kept in `tmp_path`, whose training envs are fake."""

    monkeypatch.setattr(
        "bot.cli.run_session.TrainingOrchestrator",
        partial(TrainingOrchestrator, env_factory=fake_env_factory()),
    )
    return RunTracker(tmp_path)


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

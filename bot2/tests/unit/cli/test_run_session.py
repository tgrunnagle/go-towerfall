"""Unit tests for RunSession, on a fake env."""

import logging
from functools import partial
from pathlib import Path

import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from bot.cli.run_session import RunSession
from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from tests.unit.fake_game_env import FakeGameEnv

NUM_ENVS = 2
N_STEPS = 32
ROLLOUT = NUM_ENVS * N_STEPS
"""Env steps per PPO update in these tests."""


def create_run(tracker: RunTracker, **overrides: object) -> TrainingRun:
    """Record a small run, with its registry beside the runs."""
    values: dict[str, object] = {
        "num_envs": NUM_ENVS,
        "total_timesteps": 4 * ROLLOUT,
        "registry_path": str(tracker.runs_dir / "registry"),
        "ppo_config": PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=ROLLOUT, n_epochs=1)
        ),
        "metrics_config": MetricsLoggerConfig(enabled=False),
        "checkpoint_interval": 10**9,
        "log_interval": ROLLOUT,
        "eval_interval": 10**9,
        "eval_episodes": 2,
        "seed": 0,
        **overrides,
    }
    config = OrchestratorConfig(**values)  # ty: ignore[invalid-argument-type]
    return tracker.create_run(
        config_snapshot=config.to_dict(),
        registry_path=config.registry_path,
        total_timesteps=config.total_timesteps,
    )


@pytest.fixture
def tracker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunTracker:
    """Runs kept in `tmp_path`, whose training envs are fake."""

    def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

    monkeypatch.setattr(
        "bot.cli.run_session.TrainingOrchestrator",
        partial(TrainingOrchestrator, env_factory=env_factory),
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

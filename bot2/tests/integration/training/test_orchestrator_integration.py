"""Integration tests for TrainingOrchestrator against a real game server.

The orchestrator trains SB3's PPO on stepped rooms, so the server must run
with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).

Tests cover:
- Setup and cleanup
- A short training run that registers an SB3 model
- Checkpoints, resume and graceful stop
"""

from pathlib import Path
from typing import Any

import pytest

from bot.config import NetworkConfig, PPOConfig, PPOCoreConfig, TrainingConfig
from bot.training import (
    ModelRegistry,
    OrchestratorConfig,
    TrainingGameConfig,
    TrainingOrchestrator,
)
from bot.training.orchestrator import is_sb3_checkpoint
from bot.training.orchestrator_config import MetricsLoggerConfig
from bot.training.registry import ModelFormat
from tests.conftest import requires_server

ROLLOUT = 2 * 64
"""Env steps per update: 2 envs x 64 steps."""


@pytest.fixture
def config(tmp_path: Path, server_url: str) -> OrchestratorConfig:
    """A small configuration: 2 stepped rooms, short episodes, tiny network."""
    return OrchestratorConfig(
        num_envs=2,
        game_server_url=server_url,
        total_timesteps=2 * ROLLOUT,
        ppo_config=PPOConfig(
            core=PPOCoreConfig(n_steps=64, batch_size=64, n_epochs=1),
            network=NetworkConfig(hidden_sizes=[16]),
            training=TrainingConfig(device="cpu"),
        ),
        game_config=TrainingGameConfig(
            room_name="OrchestratorTest", max_game_duration_sec=2
        ),
        metrics_config=MetricsLoggerConfig(enabled=False),
        checkpoint_interval=ROLLOUT,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        registry_path=str(tmp_path / "registry"),
        log_interval=ROLLOUT,
        eval_interval=10**9,
        eval_episodes=1,
        max_eval_episode_steps=10,
        seed=0,
    )


@pytest.mark.integration
class TestOrchestratorSmoke:
    """Setup and cleanup against the real server."""

    @requires_server
    async def test_setup_and_cleanup(self, config: OrchestratorConfig) -> None:
        async with TrainingOrchestrator(config) as orchestrator:
            assert orchestrator.env is not None
            assert orchestrator.model is not None
            assert orchestrator.registry is not None
            assert orchestrator.env.num_envs == 2
        assert orchestrator.env is None


@pytest.mark.integration
class TestOrchestratorTraining:
    """Short training runs on stepped rooms."""

    @requires_server
    async def test_short_training_registers_sb3_model(
        self, config: OrchestratorConfig
    ) -> None:
        events: list[dict[str, Any]] = []
        async with TrainingOrchestrator(config) as orchestrator:
            orchestrator.register_callback(events.append)
            metadata = await orchestrator.train()
            assert metadata is not None

        assert metadata.format == ModelFormat.SB3
        assert metadata.training_metrics.total_timesteps == 2 * ROLLOUT
        assert metadata.hyperparameters == config.ppo_config.model_dump()
        assert [
            m.model_id for m in ModelRegistry(config.registry_path).list_models()
        ] == [metadata.model_id]
        checkpoints = [e["path"] for e in events if e["type"] == "checkpoint"]
        assert len(checkpoints) == 2
        assert all(is_sb3_checkpoint(path) for path in checkpoints)
        progress = [e["metrics"] for e in events if e["type"] == "progress"]
        assert [p["timesteps"] for p in progress] == [ROLLOUT, 2 * ROLLOUT]

    @requires_server
    async def test_resume_from_checkpoint(self, config: OrchestratorConfig) -> None:
        config.total_timesteps = ROLLOUT
        async with TrainingOrchestrator(config) as first:
            await first.train()
        checkpoint = Path(config.checkpoint_dir) / f"checkpoint_{ROLLOUT}.zip"
        assert checkpoint.exists()

        config.total_timesteps = 2 * ROLLOUT
        async with TrainingOrchestrator(config) as second:
            second.load_checkpoint(str(checkpoint))
            assert second.total_timesteps == ROLLOUT
            metadata = await second.train()
            assert metadata is not None
        assert metadata.training_metrics.total_timesteps == 2 * ROLLOUT
        assert metadata.generation == 1

    @requires_server
    async def test_stop_halts_training_early(self, config: OrchestratorConfig) -> None:
        config.total_timesteps = 10 * ROLLOUT
        async with TrainingOrchestrator(config) as orchestrator:

            def stop_on_progress(event: dict[str, Any]) -> None:
                if event["type"] == "progress":
                    orchestrator.stop()

            orchestrator.register_callback(stop_on_progress)
            metadata = await orchestrator.train()
            assert metadata is not None
        assert metadata.training_metrics.total_timesteps == ROLLOUT

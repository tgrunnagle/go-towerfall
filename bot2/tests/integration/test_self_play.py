"""Integration tests for model opponents and self-play against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). AC numbers refer to issue #126.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bot.config import NetworkConfig, PPOConfig, PPOCoreConfig, TrainingConfig
from bot.controls import CONTROL_DIMS
from bot.gym import SteppedVecEnv, TerminationConfig
from bot.gym.model_opponent import ModelOpponent
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from bot.training.registry import ModelRegistry
from bot.training.self_play import SelfPlayTrainer
from bot.training.server_manager import TrainingGameConfig
from tests.conftest import requires_server

NUM_ENVS = 4
STEPS = 20


class HoldRightPolicy:
    """Always holds right and nothing else."""

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        return np.tile(np.array([2, 0, 0, 0, 0, 0]), (len(observation), 1)), None


@pytest.mark.integration
class TestSelfPlay:
    """A model plays the opponent player in stepped rooms."""

    @requires_server
    def test_model_opponent_moves_right(self, server_url: str) -> None:
        """AC1.5: holding right moves the opponent right over 20 steps."""
        env = SteppedVecEnv(
            num_envs=NUM_ENVS,
            http_url=server_url,
            seed=126,
            opponent=ModelOpponent(lambda _: HoldRightPolicy(), lambda i, n: "right"),
            termination_config=TerminationConfig.one_life(750),
            room_name_prefix="ModelOpponent",
        )
        idle = np.zeros((NUM_ENVS, len(CONTROL_DIMS)), dtype=np.int64)

        def opponent_x() -> np.ndarray:
            return np.array(
                [
                    env.game_state(i).players[env.opponent_id(i)].x
                    for i in range(NUM_ENVS)
                ]
            )

        try:
            env.reset()
            width = env.game_state(0).canvas_size_x
            moved = np.zeros(NUM_ENVS)
            x = opponent_x()
            for _ in range(STEPS):
                env.step(idle)
                # A player leaving the right edge comes back in on the left.
                moved += (opponent_x() - x + width / 2) % width - width / 2
                x = opponent_x()
        finally:
            env.close()
        assert (moved > 0).all(), moved

    @requires_server
    async def test_short_run_registers_evaluated_snapshots(
        self, server_url: str, tmp_path: Path
    ) -> None:
        """Two snapshots, the second evaluated against the first."""
        config = OrchestratorConfig(
            num_envs=2,
            game_server_url=server_url,
            total_timesteps=256,
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=64, batch_size=64, n_epochs=1),
                network=NetworkConfig(hidden_sizes=[16]),
                training=TrainingConfig(device="cpu"),
            ),
            game_config=TrainingGameConfig(
                room_name="SelfPlayTest", max_game_duration_sec=1
            ),
            metrics_config=MetricsLoggerConfig(enabled=False),
            checkpoint_dir=str(tmp_path / "checkpoints"),
            registry_path=str(tmp_path / "registry"),
            opponent="self_play",
            snapshot_interval=128,
            eval_episodes=2,
            seed=0,
        )
        async with SelfPlayTrainer(config) as trainer:
            last = await trainer.train()
        models = ModelRegistry(config.registry_path).list_models()
        assert [m.training_metrics.total_timesteps for m in models] == [128, 256]
        assert last == models[1]
        assert [[e.opponent for e in m.evaluations] for m in models] == [
            ["rule_based"],
            ["rule_based", "ppo_gen_000"],
        ]
        assert all(e.episodes == 2 for m in models for e in m.evaluations)

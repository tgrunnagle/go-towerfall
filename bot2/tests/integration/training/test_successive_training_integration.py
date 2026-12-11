"""Integration tests for SuccessiveTrainer with real go-towerfall backend.

Until self-play arrives (#126) only generation 0 trains: a later generation
would need a model opponent, which OrchestratorConfig rejects.

Tests cover:
- Setup and cleanup
- A single generation against the stationary opponent

All tests require a running go-towerfall server with
TRAINING_STEP_API_ENABLED=true.
"""

from pathlib import Path

import pytest

from bot.config import PPOConfig, PPOCoreConfig, TrainingConfig
from bot.training import (
    GenerationResult,
    OrchestratorConfig,
    PromotionCriteria,
    SuccessiveTrainer,
    SuccessiveTrainingConfig,
    TrainingGameConfig,
)
from tests.conftest import requires_server

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def successive_config_smoke(
    tmp_path: Path, server_url: str
) -> SuccessiveTrainingConfig:
    """Minimal config for smoke tests - very short training."""
    return SuccessiveTrainingConfig(
        base_config=OrchestratorConfig(
            num_envs=1,
            game_server_url=server_url,
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=16, batch_size=16, n_epochs=1),
                training=TrainingConfig(device="cpu"),
            ),
            game_config=TrainingGameConfig(
                room_name="SuccessiveSmokeTest",
                max_game_duration_sec=2,
            ),
            log_interval=32,
            max_eval_episode_steps=20,
        ),
        max_generations=2,
        timesteps_per_generation=128,
        evaluation_interval=256,  # Don't run eval during smoke tests
        evaluation_episodes=1,
        promotion_criteria=PromotionCriteria(
            min_kd_ratio=0.0,  # Very permissive - always promote
            kd_improvement=0.0,
            min_eval_episodes=1,
            consecutive_passes=1,
            confidence_threshold=0.5,  # Very permissive
        ),
        max_stagnant_evaluations=5,
        output_dir=str(tmp_path / "successive"),
    )


# ============================================================================
# Smoke Tests
# ============================================================================


@pytest.mark.integration
class TestSuccessiveTrainerSmoke:
    """Quick sanity checks for successive trainer with real backend."""

    @requires_server
    @pytest.mark.asyncio
    async def test_setup_initializes_components(
        self, successive_config_smoke: SuccessiveTrainingConfig
    ) -> None:
        """Test setup initializes all components."""
        trainer = SuccessiveTrainer(successive_config_smoke)

        try:
            await trainer.setup()

            assert trainer.registry is not None
            assert trainer.eval_manager is not None
            assert trainer.current_generation == 0
            assert trainer.current_opponent_id is None
        finally:
            await trainer.cleanup()

    @requires_server
    @pytest.mark.asyncio
    async def test_context_manager_setup_and_cleanup(
        self, successive_config_smoke: SuccessiveTrainingConfig
    ) -> None:
        """Test context manager handles setup and cleanup."""
        async with SuccessiveTrainer(successive_config_smoke) as trainer:
            assert trainer.registry is not None
            assert trainer.eval_manager is not None

    @requires_server
    @pytest.mark.asyncio
    @pytest.mark.slow
    async def test_single_generation_completes(
        self, successive_config_smoke: SuccessiveTrainingConfig
    ) -> None:
        """Test single generation training completes."""
        successive_config_smoke.max_generations = 1

        async with SuccessiveTrainer(successive_config_smoke) as trainer:
            results = await trainer.train()

            assert len(results) == 1
            assert results[0].generation == 0
            assert results[0].model_id is not None
            assert results[0].timesteps_trained > 0


@pytest.mark.integration
@pytest.mark.slow
class TestSuccessiveTrainerEdgeCases:
    """Tests for edge cases in successive training."""

    @requires_server
    @pytest.mark.asyncio
    async def test_single_generation_max(
        self, successive_config_smoke: SuccessiveTrainingConfig
    ) -> None:
        """Test training with max_generations=1."""
        successive_config_smoke.max_generations = 1

        async with SuccessiveTrainer(successive_config_smoke) as trainer:
            results = await trainer.train()

            assert len(results) == 1
            # No opponent for gen 0 (rule-based)
            assert results[0].model_metadata.opponent_model_id is None

    @requires_server
    @pytest.mark.asyncio
    async def test_generation_result_fields(
        self, successive_config_smoke: SuccessiveTrainingConfig
    ) -> None:
        """Test GenerationResult has all expected fields."""
        successive_config_smoke.max_generations = 1

        async with SuccessiveTrainer(successive_config_smoke) as trainer:
            results = await trainer.train()

            result = results[0]

            # Verify all fields are populated
            assert isinstance(result, GenerationResult)
            assert result.generation == 0
            assert isinstance(result.model_id, str)
            assert result.model_metadata is not None
            assert result.timesteps_trained > 0
            assert isinstance(result.was_promoted, bool)
            assert isinstance(result.promotion_reason, str)

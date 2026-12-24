"""Model Registry module for managing trained PPO models.

This module provides components for storing, versioning, and retrieving
trained models with associated metadata. A self-play run's registry is also
its opponent pool.

Usage:
    from bot.training.registry import ModelRegistry, TrainingMetrics

    registry = ModelRegistry("/path/to/registry")

    # Create training metrics
    metrics = TrainingMetrics(
        total_episodes=1000,
        total_timesteps=100000,
        average_reward=50.0,
        average_episode_length=500.0,
        win_rate=0.6,
        average_kills=2.5,
        average_deaths=1.5,
        kills_deaths_ratio=1.67,
    )

    # Register a trained Stable-Baselines3 PPO model
    model_id = registry.register_sb3_model(
        model=ppo,
        opponent_model_id=None,
        training_metrics=metrics,
        hyperparameters=config.model_dump(),
        training_duration_seconds=3600.0,
    )

    # Retrieve it, optionally attached to an env to continue training
    ppo, metadata = registry.get_sb3_model(model_id, env=vec_env)

SB3 is the only loadable format. Native entries, written by the in-repo PPO
before it, still list; loading one raises LegacyModelError. Loading a model
built for another observation or action space raises ModelSpaceMismatchError.
"""

from bot.training.registry.code_version import checkout_commit
from bot.training.registry.model_metadata import (
    Difficulty,
    ModelFormat,
    ModelMetadata,
    NetworkArchitecture,
    OpponentEvaluation,
    PlayCounts,
    RecipeVersion,
    TrainingMetrics,
)
from bot.training.registry.model_registry import (
    LegacyModelError,
    ModelAlreadyExistsError,
    ModelFileMissingError,
    ModelNotFoundError,
    ModelRegistry,
    ModelSpaceMismatchError,
    check_checkpoint_spaces,
)
from bot.training.registry.storage_backend import RegistryIndex, StorageBackend

__all__ = [
    # Main classes
    "ModelRegistry",
    "TrainingMetrics",
    "ModelMetadata",
    "ModelFormat",
    "Difficulty",
    "NetworkArchitecture",
    "OpponentEvaluation",
    "PlayCounts",
    "RecipeVersion",
    # Storage
    "StorageBackend",
    "RegistryIndex",
    # Exceptions
    "ModelNotFoundError",
    "LegacyModelError",
    "ModelAlreadyExistsError",
    "ModelFileMissingError",
    "ModelSpaceMismatchError",
    # Checks
    "check_checkpoint_spaces",
    # Code version
    "checkout_commit",
]

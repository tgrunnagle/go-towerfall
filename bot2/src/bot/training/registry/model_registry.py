"""Model Registry for storing, versioning, and retrieving trained PPO models.

This module provides the main ModelRegistry class for managing trained models
with associated metadata as part of the successive training pipeline.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from bot.agent.network import ActorCriticNetwork
from bot.agent.serialization import load_model, save_model
from bot.training.registry.model_metadata import (
    ModelFormat,
    ModelMetadata,
    NetworkArchitecture,
    TrainingMetrics,
)
from bot.training.registry.storage_backend import StorageBackend

if TYPE_CHECKING:
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.type_aliases import GymEnv

    from bot.agent.serialization import ModelCheckpoint


class ModelNotFoundError(Exception):
    """Raised when a requested model is not found in the registry."""


class ModelAlreadyExistsError(Exception):
    """Raised when attempting to register a model with an existing ID."""


class LegacyModelError(ValueError):
    """Raised when loading a native entry, which predates the SB3 format."""

    def __init__(self, model_id: str) -> None:
        super().__init__(
            f"Model '{model_id}' predates the SB3 format and cannot be loaded; "
            "train a new model with `bot train start`"
        )
        self.model_id = model_id


def _sb3_action_dims(action_space: "spaces.Space") -> list[int]:
    """Read the choices per action component from an SB3 model's action space.

    Raises:
        ValueError: If the space is neither MultiDiscrete nor Discrete
    """
    from gymnasium import spaces

    if isinstance(action_space, spaces.MultiDiscrete):
        if action_space.nvec.ndim != 1:
            raise ValueError(
                "SB3 models with a multi-dimensional MultiDiscrete action space "
                f"are not supported (nvec shape {action_space.nvec.shape})"
            )
        return [int(n) for n in action_space.nvec]
    if isinstance(action_space, spaces.Discrete):
        return [int(cast(np.integer, action_space.n))]
    raise ValueError(
        "SB3 models must have a MultiDiscrete or Discrete action space, "
        f"got {type(action_space).__name__}"
    )


def _sb3_observation_size(observation_space: "spaces.Space") -> int:
    """Read the flat observation size from an SB3 model's observation space.

    Raises:
        ValueError: If the space is not a Box
    """
    from gymnasium import spaces

    if not isinstance(observation_space, spaces.Box):
        raise ValueError(
            "SB3 models must have a Box observation space, "
            f"got {type(observation_space).__name__}"
        )
    return int(np.prod(observation_space.shape))


class ModelRegistry:
    """Registry for storing and retrieving trained PPO models.

    The model registry provides:
    - Persistent storage of trained models with versioning
    - Metadata tracking for performance comparison
    - Generation-based retrieval for successive training
    - Thread-safe operations with file locking

    Example usage:
        registry = ModelRegistry("/path/to/registry")

        # Register and retrieve a Stable-Baselines3 PPO model
        model_id = registry.register_sb3_model(model=ppo, generation=0, ...)
        ppo, metadata = registry.get_sb3_model(model_id, env=vec_env)

        # Get the best model's metadata for comparison
        best_meta = registry.get_best_metadata()

    Attributes:
        registry_path: Path to the registry storage directory
    """

    MODEL_ID_FORMAT = "ppo_gen_{generation:03d}"

    def __init__(self, registry_path: str | Path):
        """Initialize the model registry.

        Args:
            registry_path: Path to the registry storage directory.
                           Will be created if it doesn't exist.
        """
        self.registry_path = Path(registry_path)
        self._backend = StorageBackend(self.registry_path)
        self._backend.initialize()

    def _generate_model_id(self, generation: int) -> str:
        """Generate a model ID for a given generation.

        Args:
            generation: Generation number

        Returns:
            Model ID in format "ppo_gen_XXX"
        """
        return self.MODEL_ID_FORMAT.format(generation=generation)

    def _load_metadata_as(self, model_id: str, expected: ModelFormat) -> ModelMetadata:
        """Load metadata, requiring the entry to be stored in a given format.

        Raises:
            ModelNotFoundError: If model is not found
            ValueError: If the entry is stored in another format
        """
        metadata = self._backend.load_metadata(model_id)
        if metadata is None:
            raise ModelNotFoundError(f"Model '{model_id}' not found in registry")
        if expected == ModelFormat.SB3 and metadata.format == ModelFormat.NATIVE:
            raise LegacyModelError(model_id)
        if metadata.format != expected:
            loader = (
                "get_sb3_model" if metadata.format == ModelFormat.SB3 else "get_model"
            )
            raise ValueError(
                f"Model '{model_id}' has format '{metadata.format}', "
                f"not '{expected}'; load it with {loader}()"
            )
        return metadata

    def register_model(
        self,
        model: ActorCriticNetwork,
        generation: int,
        opponent_model_id: str | None,
        training_metrics: TrainingMetrics,
        hyperparameters: dict,
        training_duration_seconds: float,
        optimizer: torch.optim.Optimizer | None = None,
        training_step: int = 0,
        notes: str | None = None,
    ) -> str:
        """Register a new model in the registry.

        Saves the model weights to disk and stores associated metadata
        in the registry index.

        Use `register_sb3_model` for a Stable-Baselines3 model.

        Args:
            model: Trained ActorCriticNetwork to register
            generation: Generation number (0 for first model)
            opponent_model_id: ID of model trained against (None for gen 0)
            training_metrics: Performance metrics from training
            hyperparameters: PPO hyperparameters used during training
            training_duration_seconds: Total training time in seconds
            optimizer: Optional optimizer to save for training resumption
            training_step: Current training step/update number
            notes: Optional human-readable notes

        Returns:
            The assigned model_id

        Raises:
            ModelAlreadyExistsError: If model for this generation already exists
        """
        model_id = self._generate_model_id(generation)

        if self._backend.model_exists(model_id):
            raise ModelAlreadyExistsError(
                f"Model with ID '{model_id}' already exists in registry"
            )

        # Create checkpoint path relative to models directory
        checkpoint_rel_path = f"models/{model_id}/model.pt"
        checkpoint_path = self._backend.get_checkpoint_path(model_id)

        # Save the model checkpoint using existing serialization
        training_info = {
            "total_episodes": training_metrics.total_episodes,
            "final_reward": training_metrics.average_reward,
            "opponent_version": opponent_model_id,
        }

        save_model(
            network=model,
            path=checkpoint_path,
            version=model_id,
            training_step=training_step,
            total_timesteps=training_metrics.total_timesteps,
            optimizer=optimizer,
            training_info=training_info,
            hyperparameters=hyperparameters,
        )

        # Create and store metadata
        architecture = NetworkArchitecture(
            observation_size=model.observation_size,
            action_size=model.action_size,
            hidden_size=model.hidden_size,
            actor_hidden=model.actor_hidden,
            critic_hidden=model.critic_hidden,
        )

        metadata = ModelMetadata(
            model_id=model_id,
            generation=generation,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=training_duration_seconds,
            opponent_model_id=opponent_model_id,
            training_metrics=training_metrics,
            hyperparameters=hyperparameters,
            architecture=architecture,
            checkpoint_path=checkpoint_rel_path,
            notes=notes,
        )

        self._backend.save_metadata(metadata)

        return model_id

    def get_model(
        self,
        model_id: str,
        device: torch.device | str = "cpu",
    ) -> tuple[ActorCriticNetwork, ModelMetadata]:
        """Load a model and its metadata by ID.

        Args:
            model_id: Unique model identifier
            device: Device to load the model onto

        Returns:
            Tuple of (ActorCriticNetwork, ModelMetadata)

        Raises:
            ModelNotFoundError: If model is not found
            ValueError: If the model is not a native model
        """
        metadata = self._load_metadata_as(model_id, ModelFormat.NATIVE)

        checkpoint_path = self._backend.get_checkpoint_path(model_id)
        network, _ = load_model(checkpoint_path, device=device)

        return network, metadata

    def register_sb3_model(
        self,
        model: "PPO",
        generation: int,
        opponent_model_id: str | None,
        training_metrics: TrainingMetrics,
        hyperparameters: dict,
        training_duration_seconds: float,
        notes: str | None = None,
    ) -> str:
        """Register a Stable-Baselines3 PPO model in the registry.

        Writes the `PPO.save` archive under the model's directory and records
        `format: sb3`, the observation size and the action dims read from the
        model's spaces. Generation numbering, model IDs and the already-exists
        error are shared with native models.

        Args:
            model: Trained SB3 PPO model to register
            generation: Generation number (0 for first model)
            opponent_model_id: ID of model trained against (None for gen 0)
            training_metrics: Performance metrics from training
            hyperparameters: Hyperparameters used during training
            training_duration_seconds: Total training time in seconds
            notes: Optional human-readable notes

        Returns:
            The assigned model_id

        Raises:
            ModelAlreadyExistsError: If model for this generation already exists
            ValueError: If the model's action space is not MultiDiscrete or
                Discrete, or its observation space is not a Box
        """
        model_id = self._generate_model_id(generation)

        if self._backend.model_exists(model_id):
            raise ModelAlreadyExistsError(
                f"Model with ID '{model_id}' already exists in registry"
            )

        action_dims = _sb3_action_dims(model.action_space)
        architecture = NetworkArchitecture(
            observation_size=_sb3_observation_size(model.observation_space),
            action_size=sum(action_dims),
            action_dims=action_dims,
        )

        metadata = ModelMetadata(
            model_id=model_id,
            generation=generation,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=training_duration_seconds,
            opponent_model_id=opponent_model_id,
            training_metrics=training_metrics,
            hyperparameters=hyperparameters,
            architecture=architecture,
            checkpoint_path=(
                f"{StorageBackend.MODELS_DIR}/{model_id}/"
                f"{StorageBackend.SB3_MODEL_FILENAME}"
            ),
            notes=notes,
            format=ModelFormat.SB3,
        )

        # Metadata is validated above, before anything is written. If writing
        # the archive or the metadata fails, remove the model directory so a
        # half-written entry does not hold the generation's ID.
        checkpoint_path = self._backend.get_sb3_checkpoint_path(model_id)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            model.save(checkpoint_path)
            self._backend.save_metadata(metadata)
        except BaseException:
            self._backend.delete_model(model_id)
            raise

        return model_id

    def get_sb3_model(
        self,
        model_id: str,
        env: "GymEnv | None" = None,
        device: torch.device | str = "auto",
    ) -> tuple["PPO", ModelMetadata]:
        """Load a Stable-Baselines3 PPO model and its metadata by ID.

        Args:
            model_id: Unique model identifier
            env: Optional environment (a VecEnv or a gymnasium env) to attach,
                so the loaded model can continue training with `learn()`
            device: Device to load the model onto ("auto" picks CUDA if present)

        Returns:
            Tuple of (PPO, ModelMetadata)

        Raises:
            ModelNotFoundError: If model is not found
            LegacyModelError: If the entry is a native model, which predates
                the SB3 format
        """
        from stable_baselines3 import PPO

        metadata = self._load_metadata_as(model_id, ModelFormat.SB3)

        checkpoint_path = self._backend.get_sb3_checkpoint_path(model_id)
        model = PPO.load(checkpoint_path, env=env, device=device)

        return model, metadata

    def _list_metadata(self, model_format: ModelFormat | None) -> list[ModelMetadata]:
        """List index metadata, optionally only entries of one format."""
        all_metadata = self._backend.list_all_metadata()
        if model_format is None:
            return all_metadata
        return [m for m in all_metadata if m.format == model_format]

    def get_latest_metadata(
        self, model_format: ModelFormat | None = None
    ) -> ModelMetadata | None:
        """Get the metadata of the most recently registered model.

        Reads only the index; no weights are loaded.

        Args:
            model_format: Only consider entries of this format (all if None)

        Returns:
            ModelMetadata of the entry with the latest created_at, or None if
            there is no matching entry
        """
        candidates = self._list_metadata(model_format)
        if not candidates:
            return None
        return max(candidates, key=lambda m: m.created_at)

    def get_best_metadata(
        self, model_format: ModelFormat | None = None
    ) -> ModelMetadata | None:
        """Get the metadata of the model with the highest kills/deaths ratio.

        Reads only the index; no weights are loaded.

        Args:
            model_format: Only consider entries of this format (all if None)

        Returns:
            ModelMetadata of the entry with the highest K/D ratio, or None if
            there is no matching entry
        """
        candidates = self._list_metadata(model_format)
        if not candidates:
            return None
        return max(candidates, key=lambda m: m.training_metrics.kills_deaths_ratio)

    def get_latest_model(
        self,
        device: torch.device | str = "cpu",
    ) -> tuple[ActorCriticNetwork, ModelMetadata] | None:
        """Get the most recently registered native model.

        SB3 entries are skipped; use `get_latest_metadata` to see every format.

        Args:
            device: Device to load the model onto

        Returns:
            Tuple of (ActorCriticNetwork, ModelMetadata) or None if the
            registry holds no native model
        """
        latest = self.get_latest_metadata(ModelFormat.NATIVE)
        if latest is None:
            return None
        return self.get_model(latest.model_id, device=device)

    def get_model_by_generation(
        self,
        generation: int,
        device: torch.device | str = "cpu",
    ) -> tuple[ActorCriticNetwork, ModelMetadata] | None:
        """Get the native model for a specific generation.

        Args:
            generation: Generation number to retrieve
            device: Device to load the model onto

        Returns:
            Tuple of (ActorCriticNetwork, ModelMetadata) or None if not found

        Raises:
            ValueError: If the generation holds an SB3 model; it is not
                silently skipped, since the caller asked for that generation
        """
        model_id = self._generate_model_id(generation)
        try:
            return self.get_model(model_id, device=device)
        except ModelNotFoundError:
            return None

    def list_models(self) -> list[ModelMetadata]:
        """List all registered models with their metadata.

        Returns:
            List of ModelMetadata for all registered models,
            sorted by generation
        """
        all_metadata = self._backend.list_all_metadata()
        return sorted(all_metadata, key=lambda m: m.generation)

    def get_best_model(
        self,
        device: torch.device | str = "cpu",
    ) -> tuple[ActorCriticNetwork, ModelMetadata] | None:
        """Get the native model with the highest kills/deaths ratio.

        This is the primary comparison metric for the successive
        training pipeline. SB3 entries are skipped; use `get_best_metadata`
        to see every format.

        Args:
            device: Device to load the model onto

        Returns:
            Tuple of (ActorCriticNetwork, ModelMetadata) or None if the
            registry holds no native model
        """
        best = self.get_best_metadata(ModelFormat.NATIVE)
        if best is None:
            return None
        return self.get_model(best.model_id, device=device)

    def is_better_than(self, model_id_a: str, model_id_b: str) -> bool:
        """Compare two models based on kills/deaths ratio.

        Args:
            model_id_a: First model to compare
            model_id_b: Second model to compare

        Returns:
            True if model_a has higher K/D ratio than model_b

        Raises:
            ModelNotFoundError: If either model is not found
        """
        metadata_a = self._backend.load_metadata(model_id_a)
        metadata_b = self._backend.load_metadata(model_id_b)

        if metadata_a is None:
            raise ModelNotFoundError(f"Model '{model_id_a}' not found in registry")
        if metadata_b is None:
            raise ModelNotFoundError(f"Model '{model_id_b}' not found in registry")

        return (
            metadata_a.training_metrics.kills_deaths_ratio
            > metadata_b.training_metrics.kills_deaths_ratio
        )

    def delete_model(self, model_id: str) -> bool:
        """Remove a model from the registry.

        Deletes both the checkpoint files and metadata.

        Args:
            model_id: Unique model identifier

        Returns:
            True if model was deleted, False if not found
        """
        return self._backend.delete_model(model_id)

    def get_next_generation(self) -> int:
        """Get the next available generation number.

        Useful for determining the generation number for a new model
        in the successive training pipeline.

        Returns:
            Next generation number (0 if registry is empty)
        """
        return self._backend.get_next_generation()

    def get_checkpoint_data(
        self, model_id: str, device: torch.device | str = "cpu"
    ) -> "ModelCheckpoint":
        """Get the full checkpoint data for a model.

        Useful for accessing optimizer state for continued training.

        Args:
            model_id: Unique model identifier
            device: Device to load the checkpoint onto

        Returns:
            ModelCheckpoint with full checkpoint data

        Raises:
            ModelNotFoundError: If model is not found
            ValueError: If the model is not a native model
        """
        self._load_metadata_as(model_id, ModelFormat.NATIVE)

        checkpoint_path = self._backend.get_checkpoint_path(model_id)
        _, checkpoint = load_model(checkpoint_path, device=device)

        return checkpoint

    def get_metadata(self, model_id: str) -> ModelMetadata:
        """Get metadata for a model without loading weights.

        Useful for quick metadata queries without the overhead
        of loading the full model.

        Args:
            model_id: Unique model identifier

        Returns:
            ModelMetadata for the model

        Raises:
            ModelNotFoundError: If model is not found
        """
        metadata = self._backend.load_metadata(model_id)
        if metadata is None:
            raise ModelNotFoundError(f"Model '{model_id}' not found in registry")
        return metadata

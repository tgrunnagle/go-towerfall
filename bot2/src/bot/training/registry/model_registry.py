"""Model Registry for storing, versioning, and retrieving trained PPO models.

This module provides the main ModelRegistry class for managing trained models
with associated metadata. A self-play run's registry is also its opponent pool.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from bot.controls import CONTROL_DIMS
from bot.models import DEFAULT_TICKS_PER_STEP
from bot.observation.egocentric import EgocentricObservationConfig
from bot.training.registry.code_version import checkout_commit
from bot.training.registry.model_metadata import (
    Difficulty,
    ModelFormat,
    ModelMetadata,
    NetworkArchitecture,
    OpponentEvaluation,
    RecipeVersion,
    TrainingMetrics,
)
from bot.training.registry.storage_backend import StorageBackend

if TYPE_CHECKING:
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.type_aliases import GymEnv


def _no_learning(_progress_remaining: float) -> float:
    """The learning-rate schedule of a model loaded for inference only."""
    return 0.0


_INFERENCE_SCHEDULES: dict[str, object] = {
    "learning_rate": 0.0,
    "lr_schedule": _no_learning,
}
"""What `get_sb3_model` puts in place of a checkpoint's learning-rate schedules when
the model is loaded without an env, instead of unpickling them."""


class ModelNotFoundError(Exception):
    """Raised when a requested model is not found in the registry."""


class ModelFileMissingError(FileNotFoundError):
    """Raised when a registry entry's model file is not on disk."""

    def __init__(self, model_id: str, path: Path) -> None:
        super().__init__(f"The file of model '{model_id}' is missing: {path}")
        self.model_id = model_id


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


class ModelSpaceMismatchError(ValueError):
    """Raised when loading a model built for other observations or controls."""


def check_model_spaces(
    name: str, observation_size: int, action_dims: list[int] | None
) -> None:
    """Refuse a model whose spaces are not the current observation and controls.

    Args:
        name: What to call the model in the error, such as "Model 'ppo_gen_000'"
        observation_size: Observation size the model was built with
        action_dims: Choices per action component the model was built with

    Raises:
        ModelSpaceMismatchError: If the observation size or the action dims
            differ from the current ones
    """
    expected_size = EgocentricObservationConfig().total_size
    expected_dims = list(CONTROL_DIMS)
    if observation_size != expected_size or action_dims != expected_dims:
        raise ModelSpaceMismatchError(
            f"{name} was built for another observation or action space: "
            f"observation size {observation_size} (expected {expected_size}), "
            f"action dims {action_dims} (expected {expected_dims}); "
            "train a new model with `bot train start`"
        )


def check_checkpoint_spaces(path: str | Path) -> None:
    """Refuse an SB3 archive whose spaces are not the current ones.

    Reads the spaces stored in the archive, without building the model.

    Args:
        path: Path to an SB3 `PPO.save` archive

    Raises:
        ModelSpaceMismatchError: If the model's spaces differ from the current
            observation and controls
        ValueError: If the archive holds no model data, or spaces no model of
            this project has
    """
    from stable_baselines3.common.save_util import load_from_zip_file

    data, _, _ = load_from_zip_file(path, device="cpu")
    if data is None:
        raise ValueError(f"Checkpoint {path} holds no model data")
    check_model_spaces(
        f"Checkpoint '{path}'",
        _sb3_observation_size(data["observation_space"]),
        _sb3_action_dims(data["action_space"]),
    )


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
    - Generation numbers, assigned in order of registration
    - Operations safe between threads and processes, with file locking

    Example usage:
        registry = ModelRegistry("/path/to/registry")

        # Register and retrieve a Stable-Baselines3 PPO model
        model_id = registry.register_sb3_model(model=ppo, ...)
        ppo, metadata = registry.get_sb3_model(model_id, env=vec_env)

        # Get the best model's metadata for comparison
        best_meta = registry.get_best_metadata()

    Attributes:
        registry_path: Path to the registry storage directory
    """

    MODEL_ID_FORMAT = "ppo_gen_{generation:03d}"
    """A model's ID, which names its directory; `StorageBackend.MODEL_DIR_PATTERN`
    parses it back, so change them together."""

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
        return metadata

    def register_sb3_model(
        self,
        model: "PPO",
        generation: int | None = None,
        *,
        opponent_model_id: str | None,
        training_metrics: TrainingMetrics,
        hyperparameters: dict,
        training_duration_seconds: float,
        notes: str | None = None,
        evaluations: list[OpponentEvaluation] | None = None,
        decision_ticks: int = DEFAULT_TICKS_PER_STEP,
        difficulty: Difficulty | None = None,
        champion: int | None = None,
        recipe: RecipeVersion | None = None,
    ) -> str:
        """Register a Stable-Baselines3 PPO model in the registry.

        Writes the `PPO.save` archive under the model's directory and records
        `format: sb3`, the observation size and the action dims read from the
        model's spaces, and the checkout's git commit. Generation numbering,
        model IDs and the already-exists error are shared with native models.

        The registry's file lock is held from choosing the generation until the
        entry is in the index, so registrations on one registry, from any
        number of processes, get different generations.

        Args:
            model: Trained SB3 PPO model to register
            generation: Generation number; None for the next one, above every
                model the registry holds
            opponent_model_id: ID of the model trained against, if any
            training_metrics: Performance metrics from training
            hyperparameters: Hyperparameters used during training
            training_duration_seconds: Total training time in seconds
            notes: Optional human-readable notes
            evaluations: Measured win rates against opponents
            decision_ticks: The ticks_per_step the model was trained at, its
                decision interval in 20 ms ticks (1 to 50)
            difficulty: The difficulty of a champion (easy, medium or hard)
            champion: A champion's number within its difficulty, from 0
            recipe: The recipe that trained the model, if it was versioned

        Returns:
            The assigned model_id

        Raises:
            ModelAlreadyExistsError: If `generation` is given and a model for it
                already exists
            ValueError: If the model's action space is not MultiDiscrete or
                Discrete, or its observation space is not a Box, or
                decision_ticks is not in 1 to 50, difficulty is not easy, medium
                or hard, or champion is negative
        """
        action_dims = _sb3_action_dims(model.action_space)
        architecture = NetworkArchitecture(
            observation_size=_sb3_observation_size(model.observation_space),
            action_size=sum(action_dims),
            action_dims=action_dims,
        )
        git_commit = checkout_commit()

        with self._backend.lock:
            if generation is None:
                generation = self._backend.get_next_generation()
            model_id = self._generate_model_id(generation)

            if self._backend.model_exists(model_id):
                raise ModelAlreadyExistsError(
                    f"Model with ID '{model_id}' already exists in registry"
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
                evaluations=evaluations or [],
                git_commit=git_commit,
                decision_ticks=decision_ticks,
                difficulty=difficulty,
                champion=champion,
                recipe=recipe,
            )

            # Metadata is validated above, before anything is written. If
            # writing the archive or the metadata fails, remove the model
            # directory so a half-written entry does not hold the generation.
            checkpoint_path = self._backend.get_sb3_checkpoint_path(model_id)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                model.save(checkpoint_path)
                self._backend.save_metadata(metadata)
            except BaseException:
                self._backend.delete_model(model_id)
                raise

        return model_id

    def copy_model(self, model_id: str, target: "ModelRegistry") -> None:
        """Copy a model to another registry, under the same ID.

        Args:
            model_id: Unique model identifier
            target: Registry to add the copy to

        Raises:
            ModelNotFoundError: If model is not found
            ModelFileMissingError: If the model's file is not on disk
            ModelAlreadyExistsError: If the target has a model with this ID
            ValueError: If the metadata names another model, or a file outside the
                model's directory, as the copy is written to where it says
        """
        metadata = self.get_metadata(model_id)
        model_dir = Path(StorageBackend.MODELS_DIR, model_id)
        if (
            metadata.model_id != model_id
            or Path(metadata.checkpoint_path).parent != model_dir
        ):
            raise ValueError(
                f"The metadata of model '{model_id}' names model "
                f"'{metadata.model_id}' and file '{metadata.checkpoint_path}'"
            )
        source_path = self.registry_path / metadata.checkpoint_path
        if not source_path.is_file():
            raise ModelFileMissingError(model_id, source_path)

        backend = target._backend
        with backend.lock:
            if backend.get_model_dir(model_id).exists():
                raise ModelAlreadyExistsError(
                    f"Model with ID '{model_id}' already exists in "
                    f"{target.registry_path}"
                )
            target_path = target.registry_path / metadata.checkpoint_path
            target_path.parent.mkdir(parents=True)
            try:
                shutil.copyfile(source_path, target_path)
                backend.save_metadata(metadata)
            except BaseException:
                backend.delete_model(model_id)
                raise

    def register_copy(
        self,
        source: "ModelRegistry",
        model_id: str,
        *,
        notes: str | None,
        difficulty: Difficulty | None = None,
        champion: int | None = None,
    ) -> str:
        """Register a copy of another registry's SB3 model as this registry's next
        generation, as a champion is promoted.

        The copy keeps the model's file and metadata, except its ID, generation,
        file path, registration time, notes, difficulty and champion number. The
        registry's file lock is held from choosing the generation until the entry
        is in the index, as `register_sb3_model` holds it.

        Args:
            source: The registry holding the model
            model_id: The model's ID there
            notes: The copy's notes
            difficulty: The copy's difficulty, for a champion
            champion: The copy's champion number, for a champion

        Returns:
            The copy's model ID

        Raises:
            ModelNotFoundError: If the source has no such model
            LegacyModelError: If the model is a native model
            ModelFileMissingError: If the model's file is not on disk
            ValueError: If difficulty or champion is not valid
        """
        metadata = source._load_metadata_as(model_id, ModelFormat.SB3)
        source_path = source._backend.get_sb3_checkpoint_path(model_id)
        if not source_path.is_file():
            raise ModelFileMissingError(model_id, source_path)

        with self._backend.lock:
            generation = self._backend.get_next_generation()
            copy_id = self._generate_model_id(generation)
            copy = ModelMetadata.model_validate(
                {
                    **metadata.model_dump(),
                    "model_id": copy_id,
                    "generation": generation,
                    "created_at": datetime.now(timezone.utc),
                    "checkpoint_path": (
                        f"{StorageBackend.MODELS_DIR}/{copy_id}/"
                        f"{StorageBackend.SB3_MODEL_FILENAME}"
                    ),
                    "notes": notes,
                    "difficulty": difficulty,
                    "champion": champion,
                }
            )
            target_path = self._backend.get_sb3_checkpoint_path(copy_id)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copyfile(source_path, target_path)
                self._backend.save_metadata(copy)
            except BaseException:
                self._backend.delete_model(copy_id)
                raise
        return copy_id

    def get_sb3_model(
        self,
        model_id: str,
        env: "GymEnv | None" = None,
        device: torch.device | str = "auto",
        seed: int | None = None,
    ) -> tuple["PPO", ModelMetadata]:
        """Load a Stable-Baselines3 PPO model and its metadata by ID.

        The spaces recorded in the entry's metadata are checked before any
        weights are read, and those of the model itself after.

        Args:
            model_id: Unique model identifier
            env: Optional environment (a VecEnv or a gymnasium env) to attach,
                so the loaded model can continue training with `learn()`.
                Without one the model is for inference: its learning-rate
                schedules are not unpickled, so a checkpoint whose schedule is an
                object of training code loads where that code cannot be imported
            device: Device to load the model onto ("auto" picks CUDA if present)
            seed: Seeds the global random generators and the env, as a new
                model's seed does. None leaves them alone: the seed the model
                was trained with is never applied, since loading an opponent
                would then restart the learner's random numbers

        Returns:
            Tuple of (PPO, ModelMetadata)

        Raises:
            ModelNotFoundError: If model is not found
            LegacyModelError: If the entry is a native model, which predates
                the SB3 format
            ModelSpaceMismatchError: If the model's observation size or action
                dims differ from the current observation and controls
            ModelFileMissingError: If the model's file is not on disk
        """
        from stable_baselines3 import PPO

        metadata = self._load_metadata_as(model_id, ModelFormat.SB3)
        check_model_spaces(
            f"Model '{model_id}'",
            metadata.architecture.observation_size,
            metadata.architecture.action_dims,
        )

        checkpoint_path = self._backend.get_sb3_checkpoint_path(model_id)
        if not checkpoint_path.is_file():
            raise ModelFileMissingError(model_id, checkpoint_path)
        # A model loaded without an env cannot learn, so its learning-rate schedules
        # are not unpickled: the lineup trainer's schedule is an object of training
        # code, which the Bot Service's image cannot import.
        custom_objects = None if env is not None else _INFERENCE_SCHEDULES
        model = PPO.load(
            checkpoint_path,
            env=env,
            device=device,
            seed=seed,
            custom_objects=custom_objects,
        )
        check_model_spaces(
            f"Model '{model_id}'",
            _sb3_observation_size(model.observation_space),
            _sb3_action_dims(model.action_space),
        )

        return model, metadata

    def _list_metadata(self, model_format: ModelFormat | None) -> list[ModelMetadata]:
        """List the registered models' metadata, optionally only one format's."""
        all_metadata = self._backend.list_all_metadata()
        if model_format is None:
            return all_metadata
        return [m for m in all_metadata if m.format == model_format]

    def get_latest_metadata(
        self, model_format: ModelFormat | None = None
    ) -> ModelMetadata | None:
        """Get the metadata of the most recently registered model.

        Reads only the index and the metadata files; no weights are loaded.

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

        Reads only the index and the metadata files; no weights are loaded.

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

    def list_models(self) -> list[ModelMetadata]:
        """List all registered models with their metadata.

        Returns:
            List of ModelMetadata for all registered models,
            sorted by generation
        """
        all_metadata = self._backend.list_all_metadata()
        return sorted(all_metadata, key=lambda m: m.generation)

    def check_model_files(self) -> None:
        """Check that every entry's model file is on disk.

        Raises:
            ModelFileMissingError: For the first entry whose file is missing
        """
        for metadata in self.list_models():
            path = self.registry_path / metadata.checkpoint_path
            if not path.is_file():
                raise ModelFileMissingError(metadata.model_id, path)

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

        Generations are numbered in order of registration.

        Returns:
            Next generation number (0 only if no model is indexed and no model
            directory exists)
        """
        return self._backend.get_next_generation()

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

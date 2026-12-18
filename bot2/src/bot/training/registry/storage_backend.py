"""File-based storage backend for the model registry.

This module provides the file system operations for storing and retrieving
model checkpoints and metadata, with an index that names the registry's models.
"""

import json
import logging
import re
import shutil
from pathlib import Path

import filelock
import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from bot.atomic_file import read_text, remove_file, replace_text
from bot.training.registry.model_metadata import ModelMetadata

logger = logging.getLogger(__name__)

INDEX_HEADER = (
    "# The models of this registry, by ID. Each model's metadata is in\n"
    "# models/<id>/metadata.json; a model directory not listed here is not part\n"
    "# of the registry.\n"
)


class RegistryIndex(BaseModel):
    """The IDs of a registry's models, in order of registration.

    Only the IDs: each model's metadata is in its own `metadata.json`.
    """

    model_config = ConfigDict(extra="forbid")

    models: list[str] = []

    @field_validator("models")
    @classmethod
    def _ids_are_unique(cls, models: list[str]) -> list[str]:
        repeated = sorted({model for model in models if models.count(model) > 1})
        if repeated:
            raise ValueError(f"models listed more than once: {', '.join(repeated)}")
        return models


class StorageBackend:
    """File-based storage backend for the model registry.

    This backend provides persistent storage for model checkpoints and
    metadata using the filesystem with proper locking for thread safety.

    Directory structure:
        registry_path/
        ├── index.yaml           # The IDs of the registry's models
        ├── index.yaml.lock      # Lock file for concurrent access
        └── models/
            ├── ppo_gen_000/
            │   ├── model.pt     # PyTorch model checkpoint
            │   └── metadata.json
            ├── ppo_gen_001/
            │   ├── model.zip    # Stable-Baselines3 archive (format: sb3)
            │   └── metadata.json
            └── ...

    A registry written before `index.yaml` has an `index.json` instead, which
    held a copy of every model's metadata. It reads as it is, its models' IDs
    taken from it, and the first change to its index replaces it with an
    `index.yaml`. Stop every process that uses a registry before upgrading
    across that change: code from before it locks `index.json.lock`, so it
    does not wait for this code, and after the conversion it writes an
    `index.json` that this code does not read.
    """

    INDEX_FILENAME = "index.yaml"
    LEGACY_INDEX_FILENAME = "index.json"
    MODELS_DIR = "models"
    MODEL_FILENAME = "model.pt"
    SB3_MODEL_FILENAME = "model.zip"
    METADATA_FILENAME = "metadata.json"
    MODEL_DIR_PATTERN = re.compile(r"ppo_gen_(\d+)")
    """A model directory's name; the digits are its generation.

    The parsing half of `ModelRegistry.MODEL_ID_FORMAT`: change them together.
    """
    LOCK_TIMEOUT = 60.0  # seconds; a registration holds it while it saves a model

    def __init__(self, registry_path: str | Path):
        """Initialize storage backend.

        Args:
            registry_path: Root directory for the registry storage
        """
        self.registry_path = Path(registry_path)
        self._index_path = self.registry_path / self.INDEX_FILENAME
        self._legacy_index_path = self.registry_path / self.LEGACY_INDEX_FILENAME
        self._models_dir = self.registry_path / self.MODELS_DIR
        self._lock_path = self.registry_path / f"{self.INDEX_FILENAME}.lock"
        self._lock = filelock.FileLock(str(self._lock_path), timeout=self.LOCK_TIMEOUT)

    @classmethod
    def holds_registry(cls, registry_path: str | Path) -> bool:
        """Whether a directory holds a registry's index, in either format.

        Opening a registry creates one, so look with this first.
        """
        path = Path(registry_path)
        return (path / cls.INDEX_FILENAME).is_file() or (
            path / cls.LEGACY_INDEX_FILENAME
        ).is_file()

    @property
    def lock(self) -> filelock.BaseFileLock:
        """The registry's file lock, which every change to the index holds.

        It is reentrant, so a caller holding it can call the methods that take
        it themselves.
        """
        return self._lock

    def initialize(self) -> None:
        """Initialize the storage directory structure.

        Creates the registry directory and initializes an empty index
        if they don't exist. Writes nothing to a registry that has an index, in
        either format, so that one on a read-only filesystem can be read.
        """
        self.registry_path.mkdir(parents=True, exist_ok=True)

        if not self.holds_registry(self.registry_path):
            self._models_dir.mkdir(exist_ok=True)
            # Checked again under the lock, so that a process that found no
            # index cannot replace one that another has since written to.
            with self._lock:
                if not self.holds_registry(self.registry_path):
                    self._write_index(RegistryIndex())

    def _read_index(self) -> RegistryIndex:
        """Read the registry index from disk.

        Reads `index.json` when there is no `index.yaml`, taking only its
        models' IDs.

        Returns:
            RegistryIndex of the registered models, empty if there is no index

        Raises:
            ValueError: If `index.yaml` has no `models` list, or lists a model
                more than once
        """
        try:
            return self._read_yaml_index()
        except FileNotFoundError:
            pass
        try:
            legacy = json.loads(read_text(self._legacy_index_path))
        except FileNotFoundError:
            # A conversion may have written index.yaml and removed index.json
            # between the two reads above.
            try:
                return self._read_yaml_index()
            except FileNotFoundError:
                return RegistryIndex()
        return RegistryIndex(models=list(legacy.get("models", {})))

    def _read_yaml_index(self) -> RegistryIndex:
        """Read `index.yaml`, which must have a `models` list.

        Raises:
            FileNotFoundError: If there is no `index.yaml`
            ValueError: If it has no `models` list, or lists a model twice
        """
        data = yaml.safe_load(read_text(self._index_path))
        if not isinstance(data, dict) or "models" not in data:
            raise ValueError(f"{self._index_path} has no 'models' list")
        try:
            return RegistryIndex.model_validate(data)
        except ValueError as e:
            raise ValueError(f"{self._index_path}: {e}") from e

    def _write_index(self, index: RegistryIndex) -> None:
        """Replace the registry index on disk, whole.

        A registry that has an `index.json` gets an `index.yaml` in its place.
        Every model the old index listed keeps a `metadata.json`: one that has
        none, which a model saved by an older version should not lack, gets the
        old index's copy first.

        Args:
            index: RegistryIndex to write
        """
        legacy = self._legacy_index_path.is_file()
        if legacy:
            self._keep_legacy_metadata()
        body = yaml.safe_dump(index.model_dump(), sort_keys=False)
        replace_text(self._index_path, INDEX_HEADER + body)
        if legacy:
            # Best effort: index.yaml is in place and wins, and the next write
            # tries again.
            try:
                remove_file(self._legacy_index_path)
            except OSError as e:
                logger.warning(
                    "Could not remove %s, which %s replaces: %s",
                    self._legacy_index_path,
                    self.INDEX_FILENAME,
                    e,
                )

    def _keep_legacy_metadata(self) -> None:
        """Write the metadata file of every model in `index.json` that lacks one."""
        legacy = json.loads(read_text(self._legacy_index_path))
        for model_id, data in legacy.get("models", {}).items():
            if not self.get_metadata_path(model_id).is_file():
                self._write_metadata(ModelMetadata.model_validate(data))

    def get_model_dir(self, model_id: str) -> Path:
        """Get the directory path for a model.

        Args:
            model_id: Unique model identifier

        Returns:
            Path to the model's directory
        """
        return self._models_dir / model_id

    def get_checkpoint_path(self, model_id: str) -> Path:
        """Get the checkpoint file path for a model.

        Args:
            model_id: Unique model identifier

        Returns:
            Path to the model's checkpoint file
        """
        return self.get_model_dir(model_id) / self.MODEL_FILENAME

    def get_sb3_checkpoint_path(self, model_id: str) -> Path:
        """Get the Stable-Baselines3 archive path for a model.

        Args:
            model_id: Unique model identifier

        Returns:
            Path to the model's `PPO.save` archive
        """
        return self.get_model_dir(model_id) / self.SB3_MODEL_FILENAME

    def get_metadata_path(self, model_id: str) -> Path:
        """Get the metadata file path for a model.

        Args:
            model_id: Unique model identifier

        Returns:
            Path to the model's metadata file
        """
        return self.get_model_dir(model_id) / self.METADATA_FILENAME

    def model_exists(self, model_id: str) -> bool:
        """Check if a model exists in the registry.

        A model exists when its directory holds a checkpoint in either
        format, so native and SB3 models share one ID space.

        Args:
            model_id: Unique model identifier

        Returns:
            True if model exists, False otherwise
        """
        return (
            self.get_checkpoint_path(model_id).exists()
            or self.get_sb3_checkpoint_path(model_id).exists()
        )

    def _write_metadata(self, metadata: ModelMetadata) -> None:
        """Replace a model's metadata file whole, creating its directory."""
        self.get_model_dir(metadata.model_id).mkdir(parents=True, exist_ok=True)
        replace_text(
            self.get_metadata_path(metadata.model_id),
            json.dumps(metadata.model_dump(mode="json"), indent=2),
        )

    def save_metadata(self, metadata: ModelMetadata) -> None:
        """Save a model's metadata, and add the model to the index.

        The metadata file is written first, so the index on disk never names a
        model without one. This method is thread-safe and uses file locking to prevent
        concurrent writes.

        Args:
            metadata: ModelMetadata to save
        """
        self._write_metadata(metadata)

        with self._lock:
            index = self._read_index()
            if metadata.model_id not in index.models:
                index.models.append(metadata.model_id)
                self._write_index(index)

    def load_metadata(self, model_id: str) -> ModelMetadata | None:
        """Load metadata for a specific model.

        Args:
            model_id: Unique model identifier

        Returns:
            ModelMetadata if found, None otherwise
        """
        try:
            text = read_text(self.get_metadata_path(model_id))
        except FileNotFoundError:
            return None
        return ModelMetadata.model_validate(json.loads(text))

    def list_all_metadata(self) -> list[ModelMetadata]:
        """List the metadata of every model the index names.

        Reads the index and each model's metadata file. Takes no lock, which
        would write a file: every write replaces its file whole. The index on
        disk never names a model without its metadata file, but a listing that
        overlaps a delete can find one gone. A listed model whose metadata file
        is missing or cannot be read is logged and left out.

        Returns:
            List of ModelMetadata for all registered models
        """
        listed = []
        for model_id in self._read_index().models:
            try:
                metadata = self.load_metadata(model_id)
            except ValueError as e:
                # One log line per model; a pydantic error spans several lines
                logger.warning(
                    "Model '%s' of %s has an unreadable %s; left out: %s",
                    model_id,
                    self.registry_path,
                    self.METADATA_FILENAME,
                    " ".join(str(e).split()),
                )
                continue
            if metadata is None:
                logger.warning(
                    "Model '%s' is in the index of %s but has no %s; left out",
                    model_id,
                    self.registry_path,
                    self.METADATA_FILENAME,
                )
                continue
            listed.append(metadata)
        return listed

    def delete_model(self, model_id: str) -> bool:
        """Delete a model from the registry.

        This method is thread-safe. It takes the model out of the index before
        it removes the model's files, so the index on disk never names a model
        without them.

        Args:
            model_id: Unique model identifier

        Returns:
            True if model was deleted, False if not found
        """
        model_dir = self.get_model_dir(model_id)
        if not model_dir.exists():
            return False

        with self._lock:
            index = self._read_index()
            if model_id in index.models:
                index.models.remove(model_id)
                self._write_index(index)
            shutil.rmtree(model_dir)

        return True

    def get_next_generation(self) -> int:
        """Get the next available generation number.

        Above every indexed model and every model directory on disk: a process
        killed between writing a model and indexing it leaves a directory with
        no entry, whose number must not be picked again.

        Returns:
            Next generation number (0 only if no model is indexed and no model
            directory exists)
        """
        with self._lock:
            names = list(self._read_index().models)
            if self._models_dir.is_dir():
                names += [path.name for path in self._models_dir.iterdir()]

        taken = [
            int(match[1])
            for name in names
            if (match := self.MODEL_DIR_PATTERN.fullmatch(name))
        ]
        return max(taken, default=-1) + 1

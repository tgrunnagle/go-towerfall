"""Unit tests for the model registry."""

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from stable_baselines3 import PPO

from bot.training.registry import (
    LegacyModelError,
    ModelAlreadyExistsError,
    ModelFormat,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
    ModelSpaceMismatchError,
    NetworkArchitecture,
    RegistryIndex,
    StorageBackend,
    TrainingMetrics,
    storage_backend,
)
from tests.unit.fixed_spaces_env import (
    GAME_ACTION_DIMS,
    GAME_OBSERVATION_SIZE,
    OLD_SPACES,
    FixedSpacesEnv,
)
from tests.unit.multi_choice_env import MultiChoiceTargetEnv

LEGACY_REGISTRY = Path(__file__).parent / "fixtures" / "legacy_registry"
"""A registry written before the SB3 format: two native entries, no weights."""

# Fixtures


@pytest.fixture
def sample_metrics() -> TrainingMetrics:
    """Create sample training metrics for testing."""
    return TrainingMetrics(
        total_episodes=1000,
        total_timesteps=100000,
        average_reward=50.0,
        average_episode_length=500.0,
        win_rate=0.6,
        average_kills=2.5,
        average_deaths=1.5,
        kills_deaths_ratio=1.67,
    )


@pytest.fixture
def sample_hyperparams() -> dict:
    """Create sample hyperparameters for testing."""
    return {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "clip_range": 0.2,
        "n_epochs": 10,
    }


@pytest.fixture(scope="module")
def sb3_model() -> PPO:
    """A small untrained SB3 PPO model."""
    return PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")


@pytest.fixture
def temp_registry_path():
    """Create a temporary directory for registry storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "registry"


@pytest.fixture
def registry(temp_registry_path: Path) -> ModelRegistry:
    """Create a ModelRegistry with temporary storage."""
    return ModelRegistry(temp_registry_path)


# TrainingMetrics Tests


class TestTrainingMetrics:
    """Tests for TrainingMetrics Pydantic model."""

    def test_create_valid_metrics(self, sample_metrics: TrainingMetrics):
        """Test creating valid training metrics."""
        assert sample_metrics.total_episodes == 1000
        assert sample_metrics.total_timesteps == 100000
        assert sample_metrics.average_reward == 50.0
        assert sample_metrics.kills_deaths_ratio == 1.67

    def test_metrics_validation_negative_episodes(self):
        """Test that negative episodes are rejected."""
        with pytest.raises(ValueError):
            TrainingMetrics(
                total_episodes=-1,
                total_timesteps=100000,
                average_reward=50.0,
                average_episode_length=500.0,
                win_rate=0.6,
                average_kills=2.5,
                average_deaths=1.5,
                kills_deaths_ratio=1.67,
            )

    def test_metrics_validation_win_rate_range(self):
        """Test that win_rate must be between 0 and 1."""
        with pytest.raises(ValueError):
            TrainingMetrics(
                total_episodes=100,
                total_timesteps=10000,
                average_reward=50.0,
                average_episode_length=500.0,
                win_rate=1.5,  # Invalid: > 1.0
                average_kills=2.5,
                average_deaths=1.5,
                kills_deaths_ratio=1.67,
            )

    def test_metrics_frozen(self, sample_metrics: TrainingMetrics):
        """Test that metrics are immutable."""
        with pytest.raises(Exception):  # Pydantic frozen model raises ValidationError
            sample_metrics.total_episodes = 999  # ty: ignore[invalid-assignment]


class TestNetworkArchitecture:
    """Tests for NetworkArchitecture Pydantic model."""

    def test_create_valid_architecture(self):
        """Test creating valid network architecture."""
        arch = NetworkArchitecture(
            observation_size=114,
            action_size=27,
            hidden_size=256,
            actor_hidden=128,
            critic_hidden=128,
        )
        assert arch.observation_size == 114
        assert arch.action_size == 27

    def test_architecture_validation_positive_values(self):
        """Test that dimensions must be positive."""
        with pytest.raises(ValueError):
            NetworkArchitecture(
                observation_size=0,  # Invalid: must be > 0
                action_size=27,
            )


class TestModelMetadata:
    """Tests for ModelMetadata Pydantic model."""

    def test_create_full_metadata(self, sample_metrics: TrainingMetrics):
        """Test creating full model metadata."""
        arch = NetworkArchitecture(
            observation_size=114, action_size=27, hidden_size=256
        )
        metadata = ModelMetadata(
            model_id="ppo_gen_000",
            generation=0,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=3600.0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters={"learning_rate": 3e-4},
            architecture=arch,
            checkpoint_path="models/ppo_gen_000/model.pt",
            notes="First generation model",
        )
        assert metadata.model_id == "ppo_gen_000"
        assert metadata.generation == 0
        assert metadata.opponent_model_id is None
        assert metadata.notes == "First generation model"

    def test_metadata_serialization(self, sample_metrics: TrainingMetrics):
        """Test metadata serialization to dict."""
        arch = NetworkArchitecture(observation_size=114, action_size=27)
        metadata = ModelMetadata(
            model_id="ppo_gen_001",
            generation=1,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=7200.0,
            opponent_model_id="ppo_gen_000",
            training_metrics=sample_metrics,
            hyperparameters={},
            architecture=arch,
            checkpoint_path="models/ppo_gen_001/model.pt",
        )

        data = metadata.model_dump(mode="json")
        assert data["model_id"] == "ppo_gen_001"
        assert data["generation"] == 1
        assert isinstance(data["created_at"], str)  # ISO format string

        # Round-trip test
        restored = ModelMetadata.model_validate(data)
        assert restored.model_id == metadata.model_id
        assert (
            restored.training_metrics.kills_deaths_ratio
            == sample_metrics.kills_deaths_ratio
        )

    @pytest.mark.parametrize(
        ("decision_ticks", "valid"),
        [(0, False), (1, True), (4, True), (12, True), (50, True), (51, False)],
    )
    def test_decision_ticks_bounds(
        self,
        sample_metrics: TrainingMetrics,
        temp_registry_path: Path,
        decision_ticks: int,
        valid: bool,
    ) -> None:
        """AC1.2 of #412: a decision interval of 0 or 51 ticks is refused when the
        metadata loads, from a dict and from a registry's metadata.json."""
        data = _native_metadata("ppo_gen_000", sample_metrics).model_dump(mode="json")
        data["decision_ticks"] = decision_ticks
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        path = backend.get_metadata_path("ppo_gen_000")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data))
        registry = ModelRegistry(temp_registry_path)

        if valid:
            metadata = ModelMetadata.model_validate(data)
            assert metadata.decision_ticks == decision_ticks
            assert metadata.decision_interval_ms == 20 * decision_ticks
            assert registry.get_metadata("ppo_gen_000") == metadata
        else:
            with pytest.raises(ValidationError, match="decision_ticks"):
                ModelMetadata.model_validate(data)
            with pytest.raises(ValidationError, match="decision_ticks"):
                registry.get_metadata("ppo_gen_000")


# StorageBackend Tests


class TestStorageBackend:
    """Tests for StorageBackend class."""

    def test_initialize_creates_directories(self, temp_registry_path: Path):
        """Test that initialize creates required directories."""
        backend = StorageBackend(temp_registry_path)
        backend.initialize()

        assert temp_registry_path.exists()
        assert (temp_registry_path / "models").exists()
        assert (temp_registry_path / "index.yaml").exists()

    def test_model_exists_false_for_new_model(self, temp_registry_path: Path):
        """Test model_exists returns False for non-existent model."""
        backend = StorageBackend(temp_registry_path)
        backend.initialize()

        assert not backend.model_exists("ppo_gen_000")

    def test_get_next_generation_empty_registry(self, temp_registry_path: Path):
        """Test next generation is 0 for empty registry."""
        backend = StorageBackend(temp_registry_path)
        backend.initialize()

        assert backend.get_next_generation() == 0


def _native_metadata(
    model_id: str, metrics: TrainingMetrics, generation: int = 0
) -> ModelMetadata:
    """The metadata of a native entry, which needs no weights to save."""
    return ModelMetadata(
        model_id=model_id,
        generation=generation,
        created_at=datetime.now(timezone.utc),
        training_duration_seconds=3600.0,
        training_metrics=metrics,
        hyperparameters={},
        architecture=NetworkArchitecture(observation_size=114, action_size=27),
        checkpoint_path=f"models/{model_id}/model.pt",
    )


class TestRegistryIndex:
    """The index names the registry's models; their metadata is only in its files."""

    def test_create_empty_index(self):
        assert RegistryIndex().models == []

    def test_index_holds_only_ids(
        self, temp_registry_path: Path, sample_metrics: TrainingMetrics
    ):
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        for generation in (0, 1):
            model_id = f"ppo_gen_00{generation}"
            backend.save_metadata(
                _native_metadata(model_id, sample_metrics, generation)
            )

        text = (temp_registry_path / "index.yaml").read_text(encoding="utf-8")
        assert text.startswith("# ")
        assert yaml.safe_load(text) == {"models": ["ppo_gen_000", "ppo_gen_001"]}
        assert not (temp_registry_path / "index.json").exists()
        assert [m.model_id for m in backend.list_all_metadata()] == [
            "ppo_gen_000",
            "ppo_gen_001",
        ]

    def test_saving_again_changes_only_the_metadata_file(
        self, temp_registry_path: Path, sample_metrics: TrainingMetrics
    ):
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        metadata = _native_metadata("ppo_gen_000", sample_metrics)
        backend.save_metadata(metadata)
        backend.save_metadata(metadata.model_copy(update={"notes": "changed"}))

        assert backend._read_index().models == ["ppo_gen_000"]
        [listed] = backend.list_all_metadata()
        assert listed.notes == "changed"

    def test_delete_takes_the_model_out_of_the_index(
        self, temp_registry_path: Path, sample_metrics: TrainingMetrics
    ):
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_000", sample_metrics))

        assert backend.delete_model("ppo_gen_000")
        assert backend._read_index().models == []
        assert not backend.get_model_dir("ppo_gen_000").exists()

    def test_listed_model_without_metadata_is_left_out(
        self,
        temp_registry_path: Path,
        sample_metrics: TrainingMetrics,
        caplog: pytest.LogCaptureFixture,
    ):
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_000", sample_metrics))
        backend.save_metadata(_native_metadata("ppo_gen_001", sample_metrics, 1))
        backend.get_metadata_path("ppo_gen_000").unlink()

        assert [m.model_id for m in backend.list_all_metadata()] == ["ppo_gen_001"]
        assert "ppo_gen_000" in caplog.text

    def test_unreadable_metadata_is_left_out(
        self,
        temp_registry_path: Path,
        sample_metrics: TrainingMetrics,
        caplog: pytest.LogCaptureFixture,
    ):
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_000", sample_metrics))
        backend.save_metadata(_native_metadata("ppo_gen_001", sample_metrics, 1))
        backend.get_metadata_path("ppo_gen_000").write_text("{", encoding="utf-8")

        assert [m.model_id for m in backend.list_all_metadata()] == ["ppo_gen_001"]
        assert "ppo_gen_000" in caplog.text

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "no 'models' list"),
            ("# only a comment\n", "no 'models' list"),
            ("model: []\n", "no 'models' list"),
            ("models:\n- ppo_gen_000\n- ppo_gen_000\n", "more than once"),
        ],
    )
    def test_damaged_index_is_refused(
        self, temp_registry_path: Path, text: str, message: str
    ):
        """Not read as an empty registry, which the next write would make it."""
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        (temp_registry_path / "index.yaml").write_text(text, encoding="utf-8")

        with pytest.raises(ValueError, match=message):
            backend.list_all_metadata()

    def test_unlisted_model_directory_is_not_listed(
        self, temp_registry_path: Path, sample_metrics: TrainingMetrics
    ):
        """A directory the index does not name is not part of the registry."""
        backend = StorageBackend(temp_registry_path)
        backend.initialize()
        backend._write_metadata(_native_metadata("ppo_gen_000", sample_metrics))

        assert backend.list_all_metadata() == []
        assert backend.get_next_generation() == 1


class TestLegacyIndex:
    """A registry written with index.json reads as it is and converts on its first write."""

    @pytest.fixture
    def legacy_path(self, tmp_path: Path) -> Path:
        path = tmp_path / "registry"
        shutil.copytree(LEGACY_REGISTRY, path)
        return path

    def test_reads_without_writing(self, legacy_path: Path):
        backend = StorageBackend(legacy_path)
        backend.initialize()

        assert StorageBackend.holds_registry(legacy_path)
        assert not (legacy_path / "index.yaml").exists()
        assert [m.model_id for m in backend.list_all_metadata()] == [
            "ppo_gen_000",
            "ppo_gen_001",
        ]
        assert backend.get_next_generation() == 2

    def test_first_write_converts_it(
        self, legacy_path: Path, sample_metrics: TrainingMetrics
    ):
        backend = StorageBackend(legacy_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_002", sample_metrics, 2))

        assert not (legacy_path / "index.json").exists()
        index = yaml.safe_load((legacy_path / "index.yaml").read_text("utf-8"))
        assert index == {"models": ["ppo_gen_000", "ppo_gen_001", "ppo_gen_002"]}
        assert [m.model_id for m in backend.list_all_metadata()] == [
            "ppo_gen_000",
            "ppo_gen_001",
            "ppo_gen_002",
        ]

    def test_conversion_keeps_metadata_only_the_old_index_had(
        self, legacy_path: Path, sample_metrics: TrainingMetrics
    ):
        metadata_path = legacy_path / "models" / "ppo_gen_001" / "metadata.json"
        metadata_path.unlink()
        backend = StorageBackend(legacy_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_002", sample_metrics, 2))

        assert metadata_path.is_file()
        assert backend.load_metadata("ppo_gen_001") is not None

    def test_conversion_keeps_an_existing_metadata_file(
        self, legacy_path: Path, sample_metrics: TrainingMetrics
    ):
        """The model's own file wins over the old index's copy."""
        metadata_path = legacy_path / "models" / "ppo_gen_001" / "metadata.json"
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        data["notes"] = "newer than the index"
        metadata_path.write_text(json.dumps(data), encoding="utf-8")
        backend = StorageBackend(legacy_path)
        backend.initialize()
        backend.save_metadata(_native_metadata("ppo_gen_002", sample_metrics, 2))

        loaded = backend.load_metadata("ppo_gen_001")
        assert loaded is not None
        assert loaded.notes == "newer than the index"

    def test_delete_as_first_write_converts_it(self, legacy_path: Path):
        backend = StorageBackend(legacy_path)
        backend.initialize()
        assert backend.delete_model("ppo_gen_000")

        assert not (legacy_path / "index.json").exists()
        assert backend._read_index().models == ["ppo_gen_001"]

    def test_index_yaml_wins_over_a_leftover_index_json(
        self, legacy_path: Path, sample_metrics: TrainingMetrics
    ):
        """A conversion that could not remove index.json; the next write does."""
        (legacy_path / "index.yaml").write_text(
            "models:\n- ppo_gen_001\n", encoding="utf-8"
        )
        backend = StorageBackend(legacy_path)
        backend.initialize()
        assert [m.model_id for m in backend.list_all_metadata()] == ["ppo_gen_001"]

        backend.save_metadata(_native_metadata("ppo_gen_002", sample_metrics, 2))
        assert not (legacy_path / "index.json").exists()
        assert backend._read_index().models == ["ppo_gen_001", "ppo_gen_002"]

    def test_index_json_that_cannot_be_removed_is_left_for_the_next_write(
        self,
        legacy_path: Path,
        sample_metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        """As on Windows while another process has it open."""

        def busy(path: Path) -> None:
            raise PermissionError(f"in use: {path}")

        backend = StorageBackend(legacy_path)
        backend.initialize()
        with monkeypatch.context() as patch:
            patch.setattr(storage_backend, "remove_file", busy)
            backend.save_metadata(_native_metadata("ppo_gen_002", sample_metrics, 2))

        assert (legacy_path / "index.json").exists()
        assert "index.json" in caplog.text
        assert [m.model_id for m in backend.list_all_metadata()] == [
            "ppo_gen_000",
            "ppo_gen_001",
            "ppo_gen_002",
        ]
        backend.delete_model("ppo_gen_002")
        assert not (legacy_path / "index.json").exists()

    def test_reader_racing_the_conversion_finds_index_yaml(
        self, legacy_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """index.yaml written and index.json removed between a reader's two reads."""
        backend = StorageBackend(legacy_path)
        backend.initialize()
        real_read_text = storage_backend.read_text

        def convert_after_first_read(path: Path) -> str:
            if path.name == "index.yaml" and not (legacy_path / "index.yaml").exists():
                (legacy_path / "index.yaml").write_text(
                    "models:\n- ppo_gen_000\n- ppo_gen_001\n", encoding="utf-8"
                )
                (legacy_path / "index.json").unlink()
                raise FileNotFoundError(path)
            return real_read_text(path)

        monkeypatch.setattr(storage_backend, "read_text", convert_after_first_read)
        assert backend._read_index().models == ["ppo_gen_000", "ppo_gen_001"]

    def test_empty_directory_holds_no_registry(self, tmp_path: Path):
        assert not StorageBackend.holds_registry(tmp_path)


# ModelRegistry Tests


class TestModelRegistry:
    """Tests for ModelRegistry class."""

    def test_registry_initialization(self, registry: ModelRegistry):
        """Test registry initializes correctly."""
        assert registry.registry_path.exists()

    @pytest.mark.parametrize(("observation_size", "action_dims"), OLD_SPACES)
    def test_space_mismatch_rejected_on_load(
        self,
        registry: ModelRegistry,
        sample_metrics: TrainingMetrics,
        observation_size: int,
        action_dims: list[int],
    ) -> None:
        """AC5.1: a model with the old spaces is refused, naming it and both shapes."""
        env = FixedSpacesEnv(observation_size, action_dims)
        model_id = registry.register_sb3_model(
            model=PPO("MlpPolicy", env, device="cpu"),
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters={},
            training_duration_seconds=1.0,
        )

        # With an env to continue training on, the error is the same one.
        for attached in (None, FixedSpacesEnv()):
            with pytest.raises(ModelSpaceMismatchError) as excinfo:
                registry.get_sb3_model(model_id, env=attached, device="cpu")
            message = str(excinfo.value)
            assert f"'{model_id}'" in message
            assert (
                f"observation size {observation_size} "
                f"(expected {GAME_OBSERVATION_SIZE})" in message
            )
            assert f"action dims {action_dims} (expected {GAME_ACTION_DIMS})" in message

    @pytest.mark.parametrize("decision_ticks", [0, 51])
    def test_register_refuses_out_of_range_decision_ticks(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        decision_ticks: int,
    ) -> None:
        """#412: registering at 0 or 51 decision ticks raises and writes nothing."""
        with pytest.raises(ValidationError, match="decision_ticks"):
            registry.register_sb3_model(
                model=sb3_model,
                opponent_model_id=None,
                training_metrics=sample_metrics,
                hyperparameters={},
                training_duration_seconds=1.0,
                decision_ticks=decision_ticks,
            )

        assert registry.list_models() == []
        assert list((registry.registry_path / "models").iterdir()) == []
        assert registry.get_next_generation() == 0

    def test_register_model_duplicate_raises_error(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test registering duplicate model raises error."""
        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )

        with pytest.raises(ModelAlreadyExistsError):
            registry.register_sb3_model(
                model=sb3_model,
                generation=0,  # Same generation
                opponent_model_id=None,
                training_metrics=sample_metrics,
                hyperparameters=sample_hyperparams,
                training_duration_seconds=3600.0,
            )

    def test_list_models(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test listing all models."""
        # Register two models
        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )
        registry.register_sb3_model(
            model=sb3_model,
            generation=1,
            opponent_model_id="ppo_gen_000",
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=7200.0,
        )

        models = registry.list_models()
        assert len(models) == 2
        assert models[0].generation == 0  # Sorted by generation
        assert models[1].generation == 1

    def test_is_better_than(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_hyperparams: dict,
    ):
        """Test comparing two models."""
        weak_metrics = TrainingMetrics(
            total_episodes=1000,
            total_timesteps=100000,
            average_reward=30.0,
            average_episode_length=400.0,
            win_rate=0.4,
            average_kills=1.0,
            average_deaths=2.0,
            kills_deaths_ratio=0.5,
        )
        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=weak_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )

        strong_metrics = TrainingMetrics(
            total_episodes=2000,
            total_timesteps=200000,
            average_reward=80.0,
            average_episode_length=600.0,
            win_rate=0.9,
            average_kills=4.0,
            average_deaths=1.0,
            kills_deaths_ratio=4.0,
        )
        registry.register_sb3_model(
            model=sb3_model,
            generation=1,
            opponent_model_id="ppo_gen_000",
            training_metrics=strong_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=7200.0,
        )

        assert registry.is_better_than("ppo_gen_001", "ppo_gen_000") is True
        assert registry.is_better_than("ppo_gen_000", "ppo_gen_001") is False

    def test_is_better_than_model_not_found(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test is_better_than raises error for non-existent model."""
        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )

        with pytest.raises(ModelNotFoundError):
            registry.is_better_than("ppo_gen_000", "nonexistent")

    def test_delete_model(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test deleting a model."""
        model_id = registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )

        assert registry.delete_model(model_id) is True

        # Verify model is gone
        with pytest.raises(ModelNotFoundError):
            registry.get_metadata(model_id)

        # Delete non-existent model returns False
        assert registry.delete_model("nonexistent") is False

    def test_get_next_generation(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test getting the next generation number."""
        assert registry.get_next_generation() == 0

        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
        )

        assert registry.get_next_generation() == 1

        registry.register_sb3_model(
            model=sb3_model,
            generation=1,
            opponent_model_id="ppo_gen_000",
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=7200.0,
        )

        assert registry.get_next_generation() == 2

    def test_get_metadata_without_loading_weights(
        self,
        registry: ModelRegistry,
        sb3_model: PPO,
        sample_metrics: TrainingMetrics,
        sample_hyperparams: dict,
    ):
        """Test getting metadata without loading full model."""
        registry.register_sb3_model(
            model=sb3_model,
            generation=0,
            opponent_model_id=None,
            training_metrics=sample_metrics,
            hyperparameters=sample_hyperparams,
            training_duration_seconds=3600.0,
            notes="Test model",
        )

        metadata = registry.get_metadata("ppo_gen_000")
        assert metadata.model_id == "ppo_gen_000"
        assert metadata.notes == "Test model"

    def test_native_entry_lists_but_does_not_load(self, tmp_path: Path) -> None:
        """AC4.2: a native entry lists through `bot model list` and refuses to load."""
        from typer.testing import CliRunner

        from bot.cli.main import app

        registry_path = tmp_path / "registry"
        shutil.copytree(LEGACY_REGISTRY, registry_path)
        registry = ModelRegistry(registry_path)

        listed = registry.list_models()
        assert [m.model_id for m in listed] == ["ppo_gen_000", "ppo_gen_001"]
        assert all(m.format == ModelFormat.NATIVE for m in listed)

        result = CliRunner().invoke(
            app, ["model", "list", "--registry", str(registry_path)]
        )
        assert result.exit_code == 0, result.stdout
        assert "ppo_gen_000" in result.stdout
        assert "native" in result.stdout

        with pytest.raises(LegacyModelError) as excinfo:
            registry.get_sb3_model("ppo_gen_000")
        assert "ppo_gen_000" in str(excinfo.value)
        assert "predates the SB3 format" in str(excinfo.value)


class TestModelIdGeneration:
    """Tests for model ID generation."""

    def test_model_id_format(self, registry: ModelRegistry):
        """Test model ID format."""
        assert registry._generate_model_id(0) == "ppo_gen_000"
        assert registry._generate_model_id(1) == "ppo_gen_001"
        assert registry._generate_model_id(10) == "ppo_gen_010"
        assert registry._generate_model_id(100) == "ppo_gen_100"
        assert registry._generate_model_id(999) == "ppo_gen_999"

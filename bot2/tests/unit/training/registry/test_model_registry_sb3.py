"""Unit tests for storing and loading SB3 models in the model registry."""

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO

from bot.agent.network import ActorCriticNetwork
from bot.agent.serialization import save_model
from bot.training.registry import (
    LegacyModelError,
    ModelAlreadyExistsError,
    ModelFormat,
    ModelNotFoundError,
    ModelRegistry,
    TrainingMetrics,
)
from tests.unit.multi_choice_env import MultiChoiceTargetEnv
from tests.unit.native_registry_entry import add_native_entry

LEGACY_REGISTRY = Path(__file__).parent / "fixtures" / "legacy_registry"
"""Registry metadata written by the registry before the `format` field existed.

Weights are ignored by git (`*.pt`), so the test writes each entry's
checkpoint at the path its metadata names before reading the registry.
"""

GAME_ACTION_DIMS = [3, 2, 2, 2, 16]
GAME_OBSERVATION_SIZE = 64


class _FixedSpacesEnv(gym.Env[np.ndarray, np.ndarray]):
    """An env with the game's planned spaces, used only to build a PPO."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(GAME_OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(GAME_ACTION_DIMS)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(GAME_OBSERVATION_SIZE, dtype=np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros(GAME_OBSERVATION_SIZE, dtype=np.float32), 0.0, True, False, {}


@pytest.fixture
def metrics() -> TrainingMetrics:
    return TrainingMetrics(
        total_episodes=10,
        total_timesteps=2048,
        average_reward=1.0,
        average_episode_length=32.0,
        win_rate=0.5,
        average_kills=1.0,
        average_deaths=1.0,
        kills_deaths_ratio=1.0,
    )


@pytest.fixture
def registry() -> Iterator[ModelRegistry]:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield ModelRegistry(Path(tmpdir) / "registry")


def _register_sb3(
    registry: ModelRegistry,
    model: PPO,
    generation: int,
    metrics: TrainingMetrics,
) -> str:
    return registry.register_sb3_model(
        model=model,
        generation=generation,
        opponent_model_id=None,
        training_metrics=metrics,
        hyperparameters={"n_steps": model.n_steps},
        training_duration_seconds=1.0,
    )


def _register_native(
    registry: ModelRegistry, generation: int, metrics: TrainingMetrics
) -> str:
    return registry.register_model(
        model=ActorCriticNetwork(
            observation_size=8, action_size=4, hidden_size=16, actor_hidden=8
        ),
        generation=generation,
        opponent_model_id=None,
        training_metrics=metrics,
        hyperparameters={},
        training_duration_seconds=1.0,
    )


class TestModelRegistrySb3:
    """The registry stores and loads SB3 models beside native ones."""

    def test_round_trip(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A registered SB3 PPO loads back with the same predictions and spaces."""
        model = PPO("MlpPolicy", _FixedSpacesEnv(), seed=0, device="cpu")
        obs = np.linspace(-1.0, 1.0, GAME_OBSERVATION_SIZE, dtype=np.float32)
        expected, _ = model.predict(obs, deterministic=True)

        model_id = _register_sb3(registry, model, 0, metrics)
        loaded, metadata = registry.get_sb3_model(model_id, device="cpu")
        actual, _ = loaded.predict(obs, deterministic=True)

        np.testing.assert_array_equal(actual, expected)
        assert metadata.model_id == model_id
        assert metadata.format == ModelFormat.SB3
        assert metadata.architecture.action_dims == GAME_ACTION_DIMS
        assert metadata.architecture.action_size == 25
        assert metadata.architecture.observation_size == GAME_OBSERVATION_SIZE
        assert metadata.checkpoint_path == f"models/{model_id}/model.zip"
        assert (registry.registry_path / metadata.checkpoint_path).is_file()
        assert registry.get_metadata(model_id) == metadata

    def test_legacy_metadata_is_native(self) -> None:
        """A registry written before this change lists as native and loads."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry"
            shutil.copytree(LEGACY_REGISTRY, path)
            index_text = (path / "index.json").read_text(encoding="utf-8")
            assert '"format"' not in index_text
            assert '"action_dims"' not in index_text

            registry = ModelRegistry(path)
            listed = registry.list_models()
            for meta in listed:
                arch = meta.architecture
                save_model(
                    network=ActorCriticNetwork(
                        observation_size=arch.observation_size,
                        action_size=arch.action_size,
                        hidden_size=arch.hidden_size,
                        actor_hidden=arch.actor_hidden,
                        critic_hidden=arch.critic_hidden,
                    ),
                    path=path / meta.checkpoint_path,
                    version=meta.model_id,
                )

            assert [m.model_id for m in listed] == ["ppo_gen_000", "ppo_gen_001"]
            assert all(m.format == ModelFormat.NATIVE for m in listed)
            assert all(m.architecture.action_dims is None for m in listed)

            network, metadata = registry.get_model("ppo_gen_001")
            assert isinstance(network, ActorCriticNetwork)
            assert network.action_size == 4
            assert metadata.format == ModelFormat.NATIVE

    def test_native_loader_refuses_sb3(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """The native loader refuses an SB3 entry, naming the ID and the format."""
        sb3_id = _register_sb3(
            registry, PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"), 1, metrics
        )

        with pytest.raises(ValueError) as sb3_as_native:
            registry.get_model(sb3_id)
        assert sb3_id in str(sb3_as_native.value)
        assert "sb3" in str(sb3_as_native.value)

    def test_sb3_loader_refuses_native(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Loading a native entry says it predates the SB3 format."""
        native_id = add_native_entry(registry, 0, metrics)

        with pytest.raises(LegacyModelError) as native_as_sb3:
            registry.get_sb3_model(native_id)
        assert native_id in str(native_as_sb3.value)
        assert "predates the SB3 format" in str(native_as_sb3.value)

    def test_generations_shared_across_formats(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Native and SB3 models share generation numbering and ID collisions."""
        native_id = add_native_entry(registry, registry.get_next_generation(), metrics)
        sb3_model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        sb3_id = _register_sb3(
            registry, sb3_model, registry.get_next_generation(), metrics
        )

        listed = registry.list_models()
        assert [(m.model_id, m.generation, m.format) for m in listed] == [
            (native_id, 0, ModelFormat.NATIVE),
            (sb3_id, 1, ModelFormat.SB3),
        ]
        assert registry.get_next_generation() == 2

        with pytest.raises(ModelAlreadyExistsError):
            _register_sb3(registry, sb3_model, 0, metrics)
        with pytest.raises(ModelAlreadyExistsError):
            _register_sb3(registry, sb3_model, 1, metrics)

    def test_loaded_model_continues_training(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A loaded SB3 model given an env keeps training from its step count."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), seed=0, device="cpu")
        model.learn(total_timesteps=2048)
        assert model.num_timesteps == 2048

        model_id = _register_sb3(registry, model, 0, metrics)
        loaded, _ = registry.get_sb3_model(
            model_id, env=MultiChoiceTargetEnv(), device="cpu"
        )
        loaded.learn(total_timesteps=2048, reset_num_timesteps=False)

        assert loaded.num_timesteps == 4096

    def test_discrete_action_space_is_one_dim(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A Discrete action space is recorded as a single action component."""
        model = PPO("MlpPolicy", "CartPole-v1", device="cpu")

        model_id = _register_sb3(registry, model, 0, metrics)
        architecture = registry.get_metadata(model_id).architecture

        assert architecture.action_dims == [2]
        assert architecture.action_size == 2
        assert architecture.observation_size == 4

    def test_unsupported_action_space_raises(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A PPO whose action space has no discrete dims is refused, not stored."""
        model = PPO("MlpPolicy", "Pendulum-v1", device="cpu")

        with pytest.raises(ValueError, match="action space"):
            _register_sb3(registry, model, 0, metrics)
        assert registry.list_models() == []
        assert registry.get_next_generation() == 0

    @pytest.mark.parametrize(
        ("observation_space", "action_space", "message"),
        [
            pytest.param(
                spaces.Dict({"x": spaces.Box(0.0, 1.0, shape=(4,))}),
                spaces.MultiDiscrete([3, 2]),
                "observation space",
                id="dict-observation",
            ),
            pytest.param(
                spaces.Box(0.0, 1.0, shape=(4,)),
                spaces.MultiDiscrete(np.array([[3, 2], [2, 2]])),
                "multi-dimensional MultiDiscrete",
                id="2d-multi-discrete",
            ),
        ],
    )
    def test_unsupported_spaces_raise(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        message: str,
    ) -> None:
        """Spaces the metadata cannot describe are refused before any write."""
        saved: list[Path] = []
        model = SimpleNamespace(
            observation_space=observation_space,
            action_space=action_space,
            n_steps=2048,
            save=saved.append,
        )

        with pytest.raises(ValueError, match=message):
            _register_sb3(registry, cast(PPO, model), 0, metrics)
        assert saved == []
        assert registry.list_models() == []
        assert not registry._backend.get_model_dir("ppo_gen_000").exists()

    def test_failed_write_leaves_generation_free(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A registration that fails after the archive is written cleans up."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        archive = registry._backend.get_sb3_checkpoint_path("ppo_gen_000")

        def fail_after_archive(_metadata: object) -> None:
            assert archive.is_file()
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(registry._backend, "save_metadata", fail_after_archive)
            with pytest.raises(OSError, match="disk full"):
                _register_sb3(registry, model, 0, metrics)

        assert not archive.parent.exists()
        assert registry.list_models() == []

        model_id = _register_sb3(registry, model, 0, metrics)
        assert registry.get_metadata(model_id).format == ModelFormat.SB3

    def test_native_only_loaders_skip_sb3_entries(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Best/latest loaders pick among native entries; metadata sees all."""
        native_id = _register_native(registry, 0, metrics)
        sb3_id = _register_sb3(
            registry,
            PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"),
            1,
            metrics.model_copy(update={"kills_deaths_ratio": 5.0}),
        )

        best = registry.get_best_model()
        latest = registry.get_latest_model()
        assert best is not None and latest is not None
        assert isinstance(best[0], ActorCriticNetwork)
        assert best[1].model_id == native_id
        assert latest[1].model_id == native_id

        best_any = registry.get_best_metadata()
        latest_any = registry.get_latest_metadata()
        assert best_any is not None and best_any.model_id == sb3_id
        assert latest_any is not None and latest_any.model_id == sb3_id
        best_sb3 = registry.get_best_metadata(ModelFormat.SB3)
        assert best_sb3 is not None and best_sb3.model_id == sb3_id

    def test_native_only_loaders_empty_without_native(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """With only SB3 entries the native loaders find nothing."""
        _register_sb3(
            registry, PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"), 0, metrics
        )

        assert registry.get_best_model() is None
        assert registry.get_latest_model() is None
        assert registry.get_best_metadata(ModelFormat.NATIVE) is None

    def test_native_loaders_refuse_sb3_by_id(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Loading an SB3 entry by ID or generation as native names it."""
        sb3_id = _register_sb3(
            registry, PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"), 0, metrics
        )

        with pytest.raises(ValueError, match=f"{sb3_id}.*sb3"):
            registry.get_checkpoint_data(sb3_id)
        with pytest.raises(ValueError, match=f"{sb3_id}.*sb3"):
            registry.get_model_by_generation(0)

    def test_get_sb3_model_unknown_id(self, registry: ModelRegistry) -> None:
        """An unknown ID raises ModelNotFoundError, not a format error."""
        with pytest.raises(ModelNotFoundError, match="ppo_gen_042"):
            registry.get_sb3_model("ppo_gen_042")

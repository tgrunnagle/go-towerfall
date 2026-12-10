"""Unit tests for storing and loading SB3 models in the model registry."""

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO

from bot.agent.network import ActorCriticNetwork
from bot.agent.serialization import save_model
from bot.training.registry import (
    ModelAlreadyExistsError,
    ModelFormat,
    ModelRegistry,
    TrainingMetrics,
)
from tests.unit.multi_choice_env import MultiChoiceTargetEnv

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

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(GAME_OBSERVATION_SIZE, dtype=np.float32), {}

    def step(self, action):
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
        assert metadata.format == "sb3"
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

    def test_format_mismatch_raises(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Each loader refuses the other format, naming the ID and the format."""
        native_id = _register_native(registry, 0, metrics)
        sb3_id = _register_sb3(
            registry, PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"), 1, metrics
        )

        with pytest.raises(ValueError) as sb3_as_native:
            registry.get_model(sb3_id)
        assert sb3_id in str(sb3_as_native.value)
        assert "sb3" in str(sb3_as_native.value)

        with pytest.raises(ValueError) as native_as_sb3:
            registry.get_sb3_model(native_id)
        assert native_id in str(native_as_sb3.value)
        assert "native" in str(native_as_sb3.value)

    def test_generations_shared_across_formats(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Native and SB3 models share generation numbering and ID collisions."""
        native_id = _register_native(registry, registry.get_next_generation(), metrics)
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
            _register_native(registry, 1, metrics)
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

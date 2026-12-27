"""Unit tests for PPO configuration system.

Tests cover:
- Default configuration values
- Field validation with appropriate constraints
- YAML serialization and deserialization roundtrip
- Invalid value rejection
- Edge cases and boundary conditions
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from bot.config import (
    NetworkConfig,
    PPOConfig,
    PPOCoreConfig,
    TrainingConfig,
)
from tests.unit.fixed_spaces_env import FixedSpacesEnv


class TestPPOCoreConfig:
    """Tests for PPOCoreConfig validation."""

    def test_default_values(self) -> None:
        """Test that default config has expected values."""
        config = PPOCoreConfig()
        assert config.learning_rate == 3e-4
        assert config.clip_range == 0.2
        assert config.clip_range_vf is None
        assert config.n_epochs == 10
        assert config.batch_size == 64
        assert config.n_steps == 2048
        assert config.gamma == 0.99
        assert config.gae_lambda == 0.95
        assert config.ent_coef == 0.01
        assert config.vf_coef == 0.5
        assert config.max_grad_norm == 0.5

    def test_learning_rate_must_be_positive(self) -> None:
        """Test that learning_rate must be positive."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(learning_rate=-0.001)
        with pytest.raises(ValidationError):
            PPOCoreConfig(learning_rate=0)

    def test_clip_range_bounds(self) -> None:
        """Test clip_range must be in (0, 1]."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(clip_range=-0.1)
        with pytest.raises(ValidationError):
            PPOCoreConfig(clip_range=0)
        with pytest.raises(ValidationError):
            PPOCoreConfig(clip_range=1.5)
        # Edge case: exactly 1.0 should be valid
        config = PPOCoreConfig(clip_range=1.0)
        assert config.clip_range == 1.0

    def test_clip_range_vf_optional(self) -> None:
        """Test clip_range_vf can be None or non-negative."""
        config = PPOCoreConfig(clip_range_vf=None)
        assert config.clip_range_vf is None
        config = PPOCoreConfig(clip_range_vf=0.0)
        assert config.clip_range_vf == 0.0
        config = PPOCoreConfig(clip_range_vf=0.5)
        assert config.clip_range_vf == 0.5
        with pytest.raises(ValidationError):
            PPOCoreConfig(clip_range_vf=-0.1)

    def test_n_epochs_must_be_positive(self) -> None:
        """Test n_epochs must be at least 1."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(n_epochs=0)
        config = PPOCoreConfig(n_epochs=1)
        assert config.n_epochs == 1

    def test_gamma_bounds(self) -> None:
        """Test gamma must be in [0, 1]."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(gamma=-0.1)
        with pytest.raises(ValidationError):
            PPOCoreConfig(gamma=1.5)
        # Boundary values should work
        config = PPOCoreConfig(gamma=0.0)
        assert config.gamma == 0.0
        config = PPOCoreConfig(gamma=1.0)
        assert config.gamma == 1.0

    def test_gae_lambda_bounds(self) -> None:
        """Test gae_lambda must be in [0, 1]."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(gae_lambda=-0.1)
        with pytest.raises(ValidationError):
            PPOCoreConfig(gae_lambda=1.5)
        config = PPOCoreConfig(gae_lambda=0.0)
        assert config.gae_lambda == 0.0
        config = PPOCoreConfig(gae_lambda=1.0)
        assert config.gae_lambda == 1.0

    def test_coefficients_must_be_non_negative(self) -> None:
        """Test that loss coefficients must be >= 0."""
        with pytest.raises(ValidationError):
            PPOCoreConfig(ent_coef=-0.01)
        with pytest.raises(ValidationError):
            PPOCoreConfig(vf_coef=-0.5)
        with pytest.raises(ValidationError):
            PPOCoreConfig(max_grad_norm=-0.1)
        # Zero should be valid
        config = PPOCoreConfig(ent_coef=0.0, vf_coef=0.0, max_grad_norm=0.0)
        assert config.ent_coef == 0.0
        assert config.vf_coef == 0.0
        assert config.max_grad_norm == 0.0

    def test_config_is_frozen(self) -> None:
        """Test that config is immutable after creation."""
        config = PPOCoreConfig()
        with pytest.raises(ValidationError):
            config.learning_rate = 0.001  # ty: ignore[invalid-assignment]


class TestNetworkConfig:
    """Tests for NetworkConfig validation."""

    def test_default_values(self) -> None:
        """Test that default config has expected values."""
        config = NetworkConfig()
        assert config.hidden_sizes == [64, 64]
        assert config.activation == "tanh"
        assert config.ortho_init is True

    def test_hidden_sizes_must_have_at_least_one_layer(self) -> None:
        """Test hidden_sizes requires at least one element."""
        with pytest.raises(ValidationError):
            NetworkConfig(hidden_sizes=[])
        config = NetworkConfig(hidden_sizes=[32])
        assert config.hidden_sizes == [32]

    def test_activation_must_be_valid(self) -> None:
        """Test activation must be tanh, relu, or elu."""
        for valid_act in ["tanh", "relu", "elu"]:
            config = NetworkConfig(activation=valid_act)  # type: ignore[arg-type]
            assert config.activation == valid_act
        with pytest.raises(ValidationError):
            NetworkConfig(activation="invalid")  # ty: ignore[invalid-argument-type]

    def test_custom_hidden_sizes(self) -> None:
        """Test custom hidden layer sizes."""
        config = NetworkConfig(hidden_sizes=[128, 64, 32])
        assert config.hidden_sizes == [128, 64, 32]

    def test_config_is_frozen(self) -> None:
        """Test that config is immutable after creation."""
        config = NetworkConfig()
        with pytest.raises(ValidationError):
            config.activation = "relu"  # ty: ignore[invalid-assignment]

    @pytest.mark.parametrize("activation", ["tanh", "elu", None])
    def test_slots_needs_relu(self, activation: str | None) -> None:
        """An activation other than relu is refused, the default tanh included."""
        values = {"kind": "slots"} | ({"activation": activation} if activation else {})
        with pytest.raises(ValidationError, match="activation: kind slots needs relu"):
            NetworkConfig.model_validate(values)
        assert NetworkConfig(kind="slots", activation="relu").kind == "slots"


class TestTrainingConfig:
    """Tests for TrainingConfig validation."""

    def test_default_values(self) -> None:
        """Test that default config has expected values."""
        config = TrainingConfig()
        assert config.device == "cpu"
        assert config.normalize_advantage is True
        assert config.target_kl is None

    def test_device_must_be_valid(self) -> None:
        """Test device must be cpu, cuda, or auto."""
        for valid_device in ["cpu", "cuda", "auto"]:
            config = TrainingConfig(device=valid_device)  # type: ignore[arg-type]
            assert config.device == valid_device
        with pytest.raises(ValidationError):
            TrainingConfig(device="gpu")  # ty: ignore[invalid-argument-type]

    def test_target_kl_optional_and_positive(self) -> None:
        """Test target_kl must be positive if set."""
        config = TrainingConfig(target_kl=None)
        assert config.target_kl is None
        config = TrainingConfig(target_kl=0.01)
        assert config.target_kl == 0.01
        with pytest.raises(ValidationError):
            TrainingConfig(target_kl=0)
        with pytest.raises(ValidationError):
            TrainingConfig(target_kl=-0.01)

    def test_config_is_frozen(self) -> None:
        """Test that config is immutable after creation."""
        config = TrainingConfig()
        with pytest.raises(ValidationError):
            config.device = "cpu"  # ty: ignore[invalid-assignment]


class TestPPOConfig:
    """Tests for the complete PPOConfig."""

    def test_default_config(self) -> None:
        """Test that default config is valid."""
        config = PPOConfig()
        assert config.core.learning_rate == 3e-4
        assert config.core.clip_range == 0.2
        assert config.network.hidden_sizes == [64, 64]
        assert config.training.device == "cpu"

    def test_nested_config_customization(self) -> None:
        """Test customizing nested configurations."""
        config = PPOConfig(
            core=PPOCoreConfig(learning_rate=1e-3, n_epochs=5),
            network=NetworkConfig(hidden_sizes=[128, 128]),
            training=TrainingConfig(target_kl=0.02),
        )
        assert config.core.learning_rate == 1e-3
        assert config.core.n_epochs == 5
        assert config.network.hidden_sizes == [128, 128]
        assert config.training.target_kl == 0.02

    def test_config_is_frozen(self) -> None:
        """Test that config is immutable after creation."""
        config = PPOConfig()
        with pytest.raises(ValidationError):
            config.core = PPOCoreConfig()  # ty: ignore[invalid-assignment]

    def test_yaml_roundtrip(self, tmp_path: Path) -> None:
        """Test save/load from YAML maintains values."""
        config = PPOConfig(
            core=PPOCoreConfig(learning_rate=1e-3, gamma=0.95),
            network=NetworkConfig(hidden_sizes=[128, 64], activation="relu"),
            training=TrainingConfig(device="cpu", normalize_advantage=False),
        )
        yaml_path = tmp_path / "config.yaml"
        config.to_yaml(str(yaml_path))
        loaded = PPOConfig.from_yaml(str(yaml_path))
        assert config == loaded

    def test_yaml_roundtrip_defaults(self, tmp_path: Path) -> None:
        """Test that default config survives roundtrip."""
        config = PPOConfig()
        yaml_path = tmp_path / "default_config.yaml"
        config.to_yaml(str(yaml_path))
        loaded = PPOConfig.from_yaml(str(yaml_path))
        assert config == loaded

    def test_from_yaml_with_partial_config(self, tmp_path: Path) -> None:
        """Test loading YAML with only some values specified."""
        yaml_content = """
core:
  learning_rate: 0.001
network:
  activation: relu
"""
        yaml_path = tmp_path / "partial.yaml"
        yaml_path.write_text(yaml_content)
        config = PPOConfig.from_yaml(str(yaml_path))
        # Specified values
        assert config.core.learning_rate == 0.001
        assert config.network.activation == "relu"
        # Default values
        assert config.core.clip_range == 0.2
        assert config.network.hidden_sizes == [64, 64]
        assert config.training.device == "cpu"

    def test_from_yaml_empty_file(self, tmp_path: Path) -> None:
        """Test loading empty YAML file returns defaults."""
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("")
        config = PPOConfig.from_yaml(str(yaml_path))
        assert config == PPOConfig()

    def test_from_yaml_file_not_found(self) -> None:
        """Test loading non-existent YAML raises error."""
        with pytest.raises(FileNotFoundError):
            PPOConfig.from_yaml("/nonexistent/path/config.yaml")

    def test_from_yaml_invalid_values(self, tmp_path: Path) -> None:
        """Test that invalid values in YAML raise ValidationError."""
        yaml_content = """
core:
  learning_rate: -0.001
"""
        yaml_path = tmp_path / "invalid.yaml"
        yaml_path.write_text(yaml_content)
        with pytest.raises(ValidationError):
            PPOConfig.from_yaml(str(yaml_path))

    def test_model_dump(self) -> None:
        """Test that config can be dumped to dict."""
        config = PPOConfig()
        data = config.model_dump()
        assert isinstance(data, dict)
        assert "core" in data
        assert "network" in data
        assert "training" in data
        assert "logging" not in data
        assert data["core"]["learning_rate"] == 3e-4

    @pytest.mark.parametrize(
        "yaml_content",
        [
            "network:\n  share_features: true\n",
            "training:\n  total_timesteps: 1000\n",
            "training:\n  seed: 1\n",
            "logging:\n  log_interval: 10\n",
            "num_steps: 2048\n",
        ],
    )
    def test_fields_without_sb3_equivalent_are_rejected(
        self, tmp_path: Path, yaml_content: str
    ) -> None:
        """Removed fields and unknown keys fail instead of being ignored."""
        yaml_path = tmp_path / "removed.yaml"
        yaml_path.write_text(yaml_content)
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            PPOConfig.from_yaml(str(yaml_path))

    def test_network_kind_default(self) -> None:
        """AC1.5 of #507: a config without `kind` builds an `mlp`."""
        import torch

        network = {"hidden_sizes": [256, 256], "activation": "tanh"}
        config = PPOConfig.model_validate({"network": network})
        assert config.network.kind == "mlp"
        kwargs = config.to_sb3_kwargs()
        assert kwargs["policy_kwargs"] == {
            "net_arch": [256, 256],
            "activation_fn": torch.nn.Tanh,
            "ortho_init": True,
        }

    def test_shipped_models_have_their_recorded_network(self) -> None:
        """The shipped models load, and the network their metadata names is theirs."""
        from stable_baselines3 import PPO

        from bot.training.lineups.trainer import COMMITTED_REGISTRY_DIR
        from bot.training.registry import ModelRegistry

        shipped = ModelRegistry(COMMITTED_REGISTRY_DIR)
        models = shipped.list_models()
        assert len(models) == 3
        for entry in models:
            config = PPOConfig.model_validate(
                {"network": entry.hyperparameters["network"]}
            )
            built = PPO("MlpPolicy", FixedSpacesEnv(), **config.to_sb3_kwargs())
            model, _ = shipped.get_sb3_model(entry.model_id, device="cpu")
            assert str(model.policy) == str(built.policy)
            built.policy.load_state_dict(model.policy.state_dict())

    @pytest.mark.parametrize("kind", ["mlp", "slots"])
    def test_model_hyperparameters_name_the_network(self, kind: str) -> None:
        """`model_hyperparameters` is the inverse of `to_sb3_kwargs`, the kind
        included."""
        from stable_baselines3 import PPO

        from bot.config.ppo_config import model_hyperparameters

        config = PPOConfig.model_validate(
            {"network": {"kind": kind, "hidden_sizes": [8], "activation": "relu"}}
        )
        model = PPO("MlpPolicy", FixedSpacesEnv(), **config.to_sb3_kwargs())
        assert model_hyperparameters(model, "cpu") == config.model_dump()


class TestToSb3Kwargs:
    """Every field maps to an argument of SB3's PPO."""

    def test_maps_every_field(self) -> None:
        import torch.nn as nn

        config = PPOConfig(
            core=PPOCoreConfig(
                learning_rate=1e-3,
                clip_range=0.3,
                clip_range_vf=0.4,
                n_epochs=3,
                batch_size=32,
                n_steps=128,
                gamma=0.9,
                gae_lambda=0.8,
                ent_coef=0.02,
                vf_coef=0.7,
                max_grad_norm=1.5,
            ),
            network=NetworkConfig(
                hidden_sizes=[32, 16], activation="relu", ortho_init=False
            ),
            training=TrainingConfig(
                device="cpu", normalize_advantage=False, target_kl=0.05
            ),
        )
        assert config.to_sb3_kwargs() == {
            "learning_rate": 1e-3,
            "n_steps": 128,
            "batch_size": 32,
            "n_epochs": 3,
            "gamma": 0.9,
            "gae_lambda": 0.8,
            "clip_range": 0.3,
            "clip_range_vf": 0.4,
            "normalize_advantage": False,
            "ent_coef": 0.02,
            "vf_coef": 0.7,
            "max_grad_norm": 1.5,
            "target_kl": 0.05,
            "device": "cpu",
            "policy_kwargs": {
                "net_arch": [32, 16],
                "activation_fn": nn.ReLU,
                "ortho_init": False,
            },
        }

    def test_builds_an_sb3_ppo(self) -> None:
        import gymnasium as gym
        from stable_baselines3 import PPO

        kwargs = PPOConfig(
            core=PPOCoreConfig(n_steps=64, batch_size=32)
        ).to_sb3_kwargs()
        kwargs["device"] = "cpu"
        model = PPO("MlpPolicy", gym.make("CartPole-v1"), **kwargs)
        assert model.n_steps == 64
        assert model.batch_size == 32

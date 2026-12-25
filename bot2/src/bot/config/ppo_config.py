"""PPO hyperparameter configuration with Pydantic validation.

This module provides type-safe configuration classes for Stable-Baselines3's
PPO, with support for YAML file loading and sensible defaults based on PPO
best practices. Every field maps to an SB3 argument (see `to_sb3_kwargs`);
unknown keys are rejected rather than ignored.
"""

from typing import TYPE_CHECKING, Any, Literal

import torch.nn as nn
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from stable_baselines3 import PPO

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
}
"""The torch activation class for each `NetworkConfig.activation` value."""


class PPOCoreConfig(BaseModel):
    """Core PPO algorithm hyperparameters.

    These parameters control the fundamental PPO optimization process,
    including clipping, learning rate, and loss coefficients.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    learning_rate: float = Field(
        3e-4,
        gt=0,
        description="Learning rate for Adam optimizer",
    )
    clip_range: float = Field(
        0.2,
        gt=0,
        le=1.0,
        description="PPO clipping parameter (epsilon)",
    )
    clip_range_vf: float | None = Field(
        None,
        ge=0,
        description="Value function clipping range (None = no clipping)",
    )
    n_epochs: int = Field(
        10,
        ge=1,
        description="Number of epochs per PPO update",
    )
    batch_size: int = Field(
        64,
        ge=1,
        description="Minibatch size for training",
    )
    n_steps: int = Field(
        2048,
        ge=1,
        description="Number of steps to collect per rollout",
    )
    gamma: float = Field(
        0.99,
        ge=0,
        le=1.0,
        description="Discount factor for rewards",
    )
    gae_lambda: float = Field(
        0.95,
        ge=0,
        le=1.0,
        description="GAE lambda for advantage estimation",
    )
    ent_coef: float = Field(
        0.01,
        ge=0,
        description="Entropy coefficient for exploration",
    )
    vf_coef: float = Field(
        0.5,
        ge=0,
        description="Value function loss coefficient",
    )
    max_grad_norm: float = Field(
        0.5,
        ge=0,
        description="Maximum gradient norm for clipping",
    )


class NetworkConfig(BaseModel):
    """Neural network architecture configuration.

    These parameters define the structure of SB3's MlpPolicy: what its separate
    policy and value networks start with, their hidden layer sizes and their
    activation function.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["mlp", "slots"] = Field(
        "mlp",
        description="mlp: the hidden layers read the observation; slots: they read "
        "the slot network's encoders (bot.slot_network), which need relu",
    )
    hidden_sizes: list[int] = Field(
        default=[64, 64],
        min_length=1,
        description="Hidden layer sizes for policy/value networks",
    )
    activation: Literal["tanh", "relu", "elu"] = Field(
        "tanh",
        description="Activation function for hidden layers",
    )
    ortho_init: bool = Field(
        True,
        description="Use orthogonal weight initialization",
    )

    @model_validator(mode="after")
    def _check_activation(self) -> "NetworkConfig":
        if self.kind == "slots" and self.activation != "relu":
            raise ValueError(
                f"activation: kind slots needs relu, as its encoders use, got "
                f"{self.activation}"
            )
        return self

    def policy_kwargs(self) -> dict[str, Any]:
        """The `policy_kwargs` that make SB3's MlpPolicy this network."""
        kwargs: dict[str, Any] = {
            "net_arch": list(self.hidden_sizes),
            "activation_fn": ACTIVATIONS[self.activation],
            "ortho_init": self.ortho_init,
        }
        if self.kind == "slots":
            # Imported here, as it imports Stable-Baselines3
            from bot.slot_network import SlotExtractor

            kwargs["features_extractor_class"] = SlotExtractor
            # The actor and the critic each have encoders of their own.
            kwargs["share_features_extractor"] = False
        return kwargs


class TrainingConfig(BaseModel):
    """Training loop configuration.

    These parameters control device selection, advantage normalization and
    early stopping. Total timesteps and the seed belong to the orchestrator
    configuration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Literal["cpu", "cuda", "auto"] = Field(
        "cpu",
        description="Device for computation (auto selects cuda if available)",
    )
    normalize_advantage: bool = Field(
        True,
        description="Normalize advantages per minibatch",
    )
    target_kl: float | None = Field(
        None,
        gt=0,
        description="Target KL divergence for early stopping (None = disabled)",
    )


class PPOConfig(BaseModel):
    """Complete PPO configuration.

    This is the main configuration class that combines all PPO-related
    settings into a single, validated configuration object. Logging,
    checkpointing, total timesteps and the seed are set on the
    orchestrator configuration.

    The configuration can be:
    - Instantiated with defaults: `PPOConfig()`
    - Loaded from YAML: `PPOConfig.from_yaml("config.yaml")`
    - Saved to YAML: `config.to_yaml("config.yaml")`

    All nested configurations are frozen (immutable) for thread safety.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    core: PPOCoreConfig = Field(
        default_factory=PPOCoreConfig,
        description="Core PPO algorithm hyperparameters",
    )
    network: NetworkConfig = Field(
        default_factory=NetworkConfig,
        description="Neural network architecture configuration",
    )
    training: TrainingConfig = Field(
        default_factory=TrainingConfig,
        description="Training loop configuration",
    )

    @classmethod
    def from_yaml(cls, path: str) -> "PPOConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A validated PPOConfig instance.

        Raises:
            FileNotFoundError: If the configuration file doesn't exist.
            ValidationError: If the configuration is invalid.
        """
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data or {})

    def to_sb3_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for `stable_baselines3.PPO`, one per field."""
        core = self.core
        return {
            "learning_rate": core.learning_rate,
            "n_steps": core.n_steps,
            "batch_size": core.batch_size,
            "n_epochs": core.n_epochs,
            "gamma": core.gamma,
            "gae_lambda": core.gae_lambda,
            "clip_range": core.clip_range,
            "clip_range_vf": core.clip_range_vf,
            "normalize_advantage": self.training.normalize_advantage,
            "ent_coef": core.ent_coef,
            "vf_coef": core.vf_coef,
            "max_grad_norm": core.max_grad_norm,
            "target_kl": self.training.target_kl,
            "device": self.training.device,
            "policy_kwargs": self.network.policy_kwargs(),
        }

    def to_yaml(self, path: str) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Path where the YAML file will be saved.
        """
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(),
                f,
                default_flow_style=False,
                sort_keys=False,
            )


def model_hyperparameters(model: "PPO", device: str) -> dict[str, Any]:
    """The hyperparameters a PPO model trains with, in `PPOConfig`'s shape.

    The inverse of `PPOConfig.to_sb3_kwargs`. A model loaded from a
    checkpoint keeps the checkpoint's hyperparameters, which can differ from
    the configuration it is resumed with. The result is not validated, so a
    checkpoint with values `PPOConfig` would reject can still be described.

    Args:
        model: The model to describe
        device: The configured device ("auto" is not recoverable from a model)
    """

    def constant(value: Any) -> Any:
        # SB3 turns clip ranges (and may turn rates) into schedules.
        return float(value(1.0)) if callable(value) else value

    from bot.slot_network import SlotExtractor

    policy_kwargs = model.policy_kwargs or {}
    activation = policy_kwargs.get("activation_fn", nn.Tanh)
    names = {cls: name for name, cls in ACTIVATIONS.items()}
    return {
        "core": {
            "learning_rate": constant(model.learning_rate),
            "n_steps": model.n_steps,
            "batch_size": model.batch_size,
            "n_epochs": model.n_epochs,
            "gamma": model.gamma,
            "gae_lambda": model.gae_lambda,
            "clip_range": constant(model.clip_range),
            "clip_range_vf": constant(model.clip_range_vf),
            "ent_coef": model.ent_coef,
            "vf_coef": model.vf_coef,
            "max_grad_norm": model.max_grad_norm,
        },
        "network": {
            "kind": (
                "slots"
                if policy_kwargs.get("features_extractor_class") is SlotExtractor
                else "mlp"
            ),
            "hidden_sizes": policy_kwargs.get("net_arch", [64, 64]),
            "activation": names.get(activation, activation.__name__),
            "ortho_init": policy_kwargs.get("ortho_init", True),
        },
        "training": {
            "device": device,
            "normalize_advantage": model.normalize_advantage,
            "target_kl": model.target_kl,
        },
    }

"""Unit tests for the numpy copy of a policy that lineup workers play (issue #388).

Tests cover:
- Its logits, against the SB3 policy's, for a two-layer tanh network, a deeper relu
  network and a slot network
- The actions it samples, against the softmax of those logits
- Every activation an SB3 network may have
"""

from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from bot.config.ppo_config import ACTIVATIONS, NetworkConfig
from bot.controls import CONTROL_DIMS
from bot.observation.egocentric import (
    DEFAULT_EGOCENTRIC_CONFIG,
    EgocentricObservationBuilder,
)
from bot.training.lineups.numpy_policy import (
    ACTIVATION_FUNCTIONS,
    NumpyPolicy,
    export_weights,
)
from tests.unit.fixed_spaces_env import FixedSpacesEnv

SAMPLES = 20_000


def sb3_logits(model: PPO, observations: np.ndarray) -> np.ndarray:
    """The action layer's output of an SB3 policy."""
    policy = model.policy
    with torch.no_grad():
        features = policy.pi_features_extractor(torch.as_tensor(observations))
        latent = policy.mlp_extractor.forward_actor(features)
        return policy.action_net(latent).numpy()


def chi_squared_p(counts: np.ndarray, probabilities: np.ndarray) -> float:
    """The p-value of Pearson's chi-squared test of counts against probabilities.

    Categories expected fewer than 5 times are pooled, as the test needs.
    """
    expected = probabilities * counts.sum()
    keep = expected >= 5
    observed = np.append(counts[keep], counts[~keep].sum())
    expected = np.append(expected[keep], expected[~keep].sum())
    if expected[-1] == 0:
        observed, expected = observed[:-1], expected[:-1]
    statistic = float(((observed - expected) ** 2 / expected).sum())
    dof = len(observed) - 1
    if dof == 0:
        return 1.0
    return float(
        torch.special.gammaincc(
            torch.tensor(dof / 2, dtype=torch.float64),
            torch.tensor(statistic / 2, dtype=torch.float64),
        )
    )


@pytest.fixture
def observations() -> np.ndarray:
    shape = EgocentricObservationBuilder().observation_space().shape
    assert shape is not None
    rng = np.random.default_rng(0)
    values = rng.uniform(-1, 1, (16, *shape)).astype(np.float32)
    # In the second half, slots are present or empty (all zeros), as in a game: the
    # last observation has none, and those before it some of each kind.
    sections = DEFAULT_EGOCENTRIC_CONFIG.sections(values[8:])
    for slots in (sections.players, sections.arrows, sections.items):
        present = rng.random(slots.shape[:2]) < 0.5
        present[-1] = False
        slots[..., 0] = 1.0
        slots[~present] = 0.0
    return values


def two_layer_tanh_model() -> PPO:
    """A network of two tanh layers, 256 and 128 wide."""
    return PPO(
        "MlpPolicy",
        FixedSpacesEnv(),
        seed=2,
        device="cpu",
        n_steps=8,
        batch_size=8,
        policy_kwargs={"net_arch": [256, 128], "activation_fn": nn.Tanh},
    )


def deep_relu_model() -> PPO:
    return PPO(
        "MlpPolicy",
        FixedSpacesEnv(),
        seed=1,
        device="cpu",
        n_steps=8,
        batch_size=8,
        policy_kwargs={"net_arch": [64, 32, 16], "activation_fn": nn.ReLU},
    )


def slot_model() -> PPO:
    network = NetworkConfig(kind="slots", hidden_sizes=[64, 32], activation="relu")
    return PPO(
        "MlpPolicy",
        FixedSpacesEnv(),
        seed=3,
        device="cpu",
        n_steps=8,
        batch_size=8,
        policy_kwargs=network.policy_kwargs(),
    )


MODELS = {
    "two_layer_tanh": two_layer_tanh_model,
    "deep_relu": deep_relu_model,
    "slots": slot_model,
}


class TestNumpyPolicy:
    @pytest.mark.parametrize("model_name", list(MODELS))
    def test_matches_the_sb3_policy(
        self, model_name: str, observations: np.ndarray
    ) -> None:
        """AC2.1 of #388 and AC1.2 of #507: equal logits, on random observations and
        ones with empty slots, and samples that follow their softmax."""
        model = MODELS[model_name]()
        # A new network's biases are 0 and its action layer is close to 0, which would
        # hide a difference in the biases, or in the layers before the action layer.
        generator = torch.Generator().manual_seed(4)
        with torch.no_grad():
            next(model.policy.action_net.parameters()).mul_(100)
            for parameter in model.policy.parameters():
                noise = torch.randn(parameter.shape, generator=generator)
                parameter.add_(0.05 * noise)
        # A fixed seed: a correct sampler still fails each test 1% of the time.
        policy = NumpyPolicy(export_weights(model.policy), CONTROL_DIMS, seed=2)

        logits = policy.logits(observations)
        expected = sb3_logits(model, observations)
        assert np.abs(expected).max() > 0.5
        np.testing.assert_allclose(logits, expected, rtol=0, atol=1e-4)

        # The same observation many times: each control's samples follow the
        # softmax of its logits.
        samples, _ = policy.predict(np.repeat(observations[:1], SAMPLES, axis=0))
        parts = np.split(logits[0], np.cumsum(CONTROL_DIMS)[:-1])
        for control, part in enumerate(parts):
            probabilities = np.exp(part - part.max())
            probabilities /= probabilities.sum()
            counts = np.bincount(samples[:, control], minlength=CONTROL_DIMS[control])
            assert chi_squared_p(counts, probabilities) > 0.01, control

        greedy, _ = policy.predict(observations, deterministic=True)
        np.testing.assert_array_equal(
            greedy, model.predict(observations, deterministic=True)[0]
        )

    @pytest.mark.parametrize("activation", list(ACTIVATIONS))
    def test_every_activation(self, activation: str, observations: np.ndarray) -> None:
        assert set(ACTIVATION_FUNCTIONS) == set(ACTIVATIONS)
        model = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            seed=2,
            device="cpu",
            n_steps=8,
            batch_size=8,
            policy_kwargs={
                "net_arch": [32, 32],
                "activation_fn": ACTIVATIONS[activation],
            },
        )
        weights = export_weights(model.policy)
        assert weights.activation == activation
        assert len(weights.layers) == 3
        policy = NumpyPolicy(weights, CONTROL_DIMS, seed=0)
        np.testing.assert_allclose(
            policy.logits(observations), sb3_logits(model, observations), atol=1e-5
        )

    def test_same_seed_samples_the_same(self, observations: np.ndarray) -> None:
        weights = export_weights(deep_relu_model().policy)
        a = NumpyPolicy(weights, CONTROL_DIMS, seed=[1, 2]).predict(observations)[0]
        b = NumpyPolicy(weights, CONTROL_DIMS, seed=[1, 2]).predict(observations)[0]
        np.testing.assert_array_equal(a, b)
        assert weights.digest() == export_weights(deep_relu_model().policy).digest()

    def test_digest_covers_the_encoders(self) -> None:
        model = slot_model()
        before = export_weights(model.policy).digest()
        with torch.no_grad():
            model.policy.pi_features_extractor.get_parameter("items.0.bias").add_(1)
        assert export_weights(model.policy).digest() != before

    def test_refuses_another_features_extractor(self) -> None:
        class Other(BaseFeaturesExtractor):
            def __init__(self, observation_space: Any) -> None:
                super().__init__(
                    observation_space, DEFAULT_EGOCENTRIC_CONFIG.total_size
                )

            def forward(self, observations: torch.Tensor) -> torch.Tensor:
                return observations

        model = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            device="cpu",
            n_steps=8,
            batch_size=8,
            policy_kwargs={"features_extractor_class": Other},
        )
        with pytest.raises(ValueError, match="features extractor Other"):
            export_weights(model.policy)

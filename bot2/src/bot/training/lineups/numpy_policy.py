"""Frozen policies in numpy, so that a worker process needs no torch.

`export_weights` copies an SB3 `MlpPolicy`'s actor (its hidden layers, of any
sizes, and its action layer) and the name of its activation. `NumpyPolicy` runs
that copy and samples actions from it as the SB3 policy does: each control's
action is drawn from the softmax of that control's logits.

This module imports no torch: `export_weights` only reads the tensors of the policy
it is given.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


ACTIVATION_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "elu": _elu,
}
"""The numpy function of each `NetworkConfig.activation` value (`ACTIVATIONS`)."""


@dataclass(frozen=True)
class PolicyWeights:
    """An SB3 policy's actor, as numpy arrays.

    Attributes:
        activation: The hidden layers' activation, a key of ACTIVATION_FUNCTIONS
        layers: (weight, bias) of each hidden layer, then of the action layer
    """

    activation: str
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def digest(self) -> str:
        """A hash of the weights, which tells two copies of them apart."""
        import hashlib

        hasher = hashlib.sha256(self.activation.encode())
        for weight, bias in self.layers:
            hasher.update(np.ascontiguousarray(weight).tobytes())
            hasher.update(np.ascontiguousarray(bias).tobytes())
        return hasher.hexdigest()


def export_weights(policy: Any) -> PolicyWeights:
    """Copy an SB3 `MlpPolicy`'s actor and the name of its activation.

    Raises:
        ValueError: If the activation is not one of ACTIVATION_FUNCTIONS
    """
    activation = getattr(policy.activation_fn, "__name__", "").lower()
    if activation not in ACTIVATION_FUNCTIONS:
        raise ValueError(
            f"Cannot copy a policy with activation {policy.activation_fn!r}: choose "
            f"one of {', '.join(ACTIVATION_FUNCTIONS)}"
        )
    linear = [
        module
        for module in policy.mlp_extractor.policy_net
        if hasattr(module, "weight") and hasattr(module, "bias")
    ]
    layers = tuple(
        (
            layer.weight.detach().cpu().numpy().copy(),
            layer.bias.detach().cpu().numpy().copy(),
        )
        for layer in [*linear, policy.action_net]
    )
    return PolicyWeights(activation, layers)


class NumpyPolicy:
    """A frozen copy of an SB3 policy's actor, sampling its actions with numpy."""

    def __init__(
        self,
        weights: PolicyWeights,
        action_dims: Sequence[int],
        seed: int | Sequence[int],
    ) -> None:
        """Initialize the policy.

        Args:
            weights: The actor's weights
            action_dims: The number of actions of each control
            seed: Seed of the sampled actions
        """
        self._layers = weights.layers
        self._activation = ACTIVATION_FUNCTIONS[weights.activation]
        self._splits = np.cumsum(action_dims)[:-1]
        self._rng = np.random.default_rng(seed)

    def logits(self, observations: np.ndarray) -> np.ndarray:
        """The action layer's output for a batch of observations."""
        x = np.asarray(observations, dtype=np.float32)
        for weight, bias in self._layers[:-1]:
            x = self._activation(x @ weight.T + bias)
        weight, bias = self._layers[-1]
        return x @ weight.T + bias

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        """The actions for a batch of observations, as an SB3 policy returns them."""
        scores = self.logits(observation)
        if not deterministic:
            # The largest of the logits plus Gumbel noise is a categorical sample.
            scores = scores + self._rng.gumbel(size=scores.shape)
        parts = np.split(scores, self._splits, axis=1)
        return np.stack([part.argmax(axis=1) for part in parts], axis=1), None

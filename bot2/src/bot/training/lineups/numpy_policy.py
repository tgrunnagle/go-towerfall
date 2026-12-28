"""Frozen policies in numpy, so that a worker process needs no torch.

`export_weights` copies an SB3 `MlpPolicy`'s actor (its hidden layers, of any
sizes, and its action layer) and the name of its activation, and for a slot network
(`bot.slot_network`) the encoders before them. `NumpyPolicy` runs that copy and
samples actions from it as the SB3 policy does: each control's action is drawn from
the softmax of that control's logits.

This module imports no torch: `export_weights`, which only the parent process
calls, imports the slot network's class when it runs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bot.observation.egocentric import DEFAULT_EGOCENTRIC_CONFIG

Layer = tuple[np.ndarray, np.ndarray]
"""A layer's weight and bias."""


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


ACTIVATION_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "elu": _elu,
}
"""The numpy function of each `NetworkConfig.activation` value (`ACTIVATIONS`)."""


@dataclass(frozen=True)
class SlotWeights:
    """The encoders of a slot network's actor, as numpy arrays.

    Attributes:
        players: The layers each player slot goes through
        arrows: The layers each arrow slot goes through
        items: The layers each item slot goes through
        convolutions: The layers over the two map patches; a weight is (channels out,
            channels in, height, width)
        strides: Each convolution's stride
        patches: The layer after the convolutions
        ordered_arrows: The nearest arrows, whose encodings are also kept one by one
    """

    players: tuple[Layer, ...]
    arrows: tuple[Layer, ...]
    items: tuple[Layer, ...]
    convolutions: tuple[Layer, ...]
    strides: tuple[int, ...]
    patches: Layer
    ordered_arrows: int

    def layers(self) -> tuple[Layer, ...]:
        """Every layer, in a fixed order."""
        return (
            *self.players,
            *self.arrows,
            *self.items,
            *self.convolutions,
            self.patches,
        )


@dataclass(frozen=True)
class PolicyWeights:
    """An SB3 policy's actor, as numpy arrays.

    Attributes:
        activation: The hidden layers' activation, a key of ACTIVATION_FUNCTIONS
        layers: (weight, bias) of each hidden layer, then of the action layer
        slots: The encoders before the hidden layers, for a slot network
    """

    activation: str
    layers: tuple[Layer, ...]
    slots: SlotWeights | None = None

    def digest(self) -> str:
        """A hash of the weights, which tells two copies of them apart."""
        import hashlib

        hasher = hashlib.sha256(self.activation.encode())
        encoders = () if self.slots is None else self.slots.layers()
        for weight, bias in (*self.layers, *encoders):
            hasher.update(np.ascontiguousarray(weight).tobytes())
            hasher.update(np.ascontiguousarray(bias).tobytes())
        return hasher.hexdigest()


def export_weights(policy: Any) -> PolicyWeights:
    """Copy an SB3 `MlpPolicy`'s actor, its encoders and the name of its activation.

    Raises:
        ValueError: If the activation is not one of ACTIVATION_FUNCTIONS, or the
            features extractor is neither SB3's own nor the slot network's
    """
    activation = getattr(policy.activation_fn, "__name__", "").lower()
    if activation not in ACTIVATION_FUNCTIONS:
        raise ValueError(
            f"Cannot copy a policy with activation {policy.activation_fn!r}: choose "
            f"one of {', '.join(ACTIVATION_FUNCTIONS)}"
        )
    layers = (*_copy_layers(policy.mlp_extractor.policy_net), _copy(policy.action_net))
    return PolicyWeights(
        activation, layers, _export_slots(policy.pi_features_extractor)
    )


def _copy(layer: Any) -> Layer:
    return (
        layer.weight.detach().cpu().numpy().copy(),
        layer.bias.detach().cpu().numpy().copy(),
    )


def _copy_layers(modules: Any) -> tuple[Layer, ...]:
    """The layers among a sequence of modules, without the activations."""
    return tuple(
        _copy(module)
        for module in modules
        if hasattr(module, "weight") and hasattr(module, "bias")
    )


def _export_slots(extractor: Any) -> SlotWeights | None:
    """A slot network's encoders; None for an extractor without weights."""
    from stable_baselines3.common.torch_layers import FlattenExtractor

    from bot.slot_network import ORDERED_ARROWS, PATCH_STRIDES, SlotExtractor

    if isinstance(extractor, FlattenExtractor):
        return None
    if not isinstance(extractor, SlotExtractor):
        raise ValueError(
            f"Cannot copy a policy with features extractor {type(extractor).__name__}"
        )
    *convolutions, patches = _copy_layers(extractor.patches)
    return SlotWeights(
        players=_copy_layers(extractor.players),
        arrows=_copy_layers(extractor.arrows),
        items=_copy_layers(extractor.items),
        convolutions=tuple(convolutions),
        strides=PATCH_STRIDES,
        patches=patches,
        ordered_arrows=ORDERED_ARROWS,
    )


def _relu_layers(x: np.ndarray, layers: Sequence[Layer]) -> np.ndarray:
    for weight, bias in layers:
        x = np.maximum(x @ weight.T + bias, 0.0)
    return x


def _relu_convolution(x: np.ndarray, layer: Layer, stride: int) -> np.ndarray:
    """A convolution without padding of a (batch, channels, height, width) array, and
    its relu."""
    weight, bias = layer
    # (batch, channels, rows, columns, kernel height, kernel width)
    windows = np.lib.stride_tricks.sliding_window_view(x, weight.shape[2:], axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride].transpose(0, 2, 3, 1, 4, 5)
    rows = windows.reshape(*windows.shape[:3], -1)
    y = np.maximum(rows @ weight.reshape(len(weight), -1).T + bias, 0.0)
    return y.transpose(0, 3, 1, 2)


def _slot_features(observations: np.ndarray, weights: SlotWeights) -> np.ndarray:
    """What `bot.slot_network.SlotExtractor` computes from a batch of observations."""
    sections = DEFAULT_EGOCENTRIC_CONFIG.sections(observations)
    batch = len(observations)

    def encode(slots: np.ndarray, layers: Sequence[Layer]) -> np.ndarray:
        # A slot's first value is its `present`
        return _relu_layers(slots, layers) * slots[..., :1]

    arrows = encode(sections.arrows, weights.arrows)
    patches = sections.patches
    for layer, stride in zip(weights.convolutions, weights.strides, strict=True):
        patches = _relu_convolution(patches, layer, stride)
    return np.concatenate(
        [
            sections.own,
            encode(sections.players, weights.players).reshape(batch, -1),
            arrows[:, : weights.ordered_arrows].reshape(batch, -1),
            arrows.sum(axis=1),
            encode(sections.items, weights.items).sum(axis=1),
            _relu_layers(patches.reshape(batch, -1), [weights.patches]),
        ],
        axis=1,
    )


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
        self._slots = weights.slots
        self._activation = ACTIVATION_FUNCTIONS[weights.activation]
        self._splits = np.cumsum(action_dims)[:-1]
        self._rng = np.random.default_rng(seed)

    def logits(self, observations: np.ndarray) -> np.ndarray:
        """The action layer's output for a batch of observations."""
        x = np.asarray(observations, dtype=np.float32)
        if self._slots is not None:
            x = _slot_features(x, self._slots)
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

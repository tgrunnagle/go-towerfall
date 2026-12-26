"""Unit tests for the slot network (issue #507)."""

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bot.config import NetworkConfig
from bot.observation.egocentric import (
    DEFAULT_EGOCENTRIC_CONFIG,
    EgocentricObservationConfig,
)
from tests.unit.fixed_spaces_env import FixedSpacesEnv

NETWORK = NetworkConfig(kind="slots", hidden_sizes=[256, 256], activation="relu")


@pytest.fixture(scope="module")
def model() -> PPO:
    return PPO(
        "MlpPolicy",
        FixedSpacesEnv(),
        seed=0,
        device="cpu",
        n_steps=8,
        batch_size=8,
        policy_kwargs=NETWORK.policy_kwargs(),
    )


def outputs(model: PPO, observations: np.ndarray) -> np.ndarray:
    """The policy's logits and its value of each observation."""
    with torch.no_grad():
        batch = torch.as_tensor(observations)
        features = model.policy.pi_features_extractor(batch)
        latent = model.policy.mlp_extractor.forward_actor(features)
        logits = model.policy.action_net(latent)
        return torch.cat([logits, model.policy.predict_values(batch)], dim=1).numpy()


@pytest.fixture
def observation() -> np.ndarray:
    """One random observation with every slot present."""
    shape = (1, DEFAULT_EGOCENTRIC_CONFIG.total_size)
    values = np.random.default_rng(1).uniform(-1, 1, shape).astype(np.float32)
    sections = DEFAULT_EGOCENTRIC_CONFIG.sections(values)
    for slots in (sections.players, sections.arrows, sections.items):
        slots[..., 0] = 1.0
    return values


class TestSlotNetwork:
    def test_slots_share_weights(self, model: PPO, observation: np.ndarray) -> None:
        """AC1.3: swapping two arrows beyond the nearest two, or changing the other
        values of an empty slot, leaves the outputs unchanged; the same changes to
        slots that the network does tell apart, or that are present, do not."""
        before = outputs(model, observation)

        def swapped(a: int, b: int) -> np.ndarray:
            values = observation.copy()
            arrows = DEFAULT_EGOCENTRIC_CONFIG.sections(values).arrows
            arrows[:, [a, b]] = arrows[:, [b, a]]
            assert not np.array_equal(values, observation)
            return outputs(model, values)

        for a, b in ((2, 3), (2, 7), (4, 6)):
            np.testing.assert_allclose(swapped(a, b), before, rtol=0, atol=1e-5)
        for a, b in ((0, 1), (1, 2)):
            assert np.abs(swapped(a, b) - before).max() > 1e-3

        for kind in ("players", "arrows", "items"):
            sections = DEFAULT_EGOCENTRIC_CONFIG.sections(observation)
            slot_count = getattr(sections, kind).shape[1]
            for slot in range(slot_count):
                for present in (0.0, 1.0):
                    values = observation.copy()
                    slots = getattr(DEFAULT_EGOCENTRIC_CONFIG.sections(values), kind)
                    slots[:, slot, 0] = present
                    first = outputs(model, values)
                    slots[:, slot, 1:] *= -1
                    difference = np.abs(outputs(model, values) - first).max()
                    if present:
                        assert difference > 1e-3, (kind, slot)
                    else:
                        assert difference == 0, (kind, slot)

    def test_shape(self, model: PPO) -> None:
        """The network of the issue: encoders of 64 and 64, convolutions of 16 and 32
        channels, a layer of 128, then 256 and 256, once for the actor and once for
        the critic."""
        policy = model.policy
        assert policy.pi_features_extractor is not policy.vf_features_extractor
        for extractor in (policy.pi_features_extractor, policy.vf_features_extractor):
            shapes = {
                name: tuple(p.shape)
                for name, p in extractor.named_parameters()
                if name.endswith("weight")
            }
            assert shapes == {
                "players.0.weight": (64, 27),
                "players.2.weight": (64, 64),
                "arrows.0.weight": (64, 22),
                "arrows.2.weight": (64, 64),
                "items.0.weight": (64, 20),
                "items.2.weight": (64, 64),
                "patches.0.weight": (16, 2, 3, 3),
                "patches.2.weight": (32, 16, 3, 3),
                "patches.5.weight": (128, 512),
            }
            # Own features, three players, two arrows, both sums and the patches
            assert extractor.features_dim == 42 + 7 * 64 + 128
        for hidden in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
            assert [m.out_features for m in hidden if hasattr(m, "out_features")] == [
                256,
                256,
            ]

    def test_refuses_other_observations(self) -> None:
        with pytest.raises(ValueError, match="581 values"):
            PPO(
                "MlpPolicy",
                FixedSpacesEnv(observation_size=100),
                device="cpu",
                policy_kwargs=NETWORK.policy_kwargs(),
            )


def test_sections_follow_the_feature_names() -> None:
    """Each section holds the features that `feature_names` puts there."""
    config = EgocentricObservationConfig()
    names = np.array([config.feature_names])
    sections = config.sections(names)
    for section, prefix in (
        (sections.own, "own."),
        (sections.players, "player."),
        (sections.arrows, "arrow."),
        (sections.items, "item."),
        (sections.patches[:, 0], "occupancy"),
        (sections.patches[:, 1], "hazard"),
    ):
        assert all(name.startswith(prefix) for name in section.ravel())
    for slots in (sections.players, sections.arrows, sections.items):
        assert all(name.endswith(".present") for name in slots[..., 0].ravel())
    assert sum(section.size for section in sections) == config.total_size

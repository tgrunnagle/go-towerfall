"""Compare a learner's weights, and record them as PPO updates begin."""

from typing import NamedTuple

import pytest
import torch
from stable_baselines3 import PPO

from bot.training.registry import ModelRegistry

StateDict = dict[str, torch.Tensor]


class UpdateStart(NamedTuple):
    """The learner's step count and weights as a PPO update begins."""

    timesteps: int
    weights: StateDict


def weights(policy: torch.nn.Module) -> StateDict:
    """A copy of a policy's weights, which training does not change."""
    return {name: value.clone() for name, value in policy.state_dict().items()}


def registered_weights(registry: ModelRegistry, model_id: str) -> StateDict:
    """The weights of a registry model."""
    return weights(registry.get_sb3_model(model_id, device="cpu")[0].policy)


def same(a: StateDict, b: StateDict) -> bool:
    """Whether two policies have equal weights."""
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def record_update_starts(monkeypatch: pytest.MonkeyPatch) -> list[UpdateStart]:
    """A list that gets an entry as each PPO update begins."""
    starts: list[UpdateStart] = []
    update = PPO.train

    def recording_update(model: PPO) -> None:
        starts.append(UpdateStart(model.num_timesteps, weights(model.policy)))
        update(model)

    monkeypatch.setattr(PPO, "train", recording_update)
    return starts

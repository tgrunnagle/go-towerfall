"""The opponent pool: which registry model, if any, plays an episode.

The pool is the registry: every SB3 model in it whose observation size and
action dims match the learner's. Nothing else records membership, so a
self-play run uses a registry directory of its own.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from stable_baselines3.common.policies import BasePolicy

from bot.controls import CONTROL_DIMS
from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import seed_or_random
from bot.observation.egocentric import EgocentricObservationConfig
from bot.training.orchestrator_config import OpponentSampling
from bot.training.registry import ModelFormat, ModelMetadata, ModelRegistry

logger = logging.getLogger(__name__)

_DRAW_STREAM = 1
"""Keeps the pool's draws apart from `VariedRuleBasedOpponent`'s, which are
seeded with the same seed, env index and episode number."""


class FrozenPolicies:
    """Registry models' policies, loaded once each and never trained."""

    def __init__(self, registry: ModelRegistry, device: torch.device | str) -> None:
        self._registry = registry
        self._device = device
        self._policies: dict[str, BasePolicy] = {}

    def __call__(self, model_id: str) -> BasePolicy:
        """The frozen policy of a model, loaded on first use.

        Raises whatever `ModelRegistry.get_sb3_model` does.
        """
        policy = self._policies.get(model_id)
        if policy is None:
            model, _ = self._registry.get_sb3_model(model_id, device=self._device)
            policy = model.policy
            policy.set_training_mode(False)
            policy.requires_grad_(False)
            self._policies[model_id] = policy
        return policy


def fixed_model_opponent(policies: FrozenPolicies, model_id: str) -> ModelOpponent:
    """One registry model as the opponent of every episode.

    The model is loaded here, so a bad ID fails before any room is made.
    """
    policies(model_id)
    return ModelOpponent(policies, lambda env_index, episode: model_id)


def _matches_learner(metadata: ModelMetadata) -> bool:
    """Whether a model has the observation and controls every learner has."""
    architecture = metadata.architecture
    return (
        metadata.format == ModelFormat.SB3
        and architecture.observation_size == EgocentricObservationConfig().total_size
        and architecture.action_dims == list(CONTROL_DIMS)
    )


class OpponentPool:
    """Draws each episode's opponent from the registry and the rule-based bot.

    Attributes:
        model_ids: The models in the pool, by generation
    """

    def __init__(
        self,
        registry: ModelRegistry,
        sampling: OpponentSampling | None = None,
        seed: int | None = None,
    ) -> None:
        """Read the pool from the registry, logging each model left out once.

        Warns if the models were trained at different commits.

        Args:
            registry: The registry whose models are the pool
            sampling: Share of the episodes each kind of opponent plays
            seed: Seed of the draws (random if None)
        """
        self._registry = registry
        self._sampling = sampling or OpponentSampling()
        self._seed = seed_or_random(seed)
        self._excluded: set[str] = set()
        self.model_ids: list[str] = []
        self.refresh()
        self._warn_of_different_commits()

    @property
    def latest(self) -> str | None:
        """The model of the highest generation in the pool, if any."""
        return self.model_ids[-1] if self.model_ids else None

    def refresh(self) -> None:
        """Read the pool from the registry again, as after a snapshot."""
        self.model_ids = []
        for metadata in self._registry.list_models():
            if _matches_learner(metadata):
                self.model_ids.append(metadata.model_id)
            elif metadata.model_id not in self._excluded:
                self._excluded.add(metadata.model_id)
                logger.warning(
                    "Model %s is left out of the opponent pool: its architecture "
                    "does not match the learner's",
                    metadata.model_id,
                )

    def _warn_of_different_commits(self) -> None:
        """Warn if the pool's models were trained at more than one known commit.

        The game's physics can differ between commits without changing the
        observation size, so such a model stays in the pool. Only the models
        already registered are compared, not the commit this run trains at.
        """
        models: dict[str, list[str]] = {}
        for model_id in self.model_ids:
            commit = self._registry.get_metadata(model_id).git_commit
            if commit is not None:
                models.setdefault(commit, []).append(model_id)
        if len(models) > 1:
            logger.warning(
                "The opponent pool's models were trained at different commits, so "
                "the game may have changed between them: %s",
                "; ".join(f"{', '.join(ids)} at {c[:12]}" for c, ids in models.items()),
            )

    def draw(self, env_index: int, episode: int) -> str | None:
        """The opponent of one env's episode.

        The draw depends only on the seed, the env index, the episode number
        and the models in the pool.

        Returns:
            A model ID, or None for the rule-based bot. An empty pool always
            gives None, and a pool of one model gives it the earlier models'
            share too
        """
        if not self.model_ids:
            return None
        rng = np.random.default_rng([self._seed, env_index, episode, _DRAW_STREAM])
        share = rng.random()
        if share < self._sampling.rule_based:
            return None
        earlier = self.model_ids[:-1]
        if not earlier or share < self._sampling.rule_based + self._sampling.latest:
            return self.model_ids[-1]
        return earlier[int(rng.integers(len(earlier)))]

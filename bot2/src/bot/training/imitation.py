"""Imitation: PPO that first learns to play like the rule-based bot.

A new network loses nearly every match against the rule-based bot, and learns little
from it. With imitation the learner still plays every step itself, but each step is
labelled with the controls the bot would have chosen there (`RuleBasedControls`,
asked by the workers), and the update pulls the policy towards the labels:

- For the first `steps` the policy learns from the labels alone. The value function
  learns from the returns as ever, so that it knows the policy's when PPO starts.
- Over the next `fade_steps` PPO's own loss is on, and the labels' weight falls
  linearly from `weight` to 0. From then on it is plain PPO, which has to do better
  than the bot it started from.

A label is a row of integers: a value per control, then `NO_LABEL`, `NO_AIM` (the
aim does not matter) or `AIMED`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch as th
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import MultiCategoricalDistribution
from torch.nn import functional as F

from bot.controls import CONTROL_DIMS
from bot.training.imitation_labels import AIMED, LABEL_KEY, LABEL_SIZE, NO_LABEL
from bot.training.lineups.spec import ImitationSettings


def imitation_loss(
    distribution: MultiCategoricalDistribution, labels: th.Tensor
) -> th.Tensor:
    """The mean negative log-likelihood of the labels: each control's over the rows
    with a label, the aim's over the rows whose aim matters."""
    kind = labels[:, -1]
    loss = labels.new_zeros((), dtype=th.float32)
    last = len(CONTROL_DIMS) - 1
    for control, categorical in enumerate(distribution.distribution):
        rows = kind == AIMED if control == last else kind != NO_LABEL
        if rows.any():
            log_prob = categorical.log_prob(labels[:, control])
            loss = loss - log_prob[rows].mean()
    return loss


class ImitationPPO(PPO):
    """PPO with the imitation loss while `imitation` calls for it.

    The trainer sets `imitation` and gives every step's infos to `record_labels`.
    Neither is saved with the model, which is an ordinary PPO model.
    """

    imitation: ImitationSettings | None = None
    _labels: list[NDArray[np.int64]]

    def record_labels(self, infos: Sequence[Mapping[str, Any]]) -> None:
        """Keep one step's labels, for the update after this rollout."""
        if self.imitation is None:
            return
        labels = np.zeros((len(infos), LABEL_SIZE), dtype=np.int64)
        for row, info in zip(labels, infos, strict=True):
            label = info.get(LABEL_KEY)
            if label is not None:
                row[:] = label
        self.__dict__.setdefault("_labels", []).append(labels)

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "imitation", "_labels"]

    def train(self) -> None:
        """One update: PPO's own, once the labels are no longer used."""
        labels = self.__dict__.pop("_labels", [])
        settings = self.imitation
        # The rollout's first step decides, so that a whole rollout learns one way.
        start = self.num_timesteps - self.n_steps * self.n_envs
        if settings is None or start >= settings.end:
            super().train()
            return
        if len(labels) != self.n_steps:
            raise ValueError(f"{len(labels)} steps of labels for {self.n_steps}")
        self._train_with_labels(
            np.stack(labels), settings.weight_at(start), start >= settings.steps
        )

    def _train_with_labels(
        self, labels: NDArray[np.int64], weight: float, reinforce: bool
    ) -> None:
        """PPO's update with the imitation loss added.

        Args:
            labels: The rollout's labels, by step and then by room
            weight: The imitation loss's weight
            reinforce: Whether PPO's policy loss and entropy bonus are on too
        """
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self._get_clip_range()
        losses: list[float] = []
        for _ in range(self.n_epochs):
            for data, batch_labels in self._minibatches(labels):
                distribution = cast(
                    MultiCategoricalDistribution,
                    self.policy.get_distribution(data.observations),
                )
                values = self.policy.predict_values(data.observations).flatten()
                imitation = imitation_loss(distribution, batch_labels)
                losses.append(imitation.item())
                loss = weight * imitation
                loss = loss + self.vf_coef * F.mse_loss(data.returns, values)
                if reinforce:
                    advantages = data.advantages
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )
                    log_prob = distribution.log_prob(data.actions)
                    ratio = th.exp(log_prob - data.old_log_prob)
                    clipped = th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    loss = (
                        loss - th.min(advantages * ratio, advantages * clipped).mean()
                    )
                    loss = loss - self.ent_coef * distribution.entropy().mean()
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()
            self._n_updates += 1
        self.logger.record("train/imitation_loss", np.mean(losses))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def _get_clip_range(self) -> float:
        """PPO's clip range, which SB3 turns into a schedule."""
        schedule = cast(Callable[[float], float], self.clip_range)
        return schedule(self._current_progress_remaining)

    def _minibatches(
        self, labels: NDArray[np.int64]
    ) -> Iterator[tuple[Any, th.Tensor]]:
        """The rollout in shuffled minibatches, each with its rows' labels."""
        buffer = self.rollout_buffer
        rows = self.n_steps * self.n_envs
        order = np.random.permutation(rows)
        if not buffer.generator_ready:
            # `get` lays the buffer out room by room as its first batch is read.
            next(buffer.get(rows))
        flat = labels.swapaxes(0, 1).reshape(rows, LABEL_SIZE)
        for first in range(0, rows, self.batch_size):
            chosen = order[first : first + self.batch_size]
            yield (
                buffer._get_samples(chosen),
                th.as_tensor(flat[chosen], device=self.device),
            )

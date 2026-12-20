"""Seats: who may play one opponent player, and the draw of each episode's player.

A seat lists the opponents that may play it. Each episode draws one, uniformly, so a
name repeated in a seat is drawn that much more often. Besides registry model IDs a
seat may name:

- `rule_based`: the reference rule-based bot
- `rule_based_varied`: the rule-based bot with its settings drawn per episode
- `latest`: the run's newest snapshot when the episode starts, or the starting model
  before the first
- `pool`: a draw from the opponent pool, as `OpponentPool.draw` makes it, whose
  rule-based share plays `rule_based_varied`
- `stationary`: a player that sends no events and stands where it spawns

This module imports no torch: worker processes use it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

RULE_BASED = "rule_based"
RULE_BASED_VARIED = "rule_based_varied"
LATEST = "latest"
POOL = "pool"
STATIONARY = "stationary"
"""The seat entry that sends no events; `ModelOpponent` plays it as the stage of
that name (`bot.gym.opponents.STATIONARY`), which this module cannot import."""

SEAT_KEYWORDS: tuple[str, ...] = (
    RULE_BASED,
    RULE_BASED_VARIED,
    LATEST,
    POOL,
    STATIONARY,
)
"""The seat entries that are not registry model IDs."""


def seat_rule_based(names: Sequence[str]) -> str | None:
    """The rule-based bot a seat's rule-based draws play, if it has any.

    `pool` counts as `rule_based_varied`, since that is what its rule-based share
    plays.

    Raises:
        ValueError: If the seat holds both rule-based stages
    """
    varied = RULE_BASED_VARIED in names or POOL in names
    if RULE_BASED in names and varied:
        raise ValueError(
            f"a seat can hold only one of {RULE_BASED} and {RULE_BASED_VARIED} "
            f"({POOL} counts as {RULE_BASED_VARIED})"
        )
    if RULE_BASED in names:
        return RULE_BASED
    return RULE_BASED_VARIED if varied else None


@dataclass
class PoolState:
    """What a worker knows of the opponent pool, as the parent last sent it.

    Attributes:
        model_ids: The pool's models, by generation
        latest: The run's newest snapshot, or the starting model before the first
    """

    model_ids: list[str] = field(default_factory=list)
    latest: str = ""


@dataclass(frozen=True)
class PoolSampling:
    """Share of a `pool` draw each kind of opponent plays (`OpponentSampling`)."""

    latest: float = 0.5
    earlier: float = 0.3
    rule_based: float = 0.2


class SeatChooser:
    """Draws the player of one seat for each episode.

    A draw depends only on the seed, the worker, the seat, the env index, the
    episode number and the pool as the parent last sent it, which changes only at
    snapshots. Two seats of one room draw independently.
    """

    def __init__(
        self,
        names: Sequence[str],
        *,
        seed: int,
        worker: int,
        seat: int,
        pool: PoolState,
        sampling: PoolSampling | None = None,
    ) -> None:
        """Initialize the chooser.

        Raises:
            ValueError: If the seat is empty or holds both rule-based stages
        """
        if not names:
            raise ValueError("a seat needs at least one opponent")
        seat_rule_based(names)
        self.names = tuple(names)
        self._seed = seed
        self._worker = worker
        self._seat = seat
        self._pool = pool
        self._sampling = sampling or PoolSampling()

    def __call__(self, env_index: int, episode: int) -> str | None:
        """The player of an env's episode: a model ID, `stationary`, or None for the
        rule-based bot."""
        rng = np.random.default_rng(
            [self._seed, self._worker, self._seat, env_index, episode]
        )
        name = self.names[int(rng.integers(len(self.names)))]
        if name in (RULE_BASED, RULE_BASED_VARIED):
            return None
        if name == LATEST:
            return self._pool.latest
        if name == POOL:
            return self._draw_from_pool(rng)
        return name

    def _draw_from_pool(self, rng: np.random.Generator) -> str | None:
        """A draw from the pool, as `OpponentPool.draw` makes it."""
        model_ids = self._pool.model_ids
        if not model_ids:
            return None
        share = rng.random()
        if share < self._sampling.rule_based:
            return None
        earlier = model_ids[:-1]
        if not earlier or share < self._sampling.rule_based + self._sampling.latest:
            return model_ids[-1]
        return earlier[int(rng.integers(len(earlier)))]

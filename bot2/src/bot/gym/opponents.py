"""Opponents for the stepped environment: who the agent trains against.

An opponent chooses the opponent player's events for every room of a
`SteppedVecEnv` in one step. The environment calls it with the batch of
current game states, each room's opponent player ID and each room's sim time,
and sends the returned events in the same step request as the agent's. When
an env's episode ends, the environment resets the opponent for that env.

Three stages ship:

- `stationary`: sends nothing; the opponent stands where it spawns.
- `rule_based`: one `RuleBasedBot` per env, timed against the room's sim
  time.
- `rule_based_varied`: the same, with each bot's settings drawn anew for its
  episode, so that the agent cannot learn one bot's habits.

A registry model can be the opponent too (`bot.gym.model_opponent`), alone or
drawn from a pool for each episode (`self_play`, see `bot.training.self_play`).

Usage:
    from bot.gym import SteppedVecEnv
    from bot.gym.opponents import make_opponent

    env = SteppedVecEnv(num_envs=8, http_url=url, opponent=make_opponent("rule_based"))
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, get_args, runtime_checkable

import numpy as np

from bot.bots.base_bot import BotAction
from bot.bots.rule_based_bot import RuleBasedBot, RuleBasedBotConfig
from bot.models import GameState

OpponentStage = Literal["stationary", "rule_based", "rule_based_varied"]
"""The opponent the agent trains or is evaluated against."""

OPPONENT_STAGES: tuple[str, ...] = get_args(OpponentStage)

STATIONARY: OpponentStage = "stationary"
"""The stage that sends nothing; also what a `ModelOpponent` chooser names for an
episode its player sits out."""

TrainingOpponent = OpponentStage | Literal["self_play"]
"""What a run's `opponent` setting may name: a stage, or self-play."""

SELF_PLAY = "self_play"
"""Train against the opponent pool: past snapshots and the rule-based bot."""

TRAINING_OPPONENTS: tuple[str, ...] = (*OPPONENT_STAGES, SELF_PLAY)

# Ranges the `rule_based_varied` stage draws each episode's settings from.
VARIED_MIN_CHARGE_SEC = (0.1, 0.8)
VARIED_AIM_ERROR_DEG = (0.0, 12.0)
# Inside the 400 px a full-charge arrow covers level in the bot's 0.5 s flight limit.
VARIED_STANDOFF_PX = (60.0, 280.0)


def unknown_opponent_message(opponent: object) -> str:
    """The error for a training opponent that is neither a stage nor self-play."""
    return (
        f"Unknown opponent {opponent!r}: choose one of "
        f"{', '.join(TRAINING_OPPONENTS)} (to train against one registry model, "
        "set opponent_model_id in the config)"
    )


def evaluation_stage(opponent: TrainingOpponent) -> OpponentStage:
    """The stage a run training against `opponent` is evaluated against.

    The varied stage and self-play are evaluated against the fixed bot, since
    a win rate against drawn opponents would move with the draws.
    """
    if opponent == "rule_based_varied" or opponent == "self_play":
        return "rule_based"
    return opponent


def seed_or_random(seed: int | None) -> int:
    """The seed itself, or a random one if None."""
    if seed is not None:
        return seed
    return int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])


class Opponent(Protocol):
    """Chooses the opponent's events for every room in one step."""

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        """One list of events per room.

        Args:
            states: Each room's current game state
            player_ids: Each room's opponent player ID
            sim_times_ms: Each room's sim time, in milliseconds
        """
        ...

    def reset(self, env_indices: Sequence[int]) -> None:
        """Forget what the opponent knows about the given envs' episodes."""
        ...


@runtime_checkable
class DeathListener(Protocol):
    """An opponent that is told when its players die.

    A player that dies and respawns within one server step is alive in every state
    the opponent is given, but the server has let go of its keys. The environment,
    which reads the deaths in the player stats, tells an opponent with this method.
    """

    def on_deaths(self, env_indices: Sequence[int]) -> None:
        """Note that the opponent's players in the given envs died in the last
        server step."""
        ...


class StationaryOpponent:
    """An opponent that sends nothing: it stands where it spawns."""

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        return [[] for _ in states]

    def reset(self, env_indices: Sequence[int]) -> None:
        return None


stationary_opponent = StationaryOpponent()
"""The stationary opponent; it keeps no state, so one instance serves all."""


class RuleBasedOpponent:
    """`RuleBasedBot` as the opponent, one bot per env.

    Each step, each env's bot sees its room's state and decides at the
    room's sim time; its events are sent as they are. An env's bot is
    replaced when its episode ends.

    Attributes:
        config: The bots' config (the reference config if None)
    """

    def __init__(self, config: RuleBasedBotConfig | None = None) -> None:
        self.config = config
        self._bots: dict[int, RuleBasedBot] = {}

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        return [
            self.decide(i, state, player_id, sim_time_ms)
            for i, (state, player_id, sim_time_ms) in enumerate(
                zip(states, player_ids, sim_times_ms, strict=True)
            )
        ]

    def decide(
        self, env_index: int, state: GameState, player_id: str, sim_time_ms: int
    ) -> list[BotAction]:
        """One env's events this step, from that env's bot."""
        bot = self._bots.get(env_index)
        if bot is None or bot.player_id != player_id:
            bot = self._bots[env_index] = self._build_bot(env_index, player_id)
        bot.update_state(state)
        return bot.decide(sim_time_ms / 1000.0)

    def reset(self, env_indices: Sequence[int]) -> None:
        for i in env_indices:
            self._bots.pop(i, None)

    def _build_bot(self, env_index: int, player_id: str) -> RuleBasedBot:
        """The bot one env plays until its episode ends."""
        return RuleBasedBot(player_id, self.config)


class VariedRuleBasedOpponent(RuleBasedOpponent):
    """`RuleBasedOpponent` whose bots' settings are drawn for each episode.

    Each setting is uniform over its range. An episode's settings and its
    bot's aim error come from a generator seeded with the seed, the env index
    and the episode number, so they do not depend on the other envs. An env's
    first reset starts its episode 0, as in `SteppedVecEnv`.
    """

    def __init__(self, seed: int | None = None) -> None:
        """Initialize the opponent.

        Args:
            seed: Seed of the draws (random if None)
        """
        super().__init__()
        self.seed = seed_or_random(seed)
        self._episodes: dict[int, int] = {}

    def reset(self, env_indices: Sequence[int]) -> None:
        super().reset(env_indices)
        for i in env_indices:
            self._episodes[i] = self._episodes.get(i, -1) + 1

    def _build_bot(self, env_index: int, player_id: str) -> RuleBasedBot:
        rng = np.random.default_rng(
            [self.seed, env_index, self._episodes.get(env_index, 0)]
        )
        config = RuleBasedBotConfig(
            min_charge_sec=rng.uniform(*VARIED_MIN_CHARGE_SEC),
            aim_error_deg=rng.uniform(*VARIED_AIM_ERROR_DEG),
            standoff_px=rng.uniform(*VARIED_STANDOFF_PX),
        )
        return RuleBasedBot(player_id, config, rng)


def make_opponent(stage: str, seed: int | None = None) -> Opponent:
    """The opponent for a stage.

    Args:
        stage: The stage, one of OPPONENT_STAGES
        seed: Seed of everything random in the opponent (random if None).
            Only `rule_based_varied` draws anything

    Raises:
        ValueError: If the stage is not one of OPPONENT_STAGES
    """
    if stage == "stationary":
        return stationary_opponent
    if stage == "rule_based":
        return RuleBasedOpponent()
    if stage == "rule_based_varied":
        return VariedRuleBasedOpponent(seed)
    raise ValueError(
        f"Unknown opponent stage {stage!r}: choose one of {', '.join(OPPONENT_STAGES)}"
    )

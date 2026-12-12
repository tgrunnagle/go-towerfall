"""Opponents for the stepped environment: who the agent trains against.

An opponent chooses the opponent player's events for every room of a
`SteppedVecEnv` in one step. The environment calls it with the batch of
current game states, each room's opponent player ID and each room's sim time,
and sends the returned events in the same step request as the agent's. When
an env's episode ends, the environment resets the opponent for that env.

Two stages ship:

- `stationary`: sends nothing; the opponent stands where it spawns.
- `rule_based`: one `RuleBasedBot` per env, timed against the room's sim
  time.

Usage:
    from bot.gym import SteppedVecEnv
    from bot.gym.opponents import make_opponent

    env = SteppedVecEnv(num_envs=8, http_url=url, opponent=make_opponent("rule_based"))
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, get_args

from bot.bots.base_bot import BotAction
from bot.bots.rule_based_bot import RuleBasedBot, RuleBasedBotConfig
from bot.models import GameState

OpponentStage = Literal["stationary", "rule_based"]
"""The opponent the agent trains or is evaluated against."""

OPPONENT_STAGES: tuple[str, ...] = get_args(OpponentStage)


def unknown_opponent_message(opponent: object) -> str:
    """The error for an opponent that names no stage (a model ID, say)."""
    return (
        f"Unknown opponent {opponent!r}: choose one of "
        f"{', '.join(OPPONENT_STAGES)} (model opponents are not supported until "
        "self-play, #126)"
    )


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
        events: list[list[BotAction]] = []
        for i, (state, player_id, sim_time_ms) in enumerate(
            zip(states, player_ids, sim_times_ms, strict=True)
        ):
            bot = self._bots.get(i)
            if bot is None or bot.player_id != player_id:
                bot = self._bots[i] = RuleBasedBot(player_id, self.config)
            bot.update_state(state)
            events.append(bot.decide(sim_time_ms / 1000.0))
        return events

    def reset(self, env_indices: Sequence[int]) -> None:
        for i in env_indices:
            self._bots.pop(i, None)


def make_opponent(stage: OpponentStage) -> Opponent:
    """The opponent for a stage.

    Raises:
        ValueError: If the stage is not one of OPPONENT_STAGES
    """
    if stage == "stationary":
        return stationary_opponent
    if stage == "rule_based":
        return RuleBasedOpponent()
    raise ValueError(unknown_opponent_message(stage))

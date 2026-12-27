"""What the rule-based bot would do in a policy's place, as the policy's controls.

`RuleBasedBot` answers with key and click events, and remembers the keys it pressed.
A policy chooses `Controls`, less often. `RuleBasedControls` is the bot asked at a
policy's decision: it takes the keys held from the policy's previous controls, not
from its own last answer, so it can label any state the policy gets itself into.
Imitation (`bot.training.imitation`) learns from these labels.
"""

from __future__ import annotations

import math

import numpy as np

from bot.bots.base_bot import BotAction, KeyboardKey
from bot.bots.rule_based_bot import RuleBasedBot, RuleBasedBotConfig
from bot.controls import (
    NUM_AIM_BUCKETS,
    RADIANS_PER_AIM_BUCKET,
    Controls,
    Move,
    Shoot,
)
from bot.models import GameState

LABEL_CONFIG = RuleBasedBotConfig(min_charge_sec=0.2)
"""The reference config with a shorter least charge: a policy that decides every
240 ms would otherwise hold each shot for two decisions."""

_MOVES: dict[KeyboardKey | None, Move] = {
    None: Move.NONE,
    "a": Move.LEFT,
    "d": Move.RIGHT,
}
_KEYS: dict[Move, KeyboardKey | None] = {move: key for key, move in _MOVES.items()}


def nearest_aim_bucket(radians: float) -> int:
    """The aim bucket closest to an angle."""
    return round(radians / RADIANS_PER_AIM_BUCKET) % NUM_AIM_BUCKETS


class RuleBasedControls(RuleBasedBot):
    """A rule-based bot that answers with a policy's controls."""

    def __init__(self, player_id: str, config: RuleBasedBotConfig | None = None):
        # The label config has no aim error, so the generator is never drawn from.
        super().__init__(player_id, config or LABEL_CONFIG, np.random.default_rng(0))

    def choose(
        self, state: GameState, now_sec: float, previous: Controls
    ) -> tuple[Controls, bool] | None:
        """The controls the bot wants from a state.

        Args:
            state: The player's view of its room
            now_sec: The room's sim time in seconds
            previous: The controls the player holds (`controls_in_effect`)

        Returns:
            The controls, and whether their aim matters: only the release of a shot
            has one, and any other step keeps the previous aim. None for a player
            that is dead or not in the room.
        """
        self.update_state(state)
        own = self.get_own_player()
        if own is None or own.dead:
            self.reset()
            return None
        self._held_move_key = _KEYS[previous.move]
        self._jump_held = previous.jump
        self._dash_held = previous.dash
        events = self.decide(now_sec)

        shoot = Shoot.HOLD if own.shooting else Shoot.RELEASE
        aim, aimed = previous.aim, False
        click = _click(events)
        if click is not None:
            pressed, x, y = click
            shoot = Shoot.HOLD if pressed else Shoot.RELEASE
            if not pressed:
                aim = nearest_aim_bucket(math.atan2(y - own.y, x - own.x))
                aimed = True
        controls = Controls(
            move=_MOVES[self._last_direction],
            jump=("w", True) in events,
            dash=("space", True) in events,
            shoot=shoot,
            aim=aim,
        )
        return controls, aimed


def _click(events: list[BotAction]) -> tuple[bool, float, float] | None:
    """The left click among the events, if any: pressed, x and y."""
    for event in events:
        if len(event) == 4 and event[0] == "mouse_left":
            return event[1], event[2], event[3]
    return None

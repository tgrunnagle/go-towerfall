"""The labels imitation learns from, made where the rooms are stepped.

Worker processes import this, so it loads neither torch nor Stable-Baselines3 (see
`bot.training.imitation`, which learns from the labels).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from bot.bots.rule_based_controls import RuleBasedControls
from bot.controls import CONTROL_DIMS

NO_LABEL, NO_AIM, AIMED = 0, 1, 2
"""A label's last value: nothing to learn (a dead player), controls whose aim does
not matter, and controls with an aim."""

LABEL_SIZE = len(CONTROL_DIMS) + 1

LABEL_KEY = "imitation_label"
"""The key of a step's label in its info."""


class ImitationLabels:
    """What the rule-based bot would do in the learner's place, in each room."""

    def __init__(self, num_envs: int) -> None:
        self._bots: list[RuleBasedControls | None] = [None] * num_envs

    def label(self, env: Any) -> NDArray[np.int64]:
        """A label per room of a `SteppedVecEnv`, for the state it is in now."""
        labels = np.zeros((env.num_envs, LABEL_SIZE), dtype=np.int64)
        for i, row in enumerate(labels):
            player_id = env.agent_id(i)
            bot = self._bots[i]
            if bot is None or bot.player_id != player_id:
                bot = self._bots[i] = RuleBasedControls(player_id)
            chosen = bot.choose(
                env.game_state(i), env.sim_time_ms(i) / 1000.0, env.held_controls(i)
            )
            if chosen is not None:
                controls, aimed = chosen
                row[:-1] = controls.to_action()
                row[-1] = AIMED if aimed else NO_AIM
        return labels

    def episodes_ended(self, dones: NDArray[np.bool_]) -> None:
        """Forget the bots of the rooms whose episode ended."""
        for i in np.flatnonzero(dones):
            self._bots[i] = None

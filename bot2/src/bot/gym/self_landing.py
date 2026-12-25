"""Self-landings: the agent's own ordinary arrows that land near it.

A self-landing is an ordinary arrow the agent shot that lands within a radius of the
agent, and nearer to it than to the nearest living opponent. The reward function's
`self_landing_penalty` charges each once. Distances wrap at the room's edges, as the
observation's do.

A step result shows arrows, not landings, so `SelfLandingTracker` compares each step's
arrows with the last step's:

- An arrow is the agent's shot if the agent shot in the step it appears in. One that
  appears without a shot, or on the ground in a step the agent died in, is one the
  agent dropped.
- A shot has an item's power if the agent held an arrow item when the step began, as a
  shot is fired before the step's first tick. None of its arrows count, the two extra
  ones of a split shot included.
- An arrow can land and be picked up within one step, as one shot at the agent's own
  feet is, and is then in no result. It shows as an arrow pickup of the agent that no
  arrow seen lying explains, in a step in which one of its flying arrows is gone. Whoever
  picks an arrow up touches it, so such an arrow landed at the agent. A hit leaves such
  a trace too: the arrow that hit is gone, and the agent may pick up the one its victim
  dropped. So no landing is read into a step in which another player died or anybody's
  shield popped.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from bot.geometry import wrapped_displacement
from bot.models import ArrowState, GameState, PlayerState

SHIELD = "shield"
"""The player item that saves its holder from one death."""


class SelfLandingTracker:
    """Counts one room's self-landings, server step by server step."""

    def __init__(self, radius_px: float) -> None:
        """
        Args:
            radius_px: How near to the agent an arrow must land to count
        """
        self._radius_px = radius_px
        self._state: GameState | None = None
        self._stats: Mapping[str, Mapping[str, Any]] = {}
        # The agent's ordinary arrows that have not landed yet
        self._flying: set[str] = set()

    def reset(self, state: GameState, stats: Mapping[str, Mapping[str, Any]]) -> None:
        """Start an episode from its first state and player stats."""
        self._state = state
        self._stats = stats
        self._flying = set()

    def update(
        self,
        state: GameState,
        stats: Mapping[str, Mapping[str, Any]],
        agent_id: str,
        opponent_ids: Sequence[str],
    ) -> int:
        """Take one server step's result, and count its self-landings.

        Args:
            state: The room's true state after the step
            stats: Every player's stats after it, as the step API reports them
            agent_id: The agent
            opponent_ids: Its opponents, without a teammate
        """
        before = self._state
        if before is None:
            raise RuntimeError("Call reset first")
        shot = self._new(stats, agent_id, "arrowsShot") > 0
        ordinary_shot = shot and not before.players[agent_id].item
        died = self._new(stats, agent_id, "deaths") > 0

        old, now = _arrows_there(before), _arrows_there(state)
        gone = self._flying - now.keys()
        landed = [now[i] for i in self._flying - gone if now[i].grounded]
        self._flying = {i for i in self._flying - gone if not now[i].grounded}
        shot_seen = False
        if ordinary_shot:
            new = {
                i: arrow
                for i, arrow in now.items()
                if i not in old and arrow.owner_id == agent_id
            }
            flying = [i for i, arrow in new.items() if not arrow.grounded]
            self._flying.update(flying)
            if not flying and new and not died:
                landed.append(next(iter(new.values())))
            shot_seen = bool(new)

        landed_unseen = 0
        if not died and not self._others_dropped(before, state, stats, agent_id):
            taken_lying = sum(a.grounded and i not in now for i, a in old.items())
            pickups = sum(self._new(stats, p, "arrowPickups") for p in stats)
            landed_unseen = max(
                0,
                min(
                    self._new(stats, agent_id, "arrowPickups"),
                    pickups - taken_lying,
                    len(gone) + (ordinary_shot and not shot_seen),
                ),
            )

        self._state = state
        self._stats = stats
        agent = state.players[agent_id]
        opponents = [
            state.players[p] for p in opponent_ids if not state.players[p].dead
        ]
        if agent.dead or not opponents:
            return 0
        return landed_unseen + sum(
            self._is_near(arrow, agent, opponents, state) for arrow in landed
        )

    def _others_dropped(
        self,
        before: GameState,
        state: GameState,
        stats: Mapping[str, Mapping[str, Any]],
        agent_id: str,
    ) -> bool:
        """Whether a death of another player or a popped shield may have left an arrow
        in the step."""
        return any(
            p != agent_id and self._new(stats, p, "deaths") > 0 for p in stats
        ) or any(
            SHIELD in player.effects
            and (i not in state.players or SHIELD not in state.players[i].effects)
            for i, player in before.players.items()
        )

    def _new(
        self, stats: Mapping[str, Mapping[str, Any]], player_id: str, name: str
    ) -> int:
        """How much one of a player's counts rose in the step."""
        now = stats.get(player_id, {}).get(name, 0)
        return int(now) - int(self._stats.get(player_id, {}).get(name, 0))

    def _is_near(
        self,
        arrow: ArrowState,
        agent: PlayerState,
        opponents: Sequence[PlayerState],
        state: GameState,
    ) -> bool:
        """Whether an arrow lies within the radius of the agent, and nearer to it than
        to every one of the opponents."""

        def distance(player: PlayerState) -> float:
            return math.hypot(
                *wrapped_displacement(
                    arrow.x,
                    arrow.y,
                    player.x,
                    player.y,
                    state.canvas_size_x,
                    state.canvas_size_y,
                )
            )

        to_agent = distance(agent)
        return to_agent <= self._radius_px and to_agent < min(map(distance, opponents))


def _arrows_there(state: GameState) -> dict[str, ArrowState]:
    """The arrows of a state that are not used up."""
    return {i: arrow for i, arrow in state.arrows.items() if not arrow.destroyed}

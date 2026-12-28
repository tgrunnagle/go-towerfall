"""Integration test for the stepped environment's 2v2 rooms against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it)
and have stepped teams (#458). The learner's teammate and one opponent shoot
straight up; the learner's observation must mark its teammate and tell the
teammate's arrows from the opponent's.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from bot.bots.base_bot import BotAction
from bot.controls import CONTROL_DIMS
from bot.geometry import wrapped_displacement
from bot.gym.opponents import RuleBasedOpponent, stationary_opponent
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import GameState
from bot.observation.egocentric import (
    ARROW_FEATURES,
    OWN_FEATURES,
    PLAYER_FEATURES,
    EgocentricObservationConfig,
)
from tests.conftest import requires_server

STEPS = 120
"""Steps to play; each shooter fires every 12."""

CONFIG = EgocentricObservationConfig()
PLAYER_SLOTS_AT = len(OWN_FEATURES)
ARROW_SLOTS_AT = PLAYER_SLOTS_AT + CONFIG.max_other_players * len(PLAYER_FEATURES)


class UpwardShooter:
    """Holds shoot aimed straight up for 8 steps, releases, and repeats every 12."""

    def __init__(self) -> None:
        self.steps = 0

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        phase = self.steps % 12
        self.steps += 1
        events: list[list[BotAction]] = []
        for state, player_id in zip(states, player_ids, strict=True):
            me = state.players[player_id]
            target = (me.x, me.y - 200.0)
            if phase == 0:
                events.append([("mouse_left", True, *target)])
            elif phase == 8:
                events.append([("mouse_left", False, *target)])
            else:
                events.append([])
        return events

    def reset(self, env_indices: Sequence[int]) -> None:
        pass


def slots(obs: np.ndarray, at: int, size: int, count: int) -> list[np.ndarray]:
    return [obs[at + i * size : at + (i + 1) * size] for i in range(count)]


@pytest.mark.integration
class TestSteppedTeamsEnv:
    @requires_server
    def test_observation_marks_teammate_and_enemy_arrows(self, server_url: str) -> None:
        """AC1.3: `teammate` 1 in the teammate's slot only, `enemy` 0 for its
        arrows and 1 for an opponent's."""
        env = SteppedVecEnv(
            num_envs=1,
            http_url=server_url,
            seed=460,
            max_episode_steps=10_000,
            opponent=UpwardShooter(),
            extra_opponents=[stationary_opponent],
            teammate=UpwardShooter(),
        )
        seen: Counter[str] = Counter()
        try:
            obs = np.asarray(env.reset())[0]
            idle = np.zeros((1, len(CONTROL_DIMS)), dtype=np.int64)
            for _ in range(STEPS):
                state = env.game_state(0)
                agent = env.agent_id(0)
                mate = env.teammate_id(0)
                assert mate is not None
                players = state.players
                assert players[agent].team is not None
                assert players[mate].team == players[agent].team
                assert all(
                    players[p].team not in (None, players[agent].team)
                    for p in env.opponent_ids(0)
                )

                # One player slot, the teammate's, is marked.
                player_slots = slots(
                    obs, PLAYER_SLOTS_AT, len(PLAYER_FEATURES), CONFIG.max_other_players
                )
                teammate_at = PLAYER_FEATURES.index("teammate")
                marked = [s for s in player_slots if s[teammate_at] == 1.0]
                assert len(marked) == 1
                assert sum(s[0] for s in player_slots) == 3.0
                dx, dy = wrapped_displacement(
                    players[agent].x,
                    players[agent].y,
                    players[mate].x,
                    players[mate].y,
                    state.canvas_size_x,
                    state.canvas_size_y,
                )
                rel_x = PLAYER_FEATURES.index("rel_x")
                rel_y = PLAYER_FEATURES.index("rel_y")
                assert marked[0][rel_x] == pytest.approx(
                    np.clip(dx / state.canvas_size_x, -1, 1), abs=1e-5
                )
                assert marked[0][rel_y] == pytest.approx(
                    np.clip(dy / state.canvas_size_y, -1, 1), abs=1e-5
                )

                # The arrow slots hold one enemy flag per arrow, as their owners'
                # teams say.
                arrows = [a for a in state.arrows.values() if not a.destroyed]
                expected = Counter(
                    "own"
                    if a.owner_id == agent
                    else "teammate"
                    if a.owner_id == mate
                    else "enemy"
                    for a in arrows
                )
                arrow_slots = slots(
                    obs, ARROW_SLOTS_AT, len(ARROW_FEATURES), CONFIG.max_tracked_arrows
                )
                present = [s for s in arrow_slots if s[0] == 1.0]
                enemy_at = ARROW_FEATURES.index("enemy")
                own_at = ARROW_FEATURES.index("own")
                observed = Counter(
                    "own"
                    if s[own_at] == 1.0
                    else "enemy"
                    if s[enemy_at] == 1.0
                    else "teammate"
                    for s in present
                )
                if len(arrows) <= CONFIG.max_tracked_arrows:
                    assert observed == expected
                seen.update(observed)

                # After an episode ends the env has reset: the observation and
                # the state are the new episode's first.
                obs = np.asarray(env.step(idle)[0])[0]
        finally:
            env.close()
        assert seen["teammate"] > 0
        assert seen["enemy"] > 0

    @requires_server
    def test_a_team_plays_on_after_the_agent_dies(self, server_url: str) -> None:
        """A gate's 2v2 cell is won or lost by the team: an idle agent's teammate
        still wins episodes the agent died in."""
        env = SteppedVecEnv(
            num_envs=16,
            http_url=server_url,
            seed=461,
            # Its spawn points are far enough apart that a fight outlasts the agent
            map_type="hourglass",
            max_episode_steps=750,
            termination_config=TerminationConfig.last_team_standing(2, 750),
            opponent=RuleBasedOpponent(),
            extra_opponents=[RuleBasedOpponent()],
            teammate=RuleBasedOpponent(),
        )
        episodes: list[dict[str, Any]] = []
        idle = np.zeros((16, len(CONTROL_DIMS)), dtype=np.int64)
        try:
            env.reset()
            for _ in range(6_000):
                _, _, dones, infos = env.step(idle)
                episodes += [infos[i]["episode"] for i in np.flatnonzero(dones)]
                if len(episodes) >= 100:
                    break
        finally:
            env.close()
        assert len(episodes) >= 100
        # The agent stands idle, so its teammate alone wins some of them.
        assert any(e["outcome"] == "win" and e["deaths"] == 1 for e in episodes)
        assert any(e["outcome"] == "loss" for e in episodes)
        assert all(e["deaths"] == 1 for e in episodes if e["outcome"] == "loss")

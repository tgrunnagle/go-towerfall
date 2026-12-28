"""Integration tests for kill-target matches on real stepped rooms (#505): players
respawn, the first to the target wins, and a key held through a death the env never
sees is pressed again.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
Stepped rooms are deterministic for a seed, so each test drives a fixed scenario.
"""

from typing import Any

import numpy as np
import pytest

from bot.controls import Controls
from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import make_opponent
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, PlayerState
from tests.conftest import requires_server
from tests.integration.test_stepped_env import _stomping_controls

IDLE = np.array([Controls().to_action()], dtype=np.int64)
HOLD_JUMP = np.array([Controls(jump=True).to_action()], dtype=np.int64)

DECISION_STEPS = 3
"""Server steps between two decisions of the model opponent."""


class HoldJump:
    """A policy that holds jump at every decision and lets go of nothing."""

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        return np.repeat(HOLD_JUMP, len(observation), axis=0), None


def _agent(env: SteppedVecEnv) -> PlayerState:
    return env.game_state(0).players[env.agent_id(0)]


def _opponent(env: SteppedVecEnv) -> PlayerState:
    return env.game_state(0).players[env.opponent_id(0)]


def _stomp(env: SteppedVecEnv) -> np.ndarray:
    """The agent's action that lands it on the opponent."""
    wanted = _stomping_controls(_agent(env), _opponent(env))
    return np.array([wanted.to_action()], dtype=np.int64)


def _jumped(before: PlayerState, after: PlayerState) -> bool:
    """Whether a player that only ever holds jump pressed it in the last step."""
    return after.jump_count > before.jump_count and after.dy < 0


@pytest.mark.integration
class TestKillTargetRooms:
    """First to a number of kills, on a real server."""

    @requires_server
    def test_match_goes_on_until_the_second_kill(self, server_url: str) -> None:
        """AC1.1: a 1v1 to 2 goes on after the first death with both players alive,
        and ends at one player's second kill."""
        env = SteppedVecEnv(
            1,
            server_url,
            seed=0,
            termination_config=TerminationConfig.kill_target(2),
        )
        first_death_step: int | None = None
        try:
            env.reset()
            for step in range(1_500):
                _, _, dones, infos = env.step(_stomp(env))
                if dones[0]:
                    break
                stats = env.episode_stats(0)
                deaths = stats["episode_deaths"] + stats["episode_opponent_deaths"]
                if deaths and first_death_step is None:
                    first_death_step = step
                    assert deaths == 1
                    assert not _agent(env).dead
                    assert not _opponent(env).dead
        finally:
            env.close()

        assert first_death_step is not None
        assert dones[0], "the match never ended"
        assert step > first_death_step
        info = infos[0]
        episode = info["episode"]
        assert info["TimeLimit.truncated"] is False
        # Two players and no hazards: each death is the other's kill.
        winner, loser = (
            (episode["kills"], episode["deaths"])
            if episode["outcome"] == "win"
            else (episode["deaths"], episode["kills"])
        )
        assert winner == 2, episode
        assert loser < 2
        assert info["termination_reason"] == (
            "target_kills" if episode["outcome"] == "win" else "opponent_target_kills"
        )

    @requires_server
    def test_match_ends_at_the_opponents_second_kill(self, server_url: str) -> None:
        """AC1.1: the other way round. The rule-based bot kills an idle agent, which
        is alive again after the first death, and wins at its second kill."""
        env = SteppedVecEnv(
            1,
            server_url,
            seed=0,
            opponent=make_opponent("rule_based"),
            termination_config=TerminationConfig.kill_target(2),
        )
        played_on = False
        try:
            env.reset()
            for _ in range(1_500):
                _, _, dones, infos = env.step(IDLE)
                if dones[0]:
                    break
                if env.episode_stats(0)["episode_deaths"] == 1:
                    played_on = True
                    assert not _agent(env).dead
                    assert not _opponent(env).dead
        finally:
            env.close()

        assert played_on, "the match did not go on after the first death"
        assert dones[0], "the match never ended"
        assert infos[0]["TimeLimit.truncated"] is False
        assert infos[0]["termination_reason"] == "opponent_target_kills"
        episode = infos[0]["episode"]
        assert (episode["outcome"], episode["kills"], episode["deaths"]) == (
            "loss",
            0,
            2,
        )

    @requires_server
    def test_agent_jumps_again_after_an_unseen_death(self, server_url: str) -> None:
        """AC1.5: the agent holds jump from the start. It jumps once, stands with the
        key down until the rule-based bot kills it, and jumps again on its first
        decision after each respawn, though no state ever showed it dead."""
        env = SteppedVecEnv(
            1,
            server_url,
            seed=0,
            opponent=make_opponent("rule_based"),
            termination_config=TerminationConfig.kill_target(4),
        )
        deaths: list[int] = []
        jumps: list[int] = []
        try:
            env.reset()
            for step in range(1_500):
                before = _agent(env)
                assert not before.dead
                died = env.episode_stats(0)["episode_deaths"]
                _, _, dones, _ = env.step(HOLD_JUMP)
                if dones[0]:
                    break
                if env.episode_stats(0)["episode_deaths"] > died:
                    deaths.append(step)
                elif _jumped(before, _agent(env)):
                    jumps.append(step)
        finally:
            env.close()

        assert len(deaths) == 3, "the match ends at the bot's fourth kill"
        assert jumps == [0, *(d + 1 for d in deaths)]

    @requires_server
    def test_model_opponent_jumps_again_after_a_death_between_decisions(
        self, server_url: str
    ) -> None:
        """AC1.5: a model opponent holds jump and decides every third server step.
        The rule-based bot in the other seat kills it, sometimes on a step after which
        it does not decide. It jumps again at its next decision, not earlier."""
        env = SteppedVecEnv(
            1,
            server_url,
            seed=0,
            opponent=ModelOpponent(
                lambda _model_id: HoldJump(),
                lambda _env, _episode: "holds-jump",
                decision_ticks=lambda _model_id: (
                    DECISION_STEPS * DEFAULT_TICKS_PER_STEP
                ),
            ),
            extra_opponents=[make_opponent("rule_based")],
            termination_config=TerminationConfig.kill_target(10, None),
        )
        deaths: list[int] = []
        jumps: list[int] = []
        try:
            env.reset()
            model = env.opponent_id(0)
            died = 0
            for step in range(3_000):
                before = env.game_state(0).players[model]
                assert not before.dead
                _, _, dones, _ = env.step(HOLD_JUMP)
                if dones[0]:
                    break
                now = env._rooms[0].deaths[model]
                if now > died:
                    deaths.append(step)
                elif _jumped(before, env.game_state(0).players[model]):
                    jumps.append(step)
                died = now
        finally:
            env.close()

        between = [d for d in deaths if (d + 1) % DECISION_STEPS]
        assert between, f"it never died between two decisions: {deaths}"
        next_decisions = [d + DECISION_STEPS - d % DECISION_STEPS for d in deaths]
        assert jumps == [0, *next_decisions]

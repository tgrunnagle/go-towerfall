"""Integration tests for the opponent stages against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). An idle or a random agent plays one-life episodes in stepped rooms
against each stage, so an agent's loss is the opponent's win. AC numbers refer to issue #168.
"""

from collections import Counter
from typing import Literal

import numpy as np
import pytest

from bot.controls import CONTROL_DIMS
from bot.gym import SteppedVecEnv, TerminationConfig, make_opponent
from bot.gym.opponents import OpponentStage
from tests.conftest import requires_server

NUM_ENVS = 10
EPISODES_PER_ENV = 10
EPISODES = NUM_ENVS * EPISODES_PER_ENV
MAX_EPISODE_STEPS = 750

Agent = Literal["idle", "random"]


def agent_actions(agent: Agent, env: SteppedVecEnv) -> np.ndarray:
    if agent == "idle":
        return np.zeros((env.num_envs, len(CONTROL_DIMS)), dtype=np.int64)
    return np.stack([env.action_space.sample() for _ in range(env.num_envs)])


def agent_outcomes(
    server_url: str, stage: OpponentStage, agent: Agent, map_type: str = "default"
) -> Counter[str]:
    """Outcomes of each env's first EPISODES_PER_ENV one-life episodes.

    Every env counts the same number: kills end episodes early, so counting
    the first episodes to finish anywhere would leave out draws.
    """
    env = SteppedVecEnv(
        num_envs=NUM_ENVS,
        http_url=server_url,
        seed=125,
        map_type=map_type,
        opponent=make_opponent(stage),
        termination_config=TerminationConfig.one_life(MAX_EPISODE_STEPS),
        room_name_prefix="OpponentStages",
    )
    env.action_space.seed(125)
    outcomes: Counter[str] = Counter()
    counted = [0] * NUM_ENVS
    try:
        env.reset()
        while min(counted) < EPISODES_PER_ENV:
            _, _, dones, infos = env.step(agent_actions(agent, env))
            for i, (done, info) in enumerate(zip(dones, infos, strict=True)):
                if done and counted[i] < EPISODES_PER_ENV:
                    counted[i] += 1
                    outcomes[info["episode"]["outcome"]] += 1
    finally:
        env.close()
    assert outcomes.total() == EPISODES
    print(f"{stage} on {map_type} against {agent}: {dict(outcomes)}")
    return outcomes


class TestOpponentStages:
    """The rule-based stage wins when it should; the stationary one never does."""

    @requires_server
    @pytest.mark.parametrize(("agent", "wins"), [("idle", 95), ("random", 50)])
    def test_rule_based_wins_on_default_map(
        self, server_url: str, agent: Agent, wins: int
    ) -> None:
        """AC3.1: an idle agent almost always loses, a random one at least half."""
        outcomes = agent_outcomes(server_url, "rule_based", agent)
        assert outcomes["loss"] >= wins, outcomes

    @requires_server
    @pytest.mark.slow
    @pytest.mark.parametrize("map_type", ["gauntlet", "tower_1"])
    def test_rule_based_beats_idle_agent_on_other_maps(
        self, server_url: str, map_type: str
    ) -> None:
        """AC3.2: platforms stop it often, since it does not find a way around.

        The issue asks for 40, set when players could spawn on one point. With
        separate spawns (#172) six seeds gave 32 to 49 wins, 40 on average, so
        the issue's author lowered it to 30.
        """
        outcomes = agent_outcomes(server_url, "rule_based", "idle", map_type)
        assert outcomes["loss"] >= 30, outcomes

    @requires_server
    def test_stationary_never_beats_random_agent(self, server_url: str) -> None:
        outcomes = agent_outcomes(server_url, "stationary", "random")
        assert outcomes["loss"] == 0, outcomes

"""Integration tests for the opponent stages against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). A random-action agent plays one-life episodes in stepped rooms
against each stage.
"""

from collections import Counter

import numpy as np

from bot.gym import SteppedVecEnv, TerminationConfig, make_opponent
from bot.gym.opponents import OpponentStage
from tests.conftest import requires_server

EPISODES = 50
NUM_ENVS = 10
MAX_EPISODE_STEPS = 750


def _random_agent_outcomes(server_url: str, stage: OpponentStage) -> Counter[str]:
    """Outcomes of the first EPISODES one-life episodes of a random agent."""
    env = SteppedVecEnv(
        num_envs=NUM_ENVS,
        http_url=server_url,
        seed=125,
        opponent=make_opponent(stage),
        termination_config=TerminationConfig.one_life(MAX_EPISODE_STEPS),
        room_name_prefix="OpponentStages",
    )
    env.action_space.seed(125)
    outcomes: Counter[str] = Counter()
    try:
        env.reset()
        while outcomes.total() < EPISODES:
            actions = np.stack([env.action_space.sample() for _ in range(NUM_ENVS)])
            _, _, dones, infos = env.step(actions)
            for done, info in zip(dones, infos, strict=True):
                if done and outcomes.total() < EPISODES:
                    outcomes[info["episode"]["outcome"]] += 1
    finally:
        env.close()
    return outcomes


class TestOpponentStages:
    """AC2.3: the rule-based stage can beat a random agent; the stationary cannot."""

    @requires_server
    def test_rule_based_beats_random_agent_sometimes(self, server_url: str) -> None:
        outcomes = _random_agent_outcomes(server_url, "rule_based")
        assert outcomes.total() == EPISODES
        assert outcomes["loss"] >= 1, outcomes

    @requires_server
    def test_stationary_never_beats_random_agent(self, server_url: str) -> None:
        outcomes = _random_agent_outcomes(server_url, "stationary")
        assert outcomes.total() == EPISODES
        assert outcomes["loss"] == 0, outcomes

"""Integration tests for the opponent stages against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). An idle or a random agent plays one-life episodes in stepped rooms
against each stage, so an agent's loss is the opponent's win. AC numbers refer to
issue #168 unless they name another.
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
SEED = 125

Agent = Literal["idle", "random"]


def agent_actions(agent: Agent, env: SteppedVecEnv) -> np.ndarray:
    if agent == "idle":
        return np.zeros((env.num_envs, len(CONTROL_DIMS)), dtype=np.int64)
    return np.stack([env.action_space.sample() for _ in range(env.num_envs)])


def count_outcomes(episodes: list[list[tuple[str, int]]]) -> Counter[str]:
    outcomes = Counter(outcome for env in episodes for outcome, _ in env)
    assert outcomes.total() == EPISODES
    return outcomes


def agent_episodes(
    server_url: str, stage: OpponentStage, agent: Agent, map_type: str = "default"
) -> list[list[tuple[str, int]]]:
    """Outcome and length of each env's first EPISODES_PER_ENV one-life episodes.

    Every env counts the same number: kills end episodes early, so counting
    the first episodes to finish anywhere would leave out draws.
    """
    env = SteppedVecEnv(
        num_envs=NUM_ENVS,
        http_url=server_url,
        seed=SEED,
        map_type=map_type,
        opponent=make_opponent(stage, SEED),
        termination_config=TerminationConfig.one_life(MAX_EPISODE_STEPS),
        room_name_prefix="OpponentStages",
    )
    env.action_space.seed(SEED)
    episodes: list[list[tuple[str, int]]] = [[] for _ in range(NUM_ENVS)]
    try:
        env.reset()
        while min(map(len, episodes)) < EPISODES_PER_ENV:
            _, _, dones, infos = env.step(agent_actions(agent, env))
            for counted, done, info in zip(episodes, dones, infos, strict=True):
                if done and len(counted) < EPISODES_PER_ENV:
                    counted.append((info["episode"]["outcome"], info["episode"]["l"]))
    finally:
        env.close()
    outcomes = dict(count_outcomes(episodes))
    print(f"{stage} on {map_type} against {agent}: {outcomes}")
    return episodes


def episode_differences(
    first: list[list[tuple[str, int]]], second: list[list[tuple[str, int]]]
) -> str:
    """Where two runs' episodes differ, for an assertion message.

    Names both runs' outcome counts and each differing episode by env and
    episode index, with its (outcome, length) in each run, so that a failure
    shows whether the runs diverged once or throughout.
    """
    differing = [
        f"env {env} episode {episode}: {a} then {b}"
        for env, (envs_a, envs_b) in enumerate(zip(first, second, strict=True))
        for episode, (a, b) in enumerate(zip(envs_a, envs_b, strict=True))
        if a != b
    ]
    return (
        f"{len(differing)} of {EPISODES} episodes differ; outcomes "
        f"{dict(count_outcomes(first))} then {dict(count_outcomes(second))}: "
        + "; ".join(differing)
    )


def agent_outcomes(
    server_url: str, stage: OpponentStage, agent: Agent, map_type: str = "default"
) -> Counter[str]:
    """Outcomes of the episodes `agent_episodes` plays."""
    return count_outcomes(agent_episodes(server_url, stage, agent, map_type))


class TestOpponentStages:
    """The rule-based stage wins when it should; the stationary one rarely does."""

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
    @pytest.mark.parametrize(("map_type", "wins"), [("sky_islands", 90), ("keep", 40)])
    def test_rule_based_beats_idle_agent_on_other_maps(
        self, server_url: str, map_type: str, wins: int
    ) -> None:
        """AC3.2, on maps that replace the issue's gauntlet and tower_1 (#177).

        Six seeds gave 100 wins each on sky_islands and 56 to 72 on keep, where
        walls stop the bot often, since it does not find a way around. It never
        wins on tower_1 or switchback: it takes the shortest way to the enemy,
        which can lead across an edge of the room that a wall closes.
        """
        outcomes = agent_outcomes(server_url, "rule_based", "idle", map_type)
        assert outcomes["loss"] >= wins, outcomes

    @requires_server
    def test_varied_beats_idle_agent_and_repeats(self, server_url: str) -> None:
        """AC1.4 of #169: it mostly wins, and the seed decides every episode.

        It won all 100 episodes at the seed, so the 80 leave a wide margin. A
        second run must repeat every episode's outcome and length; a failure
        lists the episodes that differ.
        """
        episodes = agent_episodes(server_url, "rule_based_varied", "idle")
        outcomes = count_outcomes(episodes)
        assert outcomes["loss"] >= 80, outcomes
        repeated = agent_episodes(server_url, "rule_based_varied", "idle")
        assert repeated == episodes, episode_differences(episodes, repeated)

    @requires_server
    def test_stationary_rarely_beats_random_agent(self, server_url: str) -> None:
        """The stationary opponent wins only by falling on the agent from its spawn.

        It sends no input, but it spawns in the air, and landing on a player
        kills it (#273). It won 81 of 4,000 episodes (2.0%), all on step 10, the
        step that ends its fall. At that rate more than 6 losses in 100 episodes
        have a chance of 0.4%, and a later loss has another cause.
        """
        episodes = agent_episodes(server_url, "stationary", "random")
        outcomes = count_outcomes(episodes)
        assert outcomes["loss"] <= 6, outcomes
        loss_steps = [
            steps for env in episodes for outcome, steps in env if outcome == "loss"
        ]
        assert all(steps <= 10 for steps in loss_steps), loss_steps

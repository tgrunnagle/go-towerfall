"""Integration tests for the stepped vector environment against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). Stepped rooms are deterministic for a seed, so each test drives a
fixed scenario and checks what the game did.
"""

import math
import time
from collections.abc import Sequence

import numpy as np
import pytest

from bot.bots.base_bot import BotAction
from bot.controls import (
    CONTROL_DIMS,
    NUM_AIM_BUCKETS,
    RADIANS_PER_AIM_BUCKET,
    Controls,
    Move,
    controls_in_effect,
    map_controls,
)
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import GameState, PlayerState
from tests.conftest import requires_server

THROUGHPUT_ENVS = 8
THROUGHPUT_STEPS = 5_000
THROUGHPUT_FLOOR = 1_000
"""Env-steps per second the environment must sustain (AC1.4)."""

HOLD_RIGHT = np.array([Controls(move=Move.RIGHT).to_action()], dtype=np.int64)


class AimedShooter:
    """An opponent that aims at the agent and fires fully charged shots.

    It holds shoot for `hold_steps` steps, releases for one, and repeats,
    through the same control mapping the agent uses.
    """

    def __init__(self, hold_steps: int = 25) -> None:
        self.hold_steps = hold_steps
        self._step = 0
        self._previous: dict[int, Controls] = {}

    def __call__(
        self, states: Sequence[GameState], player_ids: Sequence[str]
    ) -> list[list[BotAction]]:
        batch: list[list[BotAction]] = []
        for i, (state, player_id) in enumerate(zip(states, player_ids, strict=True)):
            me = state.players[player_id]
            target = next(p for pid, p in state.players.items() if pid != player_id)
            angle = math.atan2(target.y - me.y, target.x - me.x) % (2 * math.pi)
            aim = round(angle / RADIANS_PER_AIM_BUCKET) % NUM_AIM_BUCKETS
            shoot = self._step % (self.hold_steps + 1) != self.hold_steps
            wanted = Controls(shoot=shoot, aim=aim)
            previous = self._previous.get(i, Controls())
            batch.append(
                map_controls(
                    previous, wanted, me, state.canvas_size_x, state.canvas_size_y
                )
            )
            self._previous[i] = controls_in_effect(wanted, me)
        self._step += 1
        return batch


class JumpOnce:
    """An opponent that jumps on its first step and then stands still."""

    def __init__(self) -> None:
        self._jumped = False

    def __call__(
        self, states: Sequence[GameState], player_ids: Sequence[str]
    ) -> list[list[BotAction]]:
        batch: list[list[BotAction]] = []
        for _ in states:
            events: list[BotAction] = [] if self._jumped else [("w", True)]
            batch.append(events)
        self._jumped = True
        return batch


def _agent(env: SteppedVecEnv, index: int = 0) -> PlayerState:
    return env.game_state(index).players[env.agent_id(index)]


def _agent_deaths(env: SteppedVecEnv, index: int = 0) -> int:
    return env.episode_stats(index)["episode_deaths"]


@pytest.mark.integration
class TestSteppedEnvBehaviour:
    """What the game does when driven through the environment."""

    @requires_server
    def test_move_right_resumes_after_wall_and_respawn(self, server_url: str) -> None:
        """AC1.5: held move right is moving again within two steps of respawning.

        The agent holds move right the whole time. On the default map walking
        off the right edge wraps it onto the floor's left face, which stops
        it; an opponent that aims at it shoots it, and the server respawns it
        within the tick. Which seeds bring a kill after a wall stop depends on
        where the two players spawn, so several seeds are driven and every
        such kill is checked.
        """
        recoveries: list[list[float]] = []
        for seed in range(10):
            env = SteppedVecEnv(
                num_envs=1,
                http_url=server_url,
                seed=seed,
                opponent=AimedShooter(),
                termination_config=TerminationConfig(
                    max_timesteps=None, max_deaths=None
                ),
            )
            try:
                env.reset()
                previous = _agent(env)
                deaths = 0
                stopped_by_wall = False
                for _ in range(300):
                    env.step(HOLD_RIGHT)
                    agent = _agent(env)
                    died = _agent_deaths(env) > deaths
                    deaths = _agent_deaths(env)
                    if died and stopped_by_wall:
                        # The respawn zeroed velocity; the held control restores it.
                        later = []
                        for _ in range(2):
                            env.step(HOLD_RIGHT)
                            later.append(_agent(env).dx)
                        recoveries.append(later)
                        stopped_by_wall = False
                        agent = _agent(env)
                    elif (
                        not died
                        and not agent.dead
                        and previous.dx > 0
                        and agent.dx == 0
                    ):
                        stopped_by_wall = True
                    previous = agent
            finally:
                env.close()

        assert recoveries, "no seed brought a kill after a wall stop"
        assert all(any(dx > 0 for dx in later) for later in recoveries), recoveries

    @requires_server
    @pytest.mark.parametrize("seed", range(10))
    def test_held_shot_flies_along_aim(self, server_url: str, seed: int) -> None:
        """AC1.6: 10 steps of shoot at aim bucket 0, then release, fires along +x.

        The two players can spawn on the same spot, where the shot would hit
        the opponent at once, so the opponent jumps out of the line of fire.
        """
        env = SteppedVecEnv(
            num_envs=1, http_url=server_url, seed=seed, opponent=JumpOnce()
        )
        try:
            env.reset()
            hold = np.array([Controls(shoot=True, aim=0).to_action()], dtype=np.int64)
            release = np.array([Controls(aim=0).to_action()], dtype=np.int64)
            for _ in range(10):
                env.step(hold)
            assert _agent(env).shooting
            env.step(release)
            state = env.game_state(0)
            own_arrows = [
                arrow
                for arrow in state.arrows.values()
                if arrow.owner_id == env.agent_id(0) and not arrow.destroyed
            ]
            assert any(arrow.dx > 0 for arrow in own_arrows), own_arrows
        finally:
            env.close()

    @requires_server
    def test_same_seed_same_actions_same_observations(self, server_url: str) -> None:
        """AC1.7: two environments with one run seed see identical observations."""
        envs = [
            SteppedVecEnv(num_envs=2, http_url=server_url, seed=11) for _ in range(2)
        ]
        try:
            first, second = (np.asarray(env.reset()) for env in envs)
            np.testing.assert_array_equal(first, second)
            rng = np.random.default_rng(3)
            for step in range(200):
                actions = rng.integers(0, CONTROL_DIMS, size=(2, len(CONTROL_DIMS)))
                (obs_a, rew_a, done_a, _), (obs_b, rew_b, done_b, _) = (
                    env.step(actions) for env in envs
                )
                np.testing.assert_array_equal(
                    np.asarray(obs_a), np.asarray(obs_b), err_msg=f"step {step}"
                )
                np.testing.assert_array_equal(rew_a, rew_b)
                np.testing.assert_array_equal(done_a, done_b)
        finally:
            for env in envs:
                env.close()


@pytest.mark.integration
@pytest.mark.slow
class TestThroughput:
    """The environment meets its throughput floor against a local server."""

    @requires_server
    def test_random_actions_sustain_floor(self, server_url: str) -> None:
        """AC1.4: 8 envs, random actions, 5,000 vector steps, >= 1,000 env-steps/s."""
        env = SteppedVecEnv(num_envs=THROUGHPUT_ENVS, http_url=server_url, seed=0)
        rng = np.random.default_rng(0)
        actions = rng.integers(
            0, CONTROL_DIMS, size=(THROUGHPUT_STEPS, THROUGHPUT_ENVS, len(CONTROL_DIMS))
        )
        try:
            env.reset()
            episodes = 0
            start = time.perf_counter()
            for step_actions in actions:
                _, _, dones, _ = env.step(step_actions)
                episodes += int(dones.sum())
            elapsed = time.perf_counter() - start
        finally:
            env.close()

        rate = THROUGHPUT_STEPS * THROUGHPUT_ENVS / elapsed
        print(
            f"\n{THROUGHPUT_STEPS} vector steps x {THROUGHPUT_ENVS} envs in "
            f"{elapsed:.2f} s: {rate:,.0f} env-steps/s ({episodes} episodes ended)"
        )
        assert rate >= THROUGHPUT_FLOOR, f"{rate:,.0f} env-steps/s"

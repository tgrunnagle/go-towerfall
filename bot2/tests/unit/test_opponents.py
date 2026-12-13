"""Unit tests for the opponent stages, against an in-memory server."""

from typing import Any

import numpy as np
import pytest

from bot.bots import RuleBasedBotConfig
from bot.controls import CONTROL_DIMS
from bot.gym import (
    RuleBasedOpponent,
    SteppedVecEnv,
    TerminationConfig,
    make_opponent,
    stationary_opponent,
)
from bot.gym.opponents import unknown_opponent_message
from bot.models import GameState, PlayerState
from tests.unit.fake_training_server import FakeTrainingServer, player_state


def make_env(server: FakeTrainingServer, num_envs: int, **kwargs: Any) -> SteppedVecEnv:
    return SteppedVecEnv(
        num_envs=num_envs,
        http_url="http://fake",
        transport=server.transport,
        seed=0,
        **kwargs,
    )


def idle(num_envs: int) -> np.ndarray:
    return np.zeros((num_envs, len(CONTROL_DIMS)), dtype=np.int64)


def opponent_events(step_body: dict[str, Any], room: int) -> list[dict[str, Any]]:
    entry = step_body["rooms"][room]
    return entry.get("actions", {}).get(f"opponent-{room}", [])


class TestRuleBasedOpponent:
    """The rule-based stage: events in the agent's step request, sim-time shots."""

    def test_events_ride_in_step_request(self) -> None:
        """AC2.1: every env's opponent events go in the one step request."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=3, opponent=make_opponent("rule_based"))
        env.reset()
        for _ in range(5):
            before = len(server.requests)
            env.step(idle(3))
            assert len(server.requests) - before == 1
        first_step = server.step_requests()[1]
        for room in range(3):
            events = opponent_events(first_step, room)
            # The opponent (x=600) walks left toward the agent (x=200) and
            # starts charging a shot at it.
            assert {"type": "key", "key": "A", "isDown": True} in events
            clicks = [e for e in events if e["type"] == "click"]
            assert len(clicks) == 1 and clicks[0]["isDown"] is True
        env.close()

    def test_moving_bot_sends_no_second_key_down(self) -> None:
        """Walking shows in the bot's velocity, so the key is not repeated."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=1, opponent=make_opponent("rule_based"))
        env.reset()
        for _ in range(3):
            env.step(idle(1))
        assert [
            [e for e in opponent_events(body, 0) if e["type"] == "key"]
            for body in server.step_requests()[1:]
        ] == [[{"type": "key", "key": "A", "isDown": True}], [], []]
        env.close()

    def test_events_are_forwarded_unfiltered(self) -> None:
        """A key pressed again at a wall goes out again."""
        opponent = RuleBasedOpponent()
        stopped = GameState(
            players={
                "me": PlayerState.model_validate(
                    player_state("me", x=600.0, jump_count=2)
                ),
                "you": PlayerState.model_validate(player_state("you", x=200.0)),
            }
        )
        for t in (1000, 1080, 1160):
            [events] = opponent([stopped], ["me"], [t])
            assert ("a", True) in events

    def test_release_follows_sim_time(self) -> None:
        """The charged shot is released after its duration of sim time."""
        charge_sec = 1.0
        server = FakeTrainingServer()
        server.agent_state = {"x": 400.0}
        env = make_env(
            server,
            num_envs=1,
            opponent=RuleBasedOpponent(RuleBasedBotConfig(min_charge_sec=charge_sec)),
            ticks_per_step=5,
        )
        env.reset()
        charge_steps = round(charge_sec / (5 * 0.02))
        for _ in range(charge_steps + 1):
            env.step(idle(1))
        clicks = [
            (i, e["isDown"])
            for i, body in enumerate(server.step_requests()[1:])
            for e in opponent_events(body, 0)
            if e["type"] == "click"
        ]
        assert clicks == [(0, True), (charge_steps, False)]
        env.close()

    def test_reset_when_episode_ends(self) -> None:
        """An ended episode starts that env's bot afresh; the others go on."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            opponent=make_opponent("rule_based"),
            termination_config=TerminationConfig.one_life(max_timesteps=100),
        )
        env.reset()
        env.step(idle(2))
        server.kill_agent(0)
        env.step(idle(2))
        env.step(idle(2))
        after_reset = server.step_requests()[-1]
        # The reset env's bot walks and presses from a standstill, with no jump
        # for a wall; the other is already moving and charging.
        sent = [
            [(e.get("key"), e["isDown"]) for e in opponent_events(after_reset, room)]
            for room in range(2)
        ]
        assert sent == [[("A", True), (None, True)], []]
        env.close()


class TestMakeOpponent:
    def test_stages(self) -> None:
        assert make_opponent("stationary") is stationary_opponent
        assert isinstance(make_opponent("rule_based"), RuleBasedOpponent)
        assert make_opponent("rule_based") is not make_opponent("rule_based")

    def test_unknown_stage(self) -> None:
        with pytest.raises(ValueError, match="stationary, rule_based") as excinfo:
            make_opponent("ppo_gen_000")  # type: ignore[arg-type]
        # The same message the config and the CLI give.
        assert str(excinfo.value) == unknown_opponent_message("ppo_gen_000")

    def test_stationary_sends_nothing(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        env.step(idle(2))
        assert all(
            opponent_events(server.step_requests()[-1], room) == [] for room in range(2)
        )
        env.close()

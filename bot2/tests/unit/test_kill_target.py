"""Unit tests for kill-target matches (#505): who wins, the step limit, deaths nobody
is credited with, and the keys a death the env never sees lets go of."""

from typing import Any

import numpy as np
import pytest

from bot.controls import Controls
from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import Opponent, stationary_opponent
from bot.gym.reward import RewardConfig
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from tests.unit.fake_training_server import FakeTrainingServer

AGENT = 0
"""The agent in a script of kills; the opponents are 1, 2 and 3, in seat order."""

IDLE = np.array([Controls().to_action()], dtype=np.int64)
JUMP = np.array([Controls(jump=True).to_action()], dtype=np.int64)
JUMP_DIVE_DASH = np.array(
    [Controls(jump=True, dive=True, dash=True).to_action()], dtype=np.int64
)


class HoldJump:
    """A policy that always holds jump."""

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        return np.repeat(JUMP, len(observation), axis=0), None


def make_env(
    server: FakeTrainingServer,
    opponents: int = 1,
    *,
    kills: int = 3,
    max_steps: int = 1_500,
    reward_config: RewardConfig | None = None,
    teammate: Opponent | None = None,
) -> SteppedVecEnv:
    return SteppedVecEnv(
        1,
        "http://fake",
        transport=server.transport,
        seed=0,
        extra_opponents=[stationary_opponent] * (opponents - 1),
        teammate=teammate,
        reward_config=reward_config,
        termination_config=TerminationConfig.kill_target(kills, max_steps),
    )


def players(env: SteppedVecEnv) -> list[str]:
    """The agent's ID, then the opponents'."""
    return [env.agent_id(0), *env.opponent_ids(0)]


def keys_sent(server: FakeTrainingServer, player_id: str) -> list[tuple[str, bool]]:
    """The key events the last step request carried for a player."""
    actions = server.step_requests()[-1]["rooms"][0].get("actions", {})
    return [
        (event["key"], event["isDown"])
        for event in actions.get(player_id, [])
        if event["type"] == "key"
    ]


class TestKillTarget:
    """A match in which players respawn and the first to a number of kills wins."""

    @pytest.mark.parametrize(
        ("steps", "ended_at", "outcome", "reason"),
        [
            pytest.param(
                [[(0, 1)], [(0, 2)], [(1, 0)], [(0, 1)]],
                4,
                "win",
                "target_kills",
                id="agent-third-kill",
            ),
            pytest.param(
                [[(0, 1), (0, 2)], [(2, 1)], [(2, 0)], [(2, 3)]],
                4,
                "loss",
                "opponent_target_kills",
                id="one-opponent-third-kill",
            ),
            pytest.param(
                [[(1, 0)], [(2, 0)], [(3, 0)]],
                None,
                None,
                None,
                id="opponents-one-each",
            ),
            pytest.param(
                [[(0, 1), (0, 2), (3, 1), (3, 2)], [(0, 1), (3, 0)]],
                2,
                "loss",
                "opponent_target_kills",
                id="both-in-one-step",
            ),
        ],
    )
    def test_outcome(
        self,
        steps: list[list[tuple[int, int]]],
        ended_at: int | None,
        outcome: str | None,
        reason: str | None,
    ) -> None:
        """AC1.2: a match to 3 with three opponents, as (killer, victim) per step."""
        server = FakeTrainingServer()
        env = make_env(server, opponents=3)
        env.reset()
        ids = players(env)

        ended: list[tuple[int, dict[str, Any]]] = []
        for number, kills in enumerate(steps, start=1):
            for killer, victim in kills:
                server.kill(0, ids[killer], ids[victim], respawn=True)
            _, _, dones, infos = env.step(IDLE)
            if dones[0]:
                ended.append((number, infos[0]))
                break

        if ended_at is None:
            assert ended == []
            return
        ((number, info),) = ended
        assert number == ended_at
        assert info["episode"]["outcome"] == outcome
        assert info["termination_reason"] == reason
        assert info["TimeLimit.truncated"] is False

    @pytest.mark.parametrize(
        ("agent_kills", "opponent_kills", "outcome"),
        [(2, 1, "win"), (1, 2, "loss"), (1, 1, "draw"), (0, 0, "draw")],
    )
    def test_step_limit(
        self, agent_kills: int, opponent_kills: int, outcome: str
    ) -> None:
        """AC1.3: at the limit the match is truncated and the leader wins, with the
        win reward, as the agent leads every opponent."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            opponents=2,
            max_steps=5,
            reward_config=RewardConfig(timestep_penalty=0.0, win_reward=0.5),
        )
        env.reset()
        agent, first, second = players(env)
        for _ in range(agent_kills):
            server.kill(0, agent, first, respawn=True)
        for _ in range(opponent_kills):
            server.kill(0, second, agent, respawn=True)

        for step in range(1, 6):
            _, _, dones, infos = env.step(IDLE)
            assert bool(dones[0]) == (step == 5)
        info = infos[0]
        assert info["TimeLimit.truncated"] is True
        assert info["episode"]["outcome"] == outcome
        assert info["episode"]["l"] == 5
        assert info["episode"]["r"] == pytest.approx(
            agent_kills - opponent_kills + (0.5 if outcome == "win" else 0.0)
        )

    def test_uncredited_death(self) -> None:
        """AC1.4: a death on spikes costs the agent the death penalty, gives no
        opponent a kill, and the match goes on: the opponent, at 2 of 3 kills, has
        not won, and the match is still a draw between them at the limit."""
        server = FakeTrainingServer()
        env = make_env(
            server, max_steps=3, reward_config=RewardConfig(timestep_penalty=0.0)
        )
        env.reset()
        for _ in range(2):
            server.kill_agent(0)
            server.kill_opponent(0)
        env.step(IDLE)

        server.kill_agent_by_hazard(0)
        _, rewards, dones, _ = env.step(IDLE)
        assert rewards[0] == pytest.approx(-1.0)
        assert not dones[0]

        _, _, dones, infos = env.step(IDLE)
        assert dones[0]
        episode = infos[0]["episode"]
        assert (episode["kills"], episode["deaths"]) == (2, 3)
        assert episode["outcome"] == "draw"

    @pytest.mark.parametrize("opponents", [1, 3])
    def test_rooms_respawn(self, opponents: int) -> None:
        """Kill-target rooms, a free-for-all's too, are created without
        disableRespawn, and with the respawn inside the tick."""
        server = FakeTrainingServer()
        make_env(server, opponents).reset()
        (created,) = [b for path, b in server.requests if path == "/api/createGame"]
        assert "disableRespawn" not in created
        assert created["disableRespawnTimer"] is True

    def test_extra_kills_of_the_last_step_do_not_count(self) -> None:
        """A step in which the agent kills past the target counts and rewards only
        the kills up to it."""
        server = FakeTrainingServer()
        env = make_env(server, reward_config=RewardConfig(timestep_penalty=0.0))
        env.reset()
        for _ in range(5):
            server.kill_opponent(0)
        _, rewards, dones, infos = env.step(IDLE)
        assert dones[0]
        assert infos[0]["episode"]["kills"] == 3
        assert rewards[0] == pytest.approx(3.0)

    def test_agent_presses_held_keys_again_after_an_unseen_death(self) -> None:
        """The agent holds jump, dive and dash; after a death that the state never
        shows, each is pressed again without a release."""
        server = FakeTrainingServer()
        env = make_env(server)
        env.reset()
        agent = env.agent_id(0)
        pressed = [("W", True), ("S", True), ("SPACE", True)]
        env.step(JUMP_DIVE_DASH)
        assert keys_sent(server, agent) == pressed
        env.step(JUMP_DIVE_DASH)
        assert keys_sent(server, agent) == []

        server.kill_agent(0)
        env.step(JUMP_DIVE_DASH)
        assert not env.game_state(0).players[agent].dead
        env.step(JUMP_DIVE_DASH)
        assert keys_sent(server, agent) == pressed
        env.step(JUMP_DIVE_DASH)
        assert keys_sent(server, agent) == []

    def test_first_death_of_the_next_episode_counts(self) -> None:
        """Deaths are counted anew in each episode: a death on the first step of a
        second match lets go of the keys, though the first match had more deaths."""
        server = FakeTrainingServer()
        env = make_env(server)
        env.reset()
        for _ in range(3):
            server.kill_agent(0)
            _, _, dones, infos = env.step(JUMP)
        assert dones[0]
        assert infos[0]["episode"]["deaths"] == 3

        agent = env.agent_id(0)
        server.kill_agent(0)
        env.step(JUMP)
        assert keys_sent(server, agent) == [("W", True)]
        env.step(JUMP)
        assert keys_sent(server, agent) == [("W", True)]
        env.step(JUMP)
        assert keys_sent(server, agent) == []

    def test_model_opponent_remembers_a_death_until_it_decides(self) -> None:
        """A model that decides every 3 server steps dies on the second one: it
        presses its held jump again at its next decision, and not before. The other
        seat's model, which lived, does not."""
        server = FakeTrainingServer()
        policy = HoldJump()

        def model() -> ModelOpponent:
            return ModelOpponent(
                lambda _: policy,
                lambda _env, _episode: "m",
                decision_ticks=lambda _: 12,
            )

        env = SteppedVecEnv(
            1,
            "http://fake",
            transport=server.transport,
            seed=0,
            opponent=model(),
            extra_opponents=[model()],
            termination_config=TerminationConfig.kill_target(3),
        )
        env.reset()
        agent, dies, lives = players(env)
        sent: list[tuple[list[Any], list[Any]]] = []
        for step in range(9):
            if step == 4:
                server.kill(0, agent, dies, respawn=True)
            env.step(IDLE)
            sent.append((keys_sent(server, dies), keys_sent(server, lives)))

        jump = [("W", True)]
        assert [step for step, (d, _) in enumerate(sent) if d == jump] == [0, 6]
        assert [step for step, (_, a) in enumerate(sent) if a == jump] == [0]
        assert all(d in ([], jump) and a in ([], jump) for d, a in sent)

    def test_refuses_teams(self) -> None:
        with pytest.raises(ValueError, match="kill-target match has no teams"):
            make_env(FakeTrainingServer(), opponents=2, teammate=stationary_opponent)

    @pytest.mark.parametrize(
        "values",
        [
            {"target_kills": None, "max_deaths": None},
            {"target_kills": 3, "max_deaths": 5},
            {"target_kills": 3, "max_deaths": None, "max_opponent_deaths": 3},
            {"target_kills": 3, "max_deaths": None, "target_score_diff": 2},
        ],
    )
    def test_config_refuses_other_ends(self, values: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="any_player needs target_kills"):
            TerminationConfig(any_player=True, **values)

    def test_preset_defaults(self) -> None:
        config = TerminationConfig.kill_target()
        assert (config.target_kills, config.max_timesteps) == (5, 1_500)

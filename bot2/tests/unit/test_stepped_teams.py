"""Unit tests for the stepped environment's 2v2 rooms with teams (#460).

Against the in-memory server, which puts each player on the team its join names
and reports it.

Tests cover:
- Rooms created with teams, the joins' teams, and the seat draw that keeps them
- What a refused create and a reset with other teams stop the env with
- Scoring: the learner's death, the teammate's kills, causes and the step limit
"""

from collections import Counter

import numpy as np
import pytest

from bot.gym.reward import RewardConfig
from bot.gym.stepped_env import SteppedEnvError, SteppedVecEnv
from bot.gym.termination import TerminationConfig
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.test_stepped_env import RecordingOpponent, idle_actions, make_env

REWARDS = RewardConfig(
    kill_reward=1.0,
    death_penalty=-1.0,
    timestep_penalty=0.0,
    win_reward=2.0,
    teammate_kill_reward=0.25,
)


def make_team_env(
    server: FakeTrainingServer, num_envs: int = 1, **kwargs: object
) -> tuple[SteppedVecEnv, RecordingOpponent, list[RecordingOpponent]]:
    """A 2v2 env, reset: its teammate and its two opponents."""
    teammate = RecordingOpponent("w")
    opponents = [RecordingOpponent("a"), RecordingOpponent("d")]
    options: dict[str, object] = {"reward_config": REWARDS, **kwargs}
    env = make_env(
        server,
        num_envs,
        opponent=opponents[0],
        extra_opponents=opponents[1:],
        teammate=teammate,
        **options,
    )
    env.reset()
    return env, teammate, opponents


def step(env: SteppedVecEnv) -> tuple[float, bool, dict]:
    _, rewards, dones, infos = env.step(idle_actions(env.num_envs))
    return float(rewards[0]), bool(dones[0]), infos[0]


class TestSteppedTeams:
    """Two against two: the agent and its teammate against the other team."""

    def test_rooms_have_teams_and_the_seats_keep_them(self) -> None:
        """AC1.1: teams and disableRespawn on every create, joins on teams 2, 1
        and 2, and in every episode the agent's teammate is on its team and the
        opponents on the other."""
        server = FakeTrainingServer()
        env, teammate, opponents = make_team_env(server, 8, max_episode_steps=1, seed=4)
        created = [b for path, b in server.requests if path == "/api/createGame"]
        assert len(created) == 8
        assert all(b["teams"] is True and b["disableRespawn"] is True for b in created)
        joined = [b for path, b in server.requests if path == "/api/joinGame"]
        assert [b["team"] for b in joined] == [2, 1, 2] * 8

        teammates_seen = set()
        for _ in range(6):
            for i in range(env.num_envs):
                players = env.game_state(i).players
                team = players[env.agent_id(i)].team
                mate = env.teammate_id(i)
                assert mate is not None
                teammates_seen.add(mate)
                assert players[mate].team == team
                rivals = env.opponent_ids(i)
                assert len(rivals) == 2
                assert all(players[p].team not in (None, team) for p in rivals)
                assert {env.agent_id(i), mate, *rivals} == set(players)
            step(env)
        assert len(teammates_seen) > 8
        # The teammate is reset with the opponents, at every episode's end.
        assert [o.resets for o in opponents] == [teammate.resets] * 2
        assert len(teammate.resets) == 7

    def test_teammate_sends_its_own_events(self) -> None:
        server = FakeTrainingServer()
        env, teammate, opponents = make_team_env(server)
        mate = env.teammate_id(0)
        assert mate is not None
        rivals = env.opponent_ids(0)
        step(env)

        assert teammate.calls[0][1] == [mate]
        assert [o.calls[0][1] for o in opponents] == [[r] for r in rivals]
        received = server.rooms[0].received_actions[0]
        assert received[mate] == [{"type": "key", "key": "W", "isDown": True}]
        assert [received[r][0]["key"] for r in rivals] == ["A", "D"]
        assert set(received) == {env.agent_id(0), mate, *rivals}

    def test_seat_draw_is_fair(self) -> None:
        """AC1.2: over 400 episodes each join position is the agent's in 20% to
        30% of them, and the same seed draws the same seats."""

        def positions(seed: int) -> list[int]:
            server = FakeTrainingServer()
            server.random_player_ids = True
            env, _, _ = make_team_env(server, 20, max_episode_steps=1, seed=seed)
            drawn: list[int] = []
            for _ in range(20):
                drawn.extend(
                    list(room.kills).index(env.agent_id(i))
                    for i, room in enumerate(server.rooms)
                )
                step(env)
            env.close()
            return drawn

        drawn = positions(9)
        assert len(drawn) == 400
        counts = Counter(drawn)
        assert sorted(counts) == [0, 1, 2, 3]
        assert all(0.2 <= counts[p] / 400 <= 0.3 for p in range(4)), counts
        assert positions(9) == drawn
        assert positions(10) != drawn

    def test_server_without_stepped_teams(self) -> None:
        """AC1.4: a create refused as a server from before stepped teams refuses
        it, quoted with a hint; and a reset whose teams are not the joins'."""
        server = FakeTrainingServer()
        server.refuse_teams = True
        env = make_env(
            server,
            1,
            opponent=RecordingOpponent(),
            extra_opponents=[RecordingOpponent()],
            teammate=RecordingOpponent(),
        )
        with pytest.raises(SteppedEnvError) as error:
            env.reset()
        message = str(error.value)
        assert "HTTP 400: teams requires roundsToWin" in message
        assert "may predate stepped teams" in message
        env.close()

        server = FakeTrainingServer()
        server.reported_teams = {"opponent-0": 1}
        env = make_env(
            server,
            1,
            opponent=RecordingOpponent(),
            extra_opponents=[RecordingOpponent()],
            teammate=RecordingOpponent(),
        )
        with pytest.raises(SteppedEnvError, match="Room room-0 reported player"):
            env.reset()
        env.close()
        assert server.rooms[0].closed

    @pytest.mark.parametrize("extra", [0, 2])
    def test_teammate_needs_two_opponents(self, extra: int) -> None:
        with pytest.raises(ValueError, match="needs 2 opponents"):
            make_env(
                FakeTrainingServer(),
                extra_opponents=[RecordingOpponent() for _ in range(extra)],
                teammate=RecordingOpponent(),
            )

    def test_last_standing_counts_the_other_team(self) -> None:
        with pytest.raises(ValueError, match="max_opponent_deaths 2"):
            make_env(
                FakeTrainingServer(),
                extra_opponents=[RecordingOpponent()],
                teammate=RecordingOpponent(),
                termination_config=TerminationConfig.last_one_standing(3, 100),
            )

    def test_agent_death_is_a_loss(self) -> None:
        """AC2.1: the learner's death is a loss with the death penalty, while its
        teammate lives."""
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server)
        rivals = env.opponent_ids(0)
        mate = env.teammate_id(0)
        assert mate is not None

        server.kill(0, rivals[0], env.agent_id(0))
        reward, done, info = step(env)
        assert (reward, done) == (-1.0, True)
        episode = info["episode"]
        assert (episode["outcome"], episode["cause"], episode["deaths"]) == (
            "loss",
            "arrow",
            1,
        )
        assert mate not in server.rooms[0].dead

    def test_teammate_kill_wins(self) -> None:
        """AC2.2: the teammate's death ends nothing; its arrow kill earns the
        teammate kill reward, and its stomp of the last opponent that and the
        win reward, a win without a kill of the agent's."""
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server)
        first, second = env.opponent_ids(0)
        mate = env.teammate_id(0)
        assert mate is not None

        server.kill(0, first, mate)
        reward, done, _ = step(env)
        assert (reward, done) == (0.0, False)

        server.kill(0, mate, first)
        reward, done, _ = step(env)
        assert (reward, done) == (0.25, False)

        server.kill(0, mate, second, stomp=True)
        reward, done, info = step(env)
        assert (reward, done) == (2.25, True)
        episode = info["episode"]
        assert (episode["outcome"], episode["kills"], episode["deaths"]) == (
            "win",
            0,
            0,
        )
        assert episode["cause"] is None
        assert episode["r"] == pytest.approx(2.5)

    def test_agent_kills_earn_the_kill_reward(self) -> None:
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server)
        first, second = env.opponent_ids(0)
        agent = env.agent_id(0)

        server.kill(0, agent, first)
        server.kill(0, agent, second, stomp=True)
        reward, done, info = step(env)
        assert (reward, done) == (4.0, True)
        assert (info["episode"]["kills"], info["episode"]["cause"]) == (2, "stomp")

    def test_teammate_kill_does_not_set_cause(self) -> None:
        """AC2.3: the agent dying in lava in the step its teammate kills an
        opponent is a loss by cause other; the teammate kill still pays."""
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server)
        first, _ = env.opponent_ids(0)
        mate = env.teammate_id(0)
        assert mate is not None

        server.kill_by_hazard(0, env.agent_id(0))
        server.kill(0, mate, first, stomp=True)
        reward, done, info = step(env)
        assert done
        assert reward == pytest.approx(-0.75)
        episode = info["episode"]
        assert (episode["outcome"], episode["cause"]) == ("loss", "other")

    def test_step_limit_draw(self) -> None:
        """AC2.4: the step limit is a draw, also after a teammate's kill."""
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server, max_episode_steps=2)
        first, _ = env.opponent_ids(0)
        mate = env.teammate_id(0)
        assert mate is not None

        server.kill(0, mate, first)
        assert step(env)[:2] == (0.25, False)
        reward, done, info = step(env)
        assert (reward, done) == (0.0, True)
        assert info["episode"]["outcome"] == "draw"
        assert info["TimeLimit.truncated"]

    def test_scores_reset_with_the_episode(self) -> None:
        """A new episode starts its teammate's kills from the reset's stats."""
        server = FakeTrainingServer()
        env, _, _ = make_team_env(server)
        for _ in range(3):
            first, second = env.opponent_ids(0)
            mate = env.teammate_id(0)
            assert mate is not None
            server.kill(0, mate, first)
            server.kill(0, mate, second)
            reward, done, _ = step(env)
            assert (reward, done) == (2.5, True)

    def test_without_teammate_no_teams_are_sent(self) -> None:
        """AC1.5 alongside the digests: a free-for-all sends no teams."""
        server = FakeTrainingServer()
        env = make_env(server, 1, extra_opponents=[RecordingOpponent()])
        env.reset()
        assert env.teammate_id(0) is None
        assert not any(
            "teams" in body or "team" in body
            for path, body in server.requests
            if path in ("/api/createGame", "/api/joinGame")
        )
        _, rewards, _, _ = env.step(np.zeros((1, 6), dtype=np.int64))
        assert rewards.shape == (1,)

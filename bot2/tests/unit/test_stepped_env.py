"""Unit tests for the stepped vector environment, against an in-memory server."""

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import httpcore
import httpx
import numpy as np
import pytest

from bot.bots.base_bot import BotAction, KeyboardKey
from bot.controls import CONTROL_DIMS, Controls, Move, Shoot
from bot.gym.reward import RewardConfig
from bot.gym.stepped_env import (
    TRAINING_STEP_API_FLAG,
    RoomStepError,
    SimTimeMismatchError,
    SteppedEnvError,
    SteppedVecEnv,
    TrainingStepAPIDisabledError,
    _CoalescingStream,
    bot_action_to_json,
    derive_seed,
)
from bot.gym.termination import TerminationConfig
from bot.models import GameState, PlayerState, RoomSettings
from bot.models.scenarios import (
    Scenario,
    ScenarioDeck,
    ScenarioSettings,
    ScenarioSpec,
    build_scenarios,
)
from bot.observation.egocentric import (
    ARROW_FEATURES,
    OWN_FEATURES,
    PLAYER_FEATURES,
    EgocentricObservationBuilder,
    EgocentricObservationConfig,
)
from bot.training.lineups.spec import LineupSpec
from bot.training.orchestrator_config import OrchestratorConfig
from tests.unit.fake_training_server import (
    LAYOUTS,
    START_SIM_TIME_MS,
    FakeTrainingServer,
    crumble_state,
    item_state,
    player_state,
    tile_state,
)
from tests.unit.training.lineup_specs import spec_values

NUM_ENVS = 8
REWARDS = RewardConfig(kill_reward=2.0, death_penalty=-1.5, timestep_penalty=-0.01)
OBSERVATION_SIZE = EgocentricObservationBuilder().size


def make_env(
    server: FakeTrainingServer,
    num_envs: int = NUM_ENVS,
    **kwargs: object,
) -> SteppedVecEnv:
    options: dict[str, object] = {"seed": 0, **kwargs}
    return SteppedVecEnv(
        num_envs=num_envs,
        http_url="http://fake",
        transport=server.transport,
        **options,  # ty: ignore[invalid-argument-type]
    )


class RecordingOpponent:
    """Presses one key in every room; records its calls and resets."""

    def __init__(self, key: KeyboardKey = "a") -> None:
        self.key = key
        self.calls: list[tuple[int, list[str], list[int]]] = []
        self.resets: list[list[int]] = []

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        self.calls.append((len(states), list(player_ids), list(sim_times_ms)))
        batch: list[list[BotAction]] = []
        for _ in states:
            batch.append([(self.key, True)])
        return batch

    def reset(self, env_indices: Sequence[int]) -> None:
        self.resets.append(list(env_indices))


def idle_actions(num_envs: int = NUM_ENVS) -> np.ndarray:
    return np.zeros((num_envs, len(CONTROL_DIMS)), dtype=np.int64)


def held_actions(num_envs: int = NUM_ENVS) -> np.ndarray:
    """Every env holds right, jump, dive and shoot at aim bucket 3."""
    action = Controls(move=Move.RIGHT, jump=True, dive=True, shoot=Shoot.HOLD, aim=3)
    return np.tile(np.array(action.to_action(), dtype=np.int64), (num_envs, 1))


def own(obs: np.ndarray, name: str) -> float:
    return float(obs[OWN_FEATURES.index(name)])


class TestSteppedVecEnv:
    """The stepped environment's requests, auto-reset and errors."""

    def test_request_count_per_step(self) -> None:
        """AC1.1: one request per step, two when episodes end."""
        server = FakeTrainingServer()
        env = make_env(server, termination_config=TerminationConfig(max_deaths=1))
        env.reset()
        assert len(server.step_requests()) == 1

        before = len(server.requests)
        env.step(idle_actions())
        assert len(server.requests) - before == 1

        server.kill_agent(2)
        server.kill_agent(5)
        before = len(server.requests)
        _, _, dones, _ = env.step(idle_actions())
        new_requests = server.requests[before:]
        assert len(new_requests) == 2
        assert [path for path, _ in new_requests] == ["/api/training/step"] * 2
        step_body, reset_body = (body for _, body in new_requests)
        assert len(step_body["rooms"]) == NUM_ENVS
        assert not any(entry.get("reset") for entry in step_body["rooms"])
        assert [entry["roomId"] for entry in reset_body["rooms"]] == [
            "room-2",
            "room-5",
        ]
        assert all(entry["reset"] for entry in reset_body["rooms"])
        assert dones.tolist() == [i in (2, 5) for i in range(NUM_ENVS)]

        before = len(server.requests)
        env.step(idle_actions())
        assert len(server.requests) - before == 1
        env.close()

    def test_same_step_autoreset_follows_sb3_convention(self) -> None:
        """AC1.2: the done step returns the new episode's first observation."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            termination_config=TerminationConfig(max_timesteps=3, max_deaths=1),
        )
        env.reset()
        actions = held_actions(2)

        env.step(actions)
        server.kill_agent(1)
        raw_obs, _, dones, infos = env.step(actions)
        obs = np.asarray(raw_obs)
        # Env 1 terminated on a death; env 0 runs on.
        assert dones.tolist() == [False, True]
        assert infos[1]["TimeLimit.truncated"] is False
        assert infos[1]["episode"]["deaths"] == 1
        terminal = infos[1]["terminal_observation"]
        assert own(terminal, "prev_move") == 1.0
        assert own(obs[1], "prev_move") == 0.0
        assert own(obs[1], "prev_shoot") == 0.0
        assert "terminal_observation" not in infos[0]

        raw_obs, _, dones, infos = env.step(actions)
        obs = np.asarray(raw_obs)
        # Env 0 reaches the time limit at its third step.
        assert dones.tolist() == [True, False]
        assert infos[0]["TimeLimit.truncated"] is True
        assert infos[0]["termination_reason"] == "max_timesteps"
        assert infos[0]["episode"]["l"] == 3
        terminal = infos[0]["terminal_observation"]
        assert terminal.shape == env.observation_space.shape
        assert own(terminal, "prev_move") == 1.0
        assert own(terminal, "prev_jump") == 1.0
        # The returned observation is the new episode's first: controls released.
        assert own(obs[0], "prev_move") == 0.0
        assert own(obs[0], "prev_jump") == 0.0
        assert not np.array_equal(obs[0], terminal)
        env.close()

    def test_spaces_match_outputs(self) -> None:
        """AC1.3: every observation lies in the space; every sampled action steps."""
        server = FakeTrainingServer(seed=7)
        server.random_states = True
        env = make_env(server, max_episode_steps=15)
        env.action_space.seed(0)
        obs = np.asarray(env.reset())
        assert obs.shape == (NUM_ENVS, OBSERVATION_SIZE)
        assert all(env.observation_space.contains(o) for o in obs)
        for _ in range(100):
            actions = np.stack([env.action_space.sample() for _ in range(NUM_ENVS)])
            assert all(env.action_space.contains(a) for a in actions)
            raw_obs, rewards, dones, infos = env.step(actions)
            obs = np.asarray(raw_obs)
            assert obs.dtype == np.float32
            assert all(env.observation_space.contains(o) for o in obs)
            assert rewards.shape == (NUM_ENVS,)
            assert dones.shape == (NUM_ENVS,)
            for info in infos:
                if "terminal_observation" in info:
                    assert env.observation_space.contains(info["terminal_observation"])
        env.close()

    def test_room_error_raises(self) -> None:
        """AC2.1: a room's error code raises, naming the room and the code."""
        server = FakeTrainingServer()
        env = make_env(server)
        env.reset()
        server.room_errors[3] = ("not_found", "room not found")
        with pytest.raises(RoomStepError, match="room-3.*not_found"):
            env.step(idle_actions())
        env.close()

    def test_room_error_on_reset_raises(self) -> None:
        server = FakeTrainingServer()
        server.room_errors[0] = ("forbidden", "bad token")
        env = make_env(server, num_envs=2)
        with pytest.raises(RoomStepError, match="room-0.*forbidden"):
            env.reset()
        env.close()

    def test_transport_error_raises_without_retry(self) -> None:
        """AC2.2: a failed step raises at once, the request sent exactly once."""
        server = FakeTrainingServer()
        env = make_env(server)
        env.reset()
        sent = len(server.step_requests())
        server.fail_step_transport = True
        with pytest.raises(SteppedEnvError, match="Training step request failed"):
            env.step(idle_actions())
        assert len(server.step_requests()) - sent == 1

        sent = len(server.step_requests())
        server.step_status = 500
        with pytest.raises(SteppedEnvError, match="HTTP 500"):
            env.step(idle_actions())
        assert len(server.step_requests()) - sent == 1
        env.close()

    def test_sim_time_mismatch_raises(self) -> None:
        """AC2.3: a step that does not advance by one step raises with both values."""
        server = FakeTrainingServer()
        env = make_env(server, ticks_per_step=4)
        env.reset()
        previous = env.sim_time_ms(1)
        server.sim_time_skew_ms[1] = 20
        with pytest.raises(SimTimeMismatchError) as excinfo:
            env.step(idle_actions())
        message = str(excinfo.value)
        assert "room-1" in message
        assert str(previous + 80) in message
        assert str(previous + 100) in message
        env.close()

    def test_disabled_api_names_flag(self) -> None:
        """AC2.4: without the step API, reset fails naming the flag."""
        server = FakeTrainingServer()
        server.step_endpoint_missing = True
        env = make_env(server)
        with pytest.raises(TrainingStepAPIDisabledError, match=TRAINING_STEP_API_FLAG):
            env.reset()
        env.close()

        server = FakeTrainingServer()
        server.stepped_disabled = True
        env = make_env(server)
        with pytest.raises(TrainingStepAPIDisabledError, match=TRAINING_STEP_API_FLAG):
            env.reset()
        env.close()

    def test_rooms_created_once_with_seeded_stepped_rooms(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=3)
        env.reset()
        env.reset()
        creates = [body for path, body in server.requests if path == "/api/createGame"]
        joins = [body for path, body in server.requests if path == "/api/joinGame"]
        assert len(creates) == 3
        assert len(joins) == 3
        assert all(body["stepped"] and body["trainingMode"] for body in creates)
        assert [body["seed"] for body in creates] == [
            derive_seed(0, i, 0) for i in range(3)
        ]
        first_reset, second_reset = server.step_requests()
        assert [e["seed"] for e in first_reset["rooms"]] == [
            derive_seed(0, i, 0) for i in range(3)
        ]
        assert [e["seed"] for e in second_reset["rooms"]] == [
            derive_seed(0, i, 1) for i in range(3)
        ]
        env.close()

    def test_step_carries_agent_and_opponent_events(self) -> None:
        opponent = RecordingOpponent()
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, opponent=opponent, ticks_per_step=3)
        env.reset()
        actions = np.array([Controls(move=Move.RIGHT).to_action()] * 2, dtype=np.int64)
        env.step(actions)
        assert opponent.calls == [
            (2, ["opponent-0", "opponent-1"], [START_SIM_TIME_MS] * 2)
        ]
        assert opponent.resets == [[0, 1]]
        step = server.step_requests()[-1]
        assert step["ticksPerStep"] == 3
        room = step["rooms"][0]
        assert room["playerToken"] == "token-0"
        assert {"type": "key", "key": "D", "isDown": True} in room["actions"]["agent-0"]
        assert room["actions"]["opponent-0"] == [
            {"type": "key", "key": "A", "isDown": True}
        ]
        env.close()

    def test_observation_uses_sim_time(self) -> None:
        """The charge feature reads the room's sim time, not a wall clock."""
        server = FakeTrainingServer()
        # The agent has held shoot for 400 ms of sim time, half a full charge.
        server.agent_state = {"sht": True, "shts": float(START_SIM_TIME_MS - 400)}
        env = make_env(server, num_envs=1)
        obs = np.asarray(env.reset())
        assert own(obs[0], "charge") == pytest.approx(0.5)
        raw, _, _, _ = env.step(idle_actions(1))
        # One 80 ms step later the charge has grown by 80 / 800.
        assert own(np.asarray(raw)[0], "charge") == pytest.approx(0.6)
        env.close()

    def test_cancel_is_sent_and_observed(self) -> None:
        """A cancel is a right-click, and the next observation says it was chosen."""
        server = FakeTrainingServer()
        server.agent_state = {"sht": True, "shts": float(START_SIM_TIME_MS)}
        env = make_env(server, num_envs=1)
        env.reset()
        cancel = np.array([Controls(shoot=Shoot.CANCEL).to_action()], dtype=np.int64)
        obs, _, _, _ = env.step(cancel)
        assert own(np.asarray(obs)[0], "prev_shoot") == -1.0
        events = server.step_requests()[-1]["rooms"][0]["actions"][env.agent_id(0)]
        assert [e["button"] for e in events if e["type"] == "click"] == [2]
        assert own(np.asarray(env.reset())[0], "prev_shoot") == 0.0
        env.close()

    def test_catch_waits_for_cooldown_on_sim_time(self) -> None:
        """Cancel starts a catch once the room's sim time reaches the cooldown's end."""
        server = FakeTrainingServer()
        # The first step is sent at the start time, the second one step later.
        server.agent_state = {"ccd": float(START_SIM_TIME_MS + 80)}
        env = make_env(server, num_envs=1)
        env.reset()
        cancel = np.array([Controls(shoot=Shoot.CANCEL).to_action()], dtype=np.int64)
        buttons = []
        for _ in range(2):
            env.step(cancel)
            actions = server.step_requests()[-1]["rooms"][0].get("actions", {})
            events = actions.get(env.agent_id(0), [])
            buttons.append([e["button"] for e in events if e["type"] == "click"])
        assert buttons == [[], [2]]
        env.close()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"ticks_per_step": 0}, "ticks_per_step"),
            ({"ticks_per_step": 51}, "ticks_per_step"),
            ({"num_envs": 0}, "num_envs"),
            ({"seed": -1}, "seed"),
            ({"setup_retries": 0}, "setup_retries"),
        ],
    )
    def test_rejects_bad_arguments(self, kwargs: dict[str, int], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            make_env(FakeTrainingServer(), **kwargs)

    def test_accepts_the_largest_step(self) -> None:
        env = make_env(FakeTrainingServer(), num_envs=1, ticks_per_step=50)
        env.reset()
        env.step(idle_actions(1))
        assert env.sim_time_ms(0) == START_SIM_TIME_MS + 50 * 20
        env.close()

    def test_rejects_wrong_action_shape(self) -> None:
        env = make_env(FakeTrainingServer(), num_envs=2)
        env.reset()
        with pytest.raises(ValueError, match="shape"):
            env.step(idle_actions(3))
        env.close()

    def test_rejects_opponent_batch_of_wrong_length(self) -> None:
        class ShortOpponent(RecordingOpponent):
            def __call__(
                self,
                states: Sequence[GameState],
                player_ids: Sequence[str],
                sim_times_ms: Sequence[int],
            ) -> list[list[BotAction]]:
                return []

        env = make_env(FakeTrainingServer(), num_envs=2, opponent=ShortOpponent())
        env.reset()
        with pytest.raises(ValueError, match="Opponent returned 0 event lists"):
            env.step(idle_actions(2))
        env.close()

    def test_seed_changes_later_room_seeds(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        assert list(env.seed(9)) == [9, 10]
        env.reset()
        assert [e["seed"] for e in server.step_requests()[-1]["rooms"]] == [
            derive_seed(9, i, 1) for i in range(2)
        ]
        env.close()

    def test_step_wait_without_step_async_raises(self) -> None:
        env = make_env(FakeTrainingServer(), num_envs=1)
        env.reset()
        with pytest.raises(RuntimeError, match="step_async"):
            env.step_wait()
        env.close()

    def test_close_closes_the_client(self) -> None:
        env = make_env(FakeTrainingServer(), num_envs=1)
        env.reset()
        env.close()
        with pytest.raises(RuntimeError, match="client has been closed"):
            env.reset()

    def test_close_closes_its_rooms_once(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=3)
        env.reset()
        env.close()
        assert [room.closed for room in server.rooms] == [True] * 3
        requests = len(server.requests)
        env.close()
        assert len(server.requests) == requests

    def test_close_closes_rooms_of_a_failed_setup(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, setup_retries=1)
        create_room = env._create_room

        def fail_second_join(env_index: int) -> object:
            if env_index == 1:
                server.setup_error = "boom"
            return create_room(env_index)

        env._create_room = fail_second_join  # ty: ignore[invalid-assignment]
        with pytest.raises(SteppedEnvError, match="boom"):
            env.reset()
        env.close()
        assert [room.closed for room in server.rooms] == [True]

    @pytest.mark.parametrize("failure", ["transport", "status"])
    def test_close_survives_a_failed_request(self, failure: str) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=1)
        env.reset()
        if failure == "transport":
            server.fail_step_transport = True
        else:
            server.step_status = 500
        env.close()
        with pytest.raises(RuntimeError, match="client has been closed"):
            env.reset()

    def test_step_before_reset_raises(self) -> None:
        env = make_env(FakeTrainingServer())
        with pytest.raises(RuntimeError, match="reset"):
            env.step(idle_actions())
        env.close()


def agent_events(body: dict[str, Any], room: int, agent_id: str) -> list[Any]:
    """The agent's events in one room's entry of a step request."""
    return body["rooms"][room].get("actions", {}).get(agent_id, [])


def scripted_run_digest(env_class: type, **kwargs: Any) -> str:
    """A hash of every step request, reward, done and info of a scripted run.

    Two rooms on random states play seeded random actions and the agent's held
    controls; deaths and kills end some one-life episodes and the time limit the
    rest. The episodes' wall time (`t`) is left out, and so is their `scenario`,
    newer than the digests, which is checked to be the default room settings', and the
    newer pickup counts, which are 0.
    """
    server = FakeTrainingServer(seed=3)
    server.random_states = True
    env = env_class(
        num_envs=2,
        http_url="http://fake",
        transport=server.transport,
        seed=5,
        reward_config=REWARDS,
        termination_config=TerminationConfig(max_timesteps=6, max_deaths=1),
        opponent=RecordingOpponent(),
        **kwargs,
    )
    rng = np.random.default_rng(11)
    record: list[Any] = [np.round(np.asarray(env.reset()), 6).tolist()]
    for step in range(14):
        if step % 5 == 2:
            server.kill_agent(step % 2)
        if step % 7 == 3:
            server.kill_opponent(1)
        actions = (
            held_actions(2)
            if step % 3 == 0
            else np.stack([rng.integers(0, dims, size=2) for dims in CONTROL_DIMS], 1)
        )
        obs, rewards, dones, infos = env.step(actions)
        for info in infos:
            if "episode" in info:
                info["episode"].pop("t")
                assert info["episode"].pop("arrow_pickups") == 0
                assert info["episode"].pop("item_pickups") == 0
                assert info["episode"].pop("scenario") == {
                    "map": "default",
                    "item_drops": False,
                    "sudden_death": False,
                    "jump_pads": True,
                    "spikes": True,
                    "crumbling_platforms": True,
                }
                info["terminal_observation"] = np.round(
                    info["terminal_observation"], 6
                ).tolist()
        record.append(
            [
                np.round(np.asarray(obs), 6).tolist(),
                np.round(rewards.astype(float), 6).tolist(),
                dones.tolist(),
                infos,
            ]
        )
    env.close()
    record.append(round_floats(server.step_requests()))
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def round_floats(value: Any) -> Any:
    """`value` with every float rounded to 6 places, as the observations are.

    A click's coordinates come from `math.sin` and `math.cos`, whose last bit
    differs between C libraries (macOS and glibc), so unrounded they would make the
    digest platform-specific.
    """
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_floats(item) for item in value]
    return value


ONE_DECISION_STEP_DIGEST = (
    "a7d680d0a10bf4b9f1eb2eca40f988813b7d4842bf9c6f6fcc642a8ab8fd68e0"
)
"""`scripted_run_digest` of `SteppedVecEnv` with one decision step. It was taken
before decision steps (commit 0c381da), again when the observation grew to 573
values, and again when arrows gained `enemy` (581 values, #459);
ZERO_OBSERVATION_DIGEST shows that only the observations changed then. All three
digests were re-taken, from code that still gave the earlier ones on Linux, when the
step requests' floats were first rounded (`round_floats`)."""

WITHOUT_ENEMY_DIGEST = (
    "573e800f6464a36b3590f5804e44c8a0084cd4afcbc6c5259e11b1a8ee4f5a9e"
)
"""`scripted_run_digest` of the 573-value observation, before arrows gained `enemy`
(#459). The 581-value observation with every `enemy` value left out gives it."""

ZERO_OBSERVATION_DIGEST = (
    "6ee0ea18920898b91c08ea2f99ddc1cbbffc1137a96262b1c854c193291647bf"
)
"""`scripted_run_digest` with every observation replaced by 282 zeros. The builder of
282 values (commit da791cc) gives the same hash, so the requests, rewards, dones and
infos of the run did not change when the observation grew."""


class TestSteppedVecEnvDecisionSteps:
    """One env step is one decision of the agent, spanning decision_steps server
    steps."""

    def test_decision_spans_server_steps(self) -> None:
        """AC1.1: three requests per env step, the agent's events in the first only,
        and each room's sim time up by three server steps."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, ticks_per_step=4, decision_steps=3)
        env.reset()
        for _ in range(2):
            before = len(server.step_requests())
            sim_times = [env.sim_time_ms(i) for i in range(2)]
            env.step(held_actions(2))
            requests = server.step_requests()[before:]
            assert len(requests) == 3
            assert all(body["ticksPerStep"] == 4 for body in requests)
            for room in range(2):
                agent_id = env.agent_id(room)
                assert agent_events(requests[0], room, agent_id)
                assert agent_events(requests[1], room, agent_id) == []
                assert agent_events(requests[2], room, agent_id) == []
                assert env.sim_time_ms(room) == sim_times[room] + 3 * 4 * 20
        env.close()

    def test_opponent_decides_every_server_step(self) -> None:
        """AC1.2: the opponent is called on each server step, and its events are in
        each request."""
        server = FakeTrainingServer()
        opponent = RecordingOpponent()
        env = make_env(server, num_envs=2, decision_steps=3, opponent=opponent)
        env.reset()
        before = len(server.step_requests())
        env.step(idle_actions(2))
        requests = server.step_requests()[before:]
        assert len(opponent.calls) == 3
        # Each call sees the sim time of its own server step.
        start = opponent.calls[0][2]
        assert [call[2] for call in opponent.calls] == [
            [t + k * 80 for t in start] for k in range(3)
        ]
        for body in requests:
            for room in range(2):
                events = body["rooms"][room]["actions"][env.opponent_id(room)]
                assert events == [{"type": "key", "key": "A", "isDown": True}]
        env.close()

    def test_reward_sums_server_steps(self) -> None:
        """AC1.3: the env step's reward is the sum of its server steps' rewards,
        timestep penalties included."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, decision_steps=3, reward_config=REWARDS)
        env.reset()
        first = len(server.step_requests()) + 1
        server.before_step[first + 1] = lambda: server.kill_agent(0)
        server.before_step[first + 2] = lambda: server.kill_opponent(0)
        _, rewards, dones, _ = env.step(idle_actions(2))
        assert not dones.any()
        assert rewards[0] == pytest.approx(
            REWARDS.death_penalty + REWARDS.kill_reward + 3 * REWARDS.timestep_penalty
        )
        assert rewards[1] == pytest.approx(3 * REWARDS.timestep_penalty)
        env.close()

    @pytest.mark.parametrize("end_on", [1, 2, 3])
    def test_episode_ending_inside_decision(self, end_on: int) -> None:
        """AC1.4: a room whose episode ends on a server step of a decision takes
        the rest without the agent's events, reports that step's terminal
        observation and reward, and returns its new episode's first observation.
        The issue's case is the second of three."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            decision_steps=3,
            reward_config=REWARDS,
            termination_config=TerminationConfig(max_deaths=1),
        )
        env.reset()
        builder = EgocentricObservationBuilder()
        action = held_actions(2)
        chosen = Controls.from_action(action[1])
        first = len(server.step_requests()) + 1
        server.before_step[first + end_on - 1] = lambda: server.kill_agent(1)
        expected_terminal: list[np.ndarray] = []
        sim_at_end: list[int] = []

        def after_the_ending_step() -> None:
            # The ending server step's result is in: the room's terminal state.
            sim_at_end.append(env.sim_time_ms(1))
            expected_terminal.append(
                builder.build(
                    env.game_state(1),
                    env.agent_id(1),
                    now_ms=env.sim_time_ms(1),
                    previous_controls=chosen,
                )
            )

        # The next request: a later server step, or the reset after the third.
        server.before_step[first + end_on] = after_the_ending_step
        start_sim = env.sim_time_ms(1)
        obs, rewards, dones, infos = env.step(action)

        requests = server.step_requests()[first - 1 :]
        # Three server steps of both rooms, then the reset of room 1 alone.
        assert len(requests) == 4
        assert agent_events(requests[0], 1, env.agent_id(1))
        for body in requests[1:3]:
            assert [e["roomId"] for e in body["rooms"]] == ["room-0", "room-1"]
            assert agent_events(body, 1, env.agent_id(1)) == []
        assert [e["roomId"] for e in requests[3]["rooms"]] == ["room-1"]
        assert requests[3]["rooms"][0]["reset"] is True

        assert dones.tolist() == [False, True]
        assert sim_at_end == [start_sim + end_on * 80]
        assert rewards[1] == pytest.approx(
            REWARDS.death_penalty + end_on * REWARDS.timestep_penalty
        )
        assert infos[1]["episode"]["l"] == end_on
        assert infos[1]["episode"]["deaths"] == 1
        np.testing.assert_array_equal(
            infos[1]["terminal_observation"], expected_terminal[0]
        )
        new_first = builder.build(
            env.game_state(1),
            env.agent_id(1),
            now_ms=env.sim_time_ms(1),
            previous_controls=Controls(),
        )
        np.testing.assert_array_equal(np.asarray(obs)[1], new_first)
        # A reset neither advances nor rewinds the clock: the room's clock kept
        # pace with the third server step.
        assert env.sim_time_ms(1) == start_sim + 3 * 80
        assert rewards[0] == pytest.approx(3 * REWARDS.timestep_penalty)
        env.close()

    def test_rooms_ending_on_different_server_steps(self) -> None:
        """Two rooms whose episodes end on the first and the third server step of
        one decision each report their own step, and are reset together."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            decision_steps=3,
            reward_config=REWARDS,
            termination_config=TerminationConfig(max_deaths=1),
        )
        env.reset()
        first = len(server.step_requests()) + 1
        server.before_step[first] = lambda: server.kill_agent(0)
        server.before_step[first + 2] = lambda: server.kill_agent(1)
        _, rewards, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, True]
        assert [info["episode"]["l"] for info in infos] == [1, 3]
        assert rewards.tolist() == pytest.approx(
            [
                REWARDS.death_penalty + REWARDS.timestep_penalty,
                REWARDS.death_penalty + 3 * REWARDS.timestep_penalty,
            ]
        )
        reset = server.step_requests()[-1]
        assert [e["roomId"] for e in reset["rooms"]] == ["room-0", "room-1"]
        assert all(e["reset"] for e in reset["rooms"])
        env.close()

    def test_time_limit_inside_decision(self) -> None:
        """An episode cut off by the time limit on a decision's first server step
        is truncated there: the limit counts server steps, not decisions."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=1,
            decision_steps=3,
            reward_config=REWARDS,
            termination_config=TerminationConfig(max_timesteps=4),
        )
        env.reset()
        _, _, dones, _ = env.step(held_actions(1))
        assert not dones[0]
        before = len(server.step_requests())
        _, rewards, dones, infos = env.step(held_actions(1))
        requests = server.step_requests()[before:]
        assert dones[0]
        assert infos[0]["TimeLimit.truncated"] is True
        assert infos[0]["episode"]["l"] == 4
        assert rewards[0] == pytest.approx(REWARDS.timestep_penalty)
        # The decision's other two server steps carry no agent events, then the
        # room is reset.
        assert len(requests) == 4
        assert agent_events(requests[0], 0, env.agent_id(0))
        assert agent_events(requests[1], 0, env.agent_id(0)) == []
        assert agent_events(requests[2], 0, env.agent_id(0)) == []
        assert requests[3]["rooms"][0]["reset"] is True
        env.close()

    def test_no_mapping_between_decisions(self) -> None:
        """AC1.5: a learner stopped by a wall on a decision's first server step
        sends no move key on the second and third."""
        server = FakeTrainingServer()
        # Against the right wall, with no velocity: a wall stopped it.
        server.agent_state = {"x": 780.0, "dx": 0.0}
        env = make_env(server, num_envs=1, decision_steps=3)
        env.reset()
        hold_right = np.array([Controls(move=Move.RIGHT).to_action()], dtype=np.int64)
        press = {"type": "key", "key": "D", "isDown": True}
        for _ in range(2):
            before = len(server.step_requests())
            env.step(hold_right)
            requests = server.step_requests()[before:]
            agent_id = env.agent_id(0)
            assert press in agent_events(requests[0], 0, agent_id)
            assert agent_events(requests[1], 0, agent_id) == []
            assert agent_events(requests[2], 0, agent_id) == []
        env.close()

    def test_run_without_observations_is_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Everything but the observations is as before the observation grew."""
        monkeypatch.setattr(
            EgocentricObservationBuilder,
            "build",
            lambda self, *args, **kwargs: np.zeros(282, dtype=np.float32),
        )
        assert scripted_run_digest(SteppedVecEnv) == ZERO_OBSERVATION_DIGEST

    def test_observation_without_enemy_is_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#459 AC1.4: on every state of the run, each value but the arrows'
        `enemy` is the value it was before, at its new position."""
        config = EgocentricObservationConfig()
        start = config.own_size + config.max_other_players * config.per_player_size
        offset = ARROW_FEATURES.index("enemy")
        enemy = [
            start + slot * config.per_arrow_size + offset
            for slot in range(config.max_tracked_arrows)
        ]
        build = EgocentricObservationBuilder.build

        def without_enemy(
            self: EgocentricObservationBuilder, *args: Any, **kwargs: Any
        ) -> np.ndarray:
            return np.delete(build(self, *args, **kwargs), enemy)

        monkeypatch.setattr(EgocentricObservationBuilder, "build", without_enemy)
        assert scripted_run_digest(SteppedVecEnv) == WITHOUT_ENEMY_DIGEST

    def test_one_decision_step_is_unchanged(self) -> None:
        """AC1.6: with one decision step, the requests, rewards and infos are those
        of the environment before decision steps, for the same seed and actions."""
        assert scripted_run_digest(SteppedVecEnv) == ONE_DECISION_STEP_DIGEST
        assert (
            scripted_run_digest(SteppedVecEnv, decision_steps=1)
            == ONE_DECISION_STEP_DIGEST
        )

    @pytest.mark.parametrize(
        ("ticks_per_step", "decision_steps"), [(4, 0), (4, 13), (50, 2), (10, 6)]
    )
    def test_decision_steps_out_of_range(
        self, ticks_per_step: int, decision_steps: int
    ) -> None:
        """No decision steps, or a decision past 50 ticks (1 s), is refused."""
        with pytest.raises(ValueError, match="decision_steps"):
            make_env(
                FakeTrainingServer(),
                ticks_per_step=ticks_per_step,
                decision_steps=decision_steps,
            )

    @pytest.mark.parametrize(
        ("ticks_per_step", "decision_steps"), [(4, 1), (4, 12), (10, 5), (50, 1)]
    )
    def test_decision_steps_in_range(
        self, ticks_per_step: int, decision_steps: int
    ) -> None:
        """Every decision up to exactly 50 ticks is accepted."""
        env = make_env(
            FakeTrainingServer(),
            ticks_per_step=ticks_per_step,
            decision_steps=decision_steps,
        )
        assert env.decision_steps == decision_steps
        env.close()


class TestSteppedVecEnvSetupAndResponses:
    """Setup retries only unsent requests; malformed step responses and players
    the env did not join stop the run."""

    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("bot.gym.stepped_env.time.sleep", lambda _: None)

    @staticmethod
    def setup_requests(server: FakeTrainingServer, endpoint: str) -> int:
        return sum(1 for path, _ in server.requests if path == endpoint)

    @pytest.mark.parametrize("endpoint", ["/api/createGame", "/api/joinGame"])
    def test_setup_retries_a_transient_transport_error(self, endpoint: str) -> None:
        """AC1.1: a connection refused once is retried, and each room holds one
        agent and one opponent."""
        server = FakeTrainingServer()
        server.fail_setup_transport = 1
        server.fail_setup_endpoint = endpoint
        env = make_env(server, num_envs=2)
        env.reset()
        # The failed attempt, its retry, and the second room's request
        assert self.setup_requests(server, endpoint) == 3
        assert len(server.rooms) == 2
        for i, room in enumerate(server.rooms):
            assert room.opponent_id
            assert room.extra_opponent_ids == []
            assert set(env.game_state(i).players) == {room.agent_id, room.opponent_id}
        env.close()

    @pytest.mark.parametrize(
        ("error", "retried"),
        [
            (httpx.ConnectError, True),
            (httpx.ConnectTimeout, True),
            (httpx.PoolTimeout, True),
            (httpx.ReadTimeout, False),
            (httpx.WriteTimeout, False),
            (httpx.ReadError, False),
            (httpx.RemoteProtocolError, False),
        ],
    )
    def test_setup_retries_only_a_request_that_was_never_sent(
        self, error: type[httpx.TransportError], retried: bool
    ) -> None:
        server = FakeTrainingServer()
        server.fail_setup_transport = 1
        server.setup_transport_error = error
        server.fail_setup_endpoint = "/api/joinGame"
        env = make_env(server, num_envs=1)
        if retried:
            env.reset()
            assert self.setup_requests(server, "/api/joinGame") == 2
        else:
            with pytest.raises(
                SteppedEnvError, match=f"/api/joinGame.*{error.__name__}"
            ):
                env.reset()
            assert self.setup_requests(server, "/api/joinGame") == 1
        env.close()

    def test_setup_does_not_retry_a_handled_join(self) -> None:
        """AC1.2: a join whose answer is lost is not sent again, so the room holds
        no opponent the env does not know of."""
        server = FakeTrainingServer()
        server.lose_setup_answer = "/api/joinGame"
        env = make_env(server, num_envs=1)
        with pytest.raises(SteppedEnvError, match="may have handled the request"):
            env.reset()
        assert self.setup_requests(server, "/api/joinGame") == 1
        assert server.rooms[0].extra_opponent_ids == []
        env.close()
        assert server.rooms[0].closed

    def test_setup_does_not_retry_a_handled_create(self) -> None:
        """AC1.3: a create whose answer is lost is not sent again, and close()
        sends nothing for the room the env never learned of."""
        server = FakeTrainingServer()
        server.lose_setup_answer = "/api/createGame"
        env = make_env(server, num_envs=2)
        with pytest.raises(SteppedEnvError, match="ReadTimeout"):
            env.reset()
        assert [path for path, _ in server.requests] == ["/api/createGame"]
        assert len(server.rooms) == 1
        env.close()
        assert server.step_requests() == []
        assert not server.rooms[0].closed

    def test_setup_gives_up_after_its_retries(self) -> None:
        """AC1.4: setup_retries unsent failures in a row raise SteppedEnvError and
        leave no room."""
        server = FakeTrainingServer()
        server.fail_setup_transport = 3
        env = make_env(server, num_envs=1, setup_retries=3)
        with pytest.raises(SteppedEnvError, match="failed after 3 attempts"):
            env.reset()
        assert server.rooms == []
        env.close()

    def test_setup_error_response_raises_with_status(self) -> None:
        server = FakeTrainingServer()
        server.setup_error = "map not found"
        env = make_env(server, num_envs=1)
        with pytest.raises(SteppedEnvError, match="HTTP 500: map not found"):
            env.reset()
        assert [p for p, _ in server.requests] == ["/api/createGame"]
        env.close()

    @pytest.mark.parametrize(
        ("malform", "match"),
        [
            ("non_json", "not JSON"),
            ("drop_room", "holds 1 rooms, expected 2"),
            ("no_sim_time", "no simTimeMs"),
            ("no_opponent", "no state for its opponent"),
            # AC2.1 and AC2.3: a player the env did not join, with a state and
            # stats, or with stats alone
            ("extra_player", "room-0 reported player ghost-player"),
            ("extra_player_stats", "room-0 reported player ghost-player"),
        ],
    )
    def test_malformed_step_response_raises(self, malform: str, match: str) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        server.malform_next_step = malform
        with pytest.raises(SteppedEnvError, match=match):
            env.step(idle_actions(2))
        env.close()

    @pytest.mark.parametrize("malform", ["extra_player", "extra_player_stats"])
    def test_unknown_player_in_a_reset_result_raises(self, malform: str) -> None:
        """AC2.1: the reset that ends an episode checks its result too."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        server.malform_next_step = malform
        with pytest.raises(
            SteppedEnvError, match="room-0 reported player ghost-player"
        ):
            env.reset()
        env.close()

    def test_unknown_player_at_reset_raises(self) -> None:
        """AC2.2: a room created with a player the env did not join stops the run
        at the first reset, before any episode starts."""
        server = FakeTrainingServer()
        server.ghost_at_creation = True
        opponent = RecordingOpponent()
        env = make_env(server, num_envs=2, opponent=opponent)
        with pytest.raises(SteppedEnvError, match="room-0 reported player ghost-0"):
            env.reset()
        assert opponent.resets == []
        assert len(server.step_requests()) == 1
        env.close()


class TestServerWithOldPlayerStats:
    """A server from before #280 is refused, not read as no stomps and no actions."""

    def test_reset_raises(self) -> None:
        server = FakeTrainingServer()
        server.malform_next_step = "old_player_stats"
        env = make_env(server, num_envs=2)
        with pytest.raises(SteppedEnvError, match="room-0.*stompKills.*predates"):
            env.reset()
        env.close()

    def test_step_raises(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        server.malform_next_step = "old_player_stats"
        with pytest.raises(SteppedEnvError, match="room-0.*stompKills.*predates"):
            env.step(idle_actions(2))
        env.close()

    def test_stats_without_pickups_raise(self) -> None:
        """AC2.3 of #461: a server that counts the other actions but no pickups."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2)
        env.reset()
        server.malform_next_step = "no_pickup_stats"
        with pytest.raises(
            SteppedEnvError,
            match="room-0.*without arrowPickups, itemPickups: .* predates them",
        ):
            env.step(idle_actions(2))
        env.close()


class TestSteppedVecEnvRewards:
    """Rewards and episode counts come from the step's player stats."""

    def test_kill_reward_and_count(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, reward_config=REWARDS)
        env.reset()
        server.kill_opponent(1)
        _, rewards, _, _ = env.step(idle_actions(2))
        assert rewards[0] == pytest.approx(REWARDS.timestep_penalty)
        assert rewards[1] == pytest.approx(
            REWARDS.kill_reward + REWARDS.timestep_penalty
        )
        assert env.episode_stats(1)["episode_kills"] == 1
        assert env.episode_stats(1)["episode_opponent_deaths"] == 1
        assert env.episode_stats(0)["episode_kills"] == 0
        env.close()

    def test_several_kills_in_one_step_all_count_without_a_cap(self) -> None:
        """Only termination thresholds cap the kills a step is credited with."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=1, reward_config=REWARDS)
        env.reset()
        server.kill_opponent(0)
        server.kill_opponent(0)
        _, rewards, _, _ = env.step(idle_actions(1))
        assert rewards[0] == pytest.approx(
            2 * REWARDS.kill_reward + REWARDS.timestep_penalty
        )
        assert env.episode_stats(0)["episode_kills"] == 2
        env.close()

    def test_death_penalty(self) -> None:
        server = FakeTrainingServer()
        env = make_env(server, num_envs=1, reward_config=REWARDS)
        env.reset()
        server.kill_agent(0)
        _, rewards, dones, _ = env.step(idle_actions(1))
        assert rewards[0] == pytest.approx(
            REWARDS.death_penalty + REWARDS.timestep_penalty
        )
        assert not dones[0]
        assert env.episode_stats(0)["episode_deaths"] == 1
        env.close()

    def test_target_kills_terminates_and_reports_episode(self) -> None:
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=1,
            reward_config=REWARDS,
            termination_config=TerminationConfig(target_kills=1),
        )
        env.reset()
        env.step(idle_actions(1))
        server.kill_opponent(0)
        _, rewards, dones, infos = env.step(idle_actions(1))
        assert dones[0]
        assert infos[0]["TimeLimit.truncated"] is False
        assert infos[0]["termination_reason"] == "target_kills"
        episode = infos[0]["episode"]
        assert episode["kills"] == 1
        assert episode["deaths"] == 0
        assert episode["l"] == 2
        assert episode["r"] == pytest.approx(
            REWARDS.kill_reward + 2 * REWARDS.timestep_penalty
        )

        # The reset rebased the reward on the new episode's stats: no repeat payout.
        _, rewards, dones, _ = env.step(idle_actions(1))
        assert rewards[0] == pytest.approx(REWARDS.timestep_penalty)
        assert not dones[0]
        assert env.episode_stats(0)["episode_kills"] == 0
        env.close()

    def test_reward_baseline_follows_server_stats_across_reset(self) -> None:
        """Stats that carry over a reset (the server zeroes them) pay nothing."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=1,
            reward_config=REWARDS,
            termination_config=TerminationConfig(max_timesteps=1),
        )
        env.reset()
        server.kill_agent(0)
        _, rewards, dones, _ = env.step(idle_actions(1))
        assert dones[0]
        assert rewards[0] == pytest.approx(
            REWARDS.death_penalty + REWARDS.timestep_penalty
        )
        _, rewards, _, _ = env.step(idle_actions(1))
        assert rewards[0] == pytest.approx(REWARDS.timestep_penalty)
        env.close()


class TestOneLifeEpisode:
    """One life is one episode, with an outcome (default rewards)."""

    STEP_PENALTY = RewardConfig().timestep_penalty

    def make_one_life_env(self, server: FakeTrainingServer) -> SteppedVecEnv:
        return make_env(
            server,
            num_envs=2,
            termination_config=TerminationConfig.one_life(max_timesteps=5),
        )

    def test_kill_ends_episode_as_win(self) -> None:
        """AC1.1: the kill step terminates with outcome win, return 1 - 0.001/step."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        env.step(idle_actions(2))
        env.step(idle_actions(2))
        server.kill_opponent(0)
        _, rewards, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, False]
        assert infos[0]["TimeLimit.truncated"] is False
        assert infos[0]["termination_reason"] == "opponent_deaths"
        episode = infos[0]["episode"]
        assert episode["outcome"] == "win"
        assert episode["l"] == 3
        assert episode["r"] == pytest.approx(1.0 + 3 * self.STEP_PENALTY)
        assert rewards[0] == pytest.approx(1.0 + self.STEP_PENALTY)
        env.close()

    def test_death_ends_episode_as_loss(self) -> None:
        """AC1.2: the agent's death terminates the episode on that step, a loss."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        server.kill_agent(1)
        _, _, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [False, True]
        assert infos[1]["TimeLimit.truncated"] is False
        assert infos[1]["termination_reason"] == "max_deaths"
        assert infos[1]["episode"]["outcome"] == "loss"
        assert infos[1]["episode"]["l"] == 1
        assert infos[1]["episode"]["r"] == pytest.approx(-1.0 + self.STEP_PENALTY)
        env.close()

    def test_step_limit_is_draw(self) -> None:
        """AC1.3: reaching max_timesteps truncates, a draw, in SB3's convention."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        for _ in range(4):
            _, _, dones, _ = env.step(idle_actions(2))
            assert not dones.any()
        _, _, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, True]
        for info in infos:
            assert info["TimeLimit.truncated"] is True
            assert info["episode"]["outcome"] == "draw"
            assert info["episode"]["cause"] is None
            assert info["episode"]["l"] == 5
            assert info["terminal_observation"].shape == env.observation_space.shape
        env.close()

    def test_mutual_kill_is_loss(self) -> None:
        """AC1.4: a step in which both players die is a loss."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        server.kill_agent(0)
        server.kill_opponent(0)
        _, _, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, False]
        assert infos[0]["TimeLimit.truncated"] is False
        assert infos[0]["episode"]["kills"] == 1
        assert infos[0]["episode"]["deaths"] == 1
        assert infos[0]["episode"]["outcome"] == "loss"
        assert infos[0]["episode"]["cause"] == "arrow"
        assert infos[0]["episode"]["trade"] is True
        env.close()

    @pytest.mark.parametrize("stomp", [True, False])
    def test_episode_reports_what_decided_it(self, stomp: bool) -> None:
        """AC2.2 of #280: a win and a loss each carry what killed the loser."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        server.kill_opponent(0, stomp=stomp)
        server.kill_agent(1, stomp=stomp)
        _, _, _, infos = env.step(idle_actions(2))
        cause = "stomp" if stomp else "arrow"
        for info, outcome in zip(infos, ("win", "loss"), strict=True):
            assert info["episode"]["outcome"] == outcome
            assert info["episode"]["cause"] == cause
            assert info["episode"]["trade"] is False
        # The stomp is not counted again in the next episode.
        server.kill_opponent(0)
        server.kill_agent(1)
        _, _, _, infos = env.step(idle_actions(2))
        assert [info["episode"]["cause"] for info in infos] == ["arrow", "arrow"]
        env.close()

    def test_trade_takes_the_cause_of_the_agents_death(self) -> None:
        """The agent's stomp does not make its death by an arrow a stomp."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        server.kill_opponent(0, stomp=True)
        server.kill_agent(0)
        server.kill_opponent(1)
        server.kill_agent(1, stomp=True)
        _, _, _, infos = env.step(idle_actions(2))
        episodes = [info["episode"] for info in infos]
        assert [e["outcome"] for e in episodes] == ["loss", "loss"]
        assert [e["cause"] for e in episodes] == ["arrow", "stomp"]
        assert all(e["trade"] for e in episodes)
        env.close()

    def test_death_nobody_is_credited_with_is_other(self) -> None:
        """AC3.1: the agent dying on spikes or in lava, with no kill for the
        opponent, is a loss by other; AC3.2: the opponent dying so is a draw."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        server.kill_agent_by_hazard(0)
        server.kill_opponent_by_hazard(1)
        _, _, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, True]
        episodes = [info["episode"] for info in infos]
        assert [e["outcome"] for e in episodes] == ["loss", "draw"]
        assert [e["cause"] for e in episodes] == ["other", None]
        # The next episode's arrow death is an arrow again.
        server.kill_agent(0)
        _, _, _, infos = env.step(idle_actions(2))
        assert infos[0]["episode"]["cause"] == "arrow"
        env.close()

    def test_episode_counts_the_agents_actions(self) -> None:
        """Catches, shots and dashes are the episode's, and start again at zero."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        for name in ("catches", "arrowsShot", "arrowsShot", "dashes"):
            server.count_agent_action(0, name)
        env.step(idle_actions(2))
        server.count_agent_action(0, "dashes")
        server.kill_opponent(0)
        _, _, _, infos = env.step(idle_actions(2))
        episode = infos[0]["episode"]
        assert (episode["catches"], episode["shots"], episode["dashes"]) == (1, 2, 2)
        server.kill_opponent(0)
        _, _, _, infos = env.step(idle_actions(2))
        episode = infos[0]["episode"]
        assert (episode["catches"], episode["shots"], episode["dashes"]) == (0, 0, 0)
        env.close()

    def test_items_arrows_and_landings_are_rewarded(self) -> None:
        """#461, #506: the rooms score the agent's item pickups, the arrows it holds and
        its arrows that land beside it, and an episode's info counts its pickups."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=1,
            reward_config=RewardConfig(
                timestep_penalty=0.0,
                item_pickup_reward=0.1,
                arrows_held_reward=0.05,
                self_landing_penalty=-0.02,
            ),
            termination_config=TerminationConfig.one_life(max_timesteps=6),
        )
        for _ in range(2):  # The second episode is scored as the first
            server.agent_state = {"ac": 2}
            server.extra_objects[0] = {}
            env.reset()
            agent = env.game_state(0).players[env.agent_id(0)]

            def lie(grounded: bool, agent: PlayerState = agent) -> None:
                """Put the agent's arrow 40 px beside it, in flight or lying."""
                server.extra_objects[0] = {
                    "shot": {
                        "id": "shot",
                        "objectType": "arrow",
                        "x": agent.x - 40,
                        "y": agent.y,
                        "dx": 0.0,
                        "dy": 0.0 if grounded else 300.0,
                        "ag": grounded,
                        "own": env.agent_id(0),
                    }
                }

            rewards = []

            def step() -> list[dict[str, Any]]:
                _, reward, _, infos = env.step(idle_actions(1))
                rewards.append(float(reward[0]))
                return infos

            server.count_agent_action(0, "arrowsShot")
            server.agent_state = {"ac": 1}
            lie(grounded=False)
            step()
            lie(grounded=True)
            step()
            server.count_agent_action(0, "arrowPickups")
            server.agent_state = {"ac": 2}
            server.extra_objects[0] = {}
            step()
            server.count_agent_action(0, "itemPickups")
            step()
            server.agent_state = {"ac": 4}
            step()
            infos = step()

            assert rewards == pytest.approx([-0.05, -0.02, 0.05, 0.1, 0, 0])
            episode = infos[0]["episode"]
            assert (episode["arrow_pickups"], episode["item_pickups"]) == (1, 1)
            assert episode["r"] == pytest.approx(sum(rewards))
        env.close()

    def test_kills_after_the_first_in_its_last_step_earn_nothing(self) -> None:
        """A multi-tick step can kill the respawned opponent again; one kill counts.

        The win's return stays 1 - 0.001 per step (AC1.1).
        """
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        for _ in range(3):
            server.kill_opponent(0)
            server.kill_agent(1)
        _, rewards, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, True]
        assert infos[0]["episode"]["kills"] == 1
        assert infos[0]["episode"]["outcome"] == "win"
        assert rewards[0] == pytest.approx(1.0 + self.STEP_PENALTY)
        assert infos[0]["episode"]["r"] == pytest.approx(1.0 + self.STEP_PENALTY)
        assert infos[1]["episode"]["deaths"] == 1
        assert rewards[1] == pytest.approx(-1.0 + self.STEP_PENALTY)
        # The next episode starts from the server's stats: nothing carries over.
        _, rewards, dones, _ = env.step(idle_actions(2))
        assert rewards.tolist() == pytest.approx([self.STEP_PENALTY] * 2)
        assert not dones.any()
        env.close()

    def test_kill_on_last_step_is_win(self) -> None:
        """A kill on the step that reaches the limit terminates as a win."""
        server = FakeTrainingServer()
        env = self.make_one_life_env(server)
        env.reset()
        for _ in range(4):
            env.step(idle_actions(2))
        server.kill_opponent(1)
        _, _, dones, infos = env.step(idle_actions(2))
        assert dones.tolist() == [True, True]
        assert infos[1]["TimeLimit.truncated"] is False
        assert infos[1]["episode"]["outcome"] == "win"
        assert infos[0]["episode"]["outcome"] == "draw"
        env.close()


class TestFreeForAll:
    """Rooms with several opponents: the last one standing wins."""

    REWARDS = RewardConfig(
        kill_reward=0.5, win_reward=2.0, death_penalty=-1.0, timestep_penalty=0.0
    )

    def make_free_for_all(
        self, server: FakeTrainingServer, num_envs: int = 1, **kwargs: object
    ) -> tuple[SteppedVecEnv, list[RecordingOpponent]]:
        opponents = [RecordingOpponent("a"), RecordingOpponent("d")]
        env = make_env(
            server,
            num_envs,
            opponent=opponents[0],
            extra_opponents=opponents[1:],
            reward_config=self.REWARDS,
            **kwargs,
        )
        env.reset()
        return env, opponents

    @staticmethod
    def step(env: SteppedVecEnv) -> tuple[float, bool, dict]:
        _, rewards, dones, infos = env.step(idle_actions(env.num_envs))
        return float(rewards[0]), bool(dones[0]), infos[0]

    def test_dead_players_stay_dead_only_in_a_free_for_all(self) -> None:
        server = FakeTrainingServer()
        self.make_free_for_all(server)
        make_env(server, 1).reset()

        created = [b for path, b in server.requests if path == "/api/createGame"]
        assert [body.get("disableRespawn") for body in created] == [True, None]

    def test_each_opponent_plays_its_own_player(self) -> None:
        server = FakeTrainingServer()
        env, opponents = self.make_free_for_all(server)
        self.step(env)

        seats = [opponent.calls[0][1][0] for opponent in opponents]
        everyone = {env.agent_id(0), *seats}
        assert everyone == set(server.rooms[0].kills)
        received = server.rooms[0].received_actions[0]
        assert [received[seat] for seat in seats] == [
            [{"type": "key", "key": key, "isDown": True}] for key in ("A", "D")
        ]
        assert [opponent.resets for opponent in opponents] == [[[0]], [[0]]]

    def test_wins_when_every_opponent_is_dead(self) -> None:
        server = FakeTrainingServer()
        env, opponents = self.make_free_for_all(server)
        self.step(env)
        first, second = (opponent.calls[0][1][0] for opponent in opponents)
        agent = env.agent_id(0)

        server.kill(0, second, first)
        reward, done, _ = self.step(env)
        assert (reward, done) == (0.0, False)

        server.kill(0, agent, second)
        reward, done, info = self.step(env)
        assert (reward, done) == (2.5, True)
        assert info["episode"]["outcome"] == "win"
        assert info["episode"]["kills"] == 1

    def test_wins_when_the_opponents_kill_each_other(self) -> None:
        """Outliving them is enough; such a win has no kill and no cause."""
        server = FakeTrainingServer()
        env, opponents = self.make_free_for_all(server)
        self.step(env)
        first, second = (opponent.calls[0][1][0] for opponent in opponents)

        server.kill(0, first, second)
        server.kill(0, second, first)
        reward, done, info = self.step(env)
        assert (reward, done) == (2.0, True)
        episode = info["episode"]
        assert (episode["outcome"], episode["kills"], episode["cause"]) == (
            "win",
            0,
            None,
        )

    def test_dying_is_a_loss_whatever_the_kills(self) -> None:
        server = FakeTrainingServer()
        env, opponents = self.make_free_for_all(server)
        self.step(env)
        first, second = (opponent.calls[0][1][0] for opponent in opponents)
        agent = env.agent_id(0)

        server.kill(0, agent, first)
        server.kill(0, agent, second)
        server.kill(0, second, agent)
        reward, done, info = self.step(env)
        assert (reward, done) == (0.0, True)
        assert info["episode"]["outcome"] == "loss"

    def test_step_limit_is_a_draw(self) -> None:
        server = FakeTrainingServer()
        env, opponents = self.make_free_for_all(server, max_episode_steps=2)
        self.step(env)
        server.kill(0, env.agent_id(0), opponents[0].calls[0][1][0])
        _, done, info = self.step(env)
        assert done
        assert info["episode"]["outcome"] == "draw"

    def test_agent_takes_every_seat(self) -> None:
        """An agent that always joined first would have the best spawns."""
        server = FakeTrainingServer()
        env, _ = self.make_free_for_all(server, 60)
        seats = [
            list(room.kills).index(env.agent_id(i))
            for i, room in enumerate(server.rooms)
        ]
        assert min(seats.count(seat) for seat in range(3)) >= 10

    def test_seat_changes_between_episodes_and_is_scored(self) -> None:
        """Each episode is scored for the player the agent is in it."""
        server = FakeTrainingServer()
        env, _ = self.make_free_for_all(server)
        players = list(server.rooms[0].kills)
        seats = set()
        for episode in range(12):
            agent = env.agent_id(0)
            seats.add(agent)
            others = [player for player in players if player != agent]
            if episode % 2:
                server.kill(0, others[0], agent)
                expected = (-1.0, "loss", 0, 1)
            else:
                for other in others:
                    server.kill(0, agent, other)
                expected = (3.0, "win", 2, 0)
            reward, done, info = self.step(env)
            assert done
            result = info["episode"]
            assert (
                reward,
                result["outcome"],
                result["kills"],
                result["deaths"],
            ) == expected
        assert seats == set(players)

    def test_seed_fixes_the_seats_whatever_the_player_ids(self) -> None:
        """The server makes the IDs at random, and places players as they joined."""

        def seats(seed: int) -> list[list[int]]:
            server = FakeTrainingServer()
            server.random_player_ids = True
            env, opponents = self.make_free_for_all(server, 20, seed=seed)
            self.step(env)
            return [
                [
                    list(room.kills).index(player)
                    for player in (
                        env.agent_id(i),
                        *(opponent.calls[0][1][i] for opponent in opponents),
                    )
                ]
                for i, room in enumerate(server.rooms)
            ]

        assert seats(3) == seats(3) != seats(4)

    def test_players_are_listed_in_join_order(self) -> None:
        """Their order breaks ties in observations, so it must not be the IDs'."""
        server = FakeTrainingServer()
        server.random_player_ids = True
        env, _ = self.make_free_for_all(server, 20)
        for i, room in enumerate(server.rooms):
            assert list(env.game_state(i).players) == list(room.kills)

    def test_server_that_would_respawn_the_dead_is_refused(self) -> None:
        server = FakeTrainingServer()
        server.ignores_disable_respawn = True
        env = make_env(server, 1, extra_opponents=[RecordingOpponent()])
        with pytest.raises(SteppedEnvError, match="disableRespawn"):
            env.reset()
        # The room exists by then, and is not left on the server.
        env.close()
        assert server.rooms[0].closed

    def test_last_standing_must_wait_for_every_opponent(self) -> None:
        with pytest.raises(ValueError, match="max_opponent_deaths 2"):
            make_env(
                FakeTrainingServer(),
                extra_opponents=[RecordingOpponent()],
                termination_config=TerminationConfig.last_one_standing(1, 100),
            )

    def test_whole_team_needs_a_teammate(self) -> None:
        with pytest.raises(ValueError, match="whole_team needs a teammate"):
            make_env(
                FakeTrainingServer(),
                extra_opponents=[RecordingOpponent()],
                termination_config=TerminationConfig.last_team_standing(2, 100),
            )


class TestHelpers:
    """Seed derivation, event JSON and the coalescing stream."""

    def test_derive_seed_is_deterministic_and_distinct(self) -> None:
        assert derive_seed(5, 0, 0) == derive_seed(5, 0, 0)
        seeds = {
            derive_seed(5, env, episode) for env in range(4) for episode in range(4)
        }
        assert len(seeds) == 16
        assert derive_seed(5, 0, 0) != derive_seed(6, 0, 0)

    def test_bot_action_to_json(self) -> None:
        assert bot_action_to_json(("w", False)) == {
            "type": "key",
            "key": "W",
            "isDown": False,
        }
        assert bot_action_to_json(("direction", 1.5)) == {
            "type": "direction",
            "direction": 1.5,
        }
        assert bot_action_to_json(("mouse_left", True, 10.0, 20.0)) == {
            "type": "click",
            "isDown": True,
            "x": 10.0,
            "y": 20.0,
            "button": 0,
        }
        assert bot_action_to_json(("mouse_right", True, 10.0, 20.0)) == {
            "type": "click",
            "isDown": True,
            "x": 10.0,
            "y": 20.0,
            "button": 2,
        }

    def test_coalescing_stream_sends_writes_together(self) -> None:
        class RecordingStream(httpcore.NetworkStream):
            def __init__(self) -> None:
                self.writes: list[bytes] = []

            def write(self, buffer: bytes, timeout: float | None = None) -> None:
                self.writes.append(buffer)

            def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
                return b"response"

        inner = RecordingStream()
        stream = _CoalescingStream(inner)
        stream.write(b"headers")
        stream.write(b"body")
        assert inner.writes == []
        assert stream.read(100) == b"response"
        assert inner.writes == [b"headersbody"]
        stream.read(100)
        assert inner.writes == [b"headersbody"]


class StateRecordingOpponent:
    """Sends nothing; records the states it is given on each call."""

    def __init__(self) -> None:
        self.states: list[list[GameState]] = []

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        self.states.append(list(states))
        return [[] for _ in states]

    def reset(self, env_indices: Sequence[int]) -> None:
        pass


def create_requests(server: FakeTrainingServer) -> list[dict[str, Any]]:
    return [body for path, body in server.requests if path == "/api/createGame"]


class TestSteppedVecEnvRoomSettings:
    """Rooms are created with the run's room settings (#423, scenario 1)."""

    def test_settings_reach_create_requests(self) -> None:
        """AC1.1: a spec's maps, items, sudden death and disabled features reach
        every create request, its 16 rooms spread 8 per map."""
        spec = LineupSpec.model_validate(
            spec_values(
                map_types=["foundry", "default"],
                item_drops=True,
                sudden_death=True,
                lava_delay_sec=30,
                disabled_features=["spikes"],
            )
        )
        server = FakeTrainingServer()
        env = make_env(server, num_envs=16, room_settings=spec.room_settings)
        env.reset()
        requests = create_requests(server)
        assert len(requests) == 16
        maps = [body["mapType"] for body in requests]
        assert maps == ["foundry", "default"] * 8
        for body in requests:
            assert body["itemDrops"] is True
            assert body["suddenDeath"] is True
            assert body["lavaDelaySec"] == 30
            assert body["disabledFeatures"] == ["spikes"]
            assert "itemKinds" not in body
            assert "itemDropIntervalSec" not in body
        # A room keeps its map: later episodes create nothing.
        env.step(idle_actions(16))
        assert len(create_requests(server)) == 16
        env.close()

    def test_item_kinds_and_interval_are_sent(self) -> None:
        settings = RoomSettings(
            map_type="foundry",
            item_drops=True,
            item_kinds=["bomb", "shield"],
            item_drop_interval_sec=2,
        )
        server = FakeTrainingServer()
        env = make_env(server, num_envs=2, room_settings=settings)
        env.reset()
        for body in create_requests(server):
            assert body["mapType"] == "foundry"
            assert body["itemKinds"] == ["bomb", "shield"]
            assert body["itemDropIntervalSec"] == 2
            assert "suddenDeath" not in body
        env.close()

    def test_defaults_unchanged(self) -> None:
        """AC1.6: a config without any new field creates the same requests as
        before: the default map and none of the new fields."""
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            room_settings=OrchestratorConfig().game_config.room_settings,
        )
        env.reset()
        for body in create_requests(server):
            assert set(body) == {
                "playerName",
                "roomName",
                "mapType",
                "trainingMode",
                "disableRespawnTimer",
                "stepped",
                "seed",
            }
            assert body["mapType"] == "default"
        env.close()

        for options in ({}, {"map_type": "keep"}):
            server = FakeTrainingServer()
            env = make_env(server, num_envs=2, **options)
            env.reset()
            assert [body["mapType"] for body in create_requests(server)] == [
                options.get("map_type", "default")
            ] * 2
            env.close()

    def test_map_type_and_room_settings_refused_together(self) -> None:
        with pytest.raises(ValueError, match="map_type or room_settings"):
            make_env(
                FakeTrainingServer(),
                map_type="keep",
                room_settings=RoomSettings(map_type="foundry"),
            )

    def test_refused_setting_stops(self) -> None:
        """AC1.3: a 400 to a create request with itemDrops stops the env with an
        error that quotes the server's message and says it may predate it."""
        server = FakeTrainingServer()
        server.refuse_setting = "itemDrops"
        env = make_env(server, num_envs=2, room_settings=RoomSettings(item_drops=True))
        with pytest.raises(SteppedEnvError) as error:
            env.reset()
        message = str(error.value)
        assert "HTTP 400" in message
        assert 'json: unknown field "itemDrops"' in message
        assert (
            "If the message names one of the room settings this run sends "
            "(itemDrops), the game server may predate it" in message
        )
        env.close()


class TestSteppedVecEnvState:
    """What the step results' new fields put in each player's view (#423)."""

    def test_crumble_follows_steps(self) -> None:
        """AC1.4: a crumbling platform reported gone on step 10 leaves the blocks
        from step 10, and is back when a later step reports it not gone."""
        server = FakeTrainingServer()
        server.extra_objects[0]["crumble-1"] = crumble_state(
            "crumble-1", 400.0, 400.0, 40.0
        )
        env = make_env(server, num_envs=1)
        env.reset()
        assert "crumble-1" in env.game_state(0).blocks
        for _ in range(9):
            env.step(idle_actions(1))
            assert "crumble-1" in env.game_state(0).blocks
        server.extra_objects[0]["crumble-1"]["gone"] = True
        env.step(idle_actions(1))
        state = env.game_state(0)
        assert "crumble-1" not in state.blocks
        assert state.crumbles["crumble-1"].gone
        # The map's other blocks stay.
        assert len(state.blocks) == 20
        env.step(idle_actions(1))
        assert "crumble-1" not in env.game_state(0).blocks
        server.extra_objects[0]["crumble-1"]["gone"] = False
        env.step(idle_actions(1))
        state = env.game_state(0)
        assert "crumble-1" in state.blocks
        assert not state.crumbles["crumble-1"].gone
        env.close()

    def test_tiles_kept_and_items_follow_steps(self) -> None:
        """The reset step's jump pads and spikes stay for the episode; the items
        are those of each step, without a taken one."""
        server = FakeTrainingServer()
        server.reset_objects[0] = {
            "spikes-1": tile_state("spikes-1", "spikes", 200.0, 320.0),
            "pad-1": tile_state("pad-1", "jump_pad", 600.0, 320.0),
        }
        env = make_env(server, num_envs=1)
        env.reset()
        env.step(idle_actions(1))
        state = env.game_state(0)
        assert set(state.spikes) == {"spikes-1"}
        assert set(state.jump_pads) == {"pad-1"}
        assert state.items == {}

        server.extra_objects[0]["item-1"] = item_state("item-1", "bomb", 400.0, 200.0)
        env.step(idle_actions(1))
        state = env.game_state(0)
        assert state.items["item-1"].kind == "bomb"
        assert set(state.spikes) == {"spikes-1"}

        server.extra_objects[0]["item-1"]["d"] = True
        env.step(idle_actions(1))
        assert env.game_state(0).items == {}
        server.extra_objects[0].clear()
        env.step(idle_actions(1))
        assert env.game_state(0).items == {}
        env.close()

    def test_lava_effects_and_disabled_features(self) -> None:
        """AC1.5: a result's lava and roomEffects reach the state; the learner's
        lava_active is 1 once startMs has passed; a run with spikes disabled has
        0 at spikes cells in its hazard patch."""
        lava = {
            "startMs": START_SIM_TIME_MS + 160,
            "endMs": START_SIM_TIME_MS + 20_160,
            "fromY": 640.0,
            "toY": -40.0,
        }
        effects = {"lowgravity": float(START_SIM_TIME_MS + 5000)}
        patch = EgocentricObservationBuilder().config.map_size

        def run(settings: RoomSettings) -> tuple[SteppedVecEnv, list[np.ndarray]]:
            server = FakeTrainingServer()
            server.result_fields[0] = {"lava": lava, "roomEffects": effects}
            # Spikes in the cell below the agent, at (200, 300)
            server.reset_objects[0] = {
                "spikes-1": tile_state("spikes-1", "spikes", 200.0, 320.0)
            }
            env = make_env(server, num_envs=1, room_settings=settings)
            observations = [np.asarray(env.reset())[0]]
            for _ in range(2):
                observations.append(np.asarray(env.step(idle_actions(1))[0])[0])
            return env, observations

        env, observations = run(RoomSettings(sudden_death=True))
        state = env.game_state(0)
        assert state.lava is not None
        assert state.lava.start_ms == lava["startMs"]
        assert state.room_effects == effects
        assert state.disabled_features == []
        assert [own(obs, "lava_active") for obs in observations] == [0.0, 0.0, 1.0]
        assert (observations[-1][-patch:] == 1.0).any()
        env.close()

        env, observations = run(
            RoomSettings(sudden_death=True, disabled_features=["spikes"])
        )
        assert env.game_state(0).disabled_features == ["spikes"]
        assert (observations[-1][-patch:] == 0.0).all()
        env.close()

    def test_cloaked_views(self) -> None:
        """AC2.1: with the opponent cloaked, the learner's observation places it
        at its hidden x, y with cloaked 1, and the opponent's own input has its
        true state; a cloaked agent sees itself and is hidden from the opponent."""
        server = FakeTrainingServer()
        opponent = StateRecordingOpponent()
        env = make_env(server, num_envs=1, opponent=opponent)
        hidden = {**player_state("opponent-0", x=100.0, y=150.0), "clk": True}
        server.result_fields[0] = {"cloaked": {"opponent-0": hidden}}
        obs = np.asarray(env.reset())[0]

        true_state = env.game_state(0)
        assert true_state.players["opponent-0"].x == 600.0
        expected = true_state.model_copy(
            update={
                "players": {
                    **true_state.players,
                    "opponent-0": PlayerState.model_validate(hidden),
                }
            }
        )
        builder = EgocentricObservationBuilder()
        np.testing.assert_array_equal(
            obs,
            builder.build(expected, "agent-0", now_ms=float(START_SIM_TIME_MS)),
        )
        assert obs[len(OWN_FEATURES) + PLAYER_FEATURES.index("cloaked")] == 1.0

        env.step(idle_actions(1))
        seen = opponent.states[-1][0].players["opponent-0"]
        assert (seen.x, seen.y, seen.cloaked) == (600.0, 300.0, False)

        hidden_agent = {**player_state("agent-0", x=50.0, y=60.0), "clk": True}
        server.result_fields[0] = {"cloaked": {"agent-0": hidden_agent}}
        stepped = np.asarray(env.step(idle_actions(1))[0])
        assert stepped[0][len(OWN_FEATURES) + PLAYER_FEATURES.index("cloaked")] == 0.0
        env.step(idle_actions(1))
        seen_agent = opponent.states[-1][0].players["agent-0"]
        assert (seen_agent.x, seen_agent.cloaked) == (50.0, True)
        assert env.game_state(0).players["agent-0"].x == 200.0
        env.close()


def requests_since(server: FakeTrainingServer, start: int) -> list[tuple[str, Any]]:
    return server.requests[start:]


def one_life_scenario_env(
    server: FakeTrainingServer,
    num_envs: int,
    scenarios: ScenarioSettings,
    **kwargs: object,
) -> SteppedVecEnv:
    options: dict[str, object] = {
        "termination_config": TerminationConfig.one_life(max_timesteps=100),
        "scenarios": scenarios,
        **kwargs,
    }
    return make_env(server, num_envs=num_envs, **options)


def kill_agent_of(server: FakeTrainingServer, env: SteppedVecEnv, i: int) -> None:
    """Script the death of env i's agent, in whichever server room it plays."""
    server.kill_agent(server.room_index(env._rooms[i].room_id))


class TestSteppedVecEnvScenarios:
    """Rooms draw their scenarios from a deck (#425, scenario 1)."""

    def test_room_recreated_after_scenario_episodes(self) -> None:
        """AC1.3: with scenario_episodes 2, room 0's third episode is played in a
        new room created with the next card, after the old room is closed; the
        other rooms send only their steps, and the new room's seeds continue the
        env's episode count."""
        server = FakeTrainingServer()
        settings = ScenarioSettings(item_kinds=["bomb"], lava_delay_sec=12)
        env = one_life_scenario_env(server, 3, settings, scenario_episodes=2)
        cards = ScenarioDeck(build_scenarios(settings.spec, LAYOUTS), seed=0)
        expected = [cards.deal() for _ in range(4)]

        env.reset()
        assert server.requests[0][0] == "/api/maps"
        creates = create_requests(server)
        for card, body in zip(expected[:3], creates, strict=True):
            assert body == {
                **body,
                "mapType": card.map_type,
                **settings.room_settings(card).create_fields(),
            }
        old_room = env._rooms[0]
        assert old_room.scenario == expected[0]

        kill_agent_of(server, env, 0)
        _, _, dones, _ = env.step(idle_actions(3))
        assert dones.tolist() == [True, False, False]
        assert env._rooms[0] is old_room
        assert len(create_requests(server)) == 3

        start = len(server.requests)
        kill_agent_of(server, env, 0)
        _, _, dones, infos = env.step(idle_actions(3))
        assert dones.tolist() == [True, False, False]
        assert infos[0]["episode"]["scenario"] == expected[0].as_info()
        new_room = env._rooms[0]
        assert new_room is not old_room
        assert new_room.scenario == expected[3]

        paths = [path for path, _ in requests_since(server, start)]
        assert paths == [
            "/api/training/step",
            "/api/training/step",
            "/api/createGame",
            "/api/joinGame",
            "/api/training/step",
        ]
        (_, step), (_, close), (_, create), (_, join), (_, reset) = requests_since(
            server, start
        )
        # The step: every room steps, and nothing else.
        assert [e["roomId"] for e in step["rooms"]] == [
            r.room_id for r in (old_room, *env._rooms[1:])
        ]
        assert not any({"reset", "close", "seed"} & e.keys() for e in step["rooms"])
        # The close: the old room only.
        assert close["rooms"] == [
            {
                "roomId": old_room.room_id,
                "playerToken": old_room.agent_token,
                "close": True,
            }
        ]
        assert server.rooms[server.room_index(old_room.room_id)].closed
        # The create: the next card's settings, and the episode count's seed.
        assert create["mapType"] == expected[3].map_type
        assert create == {
            **create,
            **settings.room_settings(expected[3]).create_fields(),
            "seed": derive_seed(0, 0, 2),
        }
        assert join["roomCode"] == new_room.room_code
        # The reset: the new room only, with the third episode's seed.
        assert reset["rooms"] == [
            {
                "roomId": new_room.room_id,
                "playerToken": new_room.agent_token,
                "reset": True,
                "seed": derive_seed(0, 0, 2),
            }
        ]
        # The opponents play the new room's players.
        assert env.opponent_id(0) == new_room.opponent_ids[0]
        assert env.opponent_id(0) in env.game_state(0).players
        env.step(idle_actions(3))
        assert server.step_requests()[-1]["rooms"][0]["roomId"] == new_room.room_id
        env.close()
        # close() closes the rooms in play, not the one closed before.
        assert [r.closed for r in server.rooms] == [True] * 4

    def test_episode_info_and_disabled_features(self) -> None:
        """AC1.4: an episode's info holds its scenario, and the learner's
        observation in a scenario with spikes off has 0 at spikes cells of the
        hazard patch, where spikes on has 1."""
        patch = EgocentricObservationBuilder().config.map_size

        def run(spikes: str) -> tuple[SteppedVecEnv, np.ndarray, dict[str, Any]]:
            server = FakeTrainingServer()
            for index in range(2):
                # Spikes in the cell below the agent, at (200, 300)
                server.reset_objects[index] = {
                    "spikes-1": tile_state("spikes-1", "spikes", 200.0, 320.0)
                }
            spec = ScenarioSpec(
                maps=["foundry"],
                item_drops="off",
                sudden_death="on",
                jump_pads="on",
                spikes=spikes,  # ty: ignore[invalid-argument-type]
                crumbling_platforms="off",
            )
            env = one_life_scenario_env(
                server, 1, ScenarioSettings(spec=spec), scenario_episodes=1
            )
            env.reset()
            server.kill_agent(0)
            obs, _, dones, infos = env.step(idle_actions(1))
            assert dones.tolist() == [True]
            # The next episode is in a new room with the same, only scenario.
            assert len(server.rooms) == 2
            return env, np.asarray(obs)[0], infos[0]

        env, obs, info = run("off")
        assert info["episode"]["scenario"] == {
            "map": "foundry",
            "item_drops": False,
            "sudden_death": True,
            "jump_pads": True,
            "spikes": False,
            "crumbling_platforms": False,
        }
        assert env.game_state(0).disabled_features == [
            "spikes",
            "crumbling_platforms",
        ]
        assert (obs[-patch:] == 0.0).all()
        assert (np.asarray(info["terminal_observation"])[-patch:] == 0.0).all()
        env.close()

        env, obs, info = run("on")
        assert info["episode"]["scenario"]["spikes"] is True
        assert env.game_state(0).disabled_features == ["crumbling_platforms"]
        assert (obs[-patch:] == 1.0).any()
        env.close()

    def test_no_scenarios_unchanged(self) -> None:
        """AC1.6: a spec without scenarios creates the requests it created before
        scenarios: the literal create bodies of its room settings, no maps
        request, one create per room, and no room closed between episodes; and
        the same requests as an env given only its room settings."""
        spec = LineupSpec.model_validate(
            spec_values(map_types=["foundry", "default"], item_drops=True)
        )
        assert spec.scenario_settings is None

        def run(**options: object) -> list[tuple[str, Any]]:
            server = FakeTrainingServer()
            env = make_env(
                server,
                num_envs=2,
                termination_config=TerminationConfig.one_life(max_timesteps=100),
                **options,
            )
            env.reset()
            for step in range(25):
                if step % 2 == 0:
                    server.kill_agent(step % 4 // 2)
                _, _, _, infos = env.step(idle_actions(2))
                for info in infos:
                    if "episode" in info:
                        assert info["episode"]["scenario"]["item_drops"] is True
            env.close()
            requests = [
                (path, {k: v for k, v in body.items() if k != "roomName"})
                for path, body in server.requests
            ]
            assert [body for path, body in requests if path == "/api/createGame"] == [
                {
                    "playerName": f"MLBot_{i}",
                    "mapType": map_type,
                    "trainingMode": True,
                    "disableRespawnTimer": True,
                    "stepped": True,
                    "seed": derive_seed(0, i, 0),
                    "itemDrops": True,
                }
                for i, map_type in enumerate(["foundry", "default"])
            ]
            assert "/api/maps" not in [path for path, _ in requests]
            closes = [
                body
                for path, body in requests
                if path == "/api/training/step"
                and any(e.get("close") for e in body["rooms"])
            ]
            assert len(closes) == 1  # close() at the end
            return requests

        assert run(
            room_settings=spec.room_settings,
            scenarios=spec.scenario_settings,
            scenario_episodes=spec.scenario_episodes,
        ) == run(room_settings=spec.room_settings)

    def test_deck_order_derives_from_the_seed(self) -> None:
        """The rooms' cards are the deck's for the run seed, in env order."""
        for seed in (0, 1):
            server = FakeTrainingServer()
            env = one_life_scenario_env(server, 8, ScenarioSettings(), seed=seed)
            env.reset()
            deck = ScenarioDeck(build_scenarios(ScenarioSpec(), LAYOUTS), seed)
            assert [r.scenario for r in env._rooms] == [deck.deal() for _ in range(8)]
            # Rounds of one card per map: 4 rooms on each of the two maps.
            maps = [r.scenario.map_type for r in env._rooms if r.scenario]
            assert sorted(maps) == ["default"] * 4 + ["foundry"] * 4
            env.close()

    def test_failed_close_warns_and_the_run_goes_on(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A failed close of an old room logs a warning naming it; the new room
        is created and played."""
        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 2, ScenarioSettings(), scenario_episodes=1)
        env.reset()
        old_id = env._rooms[1].room_id
        server.kill_agent(1)
        server.before_step[3] = lambda: setattr(server, "step_status", 500)
        with caplog.at_level("WARNING"):
            _, _, dones, _ = env.step(idle_actions(2))
        assert dones.tolist() == [False, True]
        assert f"Could not close stepped room {old_id}" in caplog.text
        assert env._rooms[1].room_id != old_id
        env.step(idle_actions(2))
        env.close()

    def test_failed_create_stops_the_run(self) -> None:
        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 2, ScenarioSettings(), scenario_episodes=1)
        env.reset()
        old, kept = env._rooms
        start = len(server.requests)
        server.kill_agent(0)
        server.setup_error = "no more rooms"
        with pytest.raises(SteppedEnvError, match="no more rooms"):
            env.step(idle_actions(2))
        # The old room was closed before the create failed, and nothing else.
        closes = [
            body["rooms"]
            for path, body in requests_since(server, start)
            if path == "/api/training/step"
            and any(e.get("close") for e in body["rooms"])
        ]
        assert closes == [
            [{"roomId": old.room_id, "playerToken": old.agent_token, "close": True}]
        ]
        assert [r.closed for r in server.rooms] == [True, False]
        # close() closes only the room still held, not the one closed already.
        start = len(server.requests)
        env.close()
        (_, body), *rest = requests_since(server, start)
        assert rest == []
        assert [e["roomId"] for e in body["rooms"]] == [kept.room_id]
        assert [r.closed for r in server.rooms] == [True, True]

    def test_room_recreated_every_scenario_episodes(self) -> None:
        """With scenario_episodes 2, a room takes a new card before its episodes
        2 and 4, each new room's seeds continuing the env's episode count."""
        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 2, ScenarioSettings(), scenario_episodes=2)
        cards = ScenarioDeck(build_scenarios(ScenarioSpec(), LAYOUTS), seed=0)
        expected = [cards.deal() for _ in range(4)]
        env.reset()
        rooms = [env._rooms[0]]
        for episode in range(1, 6):
            kill_agent_of(server, env, 0)
            _, _, dones, _ = env.step(idle_actions(2))
            assert dones.tolist() == [True, False]
            if env._rooms[0] is not rooms[-1]:
                rooms.append(env._rooms[0])
                assert episode in (2, 4)
                # Its first reset is the episode's, with that episode's seed.
                assert server.step_requests()[-1]["rooms"] == [
                    {
                        "roomId": rooms[-1].room_id,
                        "playerToken": rooms[-1].agent_token,
                        "reset": True,
                        "seed": derive_seed(0, 0, episode),
                    }
                ]
        assert [r.first_episode for r in rooms] == [0, 2, 4]
        assert [r.scenario for r in rooms] == [expected[0], expected[2], expected[3]]
        creates = [b for b in create_requests(server) if b["playerName"] == "MLBot_0"]
        assert [b["seed"] for b in creates] == [derive_seed(0, 0, e) for e in (0, 2, 4)]
        assert env._rooms[1].first_episode == 0
        env.close()

    def test_rooms_due_together_share_a_close(self) -> None:
        """Rooms due in the same step are closed in one request, created again in
        env order, and only the rooms in play are closed by close()."""
        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 3, ScenarioSettings(), scenario_episodes=1)
        env.reset()
        old = list(env._rooms)
        start = len(server.requests)
        kill_agent_of(server, env, 2)
        kill_agent_of(server, env, 0)
        _, _, dones, _ = env.step(idle_actions(3))
        assert dones.tolist() == [True, False, True]
        requests = requests_since(server, start)
        assert [path for path, _ in requests] == [
            "/api/training/step",
            "/api/training/step",
            "/api/createGame",
            "/api/joinGame",
            "/api/createGame",
            "/api/joinGame",
            "/api/training/step",
        ]
        assert [e["roomId"] for e in requests[1][1]["rooms"]] == [
            old[0].room_id,
            old[2].room_id,
        ]
        assert all(e["close"] for e in requests[1][1]["rooms"])
        assert [requests[2][1]["playerName"], requests[4][1]["playerName"]] == [
            "MLBot_0",
            "MLBot_2",
        ]
        assert env._rooms[1] is old[1]
        assert [e["roomId"] for e in requests[6][1]["rooms"]] == [
            env._rooms[0].room_id,
            env._rooms[2].room_id,
        ]
        start = len(server.requests)
        env.close()
        ((_, body),) = requests_since(server, start)
        assert sorted(e["roomId"] for e in body["rooms"]) == sorted(
            r.room_id for r in env._rooms
        )
        assert all(r.closed for r in server.rooms)

    def test_maps_request_retries_a_transport_error(self) -> None:
        server = FakeTrainingServer()
        server.fail_maps_transport = 1
        env = one_life_scenario_env(server, 1, ScenarioSettings())
        env.reset()
        assert [p for p, _ in server.requests].count("/api/maps") == 2
        assert env._rooms[0].scenario is not None
        env.close()

    def test_maps_request_gives_up_after_its_retries(self) -> None:
        server = FakeTrainingServer()
        server.fail_maps_transport = 2
        env = one_life_scenario_env(server, 1, ScenarioSettings(), setup_retries=2)
        with pytest.raises(SteppedEnvError, match="/api/maps failed after 2 attempts"):
            env.reset()
        assert [p for p, _ in server.requests] == ["/api/maps", "/api/maps"]
        env.close()

    @pytest.mark.parametrize(
        ("status", "body", "match"),
        [
            (503, None, "/api/maps failed with HTTP 503: maps unavailable"),
            (None, {"maps": [{"type": "keep"}]}, "returned maps that are not valid"),
        ],
    )
    def test_maps_request_error_stops_at_reset(
        self, status: int | None, body: dict[str, Any] | None, match: str
    ) -> None:
        server = FakeTrainingServer()
        server.maps_status = status
        server.maps_body = body
        env = one_life_scenario_env(server, 1, ScenarioSettings())
        with pytest.raises(SteppedEnvError, match=match):
            env.reset()
        assert create_requests(server) == []
        env.close()

    def test_map_without_a_layout_stops_at_reset(self) -> None:
        server = FakeTrainingServer()
        server.layouts["foundry"] = []
        env = one_life_scenario_env(server, 1, ScenarioSettings())
        with pytest.raises(SteppedEnvError, match="No layout for foundry"):
            env.reset()
        env.close()

    def test_seed_reseeds_the_deck(self) -> None:
        """seed() after the first reset deals later cards in the new seed's
        order, from the deck's start; seed() before it deals every card in the
        new seed's order."""
        scenarios = build_scenarios(ScenarioSpec(), LAYOUTS)

        def cards(seed: int, count: int) -> list[Scenario]:
            deck = ScenarioDeck(scenarios, seed)
            return [deck.deal() for _ in range(count)]

        # The orders differ, so a deck left on seed 0 would fail the test.
        assert cards(0, 4)[1:] != cards(9, 3)

        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 1, ScenarioSettings(), scenario_episodes=1)
        env.reset()
        env.seed(9)
        dealt = []
        for _ in range(3):
            kill_agent_of(server, env, 0)
            env.step(idle_actions(1))
            dealt.append(env._rooms[0].scenario)
        assert dealt == cards(9, 3)
        env.close()

        server = FakeTrainingServer()
        env = one_life_scenario_env(server, 4, ScenarioSettings())
        env.seed(9)
        env.reset()
        assert [r.scenario for r in env._rooms] == cards(9, 4)
        assert cards(0, 4) != cards(9, 4)
        env.close()

    def test_map_the_server_lacks_stops_at_reset(self) -> None:
        server = FakeTrainingServer()
        env = one_life_scenario_env(
            server, 1, ScenarioSettings(spec=ScenarioSpec(maps=["keep"]))
        )
        with pytest.raises(SteppedEnvError, match="scenarios.maps: keep not among"):
            env.reset()
        env.close()

    def test_server_without_layouts_stops_at_reset(self) -> None:
        server = FakeTrainingServer()
        server.layouts = {"default": [], "foundry": []}
        env = one_life_scenario_env(server, 1, ScenarioSettings())
        with pytest.raises(SteppedEnvError, match="sent no map layouts"):
            env.reset()
        env.close()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"map_type": "keep"}, "scenarios or fixed room settings"),
            (
                {"room_settings": RoomSettings(item_drops=True)},
                "scenarios or fixed room settings",
            ),
            ({"scenario_episodes": 0}, "scenario_episodes must be at least 1"),
        ],
    )
    def test_rejects_bad_scenario_arguments(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            make_env(
                FakeTrainingServer(),
                scenarios=ScenarioSettings(),
                **kwargs,  # ty: ignore[invalid-argument-type]
            )

    def test_fixed_settings_report_their_scenario(self) -> None:
        server = FakeTrainingServer()
        env = make_env(
            server,
            num_envs=2,
            room_settings=RoomSettings(
                map_types=["foundry", "keep"], disabled_features=["jump_pads"]
            ),
        )
        env.reset()
        assert [r.scenario for r in env._rooms] == [
            Scenario("foundry", False, False, jump_pads=False),
            Scenario("keep", False, False, jump_pads=False),
        ]
        env.close()


class TestSteppedVecEnvRoomScenarios:
    """Each room plays a list of scenarios given up front (#426)."""

    @staticmethod
    def scenarios() -> list[Scenario]:
        return [
            Scenario("default", item_drops=False, sudden_death=False),
            Scenario("default", item_drops=True, sudden_death=False),
        ]

    def test_rooms_play_their_lists_in_order(self) -> None:
        """Each room is created with its list's first scenario, plays one episode
        per scenario, is created again only when the scenario changes, and keeps
        its last scenario after the list; no deck is built."""
        off, items = self.scenarios()
        server = FakeTrainingServer()
        settings = ScenarioSettings(item_kinds=["bomb"])
        env = make_env(
            server,
            num_envs=2,
            termination_config=TerminationConfig.one_life(max_timesteps=100),
            scenarios=settings,
            room_scenarios=[[off, off, items], [items]],
        )
        env.reset()
        assert "/api/maps" not in [path for path, _ in server.requests]
        creates = create_requests(server)
        assert [c.get("itemDrops", False) for c in creates] == [False, True]
        assert creates[1] == {
            **creates[1],
            **settings.room_settings(items).create_fields(),
        }

        played: list[list[dict[str, Any]]] = [[], []]
        for _ in range(4):
            kill_agent_of(server, env, 0)
            kill_agent_of(server, env, 1)
            _, _, dones, infos = env.step(idle_actions(2))
            assert dones.tolist() == [True, True]
            for i in range(2):
                played[i].append(infos[i]["episode"]["scenario"])
        assert played[0] == [s.as_info() for s in (off, off, items, items)]
        assert played[1] == [items.as_info()] * 4
        # Room 0 was created again once, when its scenario changed; room 1 never.
        assert len(create_requests(server)) == 3
        env.close()

    def test_refuses_lists_that_do_not_fit(self) -> None:
        off, _ = self.scenarios()
        server = FakeTrainingServer()
        with pytest.raises(ValueError, match="room_scenarios"):
            make_env(server, num_envs=2, room_scenarios=[[off]])
        with pytest.raises(ValueError, match="room_scenarios"):
            make_env(server, num_envs=2, room_scenarios=[[off], []])
        with pytest.raises(ValueError, match="not both"):
            make_env(server, num_envs=1, map_type="foundry", room_scenarios=[[off]])

    def test_map_layouts(self) -> None:
        """map_layouts reads GET /api/maps and creates no room."""
        server = FakeTrainingServer()
        env = make_env(server, num_envs=1)
        assert env.map_layouts() == {m: list(rows) for m, rows in LAYOUTS.items()}
        assert [path for path, _ in server.requests] == ["/api/maps"]
        server.layouts = {m: [] for m in LAYOUTS}
        with pytest.raises(SteppedEnvError, match="no map layouts"):
            env.map_layouts()
        env.close()

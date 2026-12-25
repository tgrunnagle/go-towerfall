"""Integration tests for the stepped vector environment against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). Stepped rooms are deterministic for a seed, so each test drives a
fixed scenario and checks what the game did.
"""

import math
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import numpy as np
import pytest

from bot.bots.base_bot import BotAction
from bot.controls import (
    CONTROL_DIMS,
    NUM_AIM_BUCKETS,
    RADIANS_PER_AIM_BUCKET,
    Controls,
    Move,
    Shoot,
    controls_in_effect,
    map_controls,
)
from bot.geometry import wrapped_displacement
from bot.gym.reward import RewardConfig
from bot.gym.stepped_env import SteppedVecEnv, bot_action_to_json
from bot.gym.termination import TerminationConfig
from bot.models import (
    GAME_CONSTANTS,
    ArrowState,
    GameState,
    PlayerState,
    RoomSettings,
    ScenarioSettings,
)
from bot.models.constants import DEFAULT_TICKS_PER_STEP, TICK_MS
from bot.observation.egocentric import OWN_FEATURES
from tests.conftest import requires_server, unique_room_name

THROUGHPUT_ENVS = 8
THROUGHPUT_STEPS = 5_000
THROUGHPUT_FLOOR = 1_000
"""Env-steps per second the environment must sustain (AC1.4)."""

STOMP_JUMP_PX = 150.0
"""How near along x the stomping agent jumps: less than it walks in a jump."""

HOLD_SHOOT = np.array([Controls(shoot=Shoot.HOLD).to_action()], dtype=np.int64)
CANCEL_SHOOT = np.array([Controls(shoot=Shoot.CANCEL).to_action()], dtype=np.int64)
HOLD_RIGHT = np.array([Controls(move=Move.RIGHT).to_action()], dtype=np.int64)


class AimedShooter:
    """An opponent that aims at the agent and fires fully charged shots.

    It holds shoot for `hold_steps` steps, counted from the press the server
    accepts (`sht` true in the observed state, from its `shts`), releases, and
    repeats, through the same control mapping the agent uses. The server drops
    a press during the shot cooldown that each shot starts, and the mapping
    presses again, so every shot it fires is held the full time. It starts
    once the agent has been stopped by the floor's left face, which saves its
    few arrows for the kills that follow a wall stop.
    """

    def __init__(self, hold_steps: int = 10) -> None:
        self.hold_steps = hold_steps
        self.hold_ms = hold_steps * DEFAULT_TICKS_PER_STEP * TICK_MS
        self._started = False
        self._previous: dict[int, Controls] = {}

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        batch: list[list[BotAction]] = []
        for i, (state, player_id, now_ms) in enumerate(
            zip(states, player_ids, sim_times_ms, strict=True)
        ):
            me = state.players[player_id]
            target = next(p for pid, p in state.players.items() if pid != player_id)
            if target.dx == 0 and _at_floor_left_face(target):
                self._started = True
            angle = math.atan2(target.y - me.y, target.x - me.x) % (2 * math.pi)
            aim = round(angle / RADIANS_PER_AIM_BUCKET) % NUM_AIM_BUCKETS
            held_ms = (
                now_ms - me.shooting_start_time
                if me.shooting and me.shooting_start_time is not None
                else 0
            )
            shoot = self._started and held_ms < self.hold_ms
            wanted = Controls(shoot=Shoot.HOLD if shoot else Shoot.RELEASE, aim=aim)
            previous = self._previous.get(i, Controls())
            batch.append(
                map_controls(
                    previous,
                    wanted,
                    me,
                    state.canvas_size_x,
                    state.canvas_size_y,
                    now_ms,
                )
            )
            self._previous[i] = controls_in_effect(wanted, me)
        return batch

    def reset(self, env_indices: Sequence[int]) -> None:
        # A reset releases every control.
        for i in env_indices:
            self._previous.pop(i, None)


FLOOR_LEFT_PX = 20.0
"""x of the default map floor's left face (the floor spans tiles 1 to 38)."""

FLOOR_TOP_PX = 560.0
"""y of the default map floor's top surface."""


def _at_floor_left_face(player: PlayerState) -> bool:
    """Whether the player is pressed against the floor's left face."""
    return (
        player.x + player.radius <= FLOOR_LEFT_PX + 1.0
        and player.y + player.radius > FLOOR_TOP_PX
    )


def _wall_stop_recoveries(server_url: str, seed: int) -> list[list[float]]:
    """Hold move right for 300 steps on one seed against an aimed shooter.

    Returns, for each kill that follows a stop at the floor's left face, the
    agent's x velocity on the two steps after the respawn.
    """
    env = SteppedVecEnv(
        num_envs=1,
        http_url=server_url,
        seed=seed,
        opponent=AimedShooter(),
        termination_config=TerminationConfig(max_timesteps=None, max_deaths=None),
    )
    recoveries: list[list[float]] = []
    try:
        env.reset()
        previous = _agent(env)
        deaths = 0
        stopped_by_wall = False
        for _ in range(300):
            env.step(HOLD_RIGHT)
            agent = _agent(env)
            total = _agent_deaths(env)
            died, deaths = total > deaths, total
            if not died:
                if previous.dx > 0 and agent.dx == 0 and _at_floor_left_face(agent):
                    stopped_by_wall = True
                previous = agent
                continue
            if stopped_by_wall:
                # The respawn zeroed velocity; the held control restores it.
                later = []
                for _ in range(2):
                    env.step(HOLD_RIGHT)
                    later.append(_agent(env).dx)
                recoveries.append(later)
                stopped_by_wall = False
            previous = _agent(env)
    finally:
        env.close()
    return recoveries


def _agent(env: SteppedVecEnv, index: int = 0) -> PlayerState:
    return env.game_state(index).players[env.agent_id(index)]


def _training_room_ids(server_url: str) -> set[str]:
    sessions = httpx.get(f"{server_url}/api/training/sessions", timeout=10.0).json()
    return {session["roomId"] for session in sessions["sessions"]}


def _own_arrows(env: SteppedVecEnv) -> list[ArrowState]:
    """The first env's arrows that the agent shot."""
    return [
        arrow
        for arrow in env.game_state(0).arrows.values()
        if arrow.owner_id == env.agent_id(0) and not arrow.destroyed
    ]


def _agent_deaths(env: SteppedVecEnv, index: int = 0) -> int:
    return env.episode_stats(index)["episode_deaths"]


SPAWN_EPISODES = 100
MIN_SPAWN_DISTANCE_PX = 100.0

# Ticks the killer may take to walk to the victim; crossing the default map
# takes about 100
MAX_WALK_TICKS = 300


class _SteppedRoom:
    """A two-player stepped room, driven through POST /api/training/step.

    A stepped room advances only on request, so a test decides how much sim
    time passes. The server needs TRAINING_STEP_API_ENABLED=true, as the
    docker compose game server has.
    """

    def __init__(
        self, http: httpx.Client, room_id: str, token: str, player_ids: list[str]
    ) -> None:
        self._http = http
        self._room_id = room_id
        self._token = token
        self.player_ids = player_ids

    @classmethod
    @contextmanager
    def create(cls, http: httpx.Client, room_name: str) -> "Generator[_SteppedRoom]":
        """A stepped training room with a second player joined, closed at the end."""
        created = http.post(
            "/api/createGame",
            json={
                "playerName": "Victim",
                "roomName": room_name,
                "mapType": "default",
                "trainingMode": True,
                "stepped": True,
            },
        ).json()
        assert created["success"], f"createGame failed: {created}"
        joined = http.post(
            "/api/joinGame",
            json={
                "playerName": "Killer",
                "roomCode": created["roomCode"],
                "roomPassword": created.get("roomPassword", ""),
            },
        ).json()
        assert joined["success"], f"joinGame failed: {joined}"
        room = cls(
            http,
            created["roomId"],
            created["playerToken"],
            [created["playerId"], joined["playerId"]],
        )
        try:
            yield room
        finally:
            room._send({"close": True}, ticks=1)

    def _send(self, entry: dict[str, Any], ticks: int) -> dict[str, Any]:
        body = self._http.post(
            "/api/training/step",
            json={
                "ticksPerStep": ticks,
                "rooms": [
                    {"roomId": self._room_id, "playerToken": self._token, **entry}
                ],
            },
        ).json()
        assert body["success"], f"training step failed: {body}"
        result = body["rooms"][0]
        assert not result.get("errorCode"), f"training step failed: {result}"
        return result

    def step(
        self, actions: dict[str, list[dict[str, Any]]] | None = None, ticks: int = 1
    ) -> dict[str, Any]:
        """Apply the players' actions, then advance the room by ticks ticks."""
        return self._send({"actions": actions} if actions else {}, ticks)

    def reset(self, seed: int) -> dict[str, Any]:
        """Reset the room with a seed, which fixes the spawn points."""
        return self._send({"reset": True, "seed": seed}, ticks=1)

    def walk_to(self, walker_id: str, target_id: str) -> dict[str, Any]:
        """Walk one player along the floor until it stands on the other."""

        def key(name: str, is_down: bool) -> dict[str, list[dict[str, Any]]]:
            return {walker_id: [{"type": "key", "key": name, "isDown": is_down}]}

        state = self.step()
        walker, target = (state["objectStates"][i] for i in (walker_id, target_id))
        direction = "d" if target["x"] > walker["x"] else "a"
        state = self.step(key(direction, True))
        for _ in range(MAX_WALK_TICKS):
            walker, target = (state["objectStates"][i] for i in (walker_id, target_id))
            if math.hypot(target["x"] - walker["x"], target["y"] - walker["y"]) < (
                GAME_CONSTANTS.PLAYER_RADIUS / 2
            ):
                return self.step(key(direction, False))
            state = self.step()
        raise AssertionError(
            f"walker did not reach the target in {MAX_WALK_TICKS} ticks"
        )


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
        recoveries = [
            later
            for seed in range(10)
            for later in _wall_stop_recoveries(server_url, seed)
        ]
        assert recoveries, "no seed brought a kill after a wall stop"
        assert all(any(dx > 0 for dx in later) for later in recoveries), recoveries

    @requires_server
    def test_decision_steps_step_rooms_through_an_episode(
        self, server_url: str
    ) -> None:
        """AC1.8 of #413: with 3 decision steps every env step that does not end
        an episode raises each room's sim time by 3 server steps, and an episode
        ends on a server step inside a decision."""
        # 61 server steps: the limit falls on the first server step of a decision.
        max_steps = 61
        env = SteppedVecEnv(
            num_envs=2,
            http_url=server_url,
            seed=4,
            decision_steps=3,
            # Only the time limit ends an episode, whatever the random actions do.
            termination_config=TerminationConfig(
                max_timesteps=max_steps, max_deaths=None
            ),
            room_name_prefix=unique_room_name("Decisions"),
        )
        rng = np.random.default_rng(0)
        try:
            env.reset()
            ended: list[dict[str, Any]] = []
            decision_ms = 3 * DEFAULT_TICKS_PER_STEP * TICK_MS
            for _ in range(25):
                before = [env.sim_time_ms(i) for i in range(2)]
                actions = np.stack(
                    [rng.integers(0, dims, size=2) for dims in CONTROL_DIMS], axis=1
                )
                _, _, dones, infos = env.step(actions)
                for i in range(2):
                    if dones[i]:
                        ended.append(infos[i]["episode"])
                    else:
                        assert env.sim_time_ms(i) - before[i] == decision_ms
            # Both rooms reached the limit inside their 21st decision.
            assert [episode["l"] for episode in ended] == [max_steps, max_steps]
        finally:
            env.close()

    @requires_server
    @pytest.mark.parametrize("seed", range(10))
    def test_held_shot_flies_along_aim(self, server_url: str, seed: int) -> None:
        """AC1.6: 10 steps of shoot at aim bucket 0, then release, fires along +x."""
        env = SteppedVecEnv(num_envs=1, http_url=server_url, seed=seed)
        try:
            env.reset()
            release = np.array([Controls(aim=0).to_action()], dtype=np.int64)
            for _ in range(10):
                env.step(HOLD_SHOOT)
            assert _agent(env).shooting
            env.step(release)
            own_arrows = _own_arrows(env)
            assert any(arrow.dx > 0 for arrow in own_arrows), own_arrows
        finally:
            env.close()

    @requires_server
    def test_dash_control_moves_at_dash_speed(self, server_url: str) -> None:
        """AC1.4 of #225: a jump, then a dash to the right at 600 px/s."""

        def seen(obs: Any, name: str) -> float:
            return float(np.asarray(obs)[0][OWN_FEATURES.index(name)])

        def act(**controls: Any) -> np.ndarray:
            return np.array([Controls(**controls).to_action()], dtype=np.int64)

        env = SteppedVecEnv(num_envs=1, http_url=server_url, seed=0, ticks_per_step=4)
        try:
            env.reset()
            for _ in range(30):  # fall to the floor
                obs, _, _, _ = env.step(act())
            assert seen(obs, "jump_count") == 0.0
            assert seen(obs, "dash_cooldown") == 0.0

            obs, _, _, _ = env.step(act(jump=True))
            assert seen(obs, "jump_count") == 0.5
            before = _agent(env)
            # 80 ms into a dash of 150 ms towards the held key, not the aim. A jump
            # still held would turn it diagonal.
            obs, _, _, _ = env.step(act(move=Move.RIGHT, dash=True, aim=8))
            dashing = _agent(env)
            assert dashing.dashing
            assert (dashing.dx, dashing.dy) == (600.0, pytest.approx(0.0))
            assert dashing.x - before.x == pytest.approx(48.0)
            assert seen(obs, "jump_count") == 1.0
            assert seen(obs, "dashing") == 1.0
            assert seen(obs, "dash_cooldown") == pytest.approx(0.84)
            assert seen(obs, "prev_dash") == 1.0
        finally:
            env.close()

    @requires_server
    def test_cancel_stops_charge_at_no_cost(self, server_url: str) -> None:
        """AC3.3: 10 steps of hold, then cancel: no shot, no arrow, none lost."""
        env = SteppedVecEnv(num_envs=1, http_url=server_url, seed=0)
        try:
            env.reset()
            arrow_count = _agent(env).arrow_count
            for _ in range(10):
                env.step(HOLD_SHOOT)
            assert _agent(env).shooting
            env.step(CANCEL_SHOOT)
            assert not _agent(env).shooting
            assert _agent(env).arrow_count == arrow_count
            assert _own_arrows(env) == []
            # A cancel starts no cooldown: the next hold charges again.
            env.step(HOLD_SHOOT)
            assert _agent(env).shooting
        finally:
            env.close()

    @requires_server
    def test_held_shot_breaks_and_cools_down(self, server_url: str) -> None:
        """AC3.4: a shot held 30 steps breaks, and presses drop until cooldown is 0."""

        def cooldown(obs: Any) -> float:
            return float(np.asarray(obs)[0][OWN_FEATURES.index("cooldown")])

        env = SteppedVecEnv(num_envs=1, http_url=server_url, seed=0, ticks_per_step=4)
        try:
            obs = env.reset()
            arrow_count = _agent(env).arrow_count
            assert cooldown(obs) == 0.0
            held: list[tuple[bool, float]] = []
            for _ in range(30):
                obs, _, _, _ = env.step(HOLD_SHOOT)
                held.append((_agent(env).shooting, cooldown(obs)))
            charging = [shooting for shooting, _ in held]
            broke_at = charging.index(False)
            # The press lands at the start of step 0. Step 22 covers 1,760 to
            # 1,840 ms of hold, so the break at 1,800 ms shows there.
            assert broke_at == 22
            assert not any(charging[broke_at:]), charging
            assert all(left == 0.0 for _, left in held[:broke_at])
            assert all(left > 0.0 for _, left in held[broke_at:]), held
            assert _agent(env).arrow_count == arrow_count
            assert _own_arrows(env) == []

            # Shoot stays held: each press is dropped while the cooldown runs.
            steps = 0
            while cooldown(obs) > 0.0:
                obs, _, _, _ = env.step(HOLD_SHOOT)
                assert not _agent(env).shooting
                steps += 1
                assert steps < 20, "the cooldown never ended"
            env.step(HOLD_SHOOT)
            assert _agent(env).shooting
        finally:
            env.close()

    @requires_server
    def test_agent_and_opponent_spawn_apart(self, server_url: str) -> None:
        """Every seeded episode starts with the two players at least 100 px apart."""
        env = SteppedVecEnv(num_envs=1, http_url=server_url, seed=0)
        try:
            for episode in range(SPAWN_EPISODES):
                env.reset()
                players = env.game_state(0).players
                agent = players[env.agent_id(0)]
                opponent = players[env.opponent_id(0)]
                distance = math.hypot(agent.x - opponent.x, agent.y - opponent.y)
                assert distance >= MIN_SPAWN_DISTANCE_PX, f"episode {episode}"
        finally:
            env.close()

    @requires_server
    def test_close_removes_the_rooms(self, server_url: str) -> None:
        """A closed env leaves no room on the server, where rooms are limited."""
        env = SteppedVecEnv(num_envs=2, http_url=server_url, seed=0)
        try:
            env.reset()
            room_ids = {room.room_id for room in env._rooms}
            assert room_ids <= _training_room_ids(server_url)
        finally:
            env.close()
        assert not room_ids & _training_room_ids(server_url)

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


def _stomping_controls(me: PlayerState, target: PlayerState) -> Controls:
    """Walk up to the target, jump, and steer onto its head on the way down."""
    dx, _ = wrapped_displacement(
        me.x,
        me.y,
        target.x,
        target.y,
        GAME_CONSTANTS.ROOM_SIZE_PIXELS_X,
        GAME_CONSTANTS.ROOM_SIZE_PIXELS_Y,
    )
    move = Move.NONE
    if abs(dx) > GAME_CONSTANTS.PLAYER_RADIUS / 2:
        move = Move.RIGHT if dx > 0 else Move.LEFT
    standing = me.dy == 0 and me.jump_count == 0
    return Controls(move=move, jump=standing and abs(dx) < STOMP_JUMP_PX)


@pytest.mark.integration
class TestKillCause:
    """What an episode says about the kill that decided it."""

    @requires_server
    def test_falling_on_the_opponent_is_a_stomp_win(self, server_url: str) -> None:
        """AC2.3 of #280: the agent dashes once, shoots nothing, and lands on a
        stationary opponent."""
        env = SteppedVecEnv(
            num_envs=1,
            http_url=server_url,
            seed=0,
            termination_config=TerminationConfig.one_life(max_timesteps=750),
        )
        try:
            env.reset()
            wanted = Controls(dash=True)
            while True:
                action = np.array([wanted.to_action()], dtype=np.int64)
                _, _, dones, infos = env.step(action)
                if dones[0]:
                    break
                players = env.game_state(0).players
                wanted = _stomping_controls(
                    players[env.agent_id(0)], players[env.opponent_id(0)]
                )
        finally:
            env.close()

        episode = infos[0]["episode"]
        assert episode["outcome"] == "win", episode
        assert episode["cause"] == "stomp"
        assert episode["trade"] is False
        assert (episode["catches"], episode["shots"], episode["dashes"]) == (0, 0, 1)


@pytest.mark.integration
class TestSelfLanding:
    """The agent's own arrows that land beside it, and the arrows it holds (#506)."""

    PENALTY = -0.02
    HELD = 0.05
    STEPS = 60
    RELEASE = 21
    """The step whose controls fire the shot, after the agent landed from its spawn."""

    def _shoot_once(
        self, server_url: str, aim: float, step_away: bool = False
    ) -> tuple[list[float], list[int], list[bool], dict[str, Any]]:
        """An episode in which the agent shoots once at an angle (radians, down is
        pi / 2), with the lightest draw, from a
        stand, or stepping away from the shot and then walking back for the arrow.

        Returns:
            Each step's reward, the arrows the agent held after it, whether an arrow of
            its lay in the room after it, and the episode's info
        """
        env = SteppedVecEnv(
            num_envs=1,
            http_url=server_url,
            seed=0,
            reward_config=RewardConfig(
                timestep_penalty=0.0,
                arrows_held_reward=self.HELD,
                arrows_held_cap=4,
                self_landing_penalty=self.PENALTY,
            ),
            termination_config=TerminationConfig.one_life(max_timesteps=self.STEPS),
        )
        bucket = round(aim / RADIANS_PER_AIM_BUCKET)
        rewards, held, lying = [], [], []
        infos: list[dict[str, Any]] = []
        try:
            env.reset()
            for step in range(self.STEPS):
                move = Move.NONE
                if step_away and step == self.RELEASE:
                    move = Move.RIGHT
                elif step_away and step > self.RELEASE + 5 and held[-1] < 4:
                    move = Move.LEFT
                wanted = Controls(
                    shoot=Shoot.HOLD if step == self.RELEASE - 1 else Shoot.RELEASE,
                    aim=bucket,
                    move=move,
                )
                action = np.array([wanted.to_action()], dtype=np.int64)
                _, reward, dones, infos = env.step(action)
                rewards.append(float(reward[0]))
                if dones[0]:
                    break
                state = env.game_state(0)
                me = state.players[env.agent_id(0)]
                foe = state.players[env.opponent_id(0)]
                assert abs(foe.x - me.x) > 200, "the opponent stands far away"
                held.append(me.arrow_count)
                lying.append(
                    any(
                        a.grounded and not a.destroyed and a.owner_id == me.id
                        for a in state.arrows.values()
                    )
                )
        finally:
            env.close()
        episode = infos[0]["episode"]
        assert episode["outcome"] == "draw", episode
        assert (episode["shots"], episode["arrow_pickups"]) == (1, 1), episode
        return rewards, held, lying, episode

    @requires_server
    def test_a_shot_beside_the_agent_costs_once(self, server_url: str) -> None:
        """AC1.3: the agent shoots the ground beside it, walks over and picks the
        arrow up. The step it lands costs the penalty, and no other step does."""
        rewards, held, lying, episode = self._shoot_once(
            server_url, 7 * math.pi / 8, step_away=True
        )

        landed = lying.index(True)
        picked_up = held.index(4, held.index(3))
        assert picked_up > landed + 1, "the arrow lay beside the agent"
        expected = np.zeros(self.STEPS)
        expected[held.index(3)] -= self.HELD
        expected[landed] += self.PENALTY
        expected[picked_up] += self.HELD
        assert rewards == pytest.approx(expected.tolist())
        assert episode["r"] == pytest.approx(self.PENALTY)

    @requires_server
    def test_a_shot_at_its_feet_costs_and_does_not_pay(self, server_url: str) -> None:
        """The arrow lands and is picked up before any step result shows it lying, and
        costs the penalty all the same."""
        rewards, _, lying, episode = self._shoot_once(server_url, math.pi / 2)

        assert not any(lying)
        assert min(rewards) < 0
        assert episode["r"] == pytest.approx(self.PENALTY)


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


@pytest.mark.integration
class TestSteppedRoomRespawn:
    """The respawn timer, driven directly through the step endpoint."""

    @requires_server
    def test_player_respawns_after_death(self, server_url: str) -> None:
        """Verify a killed player respawns once the respawn time has passed.

        Runs in a stepped room, which advances only on request, so the test
        controls sim time. A second player shoots the first point-blank, which
        always kills, and the test then steps past the respawn time.
        """
        with (
            httpx.Client(base_url=server_url, timeout=10.0) as http,
            _SteppedRoom.create(http, unique_room_name("Respawn")) as room,
        ):
            victim_id, killer_id = room.player_ids

            room.reset(seed=0)
            # Players spawn apart, so the killer walks up for its shot.
            state = room.walk_to(killer_id, victim_id)
            victim = state["objectStates"][victim_id]
            assert not victim["dead"], "victim should start alive"

            # Draw for half a second, then release at the victim: the arrow is
            # created inside the victim, so it hits on the tick after the release.
            aim = {"type": "click", "x": victim["x"] + 1.0, "y": victim["y"]}
            room.step({killer_id: [{**aim, "isDown": True, "button": 0}]}, ticks=25)
            room.step({killer_id: [{**aim, "isDown": False, "button": 0}]})
            state = room.step()
            assert state["objectStates"][victim_id]["dead"], (
                "a point-blank arrow should kill the victim"
            )
            assert state["playerStats"][victim_id]["deaths"] == 1

            # Step twice the respawn time and record when the victim comes back.
            tick_sec = GAME_CONSTANTS.BASE_TICK_DURATION_SEC
            respawn_ticks = round(GAME_CONSTANTS.PLAYER_RESPAWN_TIME_SEC / tick_sec)
            ticks_until_respawn = None
            for tick in range(1, 2 * respawn_ticks + 1):
                state = room.step()
                if not state["objectStates"][victim_id]["dead"]:
                    ticks_until_respawn = tick
                    break

            assert ticks_until_respawn is not None, (
                f"victim still dead {2 * respawn_ticks} ticks after death; "
                f"respawn time is {respawn_ticks} ticks"
            )
            assert ticks_until_respawn >= respawn_ticks, (
                f"victim respawned after {ticks_until_respawn} ticks, "
                f"before the respawn time of {respawn_ticks} ticks"
            )


@pytest.mark.integration
class TestSteppedRoomCatch:
    """The policy's cancel as a catch, driven through the step endpoint."""

    @requires_server
    @pytest.mark.parametrize(
        ("shoot", "lives"),
        [
            pytest.param(Shoot.CANCEL, True, id="cancel"),
            pytest.param(Shoot.RELEASE, False, id="release"),
        ],
    )
    def test_cancel_catches_arriving_arrow(
        self, server_url: str, shoot: Shoot, lives: bool
    ) -> None:
        """An agent that chooses cancel as an arrow arrives lives, and gets no death.

        The same shot kills the agent when it chooses release instead.
        """
        with (
            httpx.Client(base_url=server_url, timeout=10.0) as http,
            _SteppedRoom.create(http, unique_room_name("Catch")) as room,
        ):
            agent_id, shooter_id = room.player_ids
            room.reset(seed=0)
            state = room.walk_to(shooter_id, agent_id)
            agent = PlayerState.model_validate(state["objectStates"][agent_id])

            # The arrow of this point-blank shot starts inside the agent.
            aim = {"type": "click", "x": agent.x + 1.0, "y": agent.y, "button": 0}
            state = room.step({shooter_id: [{**aim, "isDown": True}]}, ticks=25)
            agent = PlayerState.model_validate(state["objectStates"][agent_id])
            chosen = map_controls(
                Controls(),
                Controls(shoot=shoot),
                agent,
                int(GAME_CONSTANTS.ROOM_SIZE_PIXELS_X),
                int(GAME_CONSTANTS.ROOM_SIZE_PIXELS_Y),
                state["simTimeMs"],
            )
            state = room.step(
                {
                    shooter_id: [{**aim, "isDown": False}],
                    agent_id: [bot_action_to_json(event) for event in chosen],
                },
                ticks=DEFAULT_TICKS_PER_STEP,
            )

            agent = PlayerState.model_validate(state["objectStates"][agent_id])
            assert agent.dead != lives
            assert state["playerStats"][agent_id]["deaths"] == (0 if lives else 1)
            assert state["playerStats"][agent_id]["catches"] == (1 if lives else 0)
            assert state["playerStats"][shooter_id]["arrowsShot"] == 1
            assert state["playerStats"][shooter_id]["stompKills"] == 0
            flying = [
                obj
                for obj in state["objectStates"].values()
                if obj and obj["objectType"] == "arrow" and not obj["ag"]
            ]
            assert flying == [], "the arrow should be used up"
            if lives:
                # The catch ended the cooldown that the press had started.
                assert agent.catch_cooldown_until is not None
                assert agent.catch_cooldown_until <= state["simTimeMs"]


FOUNDRY_CRUMBLE_X = 400.0
"""The middle of the Foundry's crumbling platform, in its floor."""

FLOOR_Y = 400.0
"""A player whose y is below this stands on the Foundry's floor, not on a ledge."""

EPISODE_MS = 60_000
"""How long the hazards test steps a room after its reset."""


@pytest.mark.integration
class TestSteppedRoomHazards:
    """Item drops, crumbling platforms and lava in a stepped room (#421 AC2.7)."""

    @requires_server
    def test_items_crumble_and_lava_reach_the_step_results(
        self, server_url: str
    ) -> None:
        """Step a Foundry room with items and sudden death from reset to 60 s.

        The responses carry an item, a change of the crumbling platform once
        the player walks onto it, and the lava on every step. The test reads
        the raw responses, as no observation reads these fields yet.
        """
        with httpx.Client(base_url=server_url, timeout=10.0) as http:
            created = http.post(
                "/api/createGame",
                json={
                    "playerName": "Walker",
                    "roomName": unique_room_name("Hazards"),
                    "mapType": "foundry",
                    "trainingMode": True,
                    "stepped": True,
                    "seed": 0,
                    "itemDrops": True,
                    "itemDropIntervalSec": 2,
                    "suddenDeath": True,
                },
            ).json()
            assert created["success"], f"createGame failed: {created}"
            room = _SteppedRoom(
                http, created["roomId"], created["playerToken"], [created["playerId"]]
            )
            try:
                self._check_hazards(room, created["playerId"])
            finally:
                room._send({"close": True}, ticks=1)

    @staticmethod
    def _check_hazards(room: _SteppedRoom, walker_id: str) -> None:
        # Two of the Foundry's four spawns are on its floor: try seeds until
        # the player starts on one, so that it can walk onto the platform.
        for seed in range(20):
            state = room.reset(seed=seed)
            if state["objectStates"][walker_id]["y"] > FLOOR_Y:
                break
        else:
            raise AssertionError("no seed spawned the player on the Foundry's floor")
        reset_ms = state["simTimeMs"]
        crumbles = [
            obj_id
            for obj_id, obj in state["objectStates"].items()
            if obj and obj["objectType"] == "crumble"
        ]
        assert crumbles, "the reset step should hold the crumbling platform"
        crumble_id = crumbles[0]
        assert not state["objectStates"][crumble_id]["gone"]

        direction = (
            "d" if state["objectStates"][walker_id]["x"] < FOUNDRY_CRUMBLE_X else "a"
        )
        actions: dict[str, list[dict[str, Any]]] | None = {
            walker_id: [{"type": "key", "key": direction, "isDown": True}]
        }
        saw_item = saw_crumble_change = False
        while state["simTimeMs"] - reset_ms < EPISODE_MS:
            state = room.step(actions, ticks=DEFAULT_TICKS_PER_STEP)
            actions = None
            objects = state["objectStates"]
            walker = objects[walker_id]
            reached = (
                walker["x"] >= FOUNDRY_CRUMBLE_X
                if direction == "d"
                else walker["x"] <= FOUNDRY_CRUMBLE_X
            )
            if direction and reached:
                # Stop on the platform, so that it sets it off. A step walks
                # about 24 px, so the walker stops within that of its middle,
                # well inside the 120 px wide platform.
                actions = {
                    walker_id: [{"type": "key", "key": direction, "isDown": False}]
                }
                direction = ""
            crumble = objects.get(crumble_id)
            assert crumble, "every step should hold the crumbling platform"
            saw_crumble_change |= crumble["goesMs"] != 0 or crumble["gone"]
            saw_item |= any(
                obj and obj["objectType"] == "item" for obj in objects.values()
            )
            lava = state.get("lava")
            assert lava, f"a step at {state['simTimeMs'] - reset_ms} ms has no lava"
            assert lava["startMs"] == reset_ms + 40_000
            assert lava["endMs"] == reset_ms + 60_000

        assert saw_item, "no item appeared in 60 s with a drop every 2 s"
        assert saw_crumble_change, "the platform never changed under the player"


HAZARD_ENVS = 4
HAZARD_MAX_EPISODES = 40
"""Episodes the env test plays at most before it gives up on a death in the lava."""


@pytest.mark.integration
class TestSteppedEnvRoomSettings:
    """A run's room settings, through the environment (#423 AC4.1)."""

    @requires_server
    def test_items_crumbles_and_lava_reach_the_states(self, server_url: str) -> None:
        """Step 4 Foundry rooms with an item every 2 s and the lava 10 s after
        each reset, through whole one-life episodes.

        An agent that starts on the floor walks onto the crumbling platform and
        stops there, so the platform goes under it; the others stand still. The
        states hold items and the platform's change, and the agent's deaths in
        the lava, which nobody is credited with, end episodes with cause other.
        """
        env = SteppedVecEnv(
            num_envs=HAZARD_ENVS,
            http_url=server_url,
            seed=0,
            room_settings=RoomSettings(
                map_types=["foundry"],
                item_drops=True,
                item_drop_interval_sec=2,
                sudden_death=True,
                lava_delay_sec=10,
            ),
            termination_config=TerminationConfig.one_life(max_timesteps=750),
            room_name_prefix=unique_room_name("RoomSettings"),
        )
        saw_item = saw_crumble_gone = False
        episodes: list[dict[str, Any]] = []
        targets: list[float | None] = [None] * HAZARD_ENVS
        try:
            env.reset()
            targets = [self._target(env, i) for i in range(HAZARD_ENVS)]
            while len(episodes) < HAZARD_MAX_EPISODES and not any(
                e["cause"] == "other" for e in episodes
            ):
                actions = np.stack(
                    [
                        np.array(self._walk(env, i, targets), dtype=np.int64)
                        for i in range(HAZARD_ENVS)
                    ]
                )
                _, _, dones, infos = env.step(actions)
                for i in range(HAZARD_ENVS):
                    state = env.game_state(i)
                    saw_item |= bool(state.items)
                    for crumble_id, crumble in state.crumbles.items():
                        if crumble.gone:
                            saw_crumble_gone = True
                            assert crumble_id not in state.blocks
                    if dones[i]:
                        episodes.append(infos[i]["episode"])
                        targets[i] = self._target(env, i)
        finally:
            env.close()

        assert saw_item, "no state held an item, with a drop every 2 s"
        assert saw_crumble_gone, "no state showed the crumbling platform gone"
        causes = [(e["outcome"], e["cause"]) for e in episodes]
        assert ("loss", "other") in causes, causes

    @staticmethod
    def _target(env: SteppedVecEnv, index: int) -> float | None:
        """Where the agent of a room walks this episode: the platform's middle if
        it starts on the floor, else nowhere."""
        agent = env.game_state(index).players[env.agent_id(index)]
        return FOUNDRY_CRUMBLE_X if agent.y > FLOOR_Y else None

    @staticmethod
    def _walk(
        env: SteppedVecEnv, index: int, targets: list[float | None]
    ) -> tuple[int, ...]:
        """Move towards the room's target until within a step's walk of it."""
        target = targets[index]
        agent = env.game_state(index).players[env.agent_id(index)]
        if target is None or abs(agent.x - target) < 24.0:
            targets[index] = None
            return Controls().to_action()
        move = Move.RIGHT if agent.x < target else Move.LEFT
        return Controls(move=move).to_action()


SCENARIO_ENVS = 4
SCENARIO_EPISODES = 8
SCENARIO_EPISODE_STEPS = 25
"""Server steps before a draw: 2 s, so the rooms end their episodes quickly."""


@pytest.mark.integration
class TestSteppedEnvScenarios:
    """Rooms draw their scenarios from a deck (#425 AC1.7)."""

    @requires_server
    def test_rooms_recreated_with_each_card(self, server_url: str) -> None:
        """Step 4 rooms that take a new card after every episode, through 8
        episodes: they span at least 2 maps, each episode is played in a new
        room, and the server never holds more than 4 of the env's rooms."""
        env = SteppedVecEnv(
            num_envs=SCENARIO_ENVS,
            http_url=server_url,
            seed=0,
            scenarios=ScenarioSettings(),
            scenario_episodes=1,
            termination_config=TerminationConfig.one_life(
                max_timesteps=SCENARIO_EPISODE_STEPS
            ),
            room_name_prefix=unique_room_name("Scenarios"),
        )
        episodes: list[dict[str, Any]] = []
        created: set[str] = set()
        try:
            env.reset()
            created |= {room.room_id for room in env._rooms}
            idle = np.zeros((SCENARIO_ENVS, len(CONTROL_DIMS)), dtype=np.int64)
            idle[:] = Controls().to_action()
            while len(episodes) < SCENARIO_EPISODES:
                _, _, dones, infos = env.step(idle)
                episodes.extend(infos[i]["episode"] for i in np.flatnonzero(dones))
                created |= {room.room_id for room in env._rooms}
                held = created & _training_room_ids(server_url)
                assert len(held) <= SCENARIO_ENVS, (
                    f"the server holds {len(held)} of the env's rooms"
                )
        finally:
            env.close()
        assert not created & _training_room_ids(server_url)

        maps = {episode["scenario"]["map"] for episode in episodes}
        assert len(maps) >= 2, maps
        # Every episode after a room's first was played in a room of its own.
        assert len(created) >= SCENARIO_ENVS + len(episodes)

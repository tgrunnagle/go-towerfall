"""Integration tests for the stepped vector environment against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). Stepped rooms are deterministic for a seed, so each test drives a
fixed scenario and checks what the game did.
"""

import math
import time
from collections.abc import Sequence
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
    controls_in_effect,
    map_controls,
)
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import GAME_CONSTANTS, GameState, PlayerState
from tests.conftest import requires_server, unique_room_name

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
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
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

    def reset(self, env_indices: Sequence[int]) -> None:
        # A reset releases every control.
        for i in env_indices:
            self._previous.pop(i, None)


class JumpOnce:
    """An opponent that jumps on its first step and then stands still."""

    def __init__(self) -> None:
        self._jumped = False

    def __call__(
        self,
        states: Sequence[GameState],
        player_ids: Sequence[str],
        sim_times_ms: Sequence[int],
    ) -> list[list[BotAction]]:
        batch: list[list[BotAction]] = []
        for _ in states:
            events: list[BotAction] = [] if self._jumped else [("w", True)]
            batch.append(events)
        self._jumped = True
        return batch

    def reset(self, env_indices: Sequence[int]) -> None:
        return None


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


def _agent_deaths(env: SteppedVecEnv, index: int = 0) -> int:
    return env.episode_stats(index)["episode_deaths"]


# Seeds tried when looking for a reset that puts both players on one spawn point
MAX_SPAWN_SEEDS = 100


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
    def create(cls, http: httpx.Client, room_name: str) -> "_SteppedRoom":
        """Create a stepped training room with a second player joined."""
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
        return cls(
            http,
            created["roomId"],
            created["playerToken"],
            [created["playerId"], joined["playerId"]],
        )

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

    def reset_to_shared_spawn(self) -> dict[str, Any]:
        """Reset with the first seed that spawns both players on one point.

        The seed fixes the spawn points, so the same seed is found every run.
        """
        for seed in range(MAX_SPAWN_SEEDS):
            state = self._send({"reset": True, "seed": seed}, ticks=1)
            players = [state["objectStates"][pid] for pid in self.player_ids]
            if all(
                (p["x"], p["y"]) == (players[0]["x"], players[0]["y"]) for p in players
            ):
                return state
        raise AssertionError(
            f"no seed below {MAX_SPAWN_SEEDS} spawned both players on one point"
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
        with httpx.Client(base_url=server_url, timeout=10.0) as http:
            room = _SteppedRoom.create(http, unique_room_name("Respawn"))
            victim_id, killer_id = room.player_ids

            state = room.reset_to_shared_spawn()
            victim = state["objectStates"][victim_id]
            assert not victim["dead"], "victim should start alive"

            # Draw for half a second, then release at the victim: the arrow is
            # created inside the victim, so it hits on the release step.
            aim = {"type": "click", "x": victim["x"] + 1.0, "y": victim["y"]}
            room.step({killer_id: [{**aim, "isDown": True, "button": 0}]}, ticks=25)
            state = room.step({killer_id: [{**aim, "isDown": False, "button": 0}]})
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
            # One tick of slack: the server applies the release before that
            # step's own tick, so if the hit registers then, the respawn
            # deadline starts before the release step's tick and the release
            # step has already used one tick of the respawn time.
            assert ticks_until_respawn >= respawn_ticks - 1, (
                f"victim respawned after {ticks_until_respawn} ticks, "
                f"before the respawn time of {respawn_ticks} ticks"
            )

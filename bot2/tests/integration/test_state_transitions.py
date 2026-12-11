"""Integration tests for state transitions in ordinary (non-stepped) rooms.

These drive a live room, which ticks on its own clock, through `GameClient`
in REST mode, so they guard live-room behaviour and pass whether or not the
server enables the training step API.

Tests cover:
- Player position and velocity change on movement input
- An arrow appears, flying along the aim, after a shot
- Arrow count decrements on shoot
- Kill and death stats are tracked
- State consistency across many polls, and an egocentric observation built
  from a live state stays in range

Kills, deaths and respawns are not driven here: a live room ticks in real
time, so one player shooting another is not reproducible, and the old
respawn test passed without any death happening. They are covered
deterministically in stepped rooms (tests/integration/test_stepped_env.py),
which run the same game code on a manual clock.
"""

import asyncio
import math
import time
from collections.abc import Callable

import numpy as np
import pytest

from bot.client import ClientMode, GameClient
from bot.models import GameState, PlayerState
from bot.observation.egocentric import EgocentricObservationBuilder
from tests.conftest import requires_server, unique_room_name

DEFAULT_MAP_TYPE = "default"
POLL_TIMEOUT_SEC = 3.0


async def _create_room(client: GameClient, prefix: str) -> str:
    """Create an ordinary training room and return the client's player ID."""
    await client.create_game(
        player_name="TestBot",
        room_name=unique_room_name(prefix),
        map_type=DEFAULT_MAP_TYPE,
        training_mode=True,
    )
    assert client.player_id is not None
    return client.player_id


async def _poll_player(
    client: GameClient,
    player_id: str,
    condition: Callable[[GameState, PlayerState], bool],
    timeout: float = POLL_TIMEOUT_SEC,
) -> tuple[GameState, PlayerState]:
    """Poll the room's state until the player meets a condition."""
    deadline = time.monotonic() + timeout
    while True:
        state = await client.get_game_state()
        player = state.players[player_id]
        if condition(state, player) or time.monotonic() >= deadline:
            return state, player
        await asyncio.sleep(0.02)


@pytest.mark.integration
class TestPlayerMovement:
    """Movement input changes the player's position and velocity."""

    @requires_server
    async def test_player_position_changes_on_movement(self, server_url: str) -> None:
        """Holding move right moves the player or gives it rightward velocity."""
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as client:
            player_id = await _create_room(client, "MovePos")
            initial = (await client.get_game_state()).players[player_id]

            await client.send_keyboard_input("D", True)
            _, moved = await _poll_player(
                client,
                player_id,
                lambda _, p: abs(p.x - initial.x) > 0.1 or p.dx > 0.01,
            )
            await client.send_keyboard_input("D", False)

            assert abs(moved.x - initial.x) > 0.1 or moved.dx > 0.01, (
                f"Initial X: {initial.x}, X: {moved.x}, DX: {moved.dx}"
            )

    @requires_server
    async def test_velocity_points_the_held_direction(self, server_url: str) -> None:
        """Move right gives positive x velocity; move left, negative."""
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as client:
            player_id = await _create_room(client, "MoveVel")

            await client.send_keyboard_input("D", True)
            _, right = await _poll_player(client, player_id, lambda _, p: p.dx > 0)
            await client.send_keyboard_input("D", False)
            assert right.dx > 0, f"DX after move right: {right.dx}"

            await client.send_keyboard_input("A", True)
            _, left = await _poll_player(client, player_id, lambda _, p: p.dx < 0)
            await client.send_keyboard_input("A", False)
            assert left.dx < 0, f"DX after move left: {left.dx}"


@pytest.mark.integration
class TestArrowMechanics:
    """Shooting creates an arrow and spends one from the player's quiver."""

    @requires_server
    async def test_arrow_flies_along_aim_and_count_decrements(
        self, server_url: str
    ) -> None:
        """A charged shot aimed along +x leaves an own arrow with positive dx."""
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as client:
            player_id = await _create_room(client, "ArrowShot")
            state = await client.get_game_state()
            player = state.players[player_id]
            initial_arrows = player.arrow_count
            assert initial_arrows > 0, "Player starts with no arrows"

            await client.send_direction(0.0)
            await client.send_mouse_input("left", True, player.x + 50.0, player.y)
            await asyncio.sleep(0.3)
            state = await client.get_game_state()
            player = state.players[player_id]
            await client.send_mouse_input("left", False, player.x + 50.0, player.y)

            # Poll for the arrow in flight: once it lands it is grounded with no
            # velocity, which a slow poll could see first.
            state, player = await _poll_player(
                client,
                player_id,
                lambda s, p: any(
                    a.owner_id == player_id and not a.grounded and a.dx > 0
                    for a in s.arrows.values()
                ),
            )
            in_flight = [
                a
                for a in state.arrows.values()
                if a.owner_id == player_id and not a.grounded and a.dx > 0
            ]

            assert in_flight, f"No own arrow flying along +x: {state.arrows}"
            assert player.arrow_count == initial_arrows - 1


@pytest.mark.integration
class TestStats:
    """Kill and death stats are tracked per player."""

    @requires_server
    async def test_stats_start_at_zero_for_every_player(self, server_url: str) -> None:
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as host:
            host_id = await _create_room(host, "Stats")
            assert host.room_code is not None and host.room_password is not None
            async with GameClient(http_url=server_url, mode=ClientMode.REST) as guest:
                await guest.join_game("Guest", host.room_code, host.room_password)
                assert guest.player_id is not None

                stats = await host.get_stats()

                assert set(stats) == {host_id, guest.player_id}
                for player_stats in stats.values():
                    assert player_stats.kills == 0
                    assert player_stats.deaths == 0


@pytest.mark.integration
class TestStateConsistency:
    """Live states stay well formed while the player acts."""

    @requires_server
    async def test_state_consistency_across_polls(self, server_url: str) -> None:
        rng = np.random.default_rng(0)
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as client:
            player_id = await _create_room(client, "StateConsist")
            for _ in range(30):
                key = str(rng.choice(["W", "A", "S", "D"]))
                await client.send_keyboard_input(key, bool(rng.integers(2)))
                state = await client.get_game_state()

                assert player_id in state.players
                player = state.players[player_id]
                assert math.isfinite(player.x) and math.isfinite(player.y)
                assert player.arrow_count >= 0
                margin = 100  # Players wrap a little beyond the room's edge
                assert -margin <= player.x <= state.canvas_size_x + margin
                assert -margin <= player.y <= state.canvas_size_y + margin
                await asyncio.sleep(0.02)

    @requires_server
    async def test_egocentric_observation_from_live_state(
        self, server_url: str
    ) -> None:
        """The live bot's observation, built from a live state, stays in range."""
        builder = EgocentricObservationBuilder()
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as client:
            player_id = await _create_room(client, "ObsLive")
            await client.send_keyboard_input("D", True)
            for _ in range(10):
                state = await client.get_game_state()
                obs = builder.build(state, player_id, now_ms=time.time() * 1000.0)

                assert obs.shape == (builder.size,)
                assert np.isfinite(obs).all()
                assert builder.observation_space().contains(obs)
                await asyncio.sleep(0.05)
            await client.send_keyboard_input("D", False)

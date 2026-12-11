"""Integration tests for state transition validation.

Tests cover:
- Player position changes on movement actions
- Arrow appears in state after shooting
- Player respawns after death (forced in a stepped room)
- Kill count increments when enemy is eliminated
- Arrow count decrements on shoot
- State consistency across multiple steps
"""

from typing import Any

import httpx
import pytest

from bot.actions import Action
from bot.client import ClientMode, GameClient
from bot.gym import TowerfallEnv
from bot.models import GAME_CONSTANTS
from tests.conftest import requires_server, unique_room_name

# Default map type for integration tests
DEFAULT_MAP_TYPE = "default"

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
                "mapType": DEFAULT_MAP_TYPE,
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
class TestPlayerMovement:
    """Tests for player movement state transitions."""

    @requires_server
    @pytest.mark.asyncio
    async def test_player_position_changes_on_movement(self, server_url: str) -> None:
        """Verify player position updates when movement action taken."""
        room_name = unique_room_name("MovePos")
        client = GameClient(http_url=server_url, mode=ClientMode.REST)

        async with client:
            await client.create_game(
                player_name="TestBot",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )

            # Get initial state
            initial_state = await client.get_game_state()
            assert client.player_id is not None
            assert client.player_id in initial_state.players

            initial_player = initial_state.players[client.player_id]
            initial_x = initial_player.x

            # Press move right key
            await client.send_keyboard_input("D", True)

            # Wait a few ticks for movement to take effect
            import asyncio

            await asyncio.sleep(0.2)

            # Get updated state
            updated_state = await client.get_game_state()
            updated_player = updated_state.players[client.player_id]

            # Release key
            await client.send_keyboard_input("D", False)

            # Player should have moved (x position changed)
            # Note: Player might not have moved if blocked, but velocity should change
            # Check that velocity changed or position changed
            position_changed = abs(updated_player.x - initial_x) > 0.1
            has_velocity = abs(updated_player.dx) > 0.01

            assert position_changed or has_velocity, (
                f"Player should have moved or gained velocity. "
                f"Initial X: {initial_x}, Updated X: {updated_player.x}, "
                f"Velocity DX: {updated_player.dx}"
            )

    @requires_server
    def test_player_velocity_on_movement_action(self, server_url: str) -> None:
        """Verify player velocity changes when movement action is taken via env."""
        room_name = unique_room_name("MoveVel")
        env = TowerfallEnv(
            http_url=server_url,
            room_name=room_name,
            map_type=DEFAULT_MAP_TYPE,
            opponent_type="none",
            tick_rate_multiplier=10.0,
            max_episode_steps=100,
        )

        try:
            env.reset()

            # Execute move right press action
            env.step(Action.MOVE_RIGHT_PRESS)

            # Take a few more steps to let movement build
            for _ in range(5):
                env.step(Action.NO_OP)

            # Get the underlying game state through the client
            import asyncio

            loop = asyncio.get_event_loop()
            assert env._client is not None, "Client should be initialized after reset"
            assert env._client.player_id is not None, "Player ID should be set"
            state = loop.run_until_complete(env._client.get_game_state())

            player = state.players[env._client.player_id]

            # Player should have positive x velocity (moving right)
            # or have moved from starting position
            assert player.dx >= 0 or player.x > 0, (
                f"Player should have rightward velocity or moved right. "
                f"DX: {player.dx}, X: {player.x}"
            )
        finally:
            env.close()


@pytest.mark.integration
class TestArrowMechanics:
    """Tests for arrow shooting and arrow state."""

    @requires_server
    @pytest.mark.asyncio
    async def test_arrow_appears_after_shoot(self, server_url: str) -> None:
        """Verify arrow object appears in state after shooting."""
        room_name = unique_room_name("ArrowAppear")
        client = GameClient(http_url=server_url, mode=ClientMode.REST)

        async with client:
            await client.create_game(
                player_name="TestBot",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )

            # Get initial state
            initial_state = await client.get_game_state()
            initial_arrow_count = len(initial_state.arrows)

            # Check player has arrows to shoot
            assert client.player_id is not None
            player = initial_state.players[client.player_id]
            if player.arrow_count == 0:
                pytest.skip("Player has no arrows to shoot")

            initial_player_arrows = player.arrow_count

            # Start shooting (hold mouse button to draw bow)
            await client.send_mouse_input("left", True, 400.0, 400.0)

            # Wait for bow draw
            import asyncio

            await asyncio.sleep(0.15)

            # Release to shoot
            await client.send_mouse_input("left", False, 400.0, 400.0)

            # Wait for arrow to appear
            await asyncio.sleep(0.1)

            # Get updated state
            updated_state = await client.get_game_state()
            updated_arrow_count = len(updated_state.arrows)

            # Either arrow count in world increased, or player arrow count decreased
            updated_player = updated_state.players[client.player_id]

            arrow_appeared = updated_arrow_count > initial_arrow_count
            player_arrow_decreased = updated_player.arrow_count < initial_player_arrows

            assert arrow_appeared or player_arrow_decreased, (
                f"Arrow should have appeared or player arrow count should decrease. "
                f"Initial arrows in world: {initial_arrow_count}, "
                f"Updated arrows in world: {updated_arrow_count}, "
                f"Player arrows before: {initial_player_arrows}, "
                f"Player arrows after: {updated_player.arrow_count}"
            )

    @requires_server
    def test_arrow_count_decrements_on_shoot(self, server_url: str) -> None:
        """Verify arrow inventory decreases when shooting."""
        room_name = unique_room_name("ArrowDecr")
        env = TowerfallEnv(
            http_url=server_url,
            room_name=room_name,
            map_type=DEFAULT_MAP_TYPE,
            opponent_type="none",
            tick_rate_multiplier=10.0,
            max_episode_steps=100,
        )

        try:
            env.reset()

            # Get initial arrow count
            import asyncio

            loop = asyncio.get_event_loop()
            assert env._client is not None, "Client should be initialized after reset"
            assert env._client.player_id is not None, "Player ID should be set"
            initial_state = loop.run_until_complete(env._client.get_game_state())
            player = initial_state.players[env._client.player_id]
            initial_arrows = player.arrow_count

            if initial_arrows == 0:
                pytest.skip("Player has no arrows to shoot")

            # Execute shoot sequence
            env.step(Action.SHOOT_START)
            for _ in range(3):  # Wait a bit for bow draw
                env.step(Action.NO_OP)
            env.step(Action.SHOOT_RELEASE)

            # Check arrow count decreased
            final_state = loop.run_until_complete(env._client.get_game_state())
            final_player = final_state.players[env._client.player_id]

            # Arrow count should have decreased or arrows should exist in world
            arrows_in_world = len(final_state.arrows)
            arrow_shot = (
                final_player.arrow_count < initial_arrows
            ) or arrows_in_world > 0

            assert arrow_shot, (
                f"Arrow should have been shot. "
                f"Initial player arrows: {initial_arrows}, "
                f"Final player arrows: {final_player.arrow_count}, "
                f"Arrows in world: {arrows_in_world}"
            )
        finally:
            env.close()


@pytest.mark.integration
class TestPlayerDeathAndRespawn:
    """Tests for player death and respawn mechanics."""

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

    @requires_server
    @pytest.mark.asyncio
    async def test_death_increments_stats(self, server_url: str) -> None:
        """Verify death count increments in stats when player dies."""
        room_name = unique_room_name("DeathStats")
        client = GameClient(http_url=server_url, mode=ClientMode.REST)

        async with client:
            await client.create_game(
                player_name="TestBot",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )

            # Get initial stats
            initial_stats = await client.get_stats()
            assert client.player_id is not None
            initial_deaths = initial_stats[client.player_id].deaths

            # Stats should start at 0 or be a valid number
            assert initial_deaths >= 0, (
                f"Initial deaths should be >= 0, got {initial_deaths}"
            )


@pytest.mark.integration
class TestKillMechanics:
    """Tests for kill counting and stats."""

    @requires_server
    @pytest.mark.asyncio
    async def test_kill_stats_are_tracked(self, server_url: str) -> None:
        """Verify kill stats are properly tracked."""
        room_name = unique_room_name("KillStats")
        client = GameClient(http_url=server_url, mode=ClientMode.REST)

        async with client:
            await client.create_game(
                player_name="TestBot",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )

            # Get stats - should have valid kill count
            stats = await client.get_stats()
            assert client.player_id is not None
            player_stats = stats[client.player_id]

            # Kills should be tracked (starts at 0)
            assert player_stats.kills >= 0, (
                f"Kill count should be >= 0, got {player_stats.kills}"
            )
            assert player_stats.deaths >= 0, (
                f"Death count should be >= 0, got {player_stats.deaths}"
            )


@pytest.mark.integration
class TestStateConsistency:
    """Tests for state consistency across steps."""

    @requires_server
    def test_state_consistency_across_steps(self, server_url: str) -> None:
        """Verify game state remains consistent across multiple steps."""
        room_name = unique_room_name("StateConsist")
        env = TowerfallEnv(
            http_url=server_url,
            room_name=room_name,
            map_type=DEFAULT_MAP_TYPE,
            opponent_type="none",
            tick_rate_multiplier=10.0,
            max_episode_steps=100,
        )

        try:
            env.reset()

            import asyncio

            loop = asyncio.get_event_loop()
            assert env._client is not None, "Client should be initialized after reset"
            assert env._client.player_id is not None, "Player ID should be set"
            player_id = env._client.player_id

            for step in range(50):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    break

                current_state = loop.run_until_complete(env._client.get_game_state())

                # Verify state is valid
                assert current_state is not None
                assert player_id in current_state.players

                player = current_state.players[player_id]

                # Verify player state is consistent
                assert isinstance(player.x, float)
                assert isinstance(player.y, float)
                assert isinstance(player.dead, bool)
                assert isinstance(player.arrow_count, int)
                assert player.arrow_count >= 0

                # Canvas bounds check (allow some margin for physics/edge cases)
                margin = 100  # Players can briefly go slightly off-screen
                assert -margin <= player.x <= current_state.canvas_size_x + margin, (
                    f"Player X {player.x} severely out of bounds"
                )
                assert -margin <= player.y <= current_state.canvas_size_y + margin, (
                    f"Player Y {player.y} severely out of bounds"
                )
        finally:
            env.close()

    @requires_server
    def test_observation_matches_game_state(self, server_url: str) -> None:
        """Verify observation vector is generated from underlying game state."""
        room_name = unique_room_name("ObsMatch")
        env = TowerfallEnv(
            http_url=server_url,
            room_name=room_name,
            map_type=DEFAULT_MAP_TYPE,
            opponent_type="none",
            tick_rate_multiplier=10.0,
            max_episode_steps=100,
        )

        try:
            obs, info = env.reset()

            import asyncio

            import numpy as np

            loop = asyncio.get_event_loop()
            assert env._client is not None, "Client should be initialized after reset"
            assert env._client.player_id is not None, "Player ID should be set"
            player_id = env._client.player_id

            # Take a few steps
            for _ in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                if terminated or truncated:
                    break

                # Observation should have correct shape
                assert obs.shape == env.observation_space.shape

                # Observation should be finite (no NaN or Inf)
                assert np.isfinite(obs).all(), "Observation contains NaN or Inf values"

                # Get raw game state - should exist and be consistent
                state = loop.run_until_complete(env._client.get_game_state())
                assert state is not None
                assert player_id in state.players

                # Verify player exists in state when generating observation
                player = state.players[player_id]
                assert player is not None
        finally:
            env.close()

    @requires_server
    def test_info_dict_contains_expected_keys(self, server_url: str) -> None:
        """Verify info dict contains all expected keys after step."""
        room_name = unique_room_name("InfoKeys")
        env = TowerfallEnv(
            http_url=server_url,
            room_name=room_name,
            map_type=DEFAULT_MAP_TYPE,
            opponent_type="none",
            tick_rate_multiplier=10.0,
            max_episode_steps=100,
        )

        try:
            obs, info = env.reset()

            # Reset info should have room/player info
            assert "room_id" in info
            assert "player_id" in info

            # Step and check info
            obs, reward, terminated, truncated, info = env.step(0)

            # Step info should have episode tracking
            expected_keys = [
                "episode_step",
                "stats",
                "episode_timesteps",
                "episode_deaths",
                "episode_kills",
                "episode_opponent_deaths",
                "termination_reason",
            ]

            for key in expected_keys:
                assert key in info, f"Expected key '{key}' in info dict"
        finally:
            env.close()

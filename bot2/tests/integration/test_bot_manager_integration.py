"""Integration tests for BotManager with real backend.

Tests cover:
- Spawning rule-based bots and verifying connection to game server
- Bot lifecycle management (spawn, query status, destroy)
- Multiple bots in the same or different rooms
- The Bot Service over its HTTP API: a bot that joined, one that was refused, and
  a room that all people left
- Error handling for invalid room codes and configurations
- Rule-based bots fighting in a live room: firing, and their input rate
- Rule-based bots fighting on from round to round in a room with rounds
- A bot in a room with map rotation, which knows the blocks of the current map only
- Bots fighting on a map with jump pads and spikes, which they do not know
- Neural network bots in a live room, each deciding at its model's interval
- Bots spawned by difficulty, which play the entries of a difficulty map
- Graceful shutdown of BotManager with active bots

AC numbers refer to issue #168, except where a test names another.
"""

import asyncio
import json
import time
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import pytest
import websockets

from bot.bots import LIVE_RULE_BASED_CONFIG, RuleBasedBot, RuleBasedBotRunner
from bot.client import ClientMode, GameClient
from bot.geometry import wrapped_displacement
from bot.models import GameState
from bot.service.bot_manager import (
    BotConfig,
    BotManager,
    SpawnBotRequest,
)
from bot.service.bot_service import app, get_bot_manager
from bot.training.registry import ModelMetadata, ModelRegistry, StorageBackend
from tests.conftest import requires_server, unique_room_name
from tests.unit.registry_models import add_sb3_model


def _game_client(manager: BotManager, bot_id: str) -> GameClient:
    """The connection of a bot that has joined."""
    client = manager._bots[bot_id].client
    assert client is not None and client._client is not None
    return client._client


def _ws_url(server_url: str) -> str:
    return server_url.replace("http://", "ws://") + "/ws"


@asynccontextmanager
async def _bot_service(
    server_url: str, manager: BotManager | None = None
) -> AsyncGenerator[httpx.AsyncClient]:
    """The HTTP API of a Bot Service for the game server, by default without models."""
    manager = manager or BotManager(
        registry=None, http_url=server_url, ws_url=_ws_url(server_url)
    )
    app.dependency_overrides[get_bot_manager] = lambda: manager
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://bot-service"
        ) as service:
            yield service
    finally:
        app.dependency_overrides.clear()
        await manager.shutdown()


async def _create_free_play_room(http: httpx.AsyncClient, prefix: str) -> dict:
    """Create a room over the API of the game server, and return the answer."""
    response = await http.post(
        "/api/createGame",
        json={
            "playerName": "Host",
            "roomName": unique_room_name(prefix),
            "mapType": "default",
        },
    )
    return response.raise_for_status().json()


async def _leave(ws_url: str, room: dict[str, Any]) -> None:
    """Take the player who created the room out of it."""
    credentials = {key: room[key] for key in ("roomId", "playerId", "playerToken")}
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "RejoinGame", "payload": credentials}))
        await ws.send(json.dumps({"type": "ExitGame", "payload": {}}))
        async with asyncio.timeout(10.0):
            async for message in ws:
                if json.loads(message)["type"] == "ExitGameResponse":
                    return


@pytest.mark.integration
class TestBotServiceApi:
    """The Bot Service over its HTTP API (issue #353)."""

    @requires_server
    async def test_spawned_bot_is_in_the_room(self, server_url: str) -> None:
        """AC2.1: when the spawn answers, the bot is in the room's state."""
        async with (
            httpx.AsyncClient(base_url=server_url) as http,
            _bot_service(server_url) as service,
        ):
            room = await _create_free_play_room(http, "BotApi")
            response = await service.post(
                "/bots/spawn",
                json={
                    "room_code": room["roomCode"],
                    "room_password": room["roomPassword"],
                    "bot_config": {"bot_type": "rule_based", "player_name": "ApiBot"},
                },
            )
            state = await http.get(
                f"/api/rooms/{room['roomId']}/state",
                headers={"X-Player-Token": room["playerToken"]},
            )

            assert response.status_code == 200, response.text
            assert "ApiBot" in state.text
            assert len(state.json()["objectStates"]) > 0
            bots = (await service.get("/bots")).json()
            assert [bot["bot_id"] for bot in bots] == [response.json()["bot_id"]]

    @requires_server
    async def test_spawn_bot_invalid_room_code(self, server_url: str) -> None:
        """AC2.2: the caller gets the server's 404 and its error."""
        async with _bot_service(server_url) as service:
            response = await service.post(
                "/bots/spawn",
                json={
                    "room_code": "INVALID_ROOM_CODE_12345",
                    "room_password": "FAKE",
                    "bot_config": {"bot_type": "rule_based"},
                },
            )

            assert response.status_code == 404
            assert response.json() == {
                "success": False,
                "bot_id": None,
                "error": "Room not found",
            }
            assert (await service.get("/bots")).json() == []

    @requires_server
    @pytest.mark.slow
    async def test_room_is_gone_after_the_last_person(self, server_url: str) -> None:
        """AC1.6: the bot plays on, and the cleanup removes the room. The bot then
        leaves the service, as no GameState comes."""
        async with (
            httpx.AsyncClient(base_url=server_url) as http,
            _bot_service(server_url) as service,
        ):
            room = await _create_free_play_room(http, "BotAlone")
            response = await service.post(
                "/bots/spawn",
                json={
                    "room_code": room["roomCode"],
                    "room_password": room["roomPassword"],
                    "bot_config": {"bot_type": "rule_based"},
                },
            )
            assert response.status_code == 200, response.text
            await _leave(server_url.replace("http://", "ws://") + "/ws", room)

            async def state() -> int:
                answer = await http.get(
                    f"/api/rooms/{room['roomId']}/state",
                    headers={"X-Player-Token": room["playerToken"]},
                )
                return answer.status_code

            # The room exists, but its creator is no longer in it
            assert await state() == 403
            async with asyncio.timeout(120):
                while await state() != 404:
                    await asyncio.sleep(1)
            async with asyncio.timeout(45):
                while (await service.get("/bots")).json():
                    await asyncio.sleep(1)


@pytest.mark.integration
class TestBotManagerSpawnRuleBasedBot:
    """Integration tests for spawning rule-based bots."""

    @requires_server
    @pytest.mark.asyncio
    async def test_spawn_rule_based_bot_connects_to_game(self, server_url: str) -> None:
        """Spawn a rule-based bot and verify it connects to an existing game."""
        room_name = unique_room_name("BotMgrSpawn")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        # First, create a game room to join
        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            assert create_response.success is True
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            # Create BotManager (no registry needed for rule-based bots)
            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn a rule-based bot
                request = SpawnBotRequest(
                    room_code=room_code,
                    room_password=room_password,
                    bot_config=BotConfig(
                        bot_type="rule_based",
                        player_name="IntegrationTestBot",
                    ),
                )
                response = await manager.spawn_bot(request)

                assert response.success is True
                assert response.bot_id is not None
                assert response.bot_id.startswith("bot_")

                # Verify bot is tracked and connected
                bot_info = manager.get_bot(response.bot_id)
                assert bot_info is not None
                assert bot_info.bot_id == response.bot_id
                assert bot_info.bot_type == "rule_based"
                assert bot_info.player_name == "IntegrationTestBot"
                assert bot_info.room_code == room_code
                assert bot_info.is_connected is True

                # Verify the bot appears in the game state
                state = await host_client.get_game_state()
                assert isinstance(state, GameState)
                # Should have at least 2 players (host + bot)
                assert len(state.players) >= 2

            finally:
                await manager.shutdown()

    @requires_server
    @pytest.mark.asyncio
    async def test_spawn_rule_based_bot_receives_game_state(
        self, server_url: str
    ) -> None:
        """Verify spawned bot receives game state updates."""
        room_name = unique_room_name("BotMgrState")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        # Create a game room
        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn bot
                request = SpawnBotRequest(
                    room_code=room_code,
                    room_password=room_password,
                    bot_config=BotConfig(
                        bot_type="rule_based",
                        player_name="StateTestBot",
                    ),
                )
                response = await manager.spawn_bot(request)
                assert response.success is True

                # Give bot time to receive game state and potentially send actions
                await asyncio.sleep(0.5)

                # Bot should still be connected and active
                assert response.bot_id is not None
                bot_info = manager.get_bot(response.bot_id)
                assert bot_info is not None
                assert bot_info.is_connected is True

            finally:
                await manager.shutdown()


@pytest.mark.integration
class TestBotManagerLifecycle:
    """Integration tests for bot lifecycle management."""

    @requires_server
    @pytest.mark.asyncio
    async def test_destroy_bot_disconnects_from_game(self, server_url: str) -> None:
        """Verify destroying a bot properly disconnects it from the game."""
        room_name = unique_room_name("BotMgrDestroy")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn bot
                request = SpawnBotRequest(
                    room_code=room_code,
                    room_password=room_password,
                    bot_config=BotConfig(
                        bot_type="rule_based",
                        player_name="DestroyTestBot",
                    ),
                )
                response = await manager.spawn_bot(request)
                assert response.success is True
                bot_id = response.bot_id
                assert bot_id is not None

                # Verify bot exists
                assert manager.get_bot(bot_id) is not None
                assert len((await host_client.get_game_state()).players) == 2

                # Destroy the bot
                destroyed = await manager.destroy_bot(bot_id)
                assert destroyed is True

                # Bot should no longer be tracked
                assert manager.get_bot(bot_id) is None

                # It has left the room, so it keeps no place there
                async with asyncio.timeout(5):
                    while len((await host_client.get_game_state()).players) > 1:
                        await asyncio.sleep(0.05)

                # Destroying again should return False
                destroyed_again = await manager.destroy_bot(bot_id)
                assert destroyed_again is False

            finally:
                await manager.shutdown()

    @requires_server
    @pytest.mark.asyncio
    async def test_list_bots_returns_active_bots(self, server_url: str) -> None:
        """Verify list_bots returns all active bots."""
        room_name = unique_room_name("BotMgrList")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Initially no bots
                assert manager.list_bots() == []

                # Spawn first bot
                response1 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="Bot1",
                        ),
                    )
                )
                assert response1.success is True

                # Spawn second bot
                response2 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="Bot2",
                        ),
                    )
                )
                assert response2.success is True

                # List should have 2 bots
                bots = manager.list_bots()
                assert len(bots) == 2

                bot_ids = {b.bot_id for b in bots}
                assert response1.bot_id in bot_ids
                assert response2.bot_id in bot_ids

                # Destroy one bot
                assert response1.bot_id is not None
                await manager.destroy_bot(response1.bot_id)

                # List should have 1 bot
                bots = manager.list_bots()
                assert len(bots) == 1
                assert bots[0].bot_id == response2.bot_id

            finally:
                await manager.shutdown()


@pytest.mark.integration
class TestBotManagerMultipleBots:
    """Integration tests for multiple bot scenarios."""

    @requires_server
    @pytest.mark.asyncio
    async def test_multiple_bots_same_room(self, server_url: str) -> None:
        """Spawn multiple bots in the same game room."""
        room_name = unique_room_name("BotMgrMulti")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn 3 bots
                bot_ids = []
                for i in range(3):
                    response = await manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=room_code,
                            room_password=room_password,
                            bot_config=BotConfig(
                                bot_type="rule_based",
                                player_name=f"MultiBot{i}",
                            ),
                        )
                    )
                    assert response.success is True
                    assert response.bot_id is not None
                    bot_ids.append(response.bot_id)

                # All bot IDs should be unique
                assert len(set(bot_ids)) == 3

                # All bots should be connected
                for bot_id in bot_ids:
                    bot_info = manager.get_bot(bot_id)
                    assert bot_info is not None
                    assert bot_info.is_connected is True
                    assert bot_info.room_code == room_code

                # Game should have multiple players
                state = await host_client.get_game_state()
                # Host + 3 bots = 4 players
                assert len(state.players) >= 4

            finally:
                await manager.shutdown()

    @requires_server
    @pytest.mark.asyncio
    async def test_bots_in_different_rooms(self, server_url: str) -> None:
        """Spawn bots in different game rooms."""
        room_name1 = unique_room_name("BotMgrRoom1")
        room_name2 = unique_room_name("BotMgrRoom2")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client1 = GameClient(http_url=server_url, mode=ClientMode.REST)
        host_client2 = GameClient(http_url=server_url, mode=ClientMode.REST)

        async with host_client1, host_client2:
            # Create two separate game rooms
            response1 = await host_client1.create_game(
                player_name="Host1",
                room_name=room_name1,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            response2 = await host_client2.create_game(
                player_name="Host2",
                room_name=room_name2,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )

            room_code1 = response1.room_code
            room_password1 = response1.room_password
            room_code2 = response2.room_code
            room_password2 = response2.room_password
            assert room_code1 is not None
            assert room_code2 is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn bot in room 1
                spawn1 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code1,
                        room_password=room_password1,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="BotRoom1",
                        ),
                    )
                )
                assert spawn1.success is True

                # Spawn bot in room 2
                spawn2 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code2,
                        room_password=room_password2,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="BotRoom2",
                        ),
                    )
                )
                assert spawn2.success is True

                # Verify bots are in different rooms
                assert spawn1.bot_id is not None
                assert spawn2.bot_id is not None
                bot1_info = manager.get_bot(spawn1.bot_id)
                bot2_info = manager.get_bot(spawn2.bot_id)

                assert bot1_info is not None
                assert bot2_info is not None
                assert bot1_info.room_code == room_code1
                assert bot2_info.room_code == room_code2
                assert bot1_info.is_connected is True
                assert bot2_info.is_connected is True

            finally:
                await manager.shutdown()


HOST_NAME = "Host"


@dataclass
class Approach:
    """Time two bots spent walking toward each other, and their sends in it."""

    seconds: float = 0.0
    sends_one: int = 0
    sends_two: int = 0

    def __add__(self, other: "Approach") -> "Approach":
        return Approach(
            self.seconds + other.seconds,
            self.sends_one + other.sends_one,
            self.sends_two + other.sends_two,
        )


@pytest.fixture
def sends(monkeypatch: pytest.MonkeyPatch) -> Counter[GameClient]:
    """Counts the input messages each client sends."""
    counter: Counter[GameClient] = Counter()

    def counted(send: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
        async def wrapper(client: GameClient, *args: Any) -> None:
            counter[client] += 1
            await send(client, *args)

        return wrapper

    for name in ("send_keyboard_input", "send_mouse_input", "send_direction"):
        monkeypatch.setattr(GameClient, name, counted(getattr(GameClient, name)))
    return counter


@pytest.mark.integration
class TestRuleBasedBotFights:
    """Rule-based bots in a live room, at normal speed."""

    @staticmethod
    async def _create_room(host: GameClient, prefix: str) -> tuple[str, str]:
        created = await host.create_game(
            player_name=HOST_NAME,
            room_name=unique_room_name(prefix),
            map_type="default",
        )
        assert created.room_code is not None
        return created.room_code, created.room_password or ""

    @staticmethod
    async def _spawn(manager: BotManager, room: tuple[str, str], name: str) -> str:
        """Spawn a rule-based bot and wait until it has joined."""
        response = await manager.spawn_bot(
            SpawnBotRequest(
                room_code=room[0],
                room_password=room[1],
                bot_config=BotConfig(bot_type="rule_based", player_name=name),
            )
        )
        assert response.bot_id is not None
        info = manager.get_bot(response.bot_id)
        assert info is not None and info.is_connected
        return response.bot_id

    @requires_server
    async def test_fires_at_a_still_player(self, server_url: str) -> None:
        """AC4.2: the host never moves, and the bot fires at it within 10 s."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        manager = BotManager(registry=None, http_url=server_url, ws_url=ws_url)
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as host:
            room = await self._create_room(host, "BotFires")
            try:
                bot_id = await self._spawn(manager, room, "FiringBot")
                player_id = _game_client(manager, bot_id).player_id
                deadline = time.monotonic() + 10.0
                fired = False
                while not fired and time.monotonic() < deadline:
                    state = await host.get_game_state()
                    fired = any(a.owner_id == player_id for a in state.arrows.values())
                    await asyncio.sleep(0.05)
                assert fired
            finally:
                await manager.shutdown()

    @requires_server
    async def test_input_rate_is_bounded(
        self,
        server_url: str,
        sends: Counter[GameClient],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC4.3: every send is broadcast back as a state, so a bot that answers
        each state with a key would feed itself.

        Only the time in which both bots walk toward each other counts. One
        approach is short, so rooms are played until 5 s of it add up. With no
        standoff the bots walk the whole way to each other instead of stopping
        to shoot.
        """
        monkeypatch.setattr(
            "bot.service.bot_manager.LIVE_RULE_BASED_CONFIG",
            replace(LIVE_RULE_BASED_CONFIG, standoff_px=0.0),
        )
        # The host only holds the room open; the bots fight each other.
        get_enemies = RuleBasedBot.get_enemies
        monkeypatch.setattr(
            RuleBasedBot,
            "get_enemies",
            lambda bot: [e for e in get_enemies(bot) if e.name != HOST_NAME],
        )
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        manager = BotManager(registry=None, http_url=server_url, ws_url=ws_url)
        total = Approach()
        try:
            deadline = time.monotonic() + 60.0
            while total.seconds < 5.0 and time.monotonic() < deadline:
                for approach in await asyncio.gather(
                    *(self._play_approach(manager, server_url, sends) for _ in range(5))
                ):
                    total += approach
        finally:
            await manager.shutdown()

        assert total.seconds >= 5.0
        rates = [total.sends_one / total.seconds, total.sends_two / total.seconds]
        print(f"input messages per second over {total.seconds:.1f} s: {rates}")
        assert all(rate <= 100 for rate in rates), rates

    async def _play_approach(
        self, manager: BotManager, server_url: str, sends: Counter[GameClient]
    ) -> Approach:
        """Let two bots walk toward each other once, in a room of their own.

        The first bot sees no enemy, so it walks to the centre; the second then
        spawns 80 or 200 px to a side of it, at one of the spawn points.
        """
        async with GameClient(http_url=server_url, mode=ClientMode.REST) as host:
            room = await self._create_room(host, "BotRate")
            bot_ids = [await self._spawn(manager, room, "One")]
            one = _game_client(manager, bot_ids[0])
            await self._wait_until_centred(one)
            bot_ids.append(await self._spawn(manager, room, "Two"))
            two = _game_client(manager, bot_ids[1])
            approach = await self._measure_approach(one, two, sends)
            # Shows that the sends are counted. A bot may send nothing during the
            # approach itself: it presses its key before, and then holds it.
            if approach.seconds > 0:
                assert sends[one] > 0 and sends[two] > 0
            for bot_id in bot_ids:
                await manager.destroy_bot(bot_id)
        return approach

    @staticmethod
    async def _wait_until_centred(client: GameClient) -> None:
        async with asyncio.timeout(10.0):
            while True:
                state = client._game_state
                own = state.players.get(client.player_id or "") if state else None
                if state and own and abs(own.x - state.canvas_size_x / 2) < 60:
                    return
                await asyncio.sleep(0.02)

    async def _measure_approach(
        self, one: GameClient, two: GameClient, sends: Counter[GameClient]
    ) -> Approach:
        """The time, within 1 s, in which the bots approach, and their sends."""
        total = Approach()
        last, last_one, last_two = time.monotonic(), sends[one], sends[two]
        end = last + 1.0
        was_approaching = False
        while last < end:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            approaching = self._approaching(one, two)
            # An interval counts if they approached at both of its ends.
            if approaching and was_approaching:
                total += Approach(
                    now - last, sends[one] - last_one, sends[two] - last_two
                )
            last, last_one, last_two = now, sends[one], sends[two]
            was_approaching = approaching
        return total

    @staticmethod
    def _approaching(one: GameClient, two: GameClient) -> bool:
        """Whether both bots are alive and walking toward each other."""
        state = one._game_state
        if state is None or one.player_id is None or two.player_id is None:
            return False
        a, b = state.players.get(one.player_id), state.players.get(two.player_id)
        if a is None or b is None or a.dead or b.dead:
            return False
        dx, _ = wrapped_displacement(
            a.x, a.y, b.x, b.y, state.canvas_size_x, state.canvas_size_y
        )
        return a.dx * dx > 0 and b.dx * dx < 0


@dataclass
class FightLog:
    """Who shot and who died in each round, from the messages to a spectator."""

    shooters: dict[int, set[str]] = field(default_factory=dict)
    killers: dict[int, set[str]] = field(default_factory=dict)

    async def on_message(self, message: dict[str, Any]) -> None:
        if message.get("type") != "GameState":
            return
        payload = message["payload"]
        match = payload["match"]
        if match["phase"] == "playing":
            for state in payload["objectStates"].values():
                # A dead player's dropped arrow is grounded from the start
                if state and state["objectType"] == "arrow" and not state["ag"]:
                    self.shooters.setdefault(match["round"], set()).add(state["own"])
        for event in payload["events"] or []:
            if event["type"] == "player_died" and match["phase"] == "round_over":
                killer = event["data"]["killerID"]
                self.killers.setdefault(match["round"], set()).add(killer)


@pytest.mark.integration
class TestRuleBasedBotRounds:
    """Rule-based bots in a room with rounds (issue #263)."""

    @requires_server
    async def test_bots_fight_again_after_a_round(self, server_url: str) -> None:
        """AC2.5: the server forgets the keys a bot holds when a round starts,
        and the bots go on fighting."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        async with httpx.AsyncClient(base_url=server_url) as http:
            response = await http.post(
                "/api/createGame",
                json={
                    "playerName": HOST_NAME,
                    "roomName": unique_room_name("BotRounds"),
                    "mapType": "default",
                    "roundsToWin": 10,
                },
            )
            room = response.raise_for_status().json()

        manager = BotManager(registry=None, http_url=server_url, ws_url=ws_url)
        log = FightLog()
        try:
            async with GameClient(http_url=server_url, ws_url=ws_url) as watcher:
                watcher.register_message_handler(log.on_message)
                await watcher.join_game(
                    "Watcher", room["roomCode"], room["roomPassword"], is_spectator=True
                )
                bot_ids = set()
                for name in ("One", "Two"):
                    spawned = await manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=room["roomCode"],
                            room_password=room["roomPassword"],
                            bot_config=BotConfig(
                                bot_type="rule_based", player_name=name
                            ),
                        )
                    )
                    assert spawned.bot_id is not None
                    bot_ids.add(_game_client(manager, spawned.bot_id).player_id)
                await _leave(ws_url, room)

                def fought_again() -> bool:
                    """Two rounds ended in a kill, and both bots shot in a later one."""
                    later = [ids for round_, ids in log.shooters.items() if round_ > 1]
                    return len(log.killers) >= 2 and bot_ids <= set().union(*later)

                deadline = time.monotonic() + 150.0
                while not fought_again() and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
                assert fought_again(), log
        finally:
            await manager.shutdown()


@dataclass
class MapLog:
    """The blocks of each round, from the full updates to a spectator."""

    blocks: dict[int, set[str]] = field(default_factory=dict)
    # The blocks of the newest full update, and its seq
    current: set[str] = field(default_factory=set)
    current_seq: int = 0

    async def on_message(self, message: dict[str, Any]) -> None:
        if message.get("type") != "GameState":
            return
        payload = message["payload"]
        if not payload["fullUpdate"] or payload["seq"] < self.current_seq:
            return
        blocks = {
            object_id
            for object_id, state in payload["objectStates"].items()
            if state and state["objectType"] == "block"
        }
        self.current, self.current_seq = blocks, payload["seq"]
        round_ = payload["match"]["round"]
        if round_ > 0:
            self.blocks.setdefault(round_, blocks)


@pytest.mark.integration
class TestRuleBasedBotMapRotation:
    """A bot in a room with map rotation (issue #366)."""

    @requires_server
    async def test_bot_knows_only_the_current_map(self, server_url: str) -> None:
        """AC2.4: over two rounds on different maps, a live bot holds only the
        blocks of the map being played."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        async with httpx.AsyncClient(base_url=server_url) as http:
            response = await http.post(
                "/api/createGame",
                json={
                    "playerName": HOST_NAME,
                    "roomName": unique_room_name("BotRotation"),
                    "mapType": "default",
                    "roundsToWin": 10,
                    "mapRotation": True,
                },
            )
            room = response.raise_for_status().json()

        manager = BotManager(registry=None, http_url=server_url, ws_url=ws_url)
        log = MapLog()
        try:
            async with GameClient(http_url=server_url, ws_url=ws_url) as watcher:
                watcher.register_message_handler(log.on_message)
                await watcher.join_game(
                    "Watcher", room["roomCode"], room["roomPassword"], is_spectator=True
                )
                bots = []
                for name in ("One", "Two"):
                    spawned = await manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=room["roomCode"],
                            room_password=room["roomPassword"],
                            bot_config=BotConfig(
                                bot_type="rule_based", player_name=name
                            ),
                        )
                    )
                    assert spawned.bot_id is not None
                    bots.append(_game_client(manager, spawned.bot_id))
                await _leave(ws_url, room)

                def bot_blocks(bot: GameClient) -> set[str]:
                    state = bot._game_state
                    return set(state.blocks) if state is not None else set()

                def on_second_map() -> bool:
                    """A later round is on another map, and each bot holds just its blocks."""
                    later = [round_ for round_ in log.blocks if round_ > 1]
                    return (
                        bool(later)
                        and bool(log.current)
                        and log.current != log.blocks.get(1)
                        and all(bot_blocks(bot) == log.current for bot in bots)
                    )

                # A round lasts at most 60 s, and the next starts 3 s after it
                deadline = time.monotonic() + 90.0
                while not on_second_map() and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
                assert on_second_map(), (
                    log.blocks.keys(),
                    [len(bot_blocks(bot)) for bot in bots],
                )
                first = log.blocks[1]
                for bot in bots:
                    assert not bot_blocks(bot) & first
        finally:
            await manager.shutdown()


@dataclass
class TileLog:
    """What a spectator sees of a room on a map with jump pads and spikes."""

    # The object types of the newest full update
    object_types: Counter[str] = field(default_factory=Counter)
    shooters: set[str] = field(default_factory=set)
    # The IDs of the crumbling platforms seen, which bots count as blocks while they are there
    crumbles: set[str] = field(default_factory=set)

    async def on_message(self, message: dict[str, Any]) -> None:
        if message.get("type") != "GameState":
            return
        payload = message["payload"]
        states = [state for state in payload["objectStates"].values() if state]
        if payload["fullUpdate"]:
            self.object_types = Counter(state["objectType"] for state in states)
        for state in states:
            if state["objectType"] == "crumble":
                self.crumbles.add(state["id"])
            # A dead player's dropped arrow is grounded from the start
            if state["objectType"] == "arrow" and not state["ag"]:
                self.shooters.add(state["own"])


@pytest.mark.integration
class TestRuleBasedBotOnFoundry:
    """A bot on a map with jump pads and spikes (issue #370)."""

    @requires_server
    async def test_bot_plays_on_the_map(self, server_url: str) -> None:
        """AC2.4: two live bots join the Foundry, which has jump pads and spikes,
        and fight there, still connected and with its blocks."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        async with httpx.AsyncClient(base_url=server_url) as http:
            response = await http.post(
                "/api/createGame",
                json={
                    "playerName": HOST_NAME,
                    "roomName": unique_room_name("BotFoundry"),
                    "mapType": "foundry",
                },
            )
            room = response.raise_for_status().json()

        manager = BotManager(registry=None, http_url=server_url, ws_url=ws_url)
        log = TileLog()
        try:
            async with GameClient(http_url=server_url, ws_url=ws_url) as watcher:
                watcher.register_message_handler(log.on_message)
                await watcher.join_game(
                    "Watcher", room["roomCode"], room["roomPassword"], is_spectator=True
                )
                bot_ids = {}
                for name in ("One", "Two"):
                    spawned = await manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=room["roomCode"],
                            room_password=room["roomPassword"],
                            bot_config=BotConfig(
                                bot_type="rule_based", player_name=name
                            ),
                        )
                    )
                    assert spawned.bot_id is not None
                    bot_ids[spawned.bot_id] = _game_client(
                        manager, spawned.bot_id
                    ).player_id
                await _leave(ws_url, room)

                deadline = time.monotonic() + 30.0
                while (
                    not set(bot_ids.values()) <= log.shooters
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.1)

                assert log.object_types["jump_pad"] >= 2, log.object_types
                assert log.object_types["spikes"] >= 2, log.object_types
                assert log.object_types["crumble"] >= 1, log.object_types
                assert set(bot_ids.values()) <= log.shooters, log
                for bot_id in bot_ids:
                    info = manager.get_bot(bot_id)
                    assert info is not None and info.is_connected, bot_id
                    state = _game_client(manager, bot_id)._game_state
                    assert state is not None
                    # Every block, and the crumbling platforms only while they are there
                    plain = set(state.blocks) - log.crumbles
                    assert len(plain) == log.object_types["block"]
                    assert set(state.blocks) - plain <= log.crumbles
        finally:
            await manager.shutdown()


@pytest.mark.integration
class TestBotManagerErrorHandling:
    """Integration tests for error handling scenarios."""

    @requires_server
    @pytest.mark.asyncio
    async def test_spawn_neural_network_bot_without_registry(
        self, server_url: str
    ) -> None:
        """Spawning neural network bot without registry should fail."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        # Create manager without registry
        manager = BotManager(
            registry=None,
            http_url=server_url,
            ws_url=ws_url,
        )

        try:
            # Try to spawn neural network bot
            response = await manager.spawn_bot(
                SpawnBotRequest(
                    room_code="ANYROOM",
                    room_password="FAKE",  # Need non-empty password for server
                    bot_config=BotConfig(
                        bot_type="neural_network",
                        model_id="some_model",
                        player_name="NeuralBot",
                    ),
                )
            )

            # Should fail because no model is loaded without a registry
            assert response.success is False
            assert response.status_code == 400
            assert response.error == "Model 'some_model' is not available"

        finally:
            await manager.shutdown()


@dataclass
class Predictions:
    """When a model was asked for controls, on a monotonic clock in seconds."""

    times: list[float] = field(default_factory=list)

    def within(self, start: float, seconds: float) -> int:
        """The predictions from start, for that long."""
        return sum(start <= t < start + seconds for t in self.times)


def _count_predictions(
    manager: BotManager, model_id: str, monkeypatch: pytest.MonkeyPatch
) -> Predictions:
    """Record each prediction of a model the manager loaded."""
    model, _ = manager._models[model_id]
    predictions = Predictions()
    predict = model.predict

    def counted(*args: Any, **kwargs: Any) -> Any:
        predictions.times.append(time.monotonic())
        return predict(*args, **kwargs)

    monkeypatch.setattr(model, "predict", counted)
    return predictions


@pytest.mark.integration
class TestNeuralNetBotDecisionInterval:
    """Neural network bots in a live room, at normal speed (issue #412)."""

    WINDOW_SEC = 5.0

    @requires_server
    async def test_bot_decides_at_its_models_interval(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.4: a bot of a model recorded at 12 ticks asks its model at most 21
        times in 5 s, and one of the same model at 4 ticks at least 40 times.

        The model is an untrained model of the current spaces.
        """
        registry = ModelRegistry(tmp_path / "unchanged")
        model_id = add_sb3_model(registry)
        slow_registry = ModelRegistry(tmp_path / "registry")
        registry.copy_model(model_id, slow_registry)
        metadata = slow_registry.get_metadata(model_id)
        assert metadata.decision_ticks == 4
        StorageBackend(slow_registry.registry_path).save_metadata(
            ModelMetadata.model_validate(
                {**metadata.model_dump(mode="json"), "decision_ticks": 12}
            )
        )
        ws_url = server_url.replace("http://", "ws://") + "/ws"
        managers = {
            "Unchanged": BotManager(registry, http_url=server_url, ws_url=ws_url),
            "TwelveTicks": BotManager(
                slow_registry, http_url=server_url, ws_url=ws_url
            ),
        }
        predictions = {
            name: _count_predictions(manager, model_id, monkeypatch)
            for name, manager in managers.items()
        }

        try:
            async with GameClient(http_url=server_url, mode=ClientMode.REST) as host:
                created = await host.create_game(
                    player_name=HOST_NAME,
                    room_name=unique_room_name("BotInterval"),
                    map_type="default",
                )
                assert created.room_code is not None
                for name, manager in managers.items():
                    response = await manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=created.room_code,
                            room_password=created.room_password or "",
                            bot_config=BotConfig(
                                bot_type="neural_network",
                                model_id=model_id,
                                player_name=name,
                            ),
                        )
                    )
                    assert response.success, response.error
                # Both bots play before the count starts
                await asyncio.sleep(1.0)
                start = time.monotonic()
                await asyncio.sleep(self.WINDOW_SEC + 0.5)
        finally:
            for manager in managers.values():
                await manager.shutdown()

        counts = {
            name: counted.within(start, self.WINDOW_SEC)
            for name, counted in predictions.items()
        }
        print(f"model predictions over {self.WINDOW_SEC:.0f} s: {counts}")
        assert counts["TwelveTicks"] <= 21, counts
        assert counts["Unchanged"] >= 40, counts


@pytest.mark.integration
class TestDifficultyBots:
    """Bots spawned by difficulty in a live room (issue #489)."""

    @requires_server
    async def test_each_difficulty_plays_its_entry(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.1: easy plays the rule-based bot with the map's aim error, and hard the
        model it names. Both join with their mark, and GET /bots says what they play."""
        registry = ModelRegistry(tmp_path)
        model_id = add_sb3_model(registry)
        difficulty_map = tmp_path / "difficulties.yaml"
        difficulty_map.write_text(
            f"""
easy: {{bot_type: rule_based, rule_based: {{aim_error_deg: 12}}}}
medium: {{bot_type: rule_based}}
hard: {{bot_type: neural_network, model_id: {model_id}}}
""",
            encoding="utf-8",
        )
        manager = BotManager(
            registry,
            http_url=server_url,
            ws_url=_ws_url(server_url),
            difficulty_map_path=difficulty_map,
        )
        predictions = _count_predictions(manager, model_id, monkeypatch)

        async with (
            httpx.AsyncClient(base_url=server_url) as http,
            _bot_service(server_url, manager) as service,
        ):
            room = await _create_free_play_room(http, "BotDifficulty")
            bot_ids = []
            for config in (
                {"difficulty": "easy", "player_name": "Robot"},
                {"difficulty": "hard", "player_name": "Robot"},
                {"bot_type": "rule_based", "player_name": "Robot"},
            ):
                response = await service.post(
                    "/bots/spawn",
                    json={
                        "room_code": room["roomCode"],
                        "room_password": room["roomPassword"],
                        "bot_config": config,
                    },
                )
                assert response.status_code == 200, response.text
                bot_ids.append(response.json()["bot_id"])

            state = await http.get(
                f"/api/rooms/{room['roomId']}/state",
                headers={"X-Player-Token": room["playerToken"]},
            )
            objects = state.json()["objectStates"].values()
            names = {o["name"] for o in objects if o["objectType"] == "player"}
            assert names == {"Host", "Robot (E)", "Robot (H)", "Robot"}

            keys = ("bot_type", "model_id", "difficulty", "player_name")
            listed = (await service.get("/bots")).json()
            assert [[bot[key] for key in keys] for bot in listed] == [
                ["rule_based", None, "easy", "Robot (E)"],
                ["neural_network", model_id, "hard", "Robot (H)"],
                ["rule_based", None, None, "Robot"],
            ]

            easy = manager._bots[bot_ids[0]].client
            assert easy is not None
            assert isinstance(easy.runner, RuleBasedBotRunner)
            assert easy.runner.config == replace(
                LIVE_RULE_BASED_CONFIG, aim_error_deg=12.0
            )
            # Nothing but the hard bot asks the model
            async with asyncio.timeout(10):
                while not predictions.times:
                    await asyncio.sleep(0.05)


@pytest.mark.integration
class TestShippedDifficultyBots:
    """The shipped models play the difficulties a game master picks."""

    @requires_server
    async def test_each_difficulty_plays_its_shipped_model(
        self, server_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2: with the shipped registry and difficulty map, a bot added as easy,
        medium or hard joins a live room with its mark and plays that difficulty's
        shipped model, which it asks for actions."""
        shipped = Path(__file__).parents[2] / "models"
        manager = BotManager(
            ModelRegistry(shipped),
            http_url=server_url,
            ws_url=_ws_url(server_url),
            difficulty_map_path=shipped / "difficulties.yaml",
        )
        expected = {model.model_id: model.difficulty for model in manager.list_models()}
        assert set(expected.values()) == {"easy", "medium", "hard"}
        predictions = {
            model_id: _count_predictions(manager, model_id, monkeypatch)
            for model_id in expected
        }

        async with (
            httpx.AsyncClient(base_url=server_url) as http,
            _bot_service(server_url, manager) as service,
        ):
            room = await _create_free_play_room(http, "ShippedDifficulty")
            for difficulty in ("easy", "medium", "hard"):
                response = await service.post(
                    "/bots/spawn",
                    json={
                        "room_code": room["roomCode"],
                        "room_password": room["roomPassword"],
                        "bot_config": {
                            "difficulty": difficulty,
                            "player_name": "Robot",
                        },
                    },
                )
                assert response.status_code == 200, response.text

            state = await http.get(
                f"/api/rooms/{room['roomId']}/state",
                headers={"X-Player-Token": room["playerToken"]},
            )
            objects = state.json()["objectStates"].values()
            names = {o["name"] for o in objects if o["objectType"] == "player"}
            assert names == {"Host", "Robot (E)", "Robot (M)", "Robot (H)"}

            listed = (await service.get("/bots")).json()
            assert [
                [bot["difficulty"], bot["bot_type"], expected[bot["model_id"]]]
                for bot in listed
            ] == [
                ["easy", "neural_network", "easy"],
                ["medium", "neural_network", "medium"],
                ["hard", "neural_network", "hard"],
            ]

            async with asyncio.timeout(10):
                while not all(p.times for p in predictions.values()):
                    await asyncio.sleep(0.05)


@pytest.mark.integration
class TestBotManagerShutdown:
    """Integration tests for graceful shutdown."""

    @requires_server
    @pytest.mark.asyncio
    async def test_shutdown_stops_all_bots(self, server_url: str) -> None:
        """Verify shutdown stops all active bots."""
        room_name = unique_room_name("BotMgrShutdown")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            # Spawn multiple bots
            for i in range(3):
                response = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name=f"ShutdownBot{i}",
                        ),
                    )
                )
                assert response.success is True

            # Verify bots are active
            assert len(manager.list_bots()) == 3

            # Shutdown
            await manager.shutdown()

            # All bots should be removed
            assert len(manager.list_bots()) == 0

    @requires_server
    @pytest.mark.asyncio
    async def test_shutdown_with_no_bots(self, server_url: str) -> None:
        """Verify shutdown works correctly with no active bots."""
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        manager = BotManager(
            registry=None,
            http_url=server_url,
            ws_url=ws_url,
        )

        # Shutdown with no bots should not raise
        await manager.shutdown()

        # Should still be empty
        assert len(manager.list_bots()) == 0


@pytest.mark.integration
@pytest.mark.slow
class TestBotManagerConcurrency:
    """Integration tests for concurrent bot operations."""

    @requires_server
    @pytest.mark.asyncio
    async def test_concurrent_spawn_operations(self, server_url: str) -> None:
        """Spawn multiple bots concurrently."""
        room_name = unique_room_name("BotMgrConcurrent")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
                max_bots_per_room=5,
            )

            try:
                # Spawn 5 bots concurrently
                spawn_tasks = [
                    manager.spawn_bot(
                        SpawnBotRequest(
                            room_code=room_code,
                            room_password=room_password,
                            bot_config=BotConfig(
                                bot_type="rule_based",
                                player_name=f"ConcurrentBot{i}",
                            ),
                        )
                    )
                    for i in range(5)
                ]

                responses = await asyncio.gather(*spawn_tasks)

                # All spawns should succeed
                for response in responses:
                    assert response.success is True
                    assert response.bot_id is not None

                # All bot IDs should be unique
                bot_ids = [r.bot_id for r in responses]
                assert len(set(bot_ids)) == 5

                # All bots should be connected
                bots = manager.list_bots()
                assert len(bots) == 5
                for bot in bots:
                    assert bot.is_connected is True

            finally:
                await manager.shutdown()

    @requires_server
    @pytest.mark.asyncio
    async def test_spawn_and_destroy_interleaved(self, server_url: str) -> None:
        """Test interleaved spawn and destroy operations."""
        room_name = unique_room_name("BotMgrInterleaved")
        ws_url = server_url.replace("http://", "ws://") + "/ws"

        host_client = GameClient(http_url=server_url, mode=ClientMode.REST)
        async with host_client:
            create_response = await host_client.create_game(
                player_name="HostPlayer",
                room_name=room_name,
                map_type="default",
                training_mode=True,
                tick_rate_multiplier=10.0,
            )
            room_code = create_response.room_code
            room_password = create_response.room_password
            assert room_code is not None

            manager = BotManager(
                registry=None,
                http_url=server_url,
                ws_url=ws_url,
            )

            try:
                # Spawn first bot
                response1 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="InterleavedBot1",
                        ),
                    )
                )
                assert response1.success is True

                # Spawn second bot
                response2 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="InterleavedBot2",
                        ),
                    )
                )
                assert response2.success is True

                # Destroy first bot
                assert response1.bot_id is not None
                await manager.destroy_bot(response1.bot_id)

                # Spawn third bot
                response3 = await manager.spawn_bot(
                    SpawnBotRequest(
                        room_code=room_code,
                        room_password=room_password,
                        bot_config=BotConfig(
                            bot_type="rule_based",
                            player_name="InterleavedBot3",
                        ),
                    )
                )
                assert response3.success is True

                # Should have 2 bots (bot2 and bot3)
                bots = manager.list_bots()
                assert len(bots) == 2

                bot_ids = {b.bot_id for b in bots}
                assert response1.bot_id not in bot_ids
                assert response2.bot_id in bot_ids
                assert response3.bot_id in bot_ids

            finally:
                await manager.shutdown()

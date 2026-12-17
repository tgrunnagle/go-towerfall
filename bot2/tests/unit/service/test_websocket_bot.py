"""Unit tests for WebSocketBotClient.

Tests cover:
- Initialization with config and default config
- start() creates GameClient and joins room
- start() registers message handler
- start() raises RuntimeError if called twice (idempotency check)
- stop() exits the game and closes the client connection
- stop() waits for a start() in progress
- stop() is safe to call without start
- stop() is safe to call multiple times
- reset() delegates to runner.reset()
- reset() is safe before start
- Game state forwarded to runner.on_game_state()
- Runner errors are caught and logged (don't crash client)
- The join is that of a bot player, is sent once, and has the header of the client
- start() raises when the server refuses the rejoin or cannot be reached
- The bot reports that it lost its game
- player_id property returns client's player_id
- is_connected property reflects connection state
- Message handler only processes GameState messages
"""

import asyncio
import logging
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.client import (
    ClientMode,
    GameClient,
    GameClientError,
    GameConnectionError,
)
from bot.models import GameState
from bot.service.websocket_bot import (
    WebSocketBotClient,
    WebSocketBotClientConfig,
)
from tests.unit.service.fake_game_server import FakeGameServer


class MockBotRunner:
    """Mock bot runner for testing."""

    def __init__(self) -> None:
        self.on_game_state = AsyncMock()
        self.reset = MagicMock()
        self.client: GameClient | None = None


def _bot_client(
    server: FakeGameServer,
    on_lost: Callable[[str], None] | None = None,
    runner: MockBotRunner | None = None,
) -> WebSocketBotClient:
    """A bot client for a fake game server."""
    return WebSocketBotClient(
        runner=runner or MockBotRunner(),  # ty: ignore[invalid-argument-type]
        config=WebSocketBotClientConfig(http_url=server.http_url, ws_url=server.ws_url),
        on_lost=on_lost,
    )


class TestWebSocketBotClientInit:
    """Tests for WebSocketBotClient initialization."""

    def test_init_with_config(self) -> None:
        """Initialize with custom config."""
        runner = MockBotRunner()
        config = WebSocketBotClientConfig(
            http_url="http://example.com:8000",
            ws_url="ws://example.com:8000/ws",
            player_name="TestBot",
            timeout=60.0,
        )
        client = WebSocketBotClient(runner=runner, config=config)  # ty: ignore[invalid-argument-type]

        assert client.runner is runner
        assert client.config is config
        assert client.config.http_url == "http://example.com:8000"
        assert client.config.ws_url == "ws://example.com:8000/ws"
        assert client.config.player_name == "TestBot"
        assert client.config.timeout == 60.0

    def test_init_with_default_config(self) -> None:
        """Initialize without config uses defaults."""
        runner = MockBotRunner()
        client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert client.runner is runner
        assert client.config.http_url == "http://localhost:4000"
        assert client.config.ws_url == "ws://localhost:4000/ws"
        assert client.config.player_name == "Bot"
        assert client.config.timeout == 30.0

    def test_init_state(self) -> None:
        """Initialize with correct internal state."""
        runner = MockBotRunner()
        client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert client._client is None
        assert client._running is False


class TestWebSocketBotClientStart:
    """Tests for WebSocketBotClient.start() method."""

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_creates_client_websocket_mode(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() creates GameClient in WebSocket mode."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        config = WebSocketBotClientConfig(
            http_url="http://example.com",
            ws_url="ws://example.com/ws",
        )
        bot_client = WebSocketBotClient(runner=runner, config=config)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123", room_password="secret")

        # Verify GameClient created with correct parameters
        mock_game_client_class.assert_called_once_with(
            http_url="http://example.com",
            ws_url="ws://example.com/ws",
            mode=ClientMode.WEBSOCKET,
        )

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_connects_and_joins(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() calls connect() and join_game()."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123", room_password="secret")

        # Verify connection and join
        mock_client.connect.assert_awaited_once()
        mock_client.join_game.assert_awaited_once_with(
            room_code="ROOM123",
            player_name="Bot",
            room_password="secret",
            is_spectator=False,
            is_bot=True,
            forwarded_for=None,
        )

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_registers_message_handler(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() registers message handler."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Verify message handler registered
        mock_client.register_message_handler.assert_called_once()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_sets_running_flag(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() sets _running flag to True."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert bot_client._running is False
        await bot_client.start(room_code="ROOM123")
        assert bot_client._running is True

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_sets_runner_client(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() sets runner's client attribute."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert runner.client is None
        await bot_client.start(room_code="ROOM123")
        assert runner.client is mock_client

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_start_twice_raises_error(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """start() raises RuntimeError if already started."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Attempting to start again should raise RuntimeError
        with pytest.raises(RuntimeError, match="already started"):
            await bot_client.start(room_code="ROOM456")

    async def test_join_is_a_bots_and_has_the_client(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC2.4 of #353: the join has isBot and the header of the config, which is
        logged nowhere."""
        caplog.set_level(logging.DEBUG)
        async with FakeGameServer() as server:
            bot_client = _bot_client(server)
            bot_client.config.forwarded_for = "198.51.100.1"
            await bot_client.start(room_code="ABCD", room_password="secret")
            await bot_client.stop()

        [(headers, body)] = server.joins
        assert headers["x-forwarded-for"] == "198.51.100.1"
        assert "198.51.100.1" not in caplog.text
        assert "198.51.100.1" not in repr(bot_client.config)
        assert body == {
            "playerName": "Bot",
            "roomCode": "ABCD",
            "roomPassword": "secret",
            "isBot": True,
        }

    async def test_join_without_client_has_no_header(self) -> None:
        async with FakeGameServer() as server:
            bot_client = _bot_client(server)
            await bot_client.start(room_code="ABCD")
            await bot_client.stop()

        assert "x-forwarded-for" not in server.joins[0][0]

    async def test_lost_answer_is_not_retried(self) -> None:
        """The server may have added the bot before its answer was lost."""
        async with FakeGameServer() as server:
            server.join_status = None
            bot_client = _bot_client(server)
            with pytest.raises(GameConnectionError):
                await bot_client.start(room_code="ABCD")
            await bot_client.stop()

        assert len(server.joins) == 1

    async def test_refused_rejoin_raises(self) -> None:
        async with FakeGameServer() as server:
            server.rejoin = {"success": False, "error": "Player not found in room"}
            bot_client = _bot_client(server)
            with pytest.raises(GameClientError, match="Player not found in room"):
                await bot_client.start(room_code="ABCD")
            await bot_client.stop()

    async def test_unreachable_websocket_raises_connection_error(self) -> None:
        async with FakeGameServer() as server:
            bot_client = _bot_client(server)
            async with FakeGameServer() as closed:
                bot_client.config.ws_url = closed.ws_url
            with pytest.raises(GameConnectionError):
                await bot_client.start(room_code="ABCD")
            await bot_client.stop()


class TestWebSocketBotClientLost:
    """The bot reports once that it has lost its game."""

    async def test_closed_connection(self) -> None:
        async with FakeGameServer() as server:
            lost: asyncio.Queue[str] = asyncio.Queue()
            bot_client = _bot_client(server, on_lost=lost.put_nowait)
            await bot_client.start(room_code="ABCD")
            await server.close_connections()
            async with asyncio.timeout(5):
                assert await lost.get() == "its connection closed"
            await bot_client.stop()
            assert lost.empty()

    async def test_no_game_state(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each GameState puts the limit off; other messages do not.

        Only the time from the last GameState to the loss is checked, so a stall of
        the machine cannot fail the test.
        """
        monkeypatch.setattr("bot.service.websocket_bot.GAME_STATE_TIMEOUT_SEC", 0.5)
        now = asyncio.get_running_loop().time
        states_at: list[float] = []
        lost: asyncio.Queue[tuple[float, str]] = asyncio.Queue()

        async def on_game_state(_: GameState) -> None:
            states_at.append(now())

        runner = MockBotRunner()
        runner.on_game_state.side_effect = on_game_state
        async with FakeGameServer() as server:
            bot_client = _bot_client(
                server,
                on_lost=lambda reason: lost.put_nowait((now(), reason)),
                runner=runner,
            )
            await bot_client.start(room_code="ABCD")
            states_at.append(now())  # The limit runs from the start
            for _ in range(10):
                await asyncio.sleep(0.1)
                await server.send_game_state()

            async with asyncio.timeout(10):
                while lost.empty():
                    for connection in list(server.connections):
                        await connection.send('{"type": "Spectators", "payload": {}}')
                    await asyncio.sleep(0.05)
            lost_at, reason = lost.get_nowait()
            assert reason == "it got no GameState for 0.5 s"
            before_loss = [at for at in states_at if at <= lost_at]
            assert lost_at - before_loss[-1] >= 0.4
            await bot_client.stop()

    async def test_stop_is_no_loss(self) -> None:
        async with FakeGameServer() as server:
            lost: list[str] = []
            bot_client = _bot_client(server, on_lost=lost.append)
            await bot_client.start(room_code="ABCD")
            await bot_client.stop()
            await asyncio.sleep(0.05)
            assert lost == []
            assert server.exits == 1


class TestWebSocketBotClientStop:
    """Tests for WebSocketBotClient.stop() method."""

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_stop_exits_game(self, mock_game_client_class: MagicMock) -> None:
        """stop() exits the room, which closes the connection too."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")
        await bot_client.stop()

        mock_client.exit_game.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_stop_during_start_exits_after_join(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """stop() waits for a join in progress, and exits the game after it."""
        events: list[str] = []
        joining, answer = asyncio.Event(), asyncio.Event()

        async def join_game(**_: object) -> None:
            joining.set()
            await answer.wait()
            events.append("joined")

        async def exit_game() -> None:
            events.append("exited")

        mock_client = AsyncMock(spec=GameClient)
        mock_client.join_game.side_effect = join_game
        mock_client.exit_game.side_effect = exit_game
        mock_game_client_class.return_value = mock_client
        bot_client = WebSocketBotClient(runner=MockBotRunner())  # ty: ignore[invalid-argument-type]

        async with asyncio.timeout(5):
            start = asyncio.create_task(bot_client.start(room_code="ROOM123"))
            await joining.wait()
            stop = asyncio.create_task(bot_client.stop())
            await asyncio.sleep(0.01)  # Time for stop() to exit too early
            answer.set()
            await asyncio.gather(start, stop)

        assert events == ["joined", "exited"]
        assert bot_client.is_connected is False

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_stop_clears_running_flag(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """stop() sets _running flag to False."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")
        assert bot_client._running is True

        await bot_client.stop()
        assert bot_client._running is False

    @pytest.mark.asyncio
    async def test_stop_safe_without_start(self) -> None:
        """stop() is safe to call without start()."""
        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        # Should not raise
        await bot_client.stop()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_stop_safe_multiple_times(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """stop() is safe to call multiple times."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")
        await bot_client.stop()
        await bot_client.stop()  # Should not raise

        # It should exit the game only once
        assert mock_client.exit_game.await_count == 1


class TestWebSocketBotClientReset:
    """Tests for WebSocketBotClient.reset() method."""

    def test_reset_delegates_to_runner(self) -> None:
        """reset() calls runner.reset()."""
        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        bot_client.reset()

        runner.reset.assert_called_once()

    def test_reset_safe_before_start(self) -> None:
        """reset() is safe to call before start()."""
        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        # Should not raise
        bot_client.reset()


class TestWebSocketBotClientMessageHandling:
    """Tests for WebSocketBotClient message handling."""

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_game_state_forwarded_to_runner(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Game state messages are forwarded to runner.on_game_state()."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_state = MagicMock(spec=GameState)
        mock_client._game_state = mock_game_state
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        # Simulate GameState message
        message = {"type": "GameState", "payload": {}}
        await handler(message)

        # Verify runner.on_game_state() called with cached state
        runner.on_game_state.assert_awaited_once_with(mock_game_state)

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_non_game_state_messages_ignored(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Non-GameState messages are ignored."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client._game_state = MagicMock(spec=GameState)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        # Simulate non-GameState message
        message = {"type": "PlayerJoined", "payload": {}}
        await handler(message)

        # Verify runner.on_game_state() NOT called
        runner.on_game_state.assert_not_awaited()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_messages_ignored_after_stop(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Messages are ignored after stop() is called."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client._game_state = MagicMock(spec=GameState)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        await bot_client.stop()

        # Simulate GameState message after stop
        message = {"type": "GameState", "payload": {}}
        await handler(message)

        # Verify runner.on_game_state() NOT called
        runner.on_game_state.assert_not_awaited()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_runner_errors_caught_and_logged(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Errors in runner.on_game_state() are caught and logged."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client._game_state = MagicMock(spec=GameState)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        # Make runner raise an error
        runner.on_game_state.side_effect = ValueError("Test error")

        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        # Simulate GameState message (should not raise)
        message = {"type": "GameState", "payload": {}}
        await handler(message)

        # Verify error was caught (test passes if no exception raised)

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_messages_ignored_when_client_none(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Messages are ignored if client is None."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client._game_state = MagicMock(spec=GameState)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        # Set client to None (simulating edge case)
        bot_client._client = None

        # Simulate GameState message
        message = {"type": "GameState", "payload": {}}
        await handler(message)

        # Verify runner.on_game_state() NOT called
        runner.on_game_state.assert_not_awaited()

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_messages_ignored_when_game_state_none(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """Messages are ignored if client._game_state is None."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client._game_state = None  # No game state cached yet
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        # Get the registered message handler
        handler = mock_client.register_message_handler.call_args[0][0]

        # Simulate GameState message
        message = {"type": "GameState", "payload": {}}
        await handler(message)

        # Verify runner.on_game_state() NOT called
        runner.on_game_state.assert_not_awaited()


class TestWebSocketBotClientProperties:
    """Tests for WebSocketBotClient properties."""

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_player_id_property_returns_client_player_id(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """player_id property returns client's player_id."""
        mock_client = AsyncMock(spec=GameClient)
        mock_client.player_id = "player-123"
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        assert bot_client.player_id == "player-123"

    def test_player_id_property_none_before_start(self) -> None:
        """player_id property returns None before start()."""
        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert bot_client.player_id is None

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_is_connected_true_when_running(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """is_connected is True when client is running."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")

        assert bot_client.is_connected is True

    def test_is_connected_false_before_start(self) -> None:
        """is_connected is False before start()."""
        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        assert bot_client.is_connected is False

    @pytest.mark.asyncio
    @patch("bot.service.websocket_bot.GameClient")
    async def test_is_connected_false_after_stop(
        self, mock_game_client_class: MagicMock
    ) -> None:
        """is_connected is False after stop()."""
        mock_client = AsyncMock(spec=GameClient)
        mock_game_client_class.return_value = mock_client

        runner = MockBotRunner()
        bot_client = WebSocketBotClient(runner=runner)  # ty: ignore[invalid-argument-type]

        await bot_client.start(room_code="ROOM123")
        await bot_client.stop()

        assert bot_client.is_connected is False

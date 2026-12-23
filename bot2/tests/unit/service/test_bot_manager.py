"""Unit tests for BotManager.

Tests cover:
- BotManager initialization with and without registry
- spawn_bot() with rule-based bots
- spawn_bot() with neural network bots (by model_id and generation)
- spawn_bot() error handling (invalid model, no registry, etc.)
- spawn_bot() generates unique bot_ids
- destroy_bot() stops and removes bots
- destroy_bot() returns False for unknown bot_id
- get_bot() returns BotInfo for active bots
- get_bot() returns None for unknown bot_id
- list_bots() returns all active bots
- Loading the registry's models at the start, and list_models()
- shutdown() stops all active bots
- Failing, hanging and unfinished starts
- Refusals of the game server, and errors that only the log learns of
- Bots that lost their game
- The limits on bots
- The difficulty map: refused files, and what a valid one plays
- Pydantic model validation
"""

import asyncio
import json
from collections.abc import AsyncGenerator, Generator
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from stable_baselines3 import PPO

from bot.bots import (
    LIVE_RULE_BASED_CONFIG,
    NeuralNetBotRunner,
    RuleBasedBotConfig,
    RuleBasedBotRunner,
)
from bot.controls import CONTROL_DIMS
from bot.gym import RuleBasedOpponent, make_opponent
from bot.models import GameState
from bot.observation.egocentric import EgocentricObservationConfig
from bot.service.bot_manager import (
    SPAWN_TIMEOUT_SEC,
    BotConfig,
    BotInfo,
    BotManager,
    SpawnBotRequest,
    SpawnBotResponse,
)
from bot.service.bot_service import app, get_bot_manager
from bot.service.difficulties import (
    DifficultyMapError,
    RuleBasedEntry,
    RuleBasedSettings,
    load_difficulty_map,
)
from bot.service.websocket_bot import (
    GAME_STATE_TIMEOUT_SEC,
    WebSocketBotClient,
    WebSocketBotClientConfig,
)
from bot.training.registry import (
    ModelFormat,
    ModelMetadata,
    ModelRegistry,
    NetworkArchitecture,
    StorageBackend,
    TrainingMetrics,
)
from tests.unit.fixed_spaces_env import FixedSpacesEnv
from tests.unit.native_registry_entry import add_native_entry
from tests.unit.registry_models import add_sb3_model
from tests.unit.service.fake_game_server import FakeGameServer

CONTROLS_OBSERVATION_SIZE = EgocentricObservationConfig().total_size


def _manager(registry: "ModelRegistry | MockModelRegistry | None" = None) -> BotManager:
    """A manager for tests that reach no game server."""
    return BotManager(
        registry=registry,  # ty: ignore[invalid-argument-type]
        http_url="http://localhost:4000",
        ws_url="ws://localhost:4000/ws",
    )


def _manager_for(server: FakeGameServer) -> BotManager:
    return BotManager(registry=None, http_url=server.http_url, ws_url=server.ws_url)


def _rule_based_request(room_code: str = "ABCD") -> SpawnBotRequest:
    return SpawnBotRequest(
        room_code=room_code, bot_config=BotConfig(bot_type="rule_based")
    )


class MockSb3Model:
    """Stand-in for a loaded SB3 PPO model."""


class MockModelRegistry:
    """Mock ModelRegistry for testing."""

    def __init__(self) -> None:
        self.get_sb3_model = MagicMock()
        self.list_models = MagicMock(return_value=[])

    def setup_model(
        self, model_id: str, generation: int = 0
    ) -> tuple[MockSb3Model, ModelMetadata]:
        """Setup a mock SB3 controls model with metadata."""
        model = MockSb3Model()
        metadata = ModelMetadata(
            model_id=model_id,
            generation=generation,
            created_at=datetime(2024, 1, 1),
            training_duration_seconds=3600.0,
            training_metrics=TrainingMetrics(
                total_episodes=1000,
                total_timesteps=100000,
                average_reward=50.0,
                average_episode_length=100.0,
                win_rate=0.5,
                average_kills=2.0,
                average_deaths=2.0,
                kills_deaths_ratio=1.0,
            ),
            architecture=NetworkArchitecture(
                observation_size=CONTROLS_OBSERVATION_SIZE,
                action_size=sum(CONTROL_DIMS),
                action_dims=list(CONTROL_DIMS),
            ),
            checkpoint_path="models/test/model.zip",
            format=ModelFormat.SB3,
        )
        self.list_models.return_value = [metadata]
        self.get_sb3_model.return_value = (model, metadata)
        return model, metadata


class TestBotManagerInit:
    """Tests for BotManager initialization."""

    def test_init_with_registry(self) -> None:
        """Initialize with ModelRegistry."""
        registry = MockModelRegistry()
        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        assert manager._http_url == "http://localhost:4000"
        assert manager._ws_url == "ws://localhost:4000/ws"
        assert manager._bots == {}

    def test_init_without_registry(self) -> None:
        """Initialize without registry (rule-based only mode)."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        assert manager._http_url == "http://localhost:4000"
        assert manager._ws_url == "ws://localhost:4000/ws"

    def test_init_custom_device(self) -> None:
        """Initialize with custom device."""
        registry = MockModelRegistry()
        registry.setup_model("ppo_gen_001")
        BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
            default_device="cuda",
        )

        registry.get_sb3_model.assert_called_once_with("ppo_gen_001", device="cuda")


class TestBotManagerSpawnBot:
    """Tests for BotManager.spawn_bot() method."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_spawn_rule_based_bot(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """spawn_bot() with rule-based bot returns success."""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner = MagicMock()
        mock_runner_class.return_value = mock_runner

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            room_password="secret",
            bot_config=BotConfig(
                bot_type="rule_based",
                player_name="RuleBot",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is True
        assert response.bot_id is not None
        assert response.bot_id.startswith("bot_")
        assert response.error is None
        assert len(manager._bots) == 1

        # Verify runner was created correctly
        mock_runner_class.assert_called_once()

        # Verify client was created correctly
        mock_client_class.assert_called_once()

    @patch("bot.service.bot_manager.WebSocketBotClient")
    async def test_rule_based_bot_uses_live_config(
        self, mock_client_class: MagicMock
    ) -> None:
        """Live bots get the beatable setting; training gets the reference one."""
        mock_client_class.return_value = AsyncMock()
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        response = await manager.spawn_bot(
            SpawnBotRequest(
                room_code="ABC123", bot_config=BotConfig(bot_type="rule_based")
            )
        )

        assert response.success is True
        runner = mock_client_class.call_args.kwargs["runner"]
        assert isinstance(runner, RuleBasedBotRunner)
        assert runner.config == LIVE_RULE_BASED_CONFIG

        # The training stage's bots, as built for a room.
        opponent = make_opponent("rule_based")
        assert isinstance(opponent, RuleBasedOpponent)
        opponent([GameState()], ["player"], [0])
        assert opponent._bots[0].config == RuleBasedBotConfig()
        await manager.shutdown()

    @patch("bot.service.bot_manager.WebSocketBotClient")
    async def test_neural_bot_uses_model_decision_interval(
        self, mock_client_class: MagicMock
    ) -> None:
        """AC2.1 of #412: a bot of a model recorded at 12 ticks decides at most
        every 240 ms, and one of a model whose metadata predates the field every
        80 ms."""
        mock_client_class.side_effect = lambda **_: AsyncMock()
        registry = MockModelRegistry()
        _, metadata = registry.setup_model("ppo_gen_000", generation=0)
        data = metadata.model_dump(mode="json")
        del data["decision_ticks"]
        old = ModelMetadata.model_validate(data)
        slow = ModelMetadata.model_validate(
            {**data, "model_id": "ppo_gen_001", "generation": 1, "decision_ticks": 12}
        )
        models = {m.model_id: (MockSb3Model(), m) for m in (old, slow)}
        registry.list_models.return_value = [old, slow]
        registry.get_sb3_model.side_effect = lambda model_id, device: models[model_id]
        manager = _manager(registry)

        responses = [
            await manager.spawn_bot(_spawn_request(model_id="ppo_gen_001")),
            await manager.spawn_bot(_spawn_request(model_id="ppo_gen_000")),
        ]

        assert [response.success for response in responses] == [True, True]
        runners = [call.kwargs["runner"] for call in mock_client_class.call_args_list]
        assert all(isinstance(runner, NeuralNetBotRunner) for runner in runners)
        assert [runner.model for runner in runners] == [
            models["ppo_gen_001"][0],
            models["ppo_gen_000"][0],
        ]
        assert [runner.config.decision_interval_ms for runner in runners] == [240, 80]
        await manager.shutdown()

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.NeuralNetBotRunner")
    async def test_spawn_neural_network_bot_by_model_id(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """spawn_bot() with neural network bot by model_id returns success."""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner = MagicMock()
        mock_runner_class.return_value = mock_runner

        registry = MockModelRegistry()
        model, _ = registry.setup_model("ppo_gen_005", generation=5)

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            room_password="",
            bot_config=BotConfig(
                bot_type="neural_network",
                model_id="ppo_gen_005",
                player_name="NeuralBot",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is True
        assert response.bot_id is not None
        assert response.error is None
        assert len(manager._bots) == 1

        # Verify the SB3 model was loaded
        registry.get_sb3_model.assert_called_once_with("ppo_gen_005", device="cpu")

        # Verify runner was created with the model
        mock_runner_class.assert_called_once()
        call_kwargs = mock_runner_class.call_args.kwargs
        assert call_kwargs["model"] is model

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.NeuralNetBotRunner")
    async def test_spawn_neural_network_bot_by_generation(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """spawn_bot() with neural network bot by generation returns success."""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner = MagicMock()
        mock_runner_class.return_value = mock_runner

        registry = MockModelRegistry()
        registry.setup_model("ppo_gen_003", generation=3)

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="XYZ789",
            bot_config=BotConfig(
                bot_type="neural_network",
                generation=3,
                player_name="GenBot",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is True
        assert response.bot_id is not None
        assert response.error is None

        # Verify the generation's model was loaded
        registry.get_sb3_model.assert_called_once_with("ppo_gen_003", device="cpu")

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.NeuralNetBotRunner")
    async def test_spawn_neural_network_bot_with_both_model_id_and_generation(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """spawn_bot() with both model_id and generation uses model_id (precedence)."""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner = MagicMock()
        mock_runner_class.return_value = mock_runner

        registry = MockModelRegistry()
        model, _ = registry.setup_model("ppo_gen_005", generation=5)

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            room_password="",
            bot_config=BotConfig(
                bot_type="neural_network",
                model_id="ppo_gen_005",
                generation=3,  # Both provided, model_id should take precedence
                player_name="BothBot",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is True
        assert response.bot_id is not None

        # Verify the bot got the model of model_id (not generation)
        assert mock_runner_class.call_args.kwargs["model"] is model

    @pytest.mark.asyncio
    async def test_spawn_neural_network_bot_no_registry(self) -> None:
        """spawn_bot() with neural network but no registry returns error."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(
                bot_type="neural_network",
                model_id="ppo_gen_001",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is False
        assert response.bot_id is None
        assert response.error is not None
        assert "'ppo_gen_001' is not available" in response.error
        assert len(manager._bots) == 0

    @pytest.mark.asyncio
    async def test_spawn_neural_network_bot_invalid_model_id(self) -> None:
        """spawn_bot() with invalid model_id returns error."""
        registry = MockModelRegistry()
        registry.setup_model("ppo_gen_001")

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(
                bot_type="neural_network",
                model_id="invalid",
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is False
        assert response.bot_id is None
        assert response.error is not None
        assert "'invalid' is not available" in response.error
        assert len(manager._bots) == 0

    @pytest.mark.asyncio
    async def test_spawn_neural_network_bot_invalid_generation(self) -> None:
        """spawn_bot() with invalid generation returns error."""
        registry = MockModelRegistry()
        registry.setup_model("ppo_gen_001", generation=1)

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(
                bot_type="neural_network",
                generation=999,
            ),
        )

        response = await manager.spawn_bot(request)

        assert response.success is False
        assert response.bot_id is None
        assert response.error is not None
        assert "generation 999" in response.error
        assert len(manager._bots) == 0

    @pytest.mark.asyncio
    async def test_spawn_neural_network_bot_no_model_specified(self) -> None:
        """BotConfig with neural network but no model_id or generation raises ValidationError."""
        from pydantic import ValidationError

        # Creating BotConfig should raise ValidationError due to validator
        with pytest.raises(ValidationError, match="model_id or generation"):
            BotConfig(
                bot_type="neural_network",
            )

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_spawn_bot_generates_unique_ids(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """spawn_bot() generates unique bot_ids."""
        mock_client_class.return_value = AsyncMock()
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        response1 = await manager.spawn_bot(request)
        response2 = await manager.spawn_bot(request)
        response3 = await manager.spawn_bot(request)

        assert response1.bot_id != response2.bot_id
        assert response2.bot_id != response3.bot_id
        assert response1.bot_id != response3.bot_id
        assert len(manager._bots) == 3

    @pytest.mark.parametrize("hang_at", ["join", "websocket", "rejoin"])
    async def test_hanging_server_times_out(
        self,
        hang_at: Literal["join", "websocket", "rejoin"],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC2.5 of #353: the spawn answers at its limit, and cleans up after."""
        assert SPAWN_TIMEOUT_SEC == 8.0
        # Long next to the few milliseconds the steps before the hang take, so that
        # the spawn reaches the hang even on a loaded machine, where a shorter limit
        # ran out before the join had come
        limit = 2.0
        monkeypatch.setattr("bot.service.bot_manager.SPAWN_TIMEOUT_SEC", limit)
        async with FakeGameServer(hang_at) as server:
            manager = _manager_for(server)
            async with asyncio.timeout(limit + 3):
                response = await manager.spawn_bot(_rule_based_request())
            assert response == SpawnBotResponse(
                success=False, error="The game server did not answer", status_code=504
            )
            # It hung where it was meant to, not at an earlier step
            assert server.hung.is_set()
            # Its place is free at once, before the cleanup
            assert manager._bots == {}
            assert len(server.joins) == 1

            async with asyncio.timeout(5):
                await manager.await_pending_tasks()
                while server.connections:
                    await asyncio.sleep(0.01)

    async def test_slow_cleanup_does_not_delay_the_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A start that does not end when cancelled holds up nothing."""
        monkeypatch.setattr("bot.service.bot_manager.SPAWN_TIMEOUT_SEC", 0.1)
        release = asyncio.Event()

        async def stubborn(*_: str) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()

        client = AsyncMock()
        client.start.side_effect = stubborn
        with patch("bot.service.bot_manager.WebSocketBotClient", return_value=client):
            manager = _manager()
            async with asyncio.timeout(1):
                response = await manager.spawn_bot(_rule_based_request())
            assert response.status_code == 504
            client.stop.assert_not_awaited()

            release.set()
            async with asyncio.timeout(5):
                await manager.await_pending_tasks()
            client.stop.assert_awaited_once()

    @pytest.mark.parametrize(
        ("status", "body", "headers", "error"),
        [
            (404, '{"error": "Room not found"}', {}, "Room not found"),
            (409, '{"error": "Room is full"}', {}, "Room is full"),
            (429, '{"error": "Too many"}', {"Retry-After": "3"}, "Too many"),
            (503, '{"error": "Unavailable"}', {}, "Unavailable"),
            (500, "{}", {}, "The bot could not be added"),
            (502, "<html>secret</html>", {}, "The bot could not be added"),
        ],
    )
    async def test_refused_join(
        self, status: int, body: str, headers: dict[str, str], error: str
    ) -> None:
        async with FakeGameServer() as server:
            server.join_status, server.join_headers = status, headers
            server.join_body = body
            manager = _manager_for(server)
            response = await manager.spawn_bot(_rule_based_request())
            await manager.await_pending_tasks()

        assert response == SpawnBotResponse(
            success=False,
            error=error,
            status_code=status,
            retry_after=headers.get("Retry-After"),
        )
        assert len(server.joins) == 1
        assert manager._bots == {}

    async def test_unreachable_server(self) -> None:
        async with FakeGameServer() as server:
            manager = _manager_for(server)
        response = await manager.spawn_bot(_rule_based_request())
        assert response.status_code == 504
        assert response.error == "The game server did not answer"
        await manager.shutdown()

    @pytest.mark.parametrize(
        "error", [OSError("/secret/path"), ValueError("secret value")]
    )
    async def test_unexpected_error_is_only_logged(
        self, error: Exception, caplog: pytest.LogCaptureFixture
    ) -> None:
        manager = _manager()
        with patch("bot.service.bot_manager.WebSocketBotClient", side_effect=error):
            response = await manager.spawn_bot(_rule_based_request())

        assert response == SpawnBotResponse(
            success=False, error="The bot could not be added", status_code=500
        )
        assert str(error) in caplog.text

    @pytest.mark.parametrize("has_registry", [True, False])
    async def test_unknown_model_is_a_bad_request(self, has_registry: bool) -> None:
        registry = MockModelRegistry()
        manager = _manager(registry if has_registry else None)
        response = await manager.spawn_bot(_spawn_request("x"))
        assert response.status_code == 400

    async def test_bot_lost_before_the_answer_is_not_added(self) -> None:
        with patch("bot.service.bot_manager.WebSocketBotClient") as client_class:
            client = client_class.return_value = AsyncMock()

            async def start(*_: str) -> None:
                client_class.call_args.kwargs["on_lost"]("its connection closed")

            client.start.side_effect = start
            manager = _manager()
            response = await manager.spawn_bot(_rule_based_request())

        assert response.success is False
        assert response.status_code == 500
        assert manager._bots == {}
        await manager.shutdown()
        client.stop.assert_awaited()


class TestBotManagerLostGame:
    """Bots that lose their game leave the service (AC1.7 of #353)."""

    @pytest.fixture
    async def server(self) -> AsyncGenerator[FakeGameServer, None]:
        async with FakeGameServer() as server:
            yield server

    @pytest.fixture
    async def manager(self, server: FakeGameServer) -> AsyncGenerator[BotManager, None]:
        manager = _manager_for(server)
        app.dependency_overrides[get_bot_manager] = lambda: manager
        yield manager
        app.dependency_overrides.clear()
        await manager.shutdown()

    @staticmethod
    async def _listed_bots() -> list[str]:
        """The IDs in the answer of GET /bots."""
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://bot") as api:
            return [bot["bot_id"] for bot in (await api.get("/bots")).json()]

    async def _spawn(
        self, manager: BotManager, server: FakeGameServer
    ) -> WebSocketBotClient:
        response = await manager.spawn_bot(_rule_based_request())
        assert response.bot_id is not None
        assert await self._listed_bots() == [response.bot_id]
        client = manager._bots[response.bot_id].client
        assert client is not None
        return client

    async def _assert_dropped(
        self, client: WebSocketBotClient, before: set[asyncio.Task]
    ) -> None:
        """Wait until the bot is gone, with its connection and every task."""
        async with asyncio.timeout(5):
            while await self._listed_bots() or asyncio.all_tasks() - before:
                await asyncio.sleep(0.02)
        assert client.is_connected is False
        assert client._client is None

    async def test_closed_connection(
        self, server: FakeGameServer, manager: BotManager
    ) -> None:
        before = asyncio.all_tasks()
        client = await self._spawn(manager, server)
        await server.close_connections()
        await self._assert_dropped(client, before)

    async def test_no_game_state(
        self,
        server: FakeGameServer,
        manager: BotManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The server goes quiet, as after it removed the room."""
        assert GAME_STATE_TIMEOUT_SEC == 30.0
        monkeypatch.setattr("bot.service.websocket_bot.GAME_STATE_TIMEOUT_SEC", 2.0)
        before = asyncio.all_tasks()
        client = await self._spawn(manager, server)
        await self._assert_dropped(client, before)
        assert server.connections == set()
        assert server.exits == 1


class TestBotManagerLimits:
    """The number of bots is bounded (AC3.1 and AC3.2 of #353)."""

    @pytest.fixture(autouse=True)
    def clients(self) -> Generator[MagicMock, None, None]:
        """The class of the clients, whose start takes a moment."""

        async def start(*_: str) -> None:
            await asyncio.sleep(0.01)

        def client(**_: object) -> AsyncMock:
            return AsyncMock(start=AsyncMock(side_effect=start))

        with patch(
            "bot.service.bot_manager.WebSocketBotClient", side_effect=client
        ) as client_class:
            yield client_class

    async def test_room_limit(self) -> None:
        manager = _manager()
        for _ in range(4):
            assert (await manager.spawn_bot(_rule_based_request("ROOM"))).success

        # The server finds a room by its code in any case
        for code in ("ROOM", "room"):
            response = await manager.spawn_bot(_rule_based_request(code))
            assert response == SpawnBotResponse(
                success=False,
                error="This game has the most bots it can have",
                status_code=409,
            )
        assert (await manager.spawn_bot(_rule_based_request("MORE"))).success

    async def test_service_limit(self) -> None:
        manager = _manager()
        for i in range(50):
            request = _rule_based_request(f"ROOM{i // 4}")
            assert (await manager.spawn_bot(request)).success

        response = await manager.spawn_bot(_rule_based_request("MORE"))
        assert response == SpawnBotResponse(
            success=False,
            error="No more bots are available, try again later",
            status_code=503,
        )
        assert len(manager.list_bots()) == 50

    async def test_spawns_at_once(self) -> None:
        manager = _manager()
        responses = await asyncio.gather(
            *(manager.spawn_bot(_rule_based_request()) for _ in range(20))
        )
        added = [r.bot_id for r in responses if r.bot_id is not None]
        assert len(added) == 4
        assert [r.status_code for r in responses if not r.success] == [409] * 16

        assert await manager.destroy_bot(added[0])
        responses = await asyncio.gather(
            *(manager.spawn_bot(_rule_based_request()) for _ in range(5))
        )
        assert sum(r.success for r in responses) == 1

    async def test_failed_spawn_frees_its_place(self, clients: MagicMock) -> None:
        manager = _manager()
        working = clients.side_effect
        clients.side_effect = lambda **_: AsyncMock(
            start=AsyncMock(side_effect=Exception("Connection failed"))
        )
        for _ in range(6):
            response = await manager.spawn_bot(_rule_based_request())
            assert response.status_code == 500
        clients.side_effect = working
        for _ in range(4):
            assert (await manager.spawn_bot(_rule_based_request())).success


class TestBotManagerDestroyBot:
    """Tests for BotManager.destroy_bot() method."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_destroy_bot_stops_and_removes(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """destroy_bot() stops and removes bot."""
        mock_client = AsyncMock()
        mock_client.stop = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        response = await manager.spawn_bot(request)
        assert len(manager._bots) == 1
        assert response.bot_id is not None

        result = await manager.destroy_bot(response.bot_id)

        assert result is True
        assert len(manager._bots) == 0
        mock_client.stop.assert_called_once()

    @patch("bot.service.bot_manager.WebSocketBotClient")
    async def test_destroy_bot_of_another_room_returns_false(
        self, mock_client_class: MagicMock
    ) -> None:
        """destroy_bot() with another room leaves the bot playing."""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        manager = _manager()
        response = await manager.spawn_bot(_rule_based_request("ROOM1"))
        assert response.bot_id is not None

        assert await manager.destroy_bot(response.bot_id, "ROOM2") is False
        assert manager.get_bot(response.bot_id) is not None
        mock_client.stop.assert_not_called()

        # The game server finds a room by its code in any case
        assert await manager.destroy_bot(response.bot_id, "room1") is True
        assert manager.get_bot(response.bot_id) is None

    @pytest.mark.asyncio
    async def test_destroy_bot_unknown_id_returns_false(self) -> None:
        """destroy_bot() returns False for unknown bot_id."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        result = await manager.destroy_bot("unknown_bot_id")

        assert result is False

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_destroy_bot_handles_stop_error(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """destroy_bot() handles errors from client.stop()."""
        mock_client = AsyncMock()
        mock_client.stop = AsyncMock(side_effect=Exception("Stop failed"))
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        response = await manager.spawn_bot(request)
        assert response.bot_id is not None

        # Should return True even if stop() fails
        result = await manager.destroy_bot(response.bot_id)

        assert result is True
        assert len(manager._bots) == 0


class TestBotManagerGetBot:
    """Tests for BotManager.get_bot() method."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_get_bot_returns_info(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """get_bot() returns BotInfo for active bot."""
        mock_client = AsyncMock()
        mock_client.is_connected = True
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            room_password="secret",
            bot_config=BotConfig(
                bot_type="rule_based",
                player_name="TestBot",
            ),
        )

        response = await manager.spawn_bot(request)
        assert response.bot_id is not None

        info = manager.get_bot(response.bot_id)

        assert info is not None
        assert info.bot_id == response.bot_id
        assert info.bot_type == "rule_based"
        assert info.model_id is None
        assert info.player_name == "TestBot"
        assert info.room_code == "ABC123"
        assert info.is_connected is True

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.NeuralNetBotRunner")
    async def test_get_bot_includes_model_id(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """get_bot() includes model_id for neural network bots."""
        mock_client = AsyncMock()
        mock_client.is_connected = False
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        registry = MockModelRegistry()
        registry.setup_model("ppo_gen_002", generation=2)

        manager = BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="XYZ789",
            bot_config=BotConfig(
                bot_type="neural_network",
                model_id="ppo_gen_002",
            ),
        )

        response = await manager.spawn_bot(request)
        assert response.bot_id is not None

        info = manager.get_bot(response.bot_id)

        assert info is not None
        assert info.model_id == "ppo_gen_002"

    def test_get_bot_unknown_id_returns_none(self) -> None:
        """get_bot() returns None for unknown bot_id."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        info = manager.get_bot("unknown_id")

        assert info is None


class TestBotManagerListBots:
    """Tests for BotManager.list_bots() method."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_list_bots_returns_all_active(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """list_bots() returns all active bots."""
        mock_client_class.return_value = AsyncMock()
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request1 = SpawnBotRequest(
            room_code="ROOM1",
            bot_config=BotConfig(bot_type="rule_based", player_name="Bot1"),
        )
        request2 = SpawnBotRequest(
            room_code="ROOM2",
            bot_config=BotConfig(bot_type="rule_based", player_name="Bot2"),
        )

        await manager.spawn_bot(request1)
        await manager.spawn_bot(request2)

        bots = manager.list_bots()

        assert len(bots) == 2
        assert all(isinstance(bot, BotInfo) for bot in bots)
        player_names = {bot.player_name for bot in bots}
        assert player_names == {"Bot1", "Bot2"}

    @patch("bot.service.bot_manager.WebSocketBotClient")
    async def test_list_bots_of_a_room_in_order_added(
        self, mock_client_class: MagicMock
    ) -> None:
        """list_bots(room_code) has the bots of that room only, in order joined."""
        mock_client_class.return_value = AsyncMock()
        manager = _manager()
        for room_code, name in [("ROOM1", "C"), ("ROOM2", "X"), ("room1", "A")]:
            request = SpawnBotRequest(
                room_code=room_code,
                bot_config=BotConfig(bot_type="rule_based", player_name=name),
            )
            assert (await manager.spawn_bot(request)).success

        assert [bot.player_name for bot in manager.list_bots("Room1")] == ["C", "A"]
        assert [bot.player_name for bot in manager.list_bots("ROOM2")] == ["X"]
        assert manager.list_bots("NONE") == []
        assert len(manager.list_bots()) == 3

    async def test_list_bots_in_order_joined(self) -> None:
        """A bot whose spawn started first but joined last is listed last."""

        def client(**kwargs: object) -> AsyncMock:
            config = kwargs["config"]
            assert isinstance(config, WebSocketBotClientConfig)
            delay = 0.05 if config.player_name == "Slow" else 0.0

            async def start(*_: str) -> None:
                await asyncio.sleep(delay)

            return AsyncMock(start=AsyncMock(side_effect=start))

        with patch("bot.service.bot_manager.WebSocketBotClient", side_effect=client):
            manager = _manager()
            requests = [
                SpawnBotRequest(
                    room_code="ROOM",
                    bot_config=BotConfig(bot_type="rule_based", player_name=name),
                )
                for name in ("Slow", "Fast")
            ]
            responses = await asyncio.gather(*map(manager.spawn_bot, requests))
            assert all(response.success for response in responses)

            assert [bot.player_name for bot in manager.list_bots()] == ["Fast", "Slow"]

    def test_list_bots_returns_empty_when_no_bots(self) -> None:
        """list_bots() returns empty list when no bots."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        bots = manager.list_bots()

        assert bots == []


class TestBotManagerListModels:
    """Tests for BotManager.list_models() method."""

    def test_list_models_returns_empty_when_no_registry(self) -> None:
        """list_models() returns empty list when no registry."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        models = manager.list_models()

        assert models == []


class TestBotManagerShutdown:
    """Tests for BotManager.shutdown() method."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_shutdown_stops_all_bots(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """shutdown() stops all active bots."""
        mock_client1 = AsyncMock()
        mock_client2 = AsyncMock()
        mock_client1.start = AsyncMock()
        mock_client2.start = AsyncMock()
        mock_client_class.side_effect = [mock_client1, mock_client2]
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        await manager.spawn_bot(request)
        await manager.spawn_bot(request)

        assert len(manager._bots) == 2

        await manager.shutdown()

        assert len(manager._bots) == 0
        mock_client1.stop.assert_called_once()
        mock_client2.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_with_no_bots(self) -> None:
        """shutdown() is safe when no bots active."""
        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        await manager.shutdown()

        assert len(manager._bots) == 0


class TestBotManagerBackgroundConnection:
    """Tests for failing, concurrent and unfinished starts."""

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_background_connection_failure_removes_bot(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """A failed start is reported, without its text, and leaves no bot."""
        mock_client = AsyncMock()
        mock_client.start = AsyncMock(side_effect=Exception("Connection failed"))
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        response = await manager.spawn_bot(request)

        assert response == SpawnBotResponse(
            success=False, error="The bot could not be added", status_code=500
        )
        assert len(manager._bots) == 0

        # What the start left behind is closed
        await manager.await_pending_tasks()
        mock_client.stop.assert_awaited_once()

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_concurrent_spawn_bot_calls(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """Multiple concurrent spawn_bot() calls produce unique bot IDs."""
        mock_client = AsyncMock()
        mock_client.start = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        # Spawn multiple bots concurrently
        requests = [
            SpawnBotRequest(
                room_code=f"ROOM{i}",
                bot_config=BotConfig(bot_type="rule_based"),
            )
            for i in range(5)
        ]

        responses = await asyncio.gather(*[manager.spawn_bot(req) for req in requests])

        # All should succeed
        assert all(r.success for r in responses)

        # All bot IDs should be unique
        bot_ids = [r.bot_id for r in responses]
        assert len(bot_ids) == len(set(bot_ids))

        # All bots should be tracked
        assert len(manager._bots) == 5

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_destroy_bot_twice_idempotent(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """destroy_bot() called twice for same bot_id is idempotent."""
        mock_client = AsyncMock()
        mock_client.start = AsyncMock()
        mock_client.stop = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        response = await manager.spawn_bot(request)
        bot_id = response.bot_id
        assert bot_id is not None

        # First destroy should succeed
        result1 = await manager.destroy_bot(bot_id)
        assert result1 is True

        # Second destroy should return False (not found)
        result2 = await manager.destroy_bot(bot_id)
        assert result2 is False

        # Bot should not be in tracking
        assert len(manager._bots) == 0

    @pytest.mark.asyncio
    @patch("bot.service.bot_manager.WebSocketBotClient")
    @patch("bot.service.bot_manager.RuleBasedBotRunner")
    async def test_shutdown_with_pending_connections(
        self,
        mock_runner_class: MagicMock,
        mock_client_class: MagicMock,
    ) -> None:
        """shutdown() ends a spawn in progress, and closes its client."""
        # Create a mock client whose start never ends
        mock_client = AsyncMock()
        starting = asyncio.Event()

        async def hang(room_code: str, room_password: str) -> None:
            starting.set()
            await asyncio.Event().wait()

        mock_client.start = AsyncMock(side_effect=hang)
        mock_client.stop = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_runner_class.return_value = MagicMock()

        manager = BotManager(
            registry=None,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )
        async with asyncio.timeout(5):
            spawn = asyncio.create_task(manager.spawn_bot(request))
            await starting.wait()
            assert manager.list_bots() == []
            await manager.shutdown()
            response = await spawn
            await manager.await_pending_tasks()

        assert response.success is False
        assert response.status_code == 500
        mock_client.stop.assert_awaited()
        assert manager._bots == {}
        assert len(manager._tasks) == 0


class TestPydanticModels:
    """Tests for Pydantic model validation."""

    def test_bot_config_rule_based(self) -> None:
        """BotConfig validates rule_based type."""
        config = BotConfig(bot_type="rule_based")

        assert config.bot_type == "rule_based"
        assert config.model_id is None
        assert config.generation is None
        assert config.player_name == "Bot"

    def test_bot_config_neural_network_with_model_id(self) -> None:
        """BotConfig validates neural_network with model_id."""
        config = BotConfig(
            bot_type="neural_network",
            model_id="ppo_gen_005",
            player_name="NeuralBot",
        )

        assert config.bot_type == "neural_network"
        assert config.model_id == "ppo_gen_005"
        assert config.generation is None
        assert config.player_name == "NeuralBot"

    def test_bot_config_neural_network_with_generation(self) -> None:
        """BotConfig validates neural_network with generation."""
        config = BotConfig(
            bot_type="neural_network",
            generation=10,
        )

        assert config.bot_type == "neural_network"
        assert config.model_id is None
        assert config.generation == 10

    def test_bot_config_neural_network_with_both_model_id_and_generation(self) -> None:
        """BotConfig accepts both model_id and generation (model_id takes precedence in _load_model)."""
        config = BotConfig(
            bot_type="neural_network",
            model_id="ppo_gen_005",
            generation=3,
        )

        # Both values should be stored
        assert config.bot_type == "neural_network"
        assert config.model_id == "ppo_gen_005"
        assert config.generation == 3

    def test_bot_config_invalid_type_raises(self) -> None:
        """BotConfig raises error for invalid bot_type."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            BotConfig(bot_type="invalid_type")  # ty: ignore[invalid-argument-type]

    def test_bot_config_rule_based_with_model_id_raises(self) -> None:
        """BotConfig raises error for rule_based with model_id."""
        from pydantic import ValidationError

        with pytest.raises(
            ValidationError,
            match="Rule-based bots cannot specify model_id or generation",
        ):
            BotConfig(bot_type="rule_based", model_id="ppo_gen_005")

    def test_bot_config_rule_based_with_generation_raises(self) -> None:
        """BotConfig raises error for rule_based with generation."""
        from pydantic import ValidationError

        with pytest.raises(
            ValidationError,
            match="Rule-based bots cannot specify model_id or generation",
        ):
            BotConfig(bot_type="rule_based", generation=5)

    def test_bot_config_neural_network_without_model_or_gen_raises(self) -> None:
        """BotConfig raises error for neural_network without model_id or generation."""
        from pydantic import ValidationError

        with pytest.raises(
            ValidationError,
            match="Neural network bots require either model_id or generation",
        ):
            BotConfig(bot_type="neural_network")

    def test_spawn_bot_request_defaults(self) -> None:
        """SpawnBotRequest has correct defaults."""
        request = SpawnBotRequest(
            room_code="ABC123",
            bot_config=BotConfig(bot_type="rule_based"),
        )

        assert request.room_code == "ABC123"
        assert request.room_password == ""
        assert request.bot_config.bot_type == "rule_based"

    def test_spawn_bot_response_success(self) -> None:
        """SpawnBotResponse success state."""
        response = SpawnBotResponse(success=True, bot_id="bot_123")

        assert response.success is True
        assert response.bot_id == "bot_123"
        assert response.error is None

    def test_spawn_bot_response_error(self) -> None:
        """SpawnBotResponse error state."""
        response = SpawnBotResponse(success=False, error="Model not found")

        assert response.success is False
        assert response.bot_id is None
        assert response.error == "Model not found"

    def test_bot_info_serialization(self) -> None:
        """BotInfo serialization."""
        info = BotInfo(
            bot_id="bot_abc123",
            bot_type="neural_network",
            model_id="ppo_gen_005",
            player_name="NeuralBot",
            room_code="XYZ789",
            is_connected=True,
        )

        data = info.model_dump()

        assert data["bot_id"] == "bot_abc123"
        assert data["bot_type"] == "neural_network"
        assert data["model_id"] == "ppo_gen_005"
        assert data["player_name"] == "NeuralBot"
        assert data["room_code"] == "XYZ789"
        assert data["is_connected"] is True


_METRICS = TrainingMetrics(
    total_episodes=1,
    total_timesteps=1,
    average_reward=0.0,
    average_episode_length=1.0,
    win_rate=0.0,
    average_kills=0.0,
    average_deaths=0.0,
    kills_deaths_ratio=0.0,
)


def _spawn_request(model_id: str | None = None, generation: int | None = None):
    return SpawnBotRequest(
        room_code="ABC123",
        bot_config=BotConfig(
            bot_type="neural_network", model_id=model_id, generation=generation
        ),
    )


class TestBotManagerModels:
    """The models are loaded when the manager is created."""

    @pytest.fixture
    def registry(self, tmp_path: Path) -> ModelRegistry:
        return ModelRegistry(tmp_path / "registry")

    @staticmethod
    def _assert_left_out(
        manager: BotManager, caplog: pytest.LogCaptureFixture, model_id: str, why: str
    ) -> None:
        """The model is not listed, and one line in the log says why."""
        assert model_id not in [model.model_id for model in manager.list_models()]
        lines = [r.getMessage() for r in caplog.records if "left out" in r.msg]
        assert len(lines) == 1
        assert model_id in lines[0]
        assert why in lines[0]
        assert "\n" not in lines[0]

    async def test_bots_share_a_model_that_is_read_once(
        self, registry: ModelRegistry
    ) -> None:
        """AC2.3: two bots of one model read its file once."""
        model_id = add_sb3_model(registry)
        with (
            patch.object(PPO, "load", wraps=PPO.load) as load,
            patch("bot.service.bot_manager.WebSocketBotClient") as client_class,
        ):
            client_class.side_effect = lambda **_: AsyncMock()
            manager = _manager(registry)
            assert load.call_count == 1
            responses = [
                await manager.spawn_bot(_spawn_request(model_id=model_id)),
                await manager.spawn_bot(_spawn_request(generation=0)),
            ]

        assert load.call_count == 1
        assert [response.success for response in responses] == [True, True]
        assert [bot.model_id for bot in manager.list_bots()] == [model_id, model_id]
        first, second = [
            call.kwargs["runner"].model for call in client_class.call_args_list
        ]
        assert isinstance(first, PPO)
        assert first is second
        await manager.shutdown()

    def test_models_are_listed_by_generation(self, registry: ModelRegistry) -> None:
        for generation in (2, 0, 1):
            add_sb3_model(registry, generation=generation)
        manager = _manager(registry)
        assert [model.generation for model in manager.list_models()] == [0, 1, 2]

    async def test_out_of_range_decision_ticks_left_out(
        self, registry: ModelRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC2.2 of #412: a model recorded at 0 ticks is left out with one line in
        the log, and every other model loads and is listed by GET /bots/models."""
        model_ids = [add_sb3_model(registry) for _ in range(3)]
        path = StorageBackend(registry.registry_path).get_metadata_path(model_ids[1])
        path.write_text(
            json.dumps({**json.loads(path.read_text()), "decision_ticks": 0})
        )

        manager = _manager(registry)

        assert [m.model_id for m in manager.list_models()] == [
            model_ids[0],
            model_ids[2],
        ]
        self._assert_left_out(manager, caplog, model_ids[1], "decision_ticks")
        app.dependency_overrides[get_bot_manager] = lambda: manager
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://bot"
            ) as api:
                listed = (await api.get("/bots/models")).json()
        finally:
            app.dependency_overrides.clear()
        assert [model["model_id"] for model in listed] == [model_ids[0], model_ids[2]]
        response = await manager.spawn_bot(_spawn_request(model_id=model_ids[1]))
        assert response.status_code == 400

    @pytest.mark.parametrize("broken", ["not an archive", None])
    async def test_broken_model_is_left_out(
        self,
        registry: ModelRegistry,
        caplog: pytest.LogCaptureFixture,
        broken: str | None,
    ) -> None:
        """AC2.3: a broken model is not listed, and the others are."""
        model_ids = [add_sb3_model(registry) for _ in range(3)]
        archive = registry.registry_path / "models" / model_ids[1] / "model.zip"
        if broken is None:
            archive.unlink()
        else:
            archive.write_text(broken)

        manager = _manager(registry)

        listed = [model.model_id for model in manager.list_models()]
        assert listed == [model_ids[0], model_ids[2]]
        self._assert_left_out(manager, caplog, model_ids[1], "")
        response = await manager.spawn_bot(_spawn_request(model_id=model_ids[1]))
        assert response.status_code == 400
        assert response.error == f"Model '{model_ids[1]}' is not available"

    async def test_native_model_is_left_out(
        self, registry: ModelRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        model_id = add_native_entry(registry, 0, _METRICS)
        manager = _manager(registry)
        self._assert_left_out(manager, caplog, model_id, "predates the SB3 format")
        response = await manager.spawn_bot(_spawn_request(generation=0))
        assert response.status_code == 400

    @pytest.mark.parametrize(
        ("env", "why"),
        [
            (
                FixedSpacesEnv(observation_size=CONTROLS_OBSERVATION_SIZE + 5),
                f"observation size {CONTROLS_OBSERVATION_SIZE + 5} "
                f"(expected {CONTROLS_OBSERVATION_SIZE})",
            ),
            (
                FixedSpacesEnv(action_dims=[3, 2, 16]),
                f"action dims [3, 2, 16] (expected {list(CONTROL_DIMS)})",
            ),
        ],
    )
    @pytest.mark.parametrize("metadata_is_current", [False, True])
    async def test_model_of_other_spaces_is_left_out(
        self,
        registry: ModelRegistry,
        caplog: pytest.LogCaptureFixture,
        env: FixedSpacesEnv,
        why: str,
        metadata_is_current: bool,
    ) -> None:
        """Also one whose metadata claims the current spaces."""
        model_id = add_sb3_model(registry, env=env)
        if metadata_is_current:
            architecture = NetworkArchitecture(
                observation_size=CONTROLS_OBSERVATION_SIZE,
                action_size=sum(CONTROL_DIMS),
                action_dims=list(CONTROL_DIMS),
            )
            StorageBackend(registry.registry_path).save_metadata(
                registry.get_metadata(model_id).model_copy(
                    update={"architecture": architecture}
                )
            )

        manager = _manager(registry)

        self._assert_left_out(manager, caplog, model_id, why)


class TestDifficultyMap:
    """The file of the difficulty map, which the manager reads after the models."""

    VALID = """
easy: {bot_type: rule_based, rule_based: {aim_error_deg: 12}}
medium: {bot_type: rule_based}
hard: {bot_type: neural_network, model_id: MODEL}
"""

    @pytest.fixture
    def registry(self) -> MockModelRegistry:
        registry = MockModelRegistry()
        registry.setup_model("MODEL")
        return registry

    @staticmethod
    def _manager(registry: MockModelRegistry, path: Path, text: str) -> BotManager:
        path.write_text(text, encoding="utf-8")
        return BotManager(
            registry=registry,  # ty: ignore[invalid-argument-type]
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
            difficulty_map_path=path,
        )

    @pytest.mark.parametrize(
        ("old", "new", "key", "why"),
        [
            pytest.param(VALID, "easy: {", None, "cannot be read", id="no YAML"),
            pytest.param(VALID, "", "the map", "valid dictionary", id="empty file"),
            pytest.param(VALID, "- easy", "the map", "valid dictionary", id="a list"),
            pytest.param(
                "easy:", "brutal: {}\neasy:", "brutal", "not permitted", id="top key"
            ),
            pytest.param(
                "aim_error_deg: 12",
                "aim_eror_deg: 12",
                "easy.rule_based.aim_eror_deg",
                "not permitted",
                id="key in rule_based",
            ),
            pytest.param(
                "MODEL}",
                "MODEL, generation: 0}",
                "hard.generation",
                "not permitted",
                id="key in an entry",
            ),
            pytest.param(
                "medium: {bot_type: rule_based}\n",
                "",
                "medium",
                "required",
                id="missing difficulty",
            ),
            pytest.param(
                "aim_error_deg: 12",
                "aim_error_deg: -1",
                "easy.rule_based.aim_error_deg",
                "greater than or equal to 0",
                id="negative aim error",
            ),
            pytest.param(
                "aim_error_deg: 12",
                "aim_error_deg: .nan",
                "easy.rule_based.aim_error_deg",
                "finite",
                id="nan",
            ),
            pytest.param(
                "aim_error_deg: 12",
                "standoff_px: .inf",
                "easy.rule_based.standoff_px",
                "finite",
                id="inf",
            ),
            pytest.param(
                "aim_error_deg: 12",
                "min_charge_sec: 0",
                "easy.rule_based.min_charge_sec",
                "greater than 0",
                id="no charge",
            ),
            pytest.param(
                "aim_error_deg: 12",
                "standoff_px: 0",
                "easy.rule_based.standoff_px",
                "greater than 0",
                id="no standoff",
            ),
            pytest.param(
                "aim_error_deg: 12",
                'aim_error_deg: "12"',
                "easy.rule_based.aim_error_deg",
                "valid number",
                id="number as text",
            ),
            pytest.param(
                "aim_error_deg: 12",
                'dodges: "no"',
                "easy.rule_based.dodges",
                "valid boolean",
                id="dodges as text",
            ),
            pytest.param(
                "MODEL}",
                "MODEL, rule_based: {aim_error_deg: 1}}",
                "hard.rule_based",
                "not permitted",
                id="settings of a model",
            ),
            pytest.param(
                "medium: {bot_type: rule_based}",
                "medium: {bot_type: rule_based, model_id: MODEL}",
                "medium.model_id",
                "not permitted",
                id="model of a rule-based bot",
            ),
            pytest.param(
                ", model_id: MODEL",
                "",
                "hard.model_id",
                "required",
                id="no model",
            ),
            pytest.param(
                "model_id: MODEL",
                "model_id: OTHER",
                "hard.model_id",
                "Model 'OTHER' is not loaded",
                id="model not loaded",
            ),
            pytest.param(
                "medium: {bot_type: rule_based}",
                "medium: {bot_type: human}",
                "medium",
                "'neural_network'",
                id="other bot type",
            ),
        ],
    )
    def test_refused(
        self,
        registry: MockModelRegistry,
        tmp_path: Path,
        old: str,
        new: str,
        key: str | None,
        why: str,
    ) -> None:
        """AC1.3: the manager, and so the service, does not start, and the error
        names the file and the difficulty."""
        assert self.VALID.count(old) == 1
        path = tmp_path / "difficulties.yaml"
        with pytest.raises(DifficultyMapError) as error:
            self._manager(registry, path, self.VALID.replace(old, new))
        prefix = f"{path}: " if key is None else f"{path}: {key}: "
        assert str(error.value).startswith(prefix)
        assert why in str(error.value)

    def test_unreadable_file_is_refused(self, tmp_path: Path) -> None:
        """AC1.3: also a file that cannot be read; the built-in map is only for a
        registry without one."""
        with pytest.raises(DifficultyMapError, match="cannot be read"):
            load_difficulty_map(tmp_path, [])

        not_text = tmp_path / "difficulties.yaml"
        not_text.write_bytes(b"easy: \xff")
        with pytest.raises(DifficultyMapError, match="cannot be read"):
            load_difficulty_map(not_text, [])

    @patch("bot.service.bot_manager.WebSocketBotClient")
    async def test_valid_map_is_played(
        self, client_class: MagicMock, registry: MockModelRegistry, tmp_path: Path
    ) -> None:
        """The map the refused ones are made from is valid. The names in it lay over
        the live config."""
        client_class.side_effect = lambda **_: AsyncMock()
        manager = self._manager(registry, tmp_path / "difficulties.yaml", self.VALID)
        for difficulty in ("easy", "medium", "hard"):
            response = await manager.spawn_bot(
                SpawnBotRequest(
                    room_code="ABCD", bot_config=BotConfig(difficulty=difficulty)
                )
            )
            assert response.success, response.error

        easy, medium, hard = [c.kwargs["runner"] for c in client_class.call_args_list]
        assert easy.config == replace(LIVE_RULE_BASED_CONFIG, aim_error_deg=12.0)
        assert medium.config == LIVE_RULE_BASED_CONFIG
        assert hard.model is manager._models["MODEL"][0]
        # The name each bot joins with is the one the service lists
        names = ["Bot (E)", "Bot (M)", "Bot (H)"]
        assert [
            c.kwargs["config"].player_name for c in client_class.call_args_list
        ] == names
        assert [bot.player_name for bot in manager.list_bots()] == names
        await manager.shutdown()

    def test_perfect_aim_is_valid(self, tmp_path: Path) -> None:
        """An aim error of 0 is in range, unlike a charge or a standoff of 0."""
        path = tmp_path / "difficulties.yaml"
        path.write_text(
            self.VALID.replace("aim_error_deg: 12", "aim_error_deg: 0"),
            encoding="utf-8",
        )
        easy = load_difficulty_map(path, ["MODEL"]).easy
        assert isinstance(easy, RuleBasedEntry)
        assert easy.rule_based.aim_error_deg == 0

    def test_settings_are_the_fields_of_the_config(self) -> None:
        """An entry can name any field of RuleBasedBotConfig, and those it leaves out
        are the live config's."""
        assert RuleBasedSettings().model_dump() == asdict(LIVE_RULE_BASED_CONFIG)

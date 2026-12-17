"""Bot manager for coordinating bot lifecycle in the Bot Service.

This module provides the BotManager class that serves as the central coordinator
for bot lifecycle management. It tracks active bot instances, loads trained
Stable-Baselines3 models from the ModelRegistry, and handles spawning/destroying
bot connections.
"""

import asyncio
import logging
import uuid
from collections.abc import Coroutine
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from bot.bots.neural_net_bot import NeuralNetBotConfig, NeuralNetBotRunner
from bot.bots.rule_based_bot import LIVE_RULE_BASED_CONFIG, RuleBasedBotRunner
from bot.observation.egocentric import EgocentricObservationConfig
from bot.service.websocket_bot import WebSocketBotClient, WebSocketBotClientConfig
from bot.training.registry import (
    ModelFormat,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
)

if TYPE_CHECKING:
    from stable_baselines3 import PPO


class BotConfig(BaseModel):
    """Configuration for spawning a bot.

    Attributes:
        bot_type: Type of bot to spawn ("rule_based" or "neural_network")
        model_id: Model ID for neural network bots (e.g., "ppo_gen_005")
        generation: Generation number as alternative to model_id
        player_name: Display name for the bot in the game
    """

    bot_type: Literal["rule_based", "neural_network"]
    model_id: str | None = Field(
        default=None, description="Model ID for neural_network type"
    )
    generation: int | None = Field(
        default=None, description="Generation number (alternative to model_id)"
    )
    player_name: str = Field(default="Bot", description="Display name for the bot")

    @model_validator(mode="after")
    def validate_bot_config(self) -> "BotConfig":
        """Validate that bot configuration is consistent with bot type."""
        if self.bot_type == "rule_based":
            if self.model_id is not None or self.generation is not None:
                raise ValueError(
                    "Rule-based bots cannot specify model_id or generation"
                )
        elif self.bot_type == "neural_network":
            if self.model_id is None and self.generation is None:
                raise ValueError(
                    "Neural network bots require either model_id or generation"
                )
        return self


class SpawnBotRequest(BaseModel):
    """Request to spawn a bot into a game room.

    Attributes:
        room_code: Room code to join
        room_password: Room password (empty string if none)
        bot_config: Configuration for the bot
    """

    room_code: str
    room_password: str = ""
    bot_config: BotConfig


class SpawnBotResponse(BaseModel):
    """Response from spawning a bot.

    Attributes:
        success: Whether the spawn was initiated successfully
        bot_id: Unique identifier for the spawned bot (if success)
        error: Error message (if not success)
    """

    success: bool
    bot_id: str | None = None
    error: str | None = None


class BotInfo(BaseModel):
    """Information about an active bot.

    Attributes:
        bot_id: Unique identifier for the bot
        bot_type: Type of bot ("rule_based" or "neural_network")
        model_id: Model ID if neural network bot
        player_name: Display name of the bot
        room_code: Room the bot is in
        is_connected: Whether the bot is currently connected
    """

    bot_id: str
    bot_type: str
    model_id: str | None = None
    player_name: str
    room_code: str
    is_connected: bool


class _BotEntry:
    """Internal tracking entry for active bots."""

    def __init__(
        self,
        bot_id: str,
        client: WebSocketBotClient,
        bot_config: BotConfig,
        room_code: str,
        model_id: str | None = None,
    ) -> None:
        self.bot_id = bot_id
        self.client = client
        self.bot_config = bot_config
        self.room_code = room_code
        self.model_id = model_id


class BotManager:
    """Manages bot lifecycle for the Bot Service.

    Tracks active bots, loads models from ModelRegistry, and coordinates
    spawning/destroying bot connections.

    Example:
        registry = ModelRegistry("/path/to/registry")
        manager = BotManager(
            registry=registry,
            http_url="http://localhost:4000",
            ws_url="ws://localhost:4000/ws",
        )

        # Spawn a neural network bot
        request = SpawnBotRequest(
            room_code="ABC123",
            room_password="secret",
            bot_config=BotConfig(
                bot_type="neural_network",
                generation=5,
                player_name="NeuralBot",
            ),
        )
        response = await manager.spawn_bot(request)
        if response.success:
            print(f"Bot spawned: {response.bot_id}")

        # Later, destroy the bot
        await manager.destroy_bot(response.bot_id)
    """

    def __init__(
        self,
        registry: ModelRegistry | None,
        http_url: str,
        ws_url: str,
        default_device: str = "cpu",
    ) -> None:
        """Initialize the BotManager.

        Args:
            registry: ModelRegistry for loading trained models (None if no ML models)
            http_url: Base URL for game server REST API
            ws_url: WebSocket URL for game server
            default_device: Device for neural network inference ("cpu" or "cuda")
        """
        self._registry = registry
        self._http_url = http_url
        self._ws_url = ws_url
        self._device = default_device
        self._observation_config = EgocentricObservationConfig()
        self._bots: dict[str, _BotEntry] = {}
        self._tasks: set[asyncio.Task] = set()
        self._logger = logging.getLogger(__name__)

    async def spawn_bot(self, request: SpawnBotRequest) -> SpawnBotResponse:
        """Spawn a bot to join a game room.

        Creates the bot instance and starts connecting in the background.
        Returns immediately with the bot_id.

        Args:
            request: Spawn request with room info and bot config

        Returns:
            SpawnBotResponse with success status and bot_id
        """
        bot_id = self._generate_bot_id()

        try:
            # Create bot client
            client, model_id = self._create_bot_client(bot_id, request.bot_config)

            # Track the bot
            entry = _BotEntry(
                bot_id=bot_id,
                client=client,
                bot_config=request.bot_config,
                room_code=request.room_code,
                model_id=model_id,
            )
            self._bots[bot_id] = entry

            # Start connection in background - don't await
            self._run_in_background(self._connect_bot(bot_id, client, request))

            self._logger.info(
                "Bot spawned: %s (%s)", bot_id, request.bot_config.bot_type
            )
            return SpawnBotResponse(success=True, bot_id=bot_id)

        except ModelNotFoundError as e:
            return SpawnBotResponse(success=False, error=str(e))
        except ValueError as e:
            return SpawnBotResponse(success=False, error=str(e))
        except Exception as e:
            # Clean up if bot was added before the exception
            self._bots.pop(bot_id, None)
            self._logger.error("Failed to spawn bot: %s", e)
            return SpawnBotResponse(success=False, error=str(e))

    async def destroy_bot(self, bot_id: str) -> bool:
        """Stop and remove a bot.

        Args:
            bot_id: ID of the bot to destroy

        Returns:
            True if bot was found and destroyed, False if not found
        """
        entry = self._bots.pop(bot_id, None)
        if entry is None:
            return False

        await self._stop_client(entry)
        self._logger.info("Bot destroyed: %s", bot_id)
        return True

    def _drop_lost_bot(self, bot_id: str, reason: str) -> None:
        """Stop tracking a bot that has lost its game, and close what it holds."""
        entry = self._bots.pop(bot_id, None)
        if entry is None:
            return
        self._logger.info("Bot %s lost its game: %s", bot_id, reason)
        self._run_in_background(self._stop_client(entry))

    async def _stop_client(self, entry: _BotEntry) -> None:
        """Stop a bot's client. An error is logged only."""
        try:
            await entry.client.stop()
        except Exception as e:
            self._logger.warning("Error stopping bot %s: %s", entry.bot_id, e)

    def _run_in_background(self, work: Coroutine[Any, Any, None]) -> None:
        """Run work in a task that shutdown() waits for."""
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def get_bot(self, bot_id: str) -> BotInfo | None:
        """Get information about a specific bot.

        Args:
            bot_id: ID of the bot to look up

        Returns:
            BotInfo if found, None otherwise
        """
        entry = self._bots.get(bot_id)
        if entry is None:
            return None

        return BotInfo(
            bot_id=entry.bot_id,
            bot_type=entry.bot_config.bot_type,
            model_id=entry.model_id,
            player_name=entry.bot_config.player_name,
            room_code=entry.room_code,
            is_connected=entry.client.is_connected,
        )

    def list_bots(self) -> list[BotInfo]:
        """List all active bots.

        Returns:
            List of BotInfo for all tracked bots
        """
        result = []
        for bot_id in self._bots:
            bot_info = self.get_bot(bot_id)
            if bot_info is not None:
                result.append(bot_info)
        return result

    def list_models(self) -> list[ModelMetadata]:
        """List available trained models.

        Returns:
            List of ModelMetadata from the registry
        """
        if self._registry is None:
            return []
        return self._registry.list_models()

    async def await_pending_tasks(self) -> None:
        """Await completion of pending background tasks.

        This method allows callers to wait for background connection tasks to
        complete. Useful for testing or when you need to ensure bots are fully
        connected before proceeding.
        """
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        """Gracefully shut down all bots.

        Should be called when the service is stopping.
        """
        self._logger.info(
            "Shutting down BotManager with %d active bots", len(self._bots)
        )

        # Stop all bots concurrently
        bot_ids = list(self._bots.keys())
        tasks = [self.destroy_bot(bot_id) for bot_id in bot_ids]
        await asyncio.gather(*tasks, return_exceptions=True)

        # Wait for any pending background tasks to complete
        if self._tasks:
            self._logger.info("Waiting for %d background tasks", len(self._tasks))
            await asyncio.gather(*self._tasks, return_exceptions=True)

        self._logger.info("BotManager shutdown complete")

    def _generate_bot_id(self) -> str:
        """Generate a unique bot ID."""
        return f"bot_{uuid.uuid4().hex[:12]}"

    def _create_bot_client(
        self, bot_id: str, config: BotConfig
    ) -> tuple[WebSocketBotClient, str | None]:
        """Create a WebSocket bot client with appropriate runner.

        Args:
            bot_id: Unique bot identifier
            config: Bot configuration

        Returns:
            Tuple of (WebSocketBotClient, model_id or None)

        Raises:
            ModelNotFoundError: If neural network model not found
            ValueError: If invalid configuration
        """
        # Create WebSocket config
        ws_config = WebSocketBotClientConfig(
            http_url=self._http_url,
            ws_url=self._ws_url,
            player_name=config.player_name,
        )

        model_id = None

        if config.bot_type == "rule_based":
            # Create rule-based bot runner
            runner = RuleBasedBotRunner(
                client=None,
                config=LIVE_RULE_BASED_CONFIG,
            )
        else:  # neural_network
            # Load model from registry
            model, metadata = self._load_model(config)
            model_id = metadata.model_id

            # Create neural network bot runner
            runner = NeuralNetBotRunner(
                model=model,
                client=None,
                config=NeuralNetBotConfig(observation_config=self._observation_config),
            )

        client = WebSocketBotClient(
            runner=runner,
            config=ws_config,
            on_lost=partial(self._drop_lost_bot, bot_id),
        )
        return client, model_id

    def _load_model(self, config: BotConfig) -> tuple["PPO", ModelMetadata]:
        """Load an SB3 model trained on controls from the registry.

        The entry's metadata is checked before any weights are read.

        Args:
            config: Bot configuration with model_id or generation

        Returns:
            Tuple of (PPO, ModelMetadata)

        Raises:
            ModelNotFoundError: If model not found
            ValueError: If no registry, invalid config, a native model, or a
                model whose shapes differ from the observation and controls
        """
        if self._registry is None:
            raise ValueError("Neural network bot requires a ModelRegistry")

        if config.model_id:
            model_id = config.model_id
            metadata = self._registry.get_metadata(model_id)
        elif config.generation is not None:
            model_id = ModelRegistry.MODEL_ID_FORMAT.format(
                generation=config.generation
            )
            try:
                metadata = self._registry.get_metadata(model_id)
            except ModelNotFoundError:
                raise ModelNotFoundError(
                    f"No model found for generation {config.generation}"
                ) from None
        else:
            raise ValueError("Neural network bot requires model_id or generation")

        self._check_controls_format(metadata)
        return self._registry.get_sb3_model(model_id, device=self._device)

    def _check_controls_format(self, metadata: ModelMetadata) -> None:
        """Refuse a model stored in a format that predates the controls.

        Raises:
            ValueError: If the model is not an SB3 model
        """
        if metadata.format != ModelFormat.SB3:
            raise ValueError(
                f"Model '{metadata.model_id}' has format '{metadata.format}', "
                "which predates the controls format; neural network bots need "
                f"a '{ModelFormat.SB3}' model trained on controls"
            )

    async def _connect_bot(
        self,
        bot_id: str,
        client: WebSocketBotClient,
        request: SpawnBotRequest,
    ) -> None:
        """Connect bot in background with error handling.

        Args:
            bot_id: Unique bot identifier
            client: WebSocket bot client to connect
            request: Spawn request with room details
        """
        try:
            await client.start(request.room_code, request.room_password)
            self._logger.info("Bot %s connected to room %s", bot_id, request.room_code)
        except Exception as e:
            self._logger.error("Bot %s failed to connect: %s", bot_id, e)
            # Remove from tracking on failure
            self._bots.pop(bot_id, None)

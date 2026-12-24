"""Bot manager for coordinating bot lifecycle in the Bot Service.

This module provides the BotManager class that serves as the central coordinator
for bot lifecycle management. It loads the trained Stable-Baselines3 models of the
ModelRegistry once, tracks active bot instances, and handles spawning/destroying bot
connections.
"""

import asyncio
import logging
import uuid
from collections.abc import Coroutine
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from httpx import Response
from pydantic import BaseModel, Field, model_validator

from bot.bots.neural_net_bot import NeuralNetBotConfig, NeuralNetBotRunner
from bot.bots.rule_based_bot import (
    LIVE_RULE_BASED_CONFIG,
    RuleBasedBotConfig,
    RuleBasedBotRunner,
)
from bot.client import GameAPIError, GameConnectionError
from bot.observation.egocentric import EgocentricObservationConfig
from bot.service.difficulties import (
    DIFFICULTY_MARKS,
    RuleBasedEntry,
    load_difficulty_map,
)
from bot.service.websocket_bot import WebSocketBotClient, WebSocketBotClientConfig
from bot.training.registry import Difficulty, ModelMetadata, ModelRegistry

if TYPE_CHECKING:
    from stable_baselines3 import PPO

# How long a spawn may take before it answers that it failed. The backend waits 10 s
# for the answer (botServiceClient in http_handlers.go).
SPAWN_TIMEOUT_SEC = 8.0

# The most bots in one room, and in all.
MAX_BOTS_PER_ROOM = 4
MAX_BOTS = 50

# What the caller learns of an error whose text could hold internal addresses or paths.
SPAWN_FAILED_MESSAGE = "The bot could not be added"
NO_ANSWER_MESSAGE = "The game server did not answer"


class BotConfig(BaseModel):
    """Configuration for spawning a bot, by difficulty or by type.

    Attributes:
        difficulty: Difficulty whose bot of the difficulty map to spawn. Its mark is
            appended to player_name
        bot_type: Type of bot to spawn ("rule_based" or "neural_network"), as
            alternative to difficulty
        model_id: Model ID for neural network bots (e.g., "ppo_gen_005")
        generation: Generation number as alternative to model_id
        player_name: Display name for the bot in the game
    """

    difficulty: Difficulty | None = Field(
        default=None, description="Difficulty to play (alternative to bot_type)"
    )
    bot_type: Literal["rule_based", "neural_network"] | None = Field(
        default=None, description="Type of bot (alternative to difficulty)"
    )
    model_id: str | None = Field(
        default=None, description="Model ID for neural_network type"
    )
    generation: int | None = Field(
        default=None, description="Generation number (alternative to model_id)"
    )
    player_name: str = Field(default="Bot", description="Display name for the bot")

    @model_validator(mode="after")
    def validate_bot_config(self) -> "BotConfig":
        """Validate that the configuration fits its difficulty or bot type."""
        if (self.difficulty is None) == (self.bot_type is None):
            raise ValueError("Exactly one of difficulty and bot_type is required")
        if self.difficulty is not None:
            if self.model_id is not None or self.generation is not None:
                raise ValueError(
                    "A difficulty cannot be combined with model_id or generation"
                )
        elif self.bot_type == "rule_based":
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
        success: Whether the bot has joined the room
        bot_id: Unique identifier for the spawned bot (if success)
        error: Why the bot was not added, in words the caller may see (if not success)
        status_code: HTTP status of the answer. Not part of its body.
        retry_after: Retry-After header of a refused join. Not part of the body.
    """

    success: bool
    bot_id: str | None = None
    error: str | None = None
    status_code: int = Field(default=200, exclude=True)
    retry_after: str | None = Field(default=None, exclude=True)


class BotInfo(BaseModel):
    """Information about an active bot.

    Attributes:
        bot_id: Unique identifier for the bot
        bot_type: Type of bot ("rule_based" or "neural_network")
        model_id: Model ID if neural network bot
        difficulty: Difficulty the bot was spawned with, None if by type
        player_name: Display name of the bot, with the mark of its difficulty
        room_code: Room the bot is in
        is_connected: Whether the bot is currently connected
    """

    bot_id: str
    bot_type: str
    model_id: str | None = None
    difficulty: Difficulty | None = None
    player_name: str
    room_code: str
    is_connected: bool


class _ModelRefusedError(ValueError):
    """A neural network bot cannot get its model, for a reason the caller may see."""


@dataclass(frozen=True)
class _BotSpec:
    """What a bot is, whether it was asked for by difficulty or by type."""

    bot_type: str
    player_name: str
    model_id: str | None = None
    generation: int | None = None
    difficulty: Difficulty | None = None
    # Set for every rule-based bot
    rule_based_config: RuleBasedBotConfig | None = None


class _BotEntry:
    """Internal tracking entry for a bot that is starting or has joined."""

    def __init__(self, bot_id: str, spec: _BotSpec, room_code: str) -> None:
        self.bot_id = bot_id
        self.spec = spec
        self.room_code = room_code
        # The start of the bot, done or not. None only until spawn_bot() begins it
        self.start: asyncio.Task[None] | None = None
        # Both are set by the start
        self.client: WebSocketBotClient | None = None
        self.model_id: str | None = None
        # Whether the bot has joined. Until then nobody is told of it
        self.joined = False


class BotManager:
    """Manages bot lifecycle for the Bot Service.

    Tracks active bots and coordinates spawning/destroying bot connections. Loads
    every model of the registry when it is created, and all bots of a model share it.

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
        difficulty_map_path: Path | None = None,
        max_bots_per_room: int = MAX_BOTS_PER_ROOM,
        max_bots: int = MAX_BOTS,
    ) -> None:
        """Initialize the BotManager.

        Args:
            registry: ModelRegistry for loading trained models (None if no ML models)
            http_url: Base URL for game server REST API
            ws_url: WebSocket URL for game server
            default_device: Device for neural network inference ("cpu" or "cuda")
            difficulty_map_path: File of the difficulty map. The built-in map is used
                if it is None or there is no such file
            max_bots_per_room: The most bots in one room
            max_bots: The most bots in all rooms together

        Raises:
            DifficultyMapError: If the file of the difficulty map is not valid, or
                names a model that did not load
        """
        self._http_url = http_url
        self._ws_url = ws_url
        self._observation_config = EgocentricObservationConfig()
        self._max_bots_per_room = max_bots_per_room
        self._max_bots = max_bots
        # The bots that are starting and those that have joined. Each holds a place in
        # the limits
        self._bots: dict[str, _BotEntry] = {}
        self._tasks: set[asyncio.Task] = set()
        self._logger = logging.getLogger(__name__)
        self._models = (
            {} if registry is None else self._load_models(registry, default_device)
        )
        self._difficulties = load_difficulty_map(
            difficulty_map_path, self._models
        ).entries()

    async def spawn_bot(
        self, request: SpawnBotRequest, forwarded_for: str | None = None
    ) -> SpawnBotResponse:
        """Spawn a bot to join a game room.

        Returns once the bot has joined or was refused, and after SPAWN_TIMEOUT_SEC
        at the latest. What a failed spawn leaves behind is closed afterwards.

        Args:
            request: Spawn request with room info and bot config
            forwarded_for: X-Forwarded-For header for the bot's join. It holds an
                address, so it must not be logged

        Returns:
            SpawnBotResponse with the bot_id, or with the error and its HTTP status
        """
        entry = _BotEntry(
            self._generate_bot_id(),
            self._resolve(request.bot_config),
            request.room_code,
        )
        # No await from the check of the limits to the taking of the place, so spawns at
        # the same moment cannot pass them
        if refusal := self._check_limits(entry):
            return refusal
        self._bots[entry.bot_id] = entry
        entry.start = self._run_in_background(
            self._start_bot(entry, request, forwarded_for)
        )
        try:
            await asyncio.wait({entry.start}, timeout=SPAWN_TIMEOUT_SEC)
            return self._spawn_result(entry, entry.start)
        finally:
            if not entry.joined:
                self._bots.pop(entry.bot_id, None)
                self._run_in_background(self._close(entry))

    def _check_limits(self, entry: _BotEntry) -> SpawnBotResponse | None:
        """Return the refusal of one more bot, or None if there is a place for it."""
        in_room = sum(_in_room(e, entry.room_code) for e in self._bots.values())
        if in_room >= self._max_bots_per_room:
            return self._refuse(entry, 409, "This game has the most bots it can have")
        if len(self._bots) >= self._max_bots:
            return self._refuse(
                entry, 503, "No more bots are available, try again later"
            )
        return None

    async def _start_bot(
        self, entry: _BotEntry, request: SpawnBotRequest, forwarded_for: str | None
    ) -> None:
        """Create a bot's client and join the room with it."""
        entry.client, entry.model_id = self._create_bot_client(
            entry.bot_id, entry.spec, forwarded_for
        )
        await entry.client.start(request.room_code, request.room_password)

    def _spawn_result(
        self, entry: _BotEntry, start: asyncio.Task[None]
    ) -> SpawnBotResponse:
        """Return the answer to a spawn whose start has ended or taken too long."""
        if not start.done():
            return self._refuse(entry, 504, NO_ANSWER_MESSAGE)
        if start.cancelled():
            # By shutdown()
            return self._refuse(entry, 500, SPAWN_FAILED_MESSAGE)

        match start.exception():
            case None if entry.bot_id in self._bots:
                entry.joined = True
                # To the end, so that the bots are listed in the order they joined,
                # not in the order their spawns started
                self._bots[entry.bot_id] = self._bots.pop(entry.bot_id)
                self._logger.info(
                    "Bot spawned: %s (%s) in room %s",
                    entry.bot_id,
                    entry.spec.bot_type,
                    entry.room_code,
                )
                return SpawnBotResponse(success=True, bot_id=entry.bot_id)
            case None:
                # It lost its game as soon as it had joined
                return self._refuse(entry, 500, SPAWN_FAILED_MESSAGE)
            case _ModelRefusedError() as error:
                return self._refuse(entry, 400, str(error))
            case GameAPIError(status_code=int(status), response=Response() as answer):
                return self._refuse(
                    entry,
                    status,
                    _error_text(answer) or SPAWN_FAILED_MESSAGE,
                    answer.headers.get("Retry-After"),
                )
            case GameConnectionError():
                return self._refuse(entry, 504, NO_ANSWER_MESSAGE)
            case error:
                self._logger.error("Bot %s failed", entry.bot_id, exc_info=error)
                return self._refuse(entry, 500, SPAWN_FAILED_MESSAGE)

    def _refuse(
        self,
        entry: _BotEntry,
        status_code: int,
        error: str,
        retry_after: str | None = None,
    ) -> SpawnBotResponse:
        """Return the answer to a spawn that failed."""
        self._logger.info(
            "Bot %s not added to room %s: %d %s",
            entry.bot_id,
            entry.room_code,
            status_code,
            error,
        )
        return SpawnBotResponse(
            success=False,
            error=error,
            status_code=status_code,
            retry_after=retry_after,
        )

    async def destroy_bot(self, bot_id: str, room_code: str | None = None) -> bool:
        """Stop and remove a bot.

        Args:
            bot_id: ID of the bot to destroy
            room_code: The room the bot must be in, in any case; None for any room

        Returns:
            True if bot was found and destroyed, False if not found, also if it is
            in another room
        """
        entry = self._bots.get(bot_id)
        if entry is None or not entry.joined or not _in_room(entry, room_code):
            return False
        del self._bots[bot_id]

        await self._close(entry)
        self._logger.info("Bot destroyed: %s", bot_id)
        return True

    def _drop_lost_bot(self, bot_id: str, reason: str) -> None:
        """Stop tracking a bot that has lost its game, and close what it holds."""
        entry = self._bots.pop(bot_id, None)
        if entry is None:
            return
        self._logger.info("Bot %s lost its game: %s", bot_id, reason)
        self._run_in_background(self._close(entry))

    async def _close(self, entry: _BotEntry) -> None:
        """End a bot's start if it goes on, and close what the bot holds.

        An error is logged only.
        """
        if entry.start is not None:
            entry.start.cancel()
            await asyncio.gather(entry.start, return_exceptions=True)
        if entry.client is None:
            return
        try:
            await entry.client.stop()
        except Exception as e:
            self._logger.warning("Error stopping bot %s: %s", entry.bot_id, e)

    def _run_in_background(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Run work in a task that shutdown() waits for."""
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def get_bot(self, bot_id: str) -> BotInfo | None:
        """Get information about a specific bot.

        Args:
            bot_id: ID of the bot to look up

        Returns:
            BotInfo if found, None otherwise. A bot that has not joined yet is not
            found.
        """
        entry = self._bots.get(bot_id)
        if entry is None or not entry.joined or entry.client is None:
            return None

        return BotInfo(
            bot_id=entry.bot_id,
            bot_type=entry.spec.bot_type,
            model_id=entry.model_id,
            difficulty=entry.spec.difficulty,
            player_name=entry.spec.player_name,
            room_code=entry.room_code,
            is_connected=entry.client.is_connected,
        )

    def list_bots(self, room_code: str | None = None) -> list[BotInfo]:
        """List the active bots, in the order they joined.

        Args:
            room_code: Only the bots of this room, in any case; None for all rooms

        Returns:
            List of BotInfo for the bots that have joined
        """
        result = []
        for bot_id, entry in self._bots.items():
            if not _in_room(entry, room_code):
                continue
            bot_info = self.get_bot(bot_id)
            if bot_info is not None:
                result.append(bot_info)
        return result

    def list_models(self) -> list[ModelMetadata]:
        """List the models that loaded.

        Returns:
            List of ModelMetadata, sorted by generation
        """
        return [metadata for _, metadata in self._models.values()]

    async def await_pending_tasks(self) -> None:
        """Await completion of pending background tasks.

        These are the starts of bots, and the closing of what failed spawns and lost
        bots leave behind. Useful for testing.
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

        # Stop all bots concurrently, also those that are starting
        entries = list(self._bots.values())
        self._bots.clear()
        await asyncio.gather(*(self._close(entry) for entry in entries))

        # Wait for any pending background tasks to complete
        if self._tasks:
            self._logger.info("Waiting for %d background tasks", len(self._tasks))
            await asyncio.gather(*self._tasks, return_exceptions=True)

        self._logger.info("BotManager shutdown complete")

    def _generate_bot_id(self) -> str:
        """Generate a unique bot ID."""
        return f"bot_{uuid.uuid4().hex[:12]}"

    def _resolve(self, config: BotConfig) -> _BotSpec:
        """Return the bot that a configuration asks for, from the difficulty map if by
        difficulty."""
        if config.difficulty is None:
            assert config.bot_type is not None  # noqa: S101  BotConfig validates it
            return _BotSpec(
                bot_type=config.bot_type,
                player_name=config.player_name,
                model_id=config.model_id,
                generation=config.generation,
                rule_based_config=LIVE_RULE_BASED_CONFIG,
            )
        entry = self._difficulties[config.difficulty]
        player_name = config.player_name + DIFFICULTY_MARKS[config.difficulty]
        if isinstance(entry, RuleBasedEntry):
            return _BotSpec(
                bot_type=entry.bot_type,
                player_name=player_name,
                difficulty=config.difficulty,
                rule_based_config=entry.rule_based.to_config(),
            )
        return _BotSpec(
            bot_type=entry.bot_type,
            player_name=player_name,
            model_id=entry.model_id,
            difficulty=config.difficulty,
        )

    def _create_bot_client(
        self, bot_id: str, spec: _BotSpec, forwarded_for: str | None
    ) -> tuple[WebSocketBotClient, str | None]:
        """Create a WebSocket bot client with appropriate runner.

        Args:
            bot_id: Unique bot identifier
            spec: The bot to create
            forwarded_for: X-Forwarded-For header for the bot's join

        Returns:
            Tuple of (WebSocketBotClient, model_id or None)

        Raises:
            _ModelRefusedError: If there is no such model
        """
        # Create WebSocket config
        ws_config = WebSocketBotClientConfig(
            http_url=self._http_url,
            ws_url=self._ws_url,
            player_name=spec.player_name,
            forwarded_for=forwarded_for,
        )

        model_id = None

        if spec.bot_type == "rule_based":
            # Create rule-based bot runner
            runner = RuleBasedBotRunner(
                client=None,
                config=spec.rule_based_config,
            )
        else:  # neural_network
            model, metadata = self._find_model(spec)
            model_id = metadata.model_id

            # It decides at the cadence its model was trained at
            runner = NeuralNetBotRunner(
                model=model,
                client=None,
                config=NeuralNetBotConfig(
                    observation_config=self._observation_config,
                    decision_interval_ms=metadata.decision_interval_ms,
                ),
            )

        client = WebSocketBotClient(
            runner=runner,
            config=ws_config,
            on_lost=partial(self._drop_lost_bot, bot_id),
        )
        return client, model_id

    def _load_models(
        self, registry: ModelRegistry, device: str
    ) -> dict[str, tuple["PPO", ModelMetadata]]:
        """Load the registry's models, leaving out those that bots cannot play.

        Returns:
            The models and their metadata by model ID, sorted by generation
        """
        models = {}
        for metadata in registry.list_models():
            model_id = metadata.model_id
            try:
                models[model_id] = registry.get_sb3_model(model_id, device=device)
            except Exception as e:
                # The text of an error can have several lines
                reason = " ".join(str(e).split())
                self._logger.warning(
                    "Model %s left out: %s: %s", model_id, type(e).__name__, reason
                )
        self._logger.info("Models loaded: %s", ", ".join(models) or "none")
        return models

    def _find_model(self, spec: _BotSpec) -> tuple["PPO", ModelMetadata]:
        """Return the model that a neural network bot names.

        Raises:
            _ModelRefusedError: If it is not among the loaded ones
        """
        if spec.model_id:
            if spec.model_id in self._models:
                return self._models[spec.model_id]
            raise _ModelRefusedError(f"Model '{spec.model_id}' is not available")
        for model, metadata in self._models.values():
            if metadata.generation == spec.generation:
                return model, metadata
        raise _ModelRefusedError(
            f"No model of generation {spec.generation} is available"
        )


def _in_room(entry: _BotEntry, room_code: str | None) -> bool:
    """Return whether a bot is in a room, or True if room_code is None.

    The game server finds a room by its code in any case.
    """
    return room_code is None or entry.room_code.upper() == room_code.upper()


def _error_text(answer: Response) -> str | None:
    """Return the error text in an answer of the game server, or None without one."""
    try:
        body = answer.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, str) else None

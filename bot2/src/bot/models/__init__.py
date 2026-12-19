"""Pydantic models for the bot game client.

This package provides type-safe data validation and serialization for all interactions
between the Python bot and the Go game server.

Usage:
    from bot.models import GameState, PlayerState, GameUpdate
    from bot.models import CreateGameRequest, JoinGameResponse
    from bot.models import GAME_CONSTANTS, ObjectTypes
"""

# Base models
# HTTP API models
from bot.models.api import (
    BotAction,
    BotActionRequest,
    BotActionResponse,
    CreateGameRequest,
    CreateGameResponse,
    GetGameStateResponse,
    GetMapsResponse,
    GetRoomStatsResponse,
    JoinGameRequest,
    JoinGameResponse,
    MapInfo,
    PlayerStatsDTO,
    ResetGameRequest,
    ResetGameResponse,
)
from bot.models.base import BaseObjectState, Point

# Constants
from bot.models.constants import (
    ARROW_ITEM_KINDS,
    DEFAULT_TICKS_PER_STEP,
    GAME_CONSTANTS,
    ITEM_KINDS,
    MAX_TICKS_PER_STEP,
    TICK_MS,
    GameConstants,
    ObjectTypes,
    StateKeys,
)

# Game object models
from bot.models.game_objects import (
    ArrowState,
    BlockState,
    BulletState,
    CrumbleState,
    ItemState,
    PlayerState,
    TileState,
)

# Game state models
from bot.models.game_state import (
    GameState,
    GameUpdate,
    GameUpdateEvent,
    LavaInfo,
    MatchUpdate,
    RoomSettingsUpdate,
)

# The room settings of a training run
from bot.models.room_settings import RoomSettings

# The scenarios a run's rooms draw
from bot.models.scenarios import (
    Scenario,
    ScenarioDeck,
    ScenarioSettings,
    ScenarioSpec,
)

# WebSocket models
from bot.models.websocket import (
    ClientStateRequest,
    CreateGameWSRequest,
    CreateGameWSResponse,
    ErrorMessage,
    ExitGameRequest,
    ExitGameResponse,
    JoinGameWSRequest,
    JoinGameWSResponse,
    KeyStatusRequest,
    MessageTypes,
    PlayerClickRequest,
    RejoinGameRequest,
    RejoinGameResponse,
    SpectatorUpdate,
    WebSocketMessage,
)

__all__ = [
    # Base
    "Point",
    "BaseObjectState",
    # Game Objects
    "PlayerState",
    "ArrowState",
    "BlockState",
    "BulletState",
    "ItemState",
    "TileState",
    "CrumbleState",
    # Game State
    "GameUpdateEvent",
    "GameUpdate",
    "GameState",
    "LavaInfo",
    "MatchUpdate",
    "RoomSettingsUpdate",
    "RoomSettings",
    "Scenario",
    "ScenarioDeck",
    "ScenarioSettings",
    "ScenarioSpec",
    # HTTP API
    "MapInfo",
    "GetMapsResponse",
    "CreateGameRequest",
    "CreateGameResponse",
    "JoinGameRequest",
    "JoinGameResponse",
    "PlayerStatsDTO",
    "GetRoomStatsResponse",
    "GetGameStateResponse",
    "ResetGameRequest",
    "ResetGameResponse",
    "BotAction",
    "BotActionRequest",
    "BotActionResponse",
    # WebSocket
    "WebSocketMessage",
    "KeyStatusRequest",
    "PlayerClickRequest",
    "ClientStateRequest",
    "RejoinGameRequest",
    "RejoinGameResponse",
    "ExitGameRequest",
    "ExitGameResponse",
    "CreateGameWSRequest",
    "CreateGameWSResponse",
    "JoinGameWSRequest",
    "JoinGameWSResponse",
    "ErrorMessage",
    "SpectatorUpdate",
    "MessageTypes",
    # Constants
    "GameConstants",
    "GAME_CONSTANTS",
    "TICK_MS",
    "DEFAULT_TICKS_PER_STEP",
    "MAX_TICKS_PER_STEP",
    "ITEM_KINDS",
    "ARROW_ITEM_KINDS",
    "ObjectTypes",
    "StateKeys",
]

"""Game state container models.

This module contains models for game state updates and the overall game state container.
"""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bot.models.game_objects import (
    ArrowState,
    BlockState,
    BulletState,
    CrumbleState,
    ItemState,
    PlayerState,
    TileState,
)


class GameUpdateEvent(BaseModel):
    """Represents an event within a game update."""

    model_config = ConfigDict(populate_by_name=True)

    type: str
    data: dict[str, Any] = Field(default_factory=dict)


class LavaInfo(BaseModel):
    """When and where the lava of sudden death rises.

    Maps to Go `types.LavaInfo`. Its surface moves evenly from `from_y` at
    `start_ms` to `to_y` at `end_ms`, sim times in the unit of `simTimeMs`, and stays
    at `to_y` after that.
    """

    model_config = ConfigDict(populate_by_name=True)

    start_ms: float = Field(alias="startMs")
    end_ms: float = Field(alias="endMs")
    from_y: float = Field(alias="fromY")
    to_y: float = Field(alias="toY")

    def risen(self, now_ms: float) -> bool:
        """Whether the lava has begun to rise at a sim time."""
        return now_ms >= self.start_ms

    def surface_y(self, now_ms: float) -> float:
        """The y of the surface at a sim time; `from_y` before it rises."""
        if now_ms <= self.start_ms:
            return self.from_y
        if now_ms >= self.end_ms:
            return self.to_y
        progress = (now_ms - self.start_ms) / (self.end_ms - self.start_ms)
        return self.from_y + (self.to_y - self.from_y) * progress


class MatchUpdate(BaseModel):
    """The part of an update's `match` that bots read: the lava, while it is on."""

    model_config = ConfigDict(populate_by_name=True)

    lava: LavaInfo | None = None


class RoomSettingsUpdate(BaseModel):
    """The part of an update's `settings` that bots read.

    `disabledFeatures` is left out when every feature is on.
    """

    model_config = ConfigDict(populate_by_name=True)

    disabled_features: list[str] = Field(default_factory=list, alias="disabledFeatures")

    @field_validator("disabled_features", mode="before")
    @classmethod
    def features_null_to_empty(cls, v: list[str] | None) -> list[str]:
        """Read null as every feature on."""
        return v if v is not None else []


class GameUpdate(BaseModel):
    """Represents a game state update from WebSocket.

    Maps to Go `types.GameUpdate`.
    """

    model_config = ConfigDict(populate_by_name=True)

    full_update: bool = Field(alias="fullUpdate")
    # Grows with each update of a room, so that of two updates the newer is known. None
    # for an update that the server did not number, as one built from GET /state
    seq: int | None = None
    object_states: dict[str, dict[str, Any] | None] = Field(alias="objectStates")
    sim_time_ms: int | None = Field(default=None, alias="simTimeMs")
    events: list[GameUpdateEvent] = Field(default_factory=list)
    training_complete: bool = Field(default=False, alias="trainingComplete")
    # The room effects acting, kind -> the sim time in ms at which each ends. Left
    # out when none acts
    room_effects: dict[str, float] = Field(default_factory=dict, alias="roomEffects")
    # Every update of a match room has it; other rooms' have none
    match: MatchUpdate | None = None
    # Full updates of rooms that are not training rooms have them
    settings: RoomSettingsUpdate | None = None

    @field_validator("room_effects", mode="before")
    @classmethod
    def room_effects_null_to_empty(cls, v: dict[str, float] | None) -> dict:
        """Read null as no room effect."""
        return v if v is not None else {}

    @field_validator("events", mode="before")
    @classmethod
    def events_null_to_empty(cls, v: list[GameUpdateEvent] | None) -> list:
        """Convert null events to empty list (server may send null)."""
        return v if v is not None else []


class GameState(BaseModel):
    """High-level container for parsed game state.

    This model provides typed access to all game objects organized by type.
    Use the `from_update` class method to parse a GameUpdate into this typed structure.

    `sim_time_ms` is the room's sim clock when the server read the state, the time
    base of the players' shot and cooldown times. It can be apart from any wall
    clock. It is None for a state built without it, as the stepped training
    environment's are.

    `items`, `jump_pads`, `spikes` and `crumbles` hold those objects by ID. A
    crumbling platform that is not gone is in `blocks` too. `room_effects` maps each
    acting room effect to the sim time in ms at which it ends, `lava` is the lava of
    sudden death while a round has it, and `disabled_features` names the optional
    features that the room's settings turn off.
    """

    model_config = ConfigDict(populate_by_name=True)

    players: dict[str, PlayerState] = Field(default_factory=dict)
    arrows: dict[str, ArrowState] = Field(default_factory=dict)
    blocks: dict[str, BlockState] = Field(default_factory=dict)
    bullets: dict[str, BulletState] = Field(default_factory=dict)
    items: dict[str, ItemState] = Field(default_factory=dict)
    jump_pads: dict[str, TileState] = Field(default_factory=dict)
    spikes: dict[str, TileState] = Field(default_factory=dict)
    crumbles: dict[str, CrumbleState] = Field(default_factory=dict)
    room_effects: dict[str, float] = Field(default_factory=dict)
    lava: LavaInfo | None = Field(default=None)
    disabled_features: list[str] = Field(default_factory=list)
    canvas_size_x: int = Field(default=800)
    canvas_size_y: int = Field(default=800)
    is_game_over: bool = Field(default=False)
    sim_time_ms: int | None = Field(default=None)

    # Object type constants matching Go server
    OBJECT_TYPE_PLAYER: ClassVar[str] = "player"
    OBJECT_TYPE_ARROW: ClassVar[str] = "arrow"
    OBJECT_TYPE_BLOCK: ClassVar[str] = "block"
    OBJECT_TYPE_BULLET: ClassVar[str] = "bullet"
    OBJECT_TYPE_ITEM: ClassVar[str] = "item"
    OBJECT_TYPE_JUMP_PAD: ClassVar[str] = "jump_pad"
    OBJECT_TYPE_SPIKES: ClassVar[str] = "spikes"
    # A crumbling platform: a block while it is there, and nothing while it is gone
    OBJECT_TYPE_CRUMBLE: ClassVar[str] = "crumble"

    @classmethod
    def from_update(
        cls,
        update: GameUpdate,
        existing_state: "GameState | None" = None,
        canvas_size_x: int = 800,
        canvas_size_y: int = 800,
    ) -> "GameState":
        """Parse a GameUpdate into a typed GameState.

        Args:
            update: The GameUpdate message from the server.
            existing_state: Optional existing state to merge with (for incremental updates).
            canvas_size_x: Canvas width in pixels.
            canvas_size_y: Canvas height in pixels.

        Returns:
            A new GameState with parsed and typed objects.

        The room effects and the lava are those of the update, which leaves them out
        when there are none. The disabled features are those of the update's
        settings, or the existing state's when the update has no settings.
        """
        # Start with existing state or empty collections
        if existing_state and not update.full_update:
            players = dict(existing_state.players)
            arrows = dict(existing_state.arrows)
            blocks = dict(existing_state.blocks)
            bullets = dict(existing_state.bullets)
            items = dict(existing_state.items)
            jump_pads = dict(existing_state.jump_pads)
            spikes = dict(existing_state.spikes)
            crumbles = dict(existing_state.crumbles)
            canvas_size_x = existing_state.canvas_size_x
            canvas_size_y = existing_state.canvas_size_y
        else:
            players = {}
            arrows = {}
            blocks = {}
            bullets = {}
            items = {}
            jump_pads = {}
            spikes = {}
            crumbles = {}
        collections: tuple[dict[str, Any], ...] = (
            players,
            arrows,
            blocks,
            bullets,
            items,
            jump_pads,
            spikes,
            crumbles,
        )

        # Process object states
        for object_id, state in update.object_states.items():
            # None value means object was destroyed
            if state is None:
                for collection in collections:
                    collection.pop(object_id, None)
                continue

            object_type = state.get("objectType")
            if object_type == cls.OBJECT_TYPE_PLAYER:
                players[object_id] = PlayerState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_ARROW:
                arrows[object_id] = ArrowState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_BLOCK:
                blocks[object_id] = BlockState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_CRUMBLE:
                crumbles[object_id] = CrumbleState.model_validate(state)
                if state.get("gone"):
                    blocks.pop(object_id, None)
                else:
                    blocks[object_id] = BlockState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_BULLET:
                bullets[object_id] = BulletState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_ITEM:
                # A taken item is marked destroyed, and is no longer in the room
                if state.get("d"):
                    items.pop(object_id, None)
                else:
                    items[object_id] = ItemState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_JUMP_PAD:
                jump_pads[object_id] = TileState.model_validate(state)
            elif object_type == cls.OBJECT_TYPE_SPIKES:
                spikes[object_id] = TileState.model_validate(state)

        if update.settings is not None:
            disabled_features = list(update.settings.disabled_features)
        elif existing_state is not None:
            disabled_features = list(existing_state.disabled_features)
        else:
            disabled_features = []

        return cls(
            players=players,
            arrows=arrows,
            blocks=blocks,
            bullets=bullets,
            items=items,
            jump_pads=jump_pads,
            spikes=spikes,
            crumbles=crumbles,
            room_effects=dict(update.room_effects),
            lava=update.match.lava if update.match is not None else None,
            disabled_features=disabled_features,
            canvas_size_x=canvas_size_x,
            canvas_size_y=canvas_size_y,
            is_game_over=update.training_complete,
            sim_time_ms=update.sim_time_ms,
        )

    def require_sim_time_ms(self) -> int:
        """The sim time of a state that must have one.

        Raises:
            ValueError: If the state has no sim time
        """
        if self.sim_time_ms is None:
            raise ValueError("The game state has no sim time (simTimeMs)")
        return self.sim_time_ms

    def get_player_by_name(self, name: str) -> PlayerState | None:
        """Find a player by their name."""
        for player in self.players.values():
            if player.name == name:
                return player
        return None

    def get_living_players(self) -> list[PlayerState]:
        """Get all players that are not dead."""
        return [p for p in self.players.values() if not p.dead]

    def get_active_arrows(self) -> list[ArrowState]:
        """Get all arrows that are not destroyed."""
        return [a for a in self.arrows.values() if not a.destroyed]

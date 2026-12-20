"""Game object state models.

This module contains Pydantic models for individual game objects:
- PlayerState: Player character state
- ArrowState: Arrow projectile state
- BlockState: Static block/platform state
- BulletState: Bullet projectile state
- ItemState: An item that lies in the room
- TileState: A jump pad or spikes
- CrumbleState: A crumbling platform
"""

from functools import cached_property
from typing import Any

from pydantic import ConfigDict, Field, field_validator

from bot.models.base import BaseObjectState, Point
from bot.models.constants import GAME_CONSTANTS


class PlayerState(BaseObjectState):
    """Represents player game object state.

    Maps to Go `PlayerGameObject`.
    """

    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(alias="name")
    x: float = Field(alias="x")
    y: float = Field(alias="y")
    dx: float = Field(alias="dx")  # X velocity
    dy: float = Field(alias="dy")  # Y velocity
    direction: float = Field(alias="dir")  # Direction in radians (0=right)
    radius: float = Field(alias="rad")
    health: int = Field(alias="h")
    dead: bool = Field(alias="dead")
    shooting: bool = Field(alias="sht")
    shooting_start_time: float | None = Field(default=None, alias="shts")
    shot_cooldown_until: float | None = Field(default=None, alias="shcd")
    dashing: bool = Field(default=False, alias="dsh")
    dash_cooldown_until: float | None = Field(default=None, alias="dcd")
    catching: bool = Field(default=False, alias="cth")  # Catch window open
    catch_cooldown_until: float | None = Field(default=None, alias="ccd")
    jump_count: int = Field(alias="jc")  # Air moves used; a wall jump sets it to 1
    arrow_count: int = Field(alias="ac")
    # The player's team, 1 or 2, in a match with teams; None in other rooms
    team: int | None = Field(default=None, alias="team")
    # The kind of the arrow item in the player's slot, or "" for none
    item: str = Field(default="", alias="itm")
    # The player items acting on the player: kind -> the sim time in ms at which it
    # ends, or 0 for one without an end (a shield)
    effects: dict[str, float] = Field(default_factory=dict, alias="fx")
    # Whether this is the hidden state of a cloaked player, at its last shimmer
    cloaked: bool = Field(default=False, alias="clk")

    @field_validator("item", mode="before")
    @classmethod
    def item_null_to_empty(cls, v: str | None) -> str:
        """Read a null item as none."""
        return v if v is not None else ""

    @field_validator("effects", mode="before")
    @classmethod
    def effects_null_to_empty(cls, v: dict[str, Any] | None) -> dict[str, Any]:
        """Read null effects as none (the server may send null)."""
        return v if v is not None else {}

    @property
    def committed(self) -> bool:
        """Whether the last air move is used.

        Such a player cannot steer until it lands, kicks off a wall or falls
        through the whole room.
        """
        return self.jump_count >= GAME_CONSTANTS.PLAYER_MAX_JUMPS


class ArrowState(BaseObjectState):
    """Represents arrow projectile state.

    Maps to Go `ArrowGameObject`.
    """

    model_config = ConfigDict(populate_by_name=True)

    x: float = Field(alias="x")
    y: float = Field(alias="y")
    dx: float = Field(alias="dx")
    dy: float = Field(alias="dy")
    direction: float | None = Field(default=None, alias="dir")
    grounded: bool = Field(alias="ag")
    destroyed: bool = Field(default=False, alias="d")
    destroyed_at_x: float | None = Field(default=None, alias="dAtX")
    destroyed_at_y: float | None = Field(default=None, alias="dAtY")
    owner_id: str | None = Field(default=None, alias="own")
    # The arrow item whose power the arrow has, or "" for an ordinary arrow
    kind: str = Field(default="", alias="kind")
    # Whether it is a mine that a player sets off by coming near
    armed: bool = Field(default=False, alias="arm")
    # The reach in px of the black hole it is while that is open, otherwise 0
    reach: float = Field(default=0.0, alias="rch")
    # How often a bouncy arrow has bounced
    bounces: int = Field(default=0, alias="bnc")

    @field_validator("kind", mode="before")
    @classmethod
    def kind_null_to_empty(cls, v: str | None) -> str:
        """Read a null kind as an ordinary arrow."""
        return v if v is not None else ""


class BlockState(BaseObjectState):
    """Represents static block/platform.

    Maps to Go `BlockGameObject`.
    """

    model_config = ConfigDict(populate_by_name=True)

    points: list[Point] = Field(alias="pts")

    @cached_property
    def center(self) -> tuple[float, float]:
        """Calculate the center point of the block.

        Returns:
            Tuple of (center_x, center_y) in pixels
        """
        if not self.points:
            return (0.0, 0.0)
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)

    @cached_property
    def bounds(self) -> tuple[float, float, float, float]:
        """Get the bounding box of the block.

        Returns:
            Tuple of (min_x, min_y, max_x, max_y) in pixels
        """
        if not self.points:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))


class BulletState(BaseObjectState):
    """Represents bullet projectile state.

    The game server makes no bullets, so no update carries one. The class stays
    because `GameState.bullets` holds it and `GameState.from_update` still files
    objects of type "bullet" there: both are part of the public `GameState`
    model.
    """

    model_config = ConfigDict(populate_by_name=True)

    x: float = Field(alias="x")
    y: float = Field(alias="y")
    dx: float = Field(alias="dx")  # Normalized X direction
    dy: float = Field(alias="dy")  # Normalized Y direction
    destroyed: bool = Field(default=False, alias="d")


class ItemState(BaseObjectState):
    """An item that lies in the room until a player takes it.

    Maps to Go `ItemGameObject`.
    """

    model_config = ConfigDict(populate_by_name=True)

    x: float = Field(alias="x")
    y: float = Field(alias="y")
    radius: float = Field(default=GAME_CONSTANTS.ITEM_RADIUS_PX, alias="rad")
    kind: str = Field(alias="kind")
    destroyed: bool = Field(default=False, alias="d")


class TileState(BaseObjectState):
    """A map cell that acts on a player who touches it: a jump pad or spikes.

    Maps to Go `TileGameObject`. It is not solid, and never changes.
    """

    model_config = ConfigDict(populate_by_name=True)

    x: float = Field(alias="x")  # The cell's left edge
    y: float = Field(alias="y")  # The cell's top edge
    width: float = Field(alias="w")
    height: float = Field(alias="h")


class CrumbleState(BaseObjectState):
    """A crumbling platform.

    Maps to Go `CrumbleGameObject`. It is solid like a block until it is gone.
    """

    model_config = ConfigDict(populate_by_name=True)

    points: list[Point] = Field(alias="pts")
    gone: bool = Field(default=False, alias="gone")
    # The sim time in ms at which it goes, or 0 while nobody has set it off
    goes_ms: int = Field(default=0, alias="goesMs")

    @property
    def set_off(self) -> bool:
        """Whether a player has set it off and it has not gone yet."""
        return self.goes_ms != 0 and not self.gone

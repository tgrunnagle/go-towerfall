"""Game object state models.

This module contains Pydantic models for individual game objects:
- PlayerState: Player character state
- ArrowState: Arrow projectile state
- BlockState: Static block/platform state
- BulletState: Bullet projectile state
"""

from functools import cached_property

from pydantic import ConfigDict, Field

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

    Maps to Go `BulletGameObject`.
    """

    model_config = ConfigDict(populate_by_name=True)

    x: float = Field(alias="x")
    y: float = Field(alias="y")
    dx: float = Field(alias="dx")  # Normalized X direction
    dy: float = Field(alias="dy")  # Normalized Y direction
    destroyed: bool = Field(default=False, alias="d")

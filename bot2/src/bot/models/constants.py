"""Game constants matching Go server values.

This module contains physics and game constants that match the Go server implementation.
These constants are useful for bot logic, observation normalization, and simulation.
It also holds DEFAULT_TICKS_PER_STEP, a training default rather than a server value,
which training and live bots share.
"""

from pydantic import BaseModel


class GameConstants(BaseModel):
    """Physics and game constants matching Go server values.

    All values are class-level defaults that match the server implementation.
    This model can be instantiated if custom values are needed for testing.
    """

    # Tick/timing constants
    TICK_RATE_HZ: float = 50.0  # Server processes at 50 ticks per second
    BASE_TICK_DURATION_SEC: float = 0.02  # 1 / TICK_RATE_HZ = 20ms

    # Physics constants
    GRAVITY_METERS_PER_SEC2: float = 20.0  # Arrows
    MAX_VELOCITY_METERS_PER_SEC: float = 30.0  # On each axis; arrows have their own
    PX_PER_METER: float = 20.0

    # Room constants
    ROOM_SIZE_METERS_X: float = 40.0
    ROOM_SIZE_METERS_Y: float = 40.0
    ROOM_SIZE_PIXELS_X: float = 800.0  # ROOM_SIZE_METERS_X * PX_PER_METER
    ROOM_SIZE_PIXELS_Y: float = 800.0  # ROOM_SIZE_METERS_Y * PX_PER_METER
    ROOM_WRAP_DISTANCE_METERS: float = 2.0
    ROOM_WRAP_DISTANCE_PX: float = 40.0  # ROOM_WRAP_DISTANCE_METERS * PX_PER_METER

    # Player constants
    PLAYER_RADIUS: float = 20.0
    PLAYER_SPEED_X_METERS_PER_SEC: float = 15.0
    PLAYER_JUMP_SPEED_METERS_PER_SEC: float = 26.5
    PLAYER_GRAVITY_METERS_PER_SEC2: float = 35.0
    PLAYER_DASH_SPEED_METERS_PER_SEC: float = 30.0
    PLAYER_DASH_DURATION_SEC: float = 0.15
    PLAYER_DASH_COOLDOWN_SEC: float = 0.5  # From the start of the dash
    PLAYER_CATCH_WINDOW_SEC: float = 0.15  # From the right click
    PLAYER_CATCH_COOLDOWN_SEC: float = 0.75  # From the right click, after a miss
    PLAYER_STARTING_HEALTH: int = 100
    PLAYER_MAX_JUMPS: int = 2  # Air moves, a jump or a dash each
    PLAYER_RESPAWN_TIME_SEC: float = 5.0
    PLAYER_MASS_KG: float = 50.0
    PLAYER_STARTING_ARROWS: int = 4
    PLAYER_MAX_ARROWS: int = 4

    # Bullet constants
    BULLET_DISTANCE_PX: float = 1024.0
    BULLET_LIFETIME_SEC: float = 0.1

    # Arrow constants
    ARROW_MIN_LAUNCH_SPEED_METERS_PER_SEC: float = 15.0  # Released at the press time
    ARROW_MAX_LAUNCH_SPEED_METERS_PER_SEC: float = 40.0  # At full charge
    ARROW_MAX_POWER_TIME_SEC: float = 0.8  # Time to full charge
    ARROW_OVERCHARGE_BREAK_SEC: float = 1.0  # Hold past full charge that breaks a shot
    ARROW_BREAK_COOLDOWN_SEC: float = 1.0  # Shot cooldown a break starts
    ARROW_MASS_KG: float = 0.1
    ARROW_MAX_VELOCITY_METERS_PER_SEC: float = 40.0  # On each axis
    ARROW_LENGTH_METERS: float = 1.0
    ARROW_LENGTH_PX: float = 20.0  # ARROW_LENGTH_METERS * PX_PER_METER
    ARROW_DESTROY_DISTANCE_METERS: float = 5.0
    ARROW_DESTROY_DISTANCE_PX: float = (
        100.0  # ARROW_DESTROY_DISTANCE_METERS * PX_PER_METER
    )
    ARROW_GROUNDED_RADIUS_METERS: float = 0.5
    ARROW_GROUNDED_RADIUS_PX: float = (
        10.0  # ARROW_GROUNDED_RADIUS_METERS * PX_PER_METER
    )

    # Block constants
    BLOCK_SIZE_UNIT_METERS: float = 1.0
    BLOCK_SIZE_UNIT_PIXELS: float = 20.0  # BLOCK_SIZE_UNIT_METERS * PX_PER_METER

    # Item constants
    ITEM_RADIUS_PX: float = 12.0
    FEATHER_BOOTS_DURATION_SEC: float = 8.0
    MAGNET_DURATION_SEC: float = 5.0
    CLOAK_DURATION_SEC: float = 6.0
    GIANT_DURATION_SEC: float = 8.0
    HOT_POTATO_FUSE_SEC: float = 6.0
    LOW_GRAVITY_DURATION_SEC: float = 8.0
    BLACK_HOLE_REACH_PX: float = 200.0


# Module-level instance for convenient access
GAME_CONSTANTS = GameConstants()


# Object type constants
class ObjectTypes:
    """Object type string constants matching Go server."""

    PLAYER = "player"
    BULLET = "bullet"
    BLOCK = "block"
    ARROW = "arrow"
    ITEM = "item"
    JUMP_PAD = "jump_pad"
    SPIKES = "spikes"
    CRUMBLE = "crumble"


# State key constants (short names sent by server)
class StateKeys:
    """State key constants matching Go server short names."""

    ID = "id"
    NAME = "name"
    X = "x"
    Y = "y"
    WIDTH = "w"
    HEIGHT = "h"
    DX = "dx"
    DY = "dy"
    LAST_LOC_UPDATE_TIME = "llut"
    DIRECTION = "dir"
    RADIUS = "rad"
    POINTS = "pts"
    HEALTH = "h"
    DESTROYED = "d"
    DESTROYED_AT_X = "dAtX"
    DESTROYED_AT_Y = "dAtY"
    DEAD = "dead"
    ARROW_GROUNDED = "ag"
    SHOOTING = "sht"
    SHOOTING_START_TIME = "shts"
    SHOT_COOLDOWN_UNTIL = "shcd"
    DASHING = "dsh"
    DASH_COOLDOWN_UNTIL = "dcd"
    CATCHING = "cth"
    CATCH_COOLDOWN_UNTIL = "ccd"
    JUMP_COUNT = "jc"
    ARROW_COUNT = "ac"
    ARROW_OWNER = "own"
    ITEM = "itm"
    EFFECTS = "fx"
    CLOAKED = "clk"
    KIND = "kind"
    BOUNCES = "bnc"
    ARMED = "arm"
    REACH = "rch"
    TEAM = "team"
    GONE = "gone"
    GOES_MS = "goesMs"


ITEM_KINDS: tuple[str, ...] = (
    "bomb",
    "shield",
    "swap",
    "bouncy",
    "mine",
    "split",
    "ghost",
    "blink",
    "blackhole",
    "recall",
    "boots",
    "magnet",
    "cloak",
    "giant",
    "hotpotato",
    "lowgravity",
)
"""Every kind of item, in the order the server's `ItemKinds()` lists them
(backend/pkg/server/game_objects/item_kinds.go). A test on each side compares the
two, so a kind added to one fails until the other follows."""

ARROW_ITEM_KINDS: tuple[str, ...] = (
    "bomb",
    "swap",
    "bouncy",
    "mine",
    "split",
    "ghost",
    "blink",
    "blackhole",
    "recall",
)
"""The arrow items among `ITEM_KINDS`, in the same order: the kinds a player can
hold in its slot (`itm`) and an arrow can have (`kind`)."""

SHIELD_KIND: str = "shield"
"""The player item without a time limit: its end in `fx` is 0."""

TIMED_EFFECT_KINDS: tuple[str, ...] = (
    "boots",
    "magnet",
    "cloak",
    "giant",
    "hotpotato",
)
"""The player items with a time limit, which the observation shows as time left."""

LOW_GRAVITY_KIND: str = "lowgravity"
"""The room item, in a state's `room_effects`."""

FEATURE_JUMP_PADS: str = "jump_pads"
FEATURE_SPIKES: str = "spikes"
FEATURE_CRUMBLING_PLATFORMS: str = "crumbling_platforms"
"""Names of the optional hazard features, as `disabledFeatures` lists them."""


TICK_MS: int = 20
"""Sim time one server tick advances: BASE_TICK_DURATION_SEC in whole milliseconds."""

DEFAULT_TICKS_PER_STEP: int = 4
"""Ticks each training step advances: 80 ms of sim time per decision."""

MAX_TICKS_PER_STEP: int = 50
"""Most ticks one step may advance (the server's MaxTicksPerStep), 1 s; also the
longest decision interval a model's metadata can record."""

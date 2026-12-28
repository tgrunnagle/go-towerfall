"""Egocentric observation builder, shared by training and live bots.

Builds the policy's input from one player's point of view: its own state and
the controls it chose on the previous step, its item and effects, the room's
low gravity and lava, the other players, arrows and items relative to it, and an
occupancy patch and a hazard patch of the map centred on it.

The builder never reads a clock. The caller supplies the current time in
milliseconds, on the same time base as the `shts` (shooting start time) the
server reports, so training on a stepped room's clock and live play on the
server's sim clock (`GameState.sim_time_ms`) compute the same charge,
over-charge, shot cooldown, catch cooldown and dash cooldown, the time left of
each effect, and the lava's surface.

Players, arrows and items are placed by `wrapped_displacement`: on each axis, the
shorter of the way across the room and the way around its edge.

Layout, in order (sizes derive from `EgocentricObservationConfig`):

- Own state, one value per name in `OWN_FEATURES`
- `max_other_players` slots of `PLAYER_FEATURES`, nearest first
- `max_tracked_arrows` slots of `ARROW_FEATURES`, nearest first
- `max_tracked_items` slots of `ITEM_FEATURES`, nearest first
- `patch_cells` x `patch_cells` occupancy patch, row-major, top row first
- `patch_cells` x `patch_cells` hazard patch over the same cells

Each section keeps the features it had before items, hazards, lava, teams and
cloaks were added first, in their old order, and the new ones after them; the
arrow slot's `enemy` came last of all.

Every value lies in [-1, 1]. Flags and presence are 0 or 1; an empty slot is
all zeros. Occupancy cells are 1 for solid, -1 for empty and 0 outside the room.
Hazard cells are 1 for spikes, -1 for a jump pad, 0.5 for a crumbling platform
that is set off and not gone, and 0 elsewhere; a hazard that the room's settings
turn off is 0.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from bot.controls import Controls, Move, Shoot
from bot.geometry import wrapped_displacement
from bot.models import ArrowState, GameState, PlayerState
from bot.models.constants import (
    ARROW_ITEM_KINDS,
    FEATURE_CRUMBLING_PLATFORMS,
    FEATURE_JUMP_PADS,
    FEATURE_SPIKES,
    GAME_CONSTANTS,
    ITEM_KINDS,
    LOW_GRAVITY_KIND,
    SHIELD_KIND,
)
from bot.models.game_objects import ItemState, TileState
from bot.observation.map_encoder import MapEncoder, MapEncodingConfig
from bot.observation.normalizer import NORMALIZATION_CONSTANTS, NormalizationConstants
from bot.teams import are_teammates, is_enemy_arrow

if TYPE_CHECKING:
    from gymnasium import spaces

OWN_FEATURES: tuple[str, ...] = (
    "x",
    "y",
    "vx",
    "vy",
    "aim_sin",
    "aim_cos",
    "dead",
    "shooting",
    "charge",
    "overcharge",
    "cooldown",
    "catching",
    "catch_cooldown",
    "jump_count",
    "dashing",
    "dash_cooldown",
    "arrow_count",
    "prev_move",
    "prev_jump",
    "prev_dive",
    "prev_dash",
    "prev_shoot",
    "prev_aim_sin",
    "prev_aim_cos",
    *(f"item_{kind}" for kind in ARROW_ITEM_KINDS),
    "shield",
    "boots",
    "magnet",
    "cloak",
    "giant",
    "hotpotato",
    "low_gravity",
    "lava_active",
    "lava_rel_y",
)
"""Own state. x and y map the room to [-1, 1]; velocities are scaled by the
maximum player velocity; charge, jump and arrow counts are fractions in
[0, 1]; overcharge is the hold past full charge over the time that breaks the
shot, and cooldown the time left until a new shot over the cooldown a break
starts, both in [0, 1] (a release that fires starts a shorter cooldown, so
cooldown starts at 0.5 after a release and at 1.0 after a break); catching
is 1 while the catch window is open, and catch_cooldown the time left until a
new catch over the cooldown a miss leaves, in [0, 1]; jump_count is 1 for a
committed player, which cannot steer until it lands; dash_cooldown is the time
left until a new dash over the whole dash cooldown, in [0, 1]; prev_move is -1
(left), 0 (none) or 1 (right); prev_shoot is -1 (cancel), 0 (release) or 1
(hold). item_<kind> is a one-hot of the arrow item the player holds (all 0 for
none); shield is 1 while it has one; boots, magnet, cloak, giant and hotpotato
are the time left of each effect over its whole duration; low_gravity is the
time left of the room's low gravity over its duration; lava_active is 1 once the
lava has begun to rise, and lava_rel_y then its surface minus the player's y
over the room height, clipped (positive while the lava is below)."""

PLAYER_FEATURES: tuple[str, ...] = (
    "present",
    "rel_x",
    "rel_y",
    "vx",
    "vy",
    "aim_sin",
    "aim_cos",
    "dead",
    "shooting",
    "catching",
    "dashing",
    "committed",
    "charge",
    "arrow_count",
    "cooldown",
    "catch_cooldown",
    "dash_cooldown",
    "jump_count",
    "distance",
    "teammate",
    "cloaked",
    "has_item",
    "shield",
    "boots",
    "magnet",
    "giant",
    "hotpotato",
)
"""One other player. rel_x and rel_y are the wrapped displacement divided by the
room width and height; distance is its length over the room diagonal. committed
is 1 for a player that has used both air moves and cannot steer until it lands.
The charge, the counts and the cooldowns are scaled as in `OWN_FEATURES`, so
cooldown starts at 0.5 after the player fired and at 1.0 after its shot broke.
teammate is 1 for a player of the same team (both have one); cloaked is 1 for the
hidden state of a cloaked player, whose place is that of its last shimmer;
has_item is 1 while it holds an arrow item; shield and the effects are scaled as
in `OWN_FEATURES`."""

ARROW_FEATURES: tuple[str, ...] = (
    "present",
    "rel_x",
    "rel_y",
    "vx",
    "vy",
    "dir_sin",
    "dir_cos",
    "grounded",
    "own",
    "distance",
    *(f"kind_{kind}" for kind in ARROW_ITEM_KINDS),
    "armed",
    "reach",
    "enemy",
)
"""One arrow, scaled like `PLAYER_FEATURES`; velocities by the maximum
arrow velocity. dir is the arrow's reported direction, else its velocity's.
kind_<kind> is a one-hot of the arrow item whose power it has (all 0 for an
ordinary arrow); armed is 1 for an armed mine; reach is the reach of the black
hole it is over the full reach; enemy is 1 for an arrow an enemy shot, 0 for the
player's own and its teammates' (see `is_enemy_arrow`)."""

ITEM_FEATURES: tuple[str, ...] = (
    "present",
    "rel_x",
    "rel_y",
    "distance",
    *(f"kind_{kind}" for kind in ITEM_KINDS),
)
"""One item lying in the room, placed like a player; kind_<kind> is a one-hot of
its kind over every kind of item."""

EFFECT_DURATION_SEC: dict[str, float] = {
    "boots": GAME_CONSTANTS.FEATHER_BOOTS_DURATION_SEC,
    "magnet": GAME_CONSTANTS.MAGNET_DURATION_SEC,
    "cloak": GAME_CONSTANTS.CLOAK_DURATION_SEC,
    "giant": GAME_CONSTANTS.GIANT_DURATION_SEC,
    "hotpotato": GAME_CONSTANTS.HOT_POTATO_FUSE_SEC,
}
"""The whole duration of each timed effect, which its time left is scaled by."""

HAZARD_SPIKES: float = 1.0
HAZARD_JUMP_PAD: float = -1.0
HAZARD_CRUMBLE_SET_OFF: float = 0.5
"""Hazard patch values; every other cell is 0."""

PATCH_OUTSIDE_ROOM: float = 0.0
"""Patch value for cells outside the room."""


class ObservationSections(NamedTuple):
    """A batch of observations by section, as views of the array or tensor given."""

    own: Any
    """(batch, own_size)"""
    players: Any
    """(batch, max_other_players, per_player_size), as are the arrows and items"""
    arrows: Any
    items: Any
    patches: Any
    """(batch, 2, patch_cells, patch_cells): the occupancy and the hazard patch"""


@dataclass(frozen=True)
class EgocentricObservationConfig:
    """Configuration for the egocentric observation.

    Attributes:
        max_other_players: Slots for other players
        max_tracked_arrows: Slots for arrows
        max_tracked_items: Slots for items
        patch_cells: Width and height of the map patch in cells (odd)
        cell_size_px: Side of one patch cell in pixels
    """

    max_other_players: int = 3
    max_tracked_arrows: int = 8
    max_tracked_items: int = 2
    patch_cells: int = 11
    cell_size_px: float = 40.0

    def __post_init__(self) -> None:
        if self.patch_cells < 1 or self.patch_cells % 2 == 0:
            raise ValueError(
                f"patch_cells must be a positive odd number, got {self.patch_cells}"
            )
        if self.cell_size_px <= 0:
            raise ValueError(f"cell_size_px must be positive, got {self.cell_size_px}")

    @property
    def own_size(self) -> int:
        """Size of the own-state section."""
        return len(OWN_FEATURES)

    @property
    def per_player_size(self) -> int:
        """Size of one other-player slot."""
        return len(PLAYER_FEATURES)

    @property
    def per_arrow_size(self) -> int:
        """Size of one arrow slot."""
        return len(ARROW_FEATURES)

    @property
    def per_item_size(self) -> int:
        """Size of one item slot."""
        return len(ITEM_FEATURES)

    @property
    def map_size(self) -> int:
        """Size of one map patch section (the occupancy or the hazard patch)."""
        return self.patch_cells * self.patch_cells

    @property
    def total_size(self) -> int:
        """Size of the whole observation vector."""
        return (
            self.own_size
            + self.max_other_players * self.per_player_size
            + self.max_tracked_arrows * self.per_arrow_size
            + self.max_tracked_items * self.per_item_size
            + 2 * self.map_size
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The name of every value of the observation vector, in order.

        `own.<feature>`, `player.<feature>`, `arrow.<feature>` and
        `item.<feature>`, the same names in each slot of a section, then
        `occupancy` and `hazard` for each cell of the two patches.
        """
        return (
            *[f"own.{name}" for name in OWN_FEATURES],
            *[f"player.{name}" for name in PLAYER_FEATURES] * self.max_other_players,
            *[f"arrow.{name}" for name in ARROW_FEATURES] * self.max_tracked_arrows,
            *[f"item.{name}" for name in ITEM_FEATURES] * self.max_tracked_items,
            *["occupancy"] * self.map_size,
            *["hazard"] * self.map_size,
        )

    def sections(self, observations: Any) -> ObservationSections:
        """Split a (batch, total_size) numpy array or torch tensor by section."""
        end = 0

        def take(*shape: int) -> Any:
            nonlocal end
            start, end = end, end + math.prod(shape)
            return observations[:, start:end].reshape(-1, *shape)

        return ObservationSections(
            own=take(self.own_size),
            players=take(self.max_other_players, self.per_player_size),
            arrows=take(self.max_tracked_arrows, self.per_arrow_size),
            items=take(self.max_tracked_items, self.per_item_size),
            patches=take(2, self.patch_cells, self.patch_cells),
        )


DEFAULT_EGOCENTRIC_CONFIG = EgocentricObservationConfig()


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _fraction(value: float, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return max(0.0, min(1.0, value / maximum))


_Placed = PlayerState | ArrowState | ItemState
"""An object the observation places relative to the player."""


def _displacement(
    own: PlayerState,
    other: _Placed,
    width: float,
    height: float,
) -> tuple[float, float]:
    """The wrapped displacement from the player to another object."""
    return wrapped_displacement(own.x, own.y, other.x, other.y, width, height)


class EgocentricObservationBuilder:
    """Builds the egocentric observation vector from a game state."""

    def __init__(
        self,
        config: EgocentricObservationConfig | None = None,
        constants: NormalizationConstants | None = None,
    ) -> None:
        """Initialize the builder.

        Args:
            config: Observation configuration
            constants: Normalization constants (velocities, counts, charge and cooldown times)
        """
        self.config = config or DEFAULT_EGOCENTRIC_CONFIG
        self.constants = constants or NORMALIZATION_CONSTANTS
        self._map_encoders: dict[tuple[int, int], MapEncoder] = {}

    @property
    def size(self) -> int:
        """Size of the observation vector."""
        return self.config.total_size

    def observation_space(self) -> "spaces.Box":
        """The gymnasium Box space of the observation, bounds [-1, 1]."""
        import gymnasium as gym

        return gym.spaces.Box(low=-1.0, high=1.0, shape=(self.size,), dtype=np.float32)

    def build(
        self,
        game_state: GameState,
        player_id: str,
        now_ms: float,
        previous_controls: Controls | None = None,
    ) -> NDArray[np.float32]:
        """Build the observation from one player's point of view.

        Args:
            game_state: Current game state
            player_id: ID of the player whose view to build
            now_ms: Current time in milliseconds, on the time base of the
                server's reported shooting start time
            previous_controls: Controls the player chose on the previous step
                (neutral controls if None)

        Returns:
            Observation vector of shape (total_size,)

        Raises:
            ValueError: If player_id is not in the game state
        """
        own = game_state.players.get(player_id)
        if own is None:
            raise ValueError(f"Player {player_id} not found in game state")

        width = float(game_state.canvas_size_x)
        height = float(game_state.canvas_size_y)
        diagonal = math.hypot(width, height)

        values: list[float] = self._own_state(
            own, game_state, now_ms, previous_controls or Controls(), width, height
        )

        def nearest_slots(
            objects: list[_Placed],
            slots: int,
            slot_size: int,
            features: Callable[[Any], list[float]],
        ) -> None:
            """Append the features of the nearest objects, then zeros for the rest."""

            def order(placed: _Placed) -> tuple[float, float, float]:
                # Of two as far away the leftmost comes first, then the topmost: the
                # order of the state follows IDs, which the server makes at random
                dx, dy = _displacement(own, placed, width, height)
                return math.hypot(dx, dy), dx, dy

            objects.sort(key=order)
            for i in range(slots):
                if i < len(objects):
                    values.extend(features(objects[i]))
                else:
                    values.extend([0.0] * slot_size)

        nearest_slots(
            [p for pid, p in game_state.players.items() if pid != player_id],
            self.config.max_other_players,
            self.config.per_player_size,
            lambda p: self._other_player(p, own, now_ms, width, height, diagonal),
        )
        nearest_slots(
            [a for a in game_state.arrows.values() if not a.destroyed],
            self.config.max_tracked_arrows,
            self.config.per_arrow_size,
            lambda a: self._arrow(
                a, own, player_id, game_state.players, width, height, diagonal
            ),
        )
        nearest_slots(
            [i for i in game_state.items.values() if not i.destroyed],
            self.config.max_tracked_items,
            self.config.per_item_size,
            lambda i: self._item(i, own, width, height, diagonal),
        )

        obs = np.empty(self.config.total_size, dtype=np.float32)
        head = len(values)
        obs[:head] = values
        patch = self.config.map_size
        obs[head : head + patch] = self._patch(
            self._room_grid(game_state, width, height), own
        )
        obs[head + patch :] = self._patch(
            self._hazard_grid(game_state, width, height), own
        )
        return obs

    def _shared_features(self, player: PlayerState, now_ms: float) -> dict[str, float]:
        """The features scaled alike in the own state and an other-player slot."""
        c = self.constants

        def time_left(until: float | None, whole_sec: float) -> float:
            if until is None:
                return 0.0
            return _fraction(until - now_ms, whole_sec * 1000.0)

        charge = 0.0
        if player.shooting and player.shooting_start_time is not None:
            charge = _fraction(
                now_ms - player.shooting_start_time, c.MAX_ARROW_POWER_TIME * 1000.0
            )
        return {
            "charge": charge,
            "arrow_count": _fraction(player.arrow_count, c.MAX_ARROWS),
            "cooldown": time_left(
                player.shot_cooldown_until, c.ARROW_BREAK_COOLDOWN_SEC
            ),
            "catch_cooldown": time_left(
                player.catch_cooldown_until, c.CATCH_COOLDOWN_SEC
            ),
            "dash_cooldown": time_left(player.dash_cooldown_until, c.DASH_COOLDOWN_SEC),
            "jump_count": _fraction(player.jump_count, c.MAX_JUMPS),
            "shield": float(SHIELD_KIND in player.effects),
            **{
                kind: time_left(player.effects.get(kind), duration)
                for kind, duration in EFFECT_DURATION_SEC.items()
            },
        }

    def _own_state(
        self,
        player: PlayerState,
        game_state: GameState,
        now_ms: float,
        previous: Controls,
        width: float,
        height: float,
    ) -> list[float]:
        c = self.constants
        overcharge = 0.0
        if player.shooting and player.shooting_start_time is not None:
            held_ms = now_ms - player.shooting_start_time
            overcharge = _fraction(
                held_ms - c.MAX_ARROW_POWER_TIME * 1000.0,
                c.ARROW_OVERCHARGE_BREAK_SEC * 1000.0,
            )
        prev_move = {Move.NONE: 0.0, Move.LEFT: -1.0, Move.RIGHT: 1.0}[previous.move]
        prev_shoot = {Shoot.RELEASE: 0.0, Shoot.HOLD: 1.0, Shoot.CANCEL: -1.0}[
            previous.shoot
        ]
        prev_aim = previous.aim_radians
        low_gravity_until = game_state.room_effects.get(LOW_GRAVITY_KIND)
        low_gravity = 0.0
        if low_gravity_until is not None:
            low_gravity = _fraction(
                low_gravity_until - now_ms,
                GAME_CONSTANTS.LOW_GRAVITY_DURATION_SEC * 1000.0,
            )
        lava = game_state.lava
        lava_active = lava is not None and lava.risen(now_ms)
        lava_rel_y = 0.0
        if lava is not None and lava_active:
            lava_rel_y = _clip((lava.surface_y(now_ms) - player.y) / height)
        features = {
            "x": _clip(player.x / width * 2.0 - 1.0),
            "y": _clip(player.y / height * 2.0 - 1.0),
            "vx": _clip(player.dx / c.MAX_PLAYER_VELOCITY),
            "vy": _clip(player.dy / c.MAX_PLAYER_VELOCITY),
            "aim_sin": math.sin(player.direction),
            "aim_cos": math.cos(player.direction),
            "dead": float(player.dead),
            "shooting": float(player.shooting),
            "overcharge": overcharge,
            "catching": float(player.catching),
            "dashing": float(player.dashing),
            **self._shared_features(player, now_ms),
            "prev_move": prev_move,
            "prev_jump": float(previous.jump),
            "prev_dive": float(previous.dive),
            "prev_dash": float(previous.dash),
            "prev_shoot": prev_shoot,
            "prev_aim_sin": math.sin(prev_aim),
            "prev_aim_cos": math.cos(prev_aim),
            **{f"item_{kind}": float(player.item == kind) for kind in ARROW_ITEM_KINDS},
            "low_gravity": low_gravity,
            "lava_active": float(lava_active),
            "lava_rel_y": lava_rel_y,
        }
        return [features[name] for name in OWN_FEATURES]

    def _other_player(
        self,
        player: PlayerState,
        own: PlayerState,
        now_ms: float,
        width: float,
        height: float,
        diagonal: float,
    ) -> list[float]:
        c = self.constants
        rel_x, rel_y = _displacement(own, player, width, height)
        features = {
            "present": 1.0,
            "rel_x": _clip(rel_x / width),
            "rel_y": _clip(rel_y / height),
            "vx": _clip(player.dx / c.MAX_PLAYER_VELOCITY),
            "vy": _clip(player.dy / c.MAX_PLAYER_VELOCITY),
            "aim_sin": math.sin(player.direction),
            "aim_cos": math.cos(player.direction),
            "dead": float(player.dead),
            "shooting": float(player.shooting),
            "catching": float(player.catching),
            "dashing": float(player.dashing),
            "committed": float(player.committed),
            **self._shared_features(player, now_ms),
            "distance": _fraction(math.hypot(rel_x, rel_y), diagonal),
            "teammate": float(are_teammates(own, player)),
            "cloaked": float(player.cloaked),
            "has_item": float(player.item != ""),
        }
        return [features[name] for name in PLAYER_FEATURES]

    def _arrow(
        self,
        arrow: ArrowState,
        own: PlayerState,
        own_id: str,
        players: dict[str, PlayerState],
        width: float,
        height: float,
        diagonal: float,
    ) -> list[float]:
        c = self.constants
        if arrow.direction is not None:
            dir_sin, dir_cos = math.sin(arrow.direction), math.cos(arrow.direction)
        elif arrow.dx != 0.0 or arrow.dy != 0.0:
            angle = math.atan2(arrow.dy, arrow.dx)
            dir_sin, dir_cos = math.sin(angle), math.cos(angle)
        else:
            dir_sin, dir_cos = 0.0, 0.0
        rel_x, rel_y = _displacement(own, arrow, width, height)
        features = {
            "present": 1.0,
            "rel_x": _clip(rel_x / width),
            "rel_y": _clip(rel_y / height),
            "vx": _clip(arrow.dx / c.MAX_ARROW_VELOCITY),
            "vy": _clip(arrow.dy / c.MAX_ARROW_VELOCITY),
            "dir_sin": dir_sin,
            "dir_cos": dir_cos,
            "grounded": float(arrow.grounded),
            "own": float(arrow.owner_id == own_id),
            "distance": _fraction(math.hypot(rel_x, rel_y), diagonal),
            **{f"kind_{kind}": float(arrow.kind == kind) for kind in ARROW_ITEM_KINDS},
            "armed": float(arrow.armed),
            "reach": _fraction(arrow.reach, GAME_CONSTANTS.BLACK_HOLE_REACH_PX),
            "enemy": float(is_enemy_arrow(arrow, own_id, players)),
        }
        return [features[name] for name in ARROW_FEATURES]

    def _item(
        self,
        item: ItemState,
        own: PlayerState,
        width: float,
        height: float,
        diagonal: float,
    ) -> list[float]:
        rel_x, rel_y = _displacement(own, item, width, height)
        features = {
            "present": 1.0,
            "rel_x": _clip(rel_x / width),
            "rel_y": _clip(rel_y / height),
            "distance": _fraction(math.hypot(rel_x, rel_y), diagonal),
            **{f"kind_{kind}": float(item.kind == kind) for kind in ITEM_KINDS},
        }
        return [features[name] for name in ITEM_FEATURES]

    def _grid_shape(self, width: float, height: float) -> tuple[int, int]:
        """(height, width) in cells of the room rasterised at `cell_size_px`."""
        cell = self.config.cell_size_px
        return max(1, math.ceil(height / cell)), max(1, math.ceil(width / cell))

    def _room_grid(
        self, game_state: GameState, width: float, height: float
    ) -> NDArray[np.float32]:
        """The whole room's occupancy, rasterised into cells of `cell_size_px`."""
        cell = self.config.cell_size_px
        grid_height, grid_width = self._grid_shape(width, height)
        encoder = self._map_encoders.get((grid_width, grid_height))
        if encoder is None:
            encoder = MapEncoder(
                MapEncodingConfig(
                    grid_width=grid_width,
                    grid_height=grid_height,
                    room_width_px=grid_width * cell,
                    room_height_px=grid_height * cell,
                )
            )
            self._map_encoders[(grid_width, grid_height)] = encoder
        flat = encoder.encode(list(game_state.blocks.values()))
        return flat.reshape(grid_height, grid_width)

    def _hazard_grid(
        self, game_state: GameState, width: float, height: float
    ) -> NDArray[np.float32]:
        """The whole room's hazards, rasterised into cells of `cell_size_px`.

        A cell that two hazards share shows the more dangerous: spikes over a
        jump pad over a crumbling platform.
        """
        grid = np.zeros(self._grid_shape(width, height), dtype=np.float32)
        off = set(game_state.disabled_features)
        if FEATURE_CRUMBLING_PLATFORMS not in off:
            for crumble in game_state.crumbles.values():
                if crumble.set_off and crumble.points:
                    xs = [p.x for p in crumble.points]
                    ys = [p.y for p in crumble.points]
                    self._mark(
                        grid,
                        (min(xs), min(ys), max(xs), max(ys)),
                        HAZARD_CRUMBLE_SET_OFF,
                    )
        for feature, tiles, value in (
            (FEATURE_JUMP_PADS, game_state.jump_pads, HAZARD_JUMP_PAD),
            (FEATURE_SPIKES, game_state.spikes, HAZARD_SPIKES),
        ):
            if feature not in off:
                for tile in tiles.values():
                    self._mark(grid, _tile_bounds(tile), value)
        return grid

    def _mark(
        self,
        grid: NDArray[np.float32],
        bounds: tuple[float, float, float, float],
        value: float,
    ) -> None:
        """Set the cells that a box (min x, min y, max x, max y) overlaps."""
        cell = self.config.cell_size_px
        grid_height, grid_width = grid.shape
        min_x, min_y, max_x, max_y = bounds
        start_col = max(0, math.floor(min_x / cell))
        end_col = min(grid_width, math.ceil(max_x / cell))
        start_row = max(0, math.floor(min_y / cell))
        end_row = min(grid_height, math.ceil(max_y / cell))
        grid[start_row:end_row, start_col:end_col] = value

    def _patch(
        self, grid: NDArray[np.float32], own: PlayerState
    ) -> NDArray[np.float32]:
        """The patch of a room grid centred on the cell holding the player."""
        grid_height, grid_width = grid.shape
        size = self.config.patch_cells
        half = size // 2
        # Pad by a full patch width so any centre within half a patch of the
        # room can be sliced; centres farther out are clamped to that band.
        pad = 2 * half
        padded = np.full(
            (grid_height + 2 * pad, grid_width + 2 * pad),
            PATCH_OUTSIDE_ROOM,
            dtype=np.float32,
        )
        padded[pad : pad + grid_height, pad : pad + grid_width] = grid
        cell = self.config.cell_size_px
        row = min(max(math.floor(own.y / cell), -half), grid_height - 1 + half)
        col = min(max(math.floor(own.x / cell), -half), grid_width - 1 + half)
        top = row + pad - half
        left = col + pad - half
        return padded[top : top + size, left : left + size].flatten()


def _tile_bounds(tile: TileState) -> tuple[float, float, float, float]:
    """A tile's cell as (min x, min y, max x, max y)."""
    return (tile.x, tile.y, tile.x + tile.width, tile.y + tile.height)

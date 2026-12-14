"""Egocentric observation builder, shared by training and live bots.

Builds the policy's input from one player's point of view: its own state and
the controls it chose on the previous step, the other players and arrows
relative to it, and an occupancy patch of the map centred on it.

The builder never reads a clock. The caller supplies the current time in
milliseconds, on the same time base as the `shts` (shooting start time) the
server reports, so training on a simulated clock and live play on the wall
clock compute the same charge, over-charge, shot cooldown, catch cooldown and
dash cooldown.

Layout, in order (sizes derive from `EgocentricObservationConfig`):

- Own state, one value per name in `OWN_FEATURES`
- `max_other_players` slots of `PLAYER_FEATURES`, nearest first
- `max_tracked_arrows` slots of `ARROW_FEATURES`, nearest first
- `patch_cells` x `patch_cells` occupancy patch, row-major, top row first

Every value lies in [-1, 1]. Flags and presence are 0 or 1; an empty slot is
all zeros. Patch cells are 1 for solid, -1 for empty and 0 outside the room.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from bot.controls import Controls, Move, Shoot
from bot.models import ArrowState, GameState, PlayerState
from bot.observation.map_encoder import MapEncoder, MapEncodingConfig
from bot.observation.normalizer import NORMALIZATION_CONSTANTS, NormalizationConstants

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
)
"""Own state. x and y map the room to [-1, 1]; velocities are scaled by the
maximum player velocity; charge, jump and arrow counts are fractions in
[0, 1]; overcharge is the hold past full charge over the time that breaks the
shot, and cooldown the time left until a new shot over the cooldown a break
starts, both in [0, 1]; catching is 1 while the catch window is open, and
catch_cooldown the time left until a new catch over the cooldown a miss
leaves, in [0, 1]; jump_count is 1 for a committed player, which cannot steer
until it lands; dash_cooldown is the time left until a new dash over the whole
dash cooldown, in [0, 1]; prev_move is -1 (left), 0 (none) or 1 (right);
prev_shoot is -1 (cancel), 0 (release) or 1 (hold)."""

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
    "distance",
)
"""One other player. rel_x and rel_y are divided by the room width and
height; distance by the room diagonal. committed is 1 for a player that has
used both air moves and cannot steer until it lands."""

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
)
"""One arrow, scaled like `PLAYER_FEATURES`; velocities by the maximum
arrow velocity. dir is the arrow's reported direction, else its velocity's."""

PATCH_OUTSIDE_ROOM: float = 0.0
"""Patch value for cells outside the room."""


@dataclass(frozen=True)
class EgocentricObservationConfig:
    """Configuration for the egocentric observation.

    Attributes:
        max_other_players: Slots for other players
        max_tracked_arrows: Slots for arrows
        patch_cells: Width and height of the map patch in cells (odd)
        cell_size_px: Side of one patch cell in pixels
    """

    max_other_players: int = 3
    max_tracked_arrows: int = 8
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
    def map_size(self) -> int:
        """Size of the map patch section."""
        return self.patch_cells * self.patch_cells

    @property
    def total_size(self) -> int:
        """Size of the whole observation vector."""
        return (
            self.own_size
            + self.max_other_players * self.per_player_size
            + self.max_tracked_arrows * self.per_arrow_size
            + self.map_size
        )


DEFAULT_EGOCENTRIC_CONFIG = EgocentricObservationConfig()


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _fraction(value: float, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return max(0.0, min(1.0, value / maximum))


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
            own, now_ms, previous_controls or Controls(), width, height
        )

        others = [p for pid, p in game_state.players.items() if pid != player_id]
        others.sort(key=lambda p: math.hypot(p.x - own.x, p.y - own.y))
        for i in range(self.config.max_other_players):
            if i < len(others):
                values.extend(
                    self._other_player(others[i], own, width, height, diagonal)
                )
            else:
                values.extend([0.0] * self.config.per_player_size)

        arrows = [a for a in game_state.arrows.values() if not a.destroyed]
        arrows.sort(key=lambda a: math.hypot(a.x - own.x, a.y - own.y))
        for i in range(self.config.max_tracked_arrows):
            if i < len(arrows):
                values.extend(
                    self._arrow(arrows[i], own, player_id, width, height, diagonal)
                )
            else:
                values.extend([0.0] * self.config.per_arrow_size)

        obs = np.empty(self.config.total_size, dtype=np.float32)
        head = len(values)
        obs[:head] = values
        obs[head:] = self._map_patch(game_state, own, width, height)
        return obs

    def _own_state(
        self,
        player: PlayerState,
        now_ms: float,
        previous: Controls,
        width: float,
        height: float,
    ) -> list[float]:
        c = self.constants
        charge = overcharge = cooldown = catch_cooldown = dash_cooldown = 0.0
        if player.shooting and player.shooting_start_time is not None:
            held_ms = now_ms - player.shooting_start_time
            full_charge_ms = c.MAX_ARROW_POWER_TIME * 1000.0
            charge = _fraction(held_ms, full_charge_ms)
            overcharge = _fraction(
                held_ms - full_charge_ms, c.ARROW_OVERCHARGE_BREAK_SEC * 1000.0
            )
        if player.shot_cooldown_until is not None:
            cooldown = _fraction(
                player.shot_cooldown_until - now_ms, c.ARROW_BREAK_COOLDOWN_SEC * 1000.0
            )
        if player.catch_cooldown_until is not None:
            catch_cooldown = _fraction(
                player.catch_cooldown_until - now_ms, c.CATCH_COOLDOWN_SEC * 1000.0
            )
        if player.dash_cooldown_until is not None:
            dash_cooldown = _fraction(
                player.dash_cooldown_until - now_ms, c.DASH_COOLDOWN_SEC * 1000.0
            )
        prev_move = {Move.NONE: 0.0, Move.LEFT: -1.0, Move.RIGHT: 1.0}[previous.move]
        prev_shoot = {Shoot.RELEASE: 0.0, Shoot.HOLD: 1.0, Shoot.CANCEL: -1.0}[
            previous.shoot
        ]
        prev_aim = previous.aim_radians
        features = {
            "x": _clip(player.x / width * 2.0 - 1.0),
            "y": _clip(player.y / height * 2.0 - 1.0),
            "vx": _clip(player.dx / c.MAX_PLAYER_VELOCITY),
            "vy": _clip(player.dy / c.MAX_PLAYER_VELOCITY),
            "aim_sin": math.sin(player.direction),
            "aim_cos": math.cos(player.direction),
            "dead": float(player.dead),
            "shooting": float(player.shooting),
            "charge": charge,
            "overcharge": overcharge,
            "cooldown": cooldown,
            "catching": float(player.catching),
            "catch_cooldown": catch_cooldown,
            "jump_count": _fraction(player.jump_count, c.MAX_JUMPS),
            "dashing": float(player.dashing),
            "dash_cooldown": dash_cooldown,
            "arrow_count": _fraction(player.arrow_count, c.MAX_ARROWS),
            "prev_move": prev_move,
            "prev_jump": float(previous.jump),
            "prev_dive": float(previous.dive),
            "prev_dash": float(previous.dash),
            "prev_shoot": prev_shoot,
            "prev_aim_sin": math.sin(prev_aim),
            "prev_aim_cos": math.cos(prev_aim),
        }
        return [features[name] for name in OWN_FEATURES]

    def _other_player(
        self,
        player: PlayerState,
        own: PlayerState,
        width: float,
        height: float,
        diagonal: float,
    ) -> list[float]:
        c = self.constants
        features = {
            "present": 1.0,
            "rel_x": _clip((player.x - own.x) / width),
            "rel_y": _clip((player.y - own.y) / height),
            "vx": _clip(player.dx / c.MAX_PLAYER_VELOCITY),
            "vy": _clip(player.dy / c.MAX_PLAYER_VELOCITY),
            "aim_sin": math.sin(player.direction),
            "aim_cos": math.cos(player.direction),
            "dead": float(player.dead),
            "shooting": float(player.shooting),
            "catching": float(player.catching),
            "dashing": float(player.dashing),
            "committed": float(player.committed),
            "distance": _fraction(
                math.hypot(player.x - own.x, player.y - own.y), diagonal
            ),
        }
        return [features[name] for name in PLAYER_FEATURES]

    def _arrow(
        self,
        arrow: ArrowState,
        own: PlayerState,
        own_id: str,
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
        features = {
            "present": 1.0,
            "rel_x": _clip((arrow.x - own.x) / width),
            "rel_y": _clip((arrow.y - own.y) / height),
            "vx": _clip(arrow.dx / c.MAX_ARROW_VELOCITY),
            "vy": _clip(arrow.dy / c.MAX_ARROW_VELOCITY),
            "dir_sin": dir_sin,
            "dir_cos": dir_cos,
            "grounded": float(arrow.grounded),
            "own": float(arrow.owner_id == own_id),
            "distance": _fraction(
                math.hypot(arrow.x - own.x, arrow.y - own.y), diagonal
            ),
        }
        return [features[name] for name in ARROW_FEATURES]

    def _room_grid(
        self, game_state: GameState, width: float, height: float
    ) -> NDArray[np.float32]:
        """The whole room rasterised into cells of `cell_size_px`."""
        cell = self.config.cell_size_px
        grid_width = max(1, math.ceil(width / cell))
        grid_height = max(1, math.ceil(height / cell))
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

    def _map_patch(
        self,
        game_state: GameState,
        own: PlayerState,
        width: float,
        height: float,
    ) -> NDArray[np.float32]:
        """The patch of cells centred on the cell holding the player."""
        grid = self._room_grid(game_state, width, height)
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

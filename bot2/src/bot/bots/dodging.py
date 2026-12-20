"""Dodging for the rule-based bot: which move makes an arrow miss.

Like `shooting_utils`, these helpers step the arrow and the player the way the
server does, once per 20 ms tick, and stop both at blocks. They are pure: the
caller turns the chosen move into key events.

Coordinates are pixels with y pointing down, and velocities are px/s.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum

from bot.bots.shooting_utils import (
    ARROW_GRAVITY_PX_PER_SEC2,
    ARROW_MAX_AXIS_SPEED,
    PLAYER_GRAVITY_PX_PER_SEC2,
    PLAYER_MAX_AXIS_SPEED,
    TICK_SEC,
    cap_velocity,
    distance_to_segment,
    segment_meets_box,
    unit_vector,
    wrap_position,
)
from bot.geometry import wrapped_displacement
from bot.models import GAME_CONSTANTS, ArrowState, GameState, PlayerState
from bot.teams import is_enemy_arrow

# An arrow that comes closer than this is dodged. It touches a player at 20 px.
SAFE_DISTANCE_PX = 30.0
# How far ahead an arrow counts as a threat.
THREAT_SEC = 0.3
# How long a move has to keep the arrow away.
MOVE_SEC = 0.5

WALK_SPEED = GAME_CONSTANTS.PLAYER_SPEED_X_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
JUMP_SPEED = (
    GAME_CONSTANTS.PLAYER_JUMP_SPEED_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
)
DASH_SPEED = (
    GAME_CONSTANTS.PLAYER_DASH_SPEED_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
)
# A dash is open only with no block this close to the player's side.
DASH_CLEARANCE_PX = DASH_SPEED * GAME_CONSTANTS.PLAYER_DASH_DURATION_SEC

# How close to a block still counts as touching it, as on the server.
_CONTACT_SLOP_PX = 1e-6
# Float error allowed when comparing times given in seconds.
_TIME_TOLERANCE_SEC = 1e-6

Box = tuple[float, float, float, float]


class Dodge(Enum):
    """A move that can get the player out of an arrow's way."""

    DASH_LEFT = "dash left"
    DASH_RIGHT = "dash right"
    JUMP = "jump"


@dataclass(frozen=True)
class _ArrowTick:
    """One tick of an arrow's flight: its start, its move, and its body after it.

    The server kills a player on the line of the move as well as one on the
    arrow's body. An arrow that has landed has no body.
    """

    x: float
    y: float
    move: tuple[float, float]
    body: tuple[float, float]

    def distance_to(self, x: float, y: float, state: GameState) -> float:
        """How near the arrow came to a point in this tick."""
        dx, dy = wrapped_displacement(
            self.x, self.y, x, y, state.canvas_size_x, state.canvas_size_y
        )
        return min(
            distance_to_segment(dx, dy, *self.move),
            distance_to_segment(dx - self.move[0], dy - self.move[1], *self.body),
        )


@dataclass
class _Player:
    """A player's motion under the server's rules.

    Attributes:
        walk_dx: Horizontal velocity the held move key asks for
        dash_left_sec: Time left of the dash, if dashing
    """

    x: float
    y: float
    dx: float
    dy: float
    jump_count: int
    walk_dx: float
    dashing: bool = False
    dash_left_sec: float = 0.0

    @property
    def _committed(self) -> bool:
        return self.jump_count >= GAME_CONSTANTS.PLAYER_MAX_JUMPS

    def make(self, dodge: Dodge) -> None:
        """Start a move, which uses an air move."""
        if dodge is Dodge.JUMP:
            if self.dashing:
                self._end_dash()
            self.dy = -JUMP_SPEED
        else:
            side = -1.0 if dodge is Dodge.DASH_LEFT else 1.0
            self.walk_dx = side * WALK_SPEED
            self.dx, self.dy = side * DASH_SPEED, 0.0
            self.dashing = True
            self.dash_left_sec = GAME_CONSTANTS.PLAYER_DASH_DURATION_SEC
        self.jump_count += 1

    def tick(self, boxes: list[Box], state: GameState) -> None:
        """Advance one server tick, split at the end of a dash."""
        fall_sec = TICK_SEC
        if self.dashing:
            dash_sec = min(TICK_SEC, self.dash_left_sec)
            self.dash_left_sec -= dash_sec
            fall_sec -= dash_sec
            self._travel(self.dx * dash_sec, self.dy * dash_sec, boxes)
            stopped = self.dx == 0 and self.dy == 0
            if stopped or self.dash_left_sec <= _TIME_TOLERANCE_SEC:
                self._end_dash()
        if fall_sec > 0:
            move_x, move_y = self.dx * fall_sec, self.dy * fall_sec
            self.dx = cap_velocity(self.dx, PLAYER_MAX_AXIS_SPEED)
            self.dy = cap_velocity(
                self.dy + PLAYER_GRAVITY_PX_PER_SEC2 * fall_sec, PLAYER_MAX_AXIS_SPEED
            )
            self._travel(move_x, move_y, boxes)
        self.x = wrap_position(self.x, state.canvas_size_x)
        self.y = wrap_position(self.y, state.canvas_size_y)

    def _end_dash(self) -> None:
        self.dashing = False
        self.dx /= 2
        self.dy /= 2
        if not self._committed:
            self.dx = self.walk_dx

    def _travel(self, move_x: float, move_y: float, boxes: list[Box]) -> None:
        """Move, stopping at the blocks. Touching ground gives the air moves back."""
        self.x += move_x
        self.y += move_y
        for box in boxes:
            if self._push_out(box):
                if self._committed and not self.dashing:
                    self.dx = self.walk_dx
                self.jump_count = 0

    def _push_out(self, box: Box) -> bool:
        """Leave a block on the side of the larger offset; True if it is ground."""
        radius = GAME_CONSTANTS.PLAYER_RADIUS
        min_x, min_y, max_x, max_y = box
        off_x = self.x - max(min_x, min(max_x, self.x))
        off_y = self.y - max(min_y, min(max_y, self.y))
        if math.hypot(off_x, off_y) > radius + _CONTACT_SLOP_PX:
            return False
        if abs(off_x) > abs(off_y):
            clear = math.sqrt(radius**2 - off_y**2)
            self.x += math.copysign(max(0.0, clear - abs(off_x)), off_x)
            if self.dx * off_x < 0:
                self.dx = 0.0
            return False
        clear = math.sqrt(radius**2 - off_x**2)
        self.y += math.copysign(max(0.0, clear - abs(off_y)), off_y)
        on_ground = off_y < 0 and self.dy >= 0
        if self.dy * off_y < 0:
            self.dy = 0.0
        return on_ground


def choose_dodge(
    state: GameState,
    own: PlayerState,
    now_sec: float,
    walk_dx: float,
    dodged: Collection[str],
) -> tuple[Dodge, str] | None:
    """The move that dodges an arrow, if one threatens the player and a move helps.

    An enemy arrow in flight is a threat if it comes within `SAFE_DISTANCE_PX`
    of the player in the next `THREAT_SEC`. An arrow is an enemy's as
    `is_enemy_arrow` says: a teammate's cannot hit the player, and one whose
    owner is not in the state can. The move is the one that keeps it
    furthest away over the next `MOVE_SEC`, if that is at least
    `SAFE_DISTANCE_PX`.

    Args:
        state: The game state
        own: The player that dodges
        now_sec: The current time in seconds, on the time base of the server's
            dash cooldown ends
        walk_dx: Horizontal velocity the player's held move key asks for
        dodged: IDs of arrows to leave out

    Returns:
        The move and the ID of the arrow it dodges, or None
    """
    if own.committed:
        return None
    arrows = [
        arrow
        for arrow in state.arrows.values()
        if not arrow.grounded
        and not arrow.destroyed
        and is_enemy_arrow(arrow, own.id, state.players)
        and arrow.id not in dodged
    ]
    if not arrows:
        return None

    boxes = [block.bounds for block in state.blocks.values()]
    threat_ticks = round(THREAT_SEC / TICK_SEC)
    unmoved = _path(state, own, now_sec, walk_dx, boxes, None)
    moves = None
    for arrow in arrows:
        flight = _flight(state, arrow, boxes)
        if _closest(state, flight[:threat_ticks], unmoved) >= SAFE_DISTANCE_PX:
            continue
        if moves is None:
            moves = {
                dodge: _path(state, own, now_sec, walk_dx, boxes, dodge)
                for dodge in _open_moves(state, own, now_sec, boxes)
            }
        kept = {dodge: _closest(state, flight, path) for dodge, path in moves.items()}
        best = max(kept, key=kept.__getitem__)
        if kept[best] >= SAFE_DISTANCE_PX:
            return best, arrow.id
    return None


def _open_moves(
    state: GameState, own: PlayerState, now_sec: float, boxes: list[Box]
) -> list[Dodge]:
    """The moves the server would make and no block would cut short."""
    moves = [Dodge.JUMP]
    cooldown_until_sec = (own.dash_cooldown_until or 0.0) / 1000.0
    if now_sec + _TIME_TOLERANCE_SEC >= cooldown_until_sec:
        moves += [
            dodge
            for dodge in (Dodge.DASH_LEFT, Dodge.DASH_RIGHT)
            if _side_is_clear(state, own, dodge, boxes)
        ]
    return moves


def _side_is_clear(
    state: GameState, own: PlayerState, dodge: Dodge, boxes: list[Box]
) -> bool:
    """Whether no block is level with the player and close on the dash's side."""
    radius = GAME_CONSTANTS.PLAYER_RADIUS
    period = state.canvas_size_x + 2 * GAME_CONSTANTS.ROOM_WRAP_DISTANCE_PX
    for min_x, min_y, max_x, max_y in boxes:
        # The block the player stands on touches it, but is not at its side.
        if (
            max_y <= own.y - radius + _CONTACT_SLOP_PX
            or min_y >= own.y + radius - _CONTACT_SLOP_PX
        ):
            continue
        # From the player's centre to the block's near face, around the edge too.
        ahead = own.x - max_x if dodge is Dodge.DASH_LEFT else min_x - own.x
        if ahead % period < radius + DASH_CLEARANCE_PX:
            return False
    return True


def _path(
    state: GameState,
    own: PlayerState,
    now_sec: float,
    walk_dx: float,
    boxes: list[Box],
    dodge: Dodge | None,
) -> list[tuple[float, float]]:
    """The player's position after each tick, making a move now or none."""
    player = _Player(own.x, own.y, own.dx, own.dy, own.jump_count, walk_dx)
    if own.dashing:
        # The cooldown runs from the start of the dash.
        started_sec = (
            own.dash_cooldown_until or 0.0
        ) / 1000.0 - GAME_CONSTANTS.PLAYER_DASH_COOLDOWN_SEC
        left_sec = started_sec + GAME_CONSTANTS.PLAYER_DASH_DURATION_SEC - now_sec
        player.dashing = True
        player.dash_left_sec = max(
            0.0, min(GAME_CONSTANTS.PLAYER_DASH_DURATION_SEC, left_sec)
        )
    if dodge is not None:
        player.make(dodge)
    path = []
    for _ in range(round(MOVE_SEC / TICK_SEC)):
        player.tick(boxes, state)
        path.append((player.x, player.y))
    return path


def _flight(state: GameState, arrow: ArrowState, boxes: list[Box]) -> list[_ArrowTick]:
    """The arrow's flight, tick by tick, until it lands or `MOVE_SEC` is over.

    The server checks a tick's move in steps of at most the arrow's length, and
    lands the arrow at the first step where it touches a block.
    """
    length = GAME_CONSTANTS.ARROW_LENGTH_PX
    x, y, vx, vy = arrow.x, arrow.y, arrow.dx, arrow.dy
    flight = []
    for _ in range(round(MOVE_SEC / TICK_SEC)):
        move = vx * TICK_SEC, vy * TICK_SEC
        vx = cap_velocity(vx, ARROW_MAX_AXIS_SPEED)
        vy = cap_velocity(
            vy + ARROW_GRAVITY_PX_PER_SEC2 * TICK_SEC, ARROW_MAX_AXIS_SPEED
        )
        steps = max(1, math.ceil(math.hypot(*move) / length))
        for step in range(1, steps + 1):
            part = step / steps
            # Along the move until its last step, then along the new velocity.
            heading = unit_vector(*(move if step < steps else (vx, vy)))
            body = heading[0] * length, heading[1] * length
            flown = part * move[0], part * move[1]
            if any(
                segment_meets_box(x + flown[0], y + flown[1], *body, box)
                for box in boxes
            ):
                return [*flight, _ArrowTick(x, y, flown, (0.0, 0.0))]
        flight.append(_ArrowTick(x, y, move, body))
        x = wrap_position(x + move[0], state.canvas_size_x)
        y = wrap_position(y + move[1], state.canvas_size_y)
    return flight


def _closest(
    state: GameState, flight: list[_ArrowTick], path: list[tuple[float, float]]
) -> float:
    """How near the arrow comes to the player over the ticks both are given for."""
    return min(
        (
            tick.distance_to(x, y, state)
            for tick, (x, y) in zip(flight, path, strict=False)
        ),
        default=math.inf,
    )

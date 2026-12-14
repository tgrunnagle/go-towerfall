"""Aiming for the rule-based bot, and the server's movement steps `dodging` shares.

The server moves an object once per 20 ms tick: first by the velocity it had,
then it adds gravity and caps the velocity on each axis. Players fall under a
stronger gravity than arrows, and their cap is lower. These helpers step the
same way, so an answer holds for the arrow the server fires.

Coordinates are pixels with y pointing down, and velocities are px/s.
"""

import math
from dataclasses import dataclass

from bot.models import GAME_CONSTANTS, GameState

TICK_SEC = GAME_CONSTANTS.BASE_TICK_DURATION_SEC
ARROW_GRAVITY_PX_PER_SEC2 = (
    GAME_CONSTANTS.GRAVITY_METERS_PER_SEC2 * GAME_CONSTANTS.PX_PER_METER
)  # 400 px/s^2
PLAYER_GRAVITY_PX_PER_SEC2 = (
    GAME_CONSTANTS.PLAYER_GRAVITY_METERS_PER_SEC2 * GAME_CONSTANTS.PX_PER_METER
)  # 700 px/s^2
ARROW_MAX_AXIS_SPEED = (
    GAME_CONSTANTS.ARROW_MAX_VELOCITY_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
)  # 800 px/s
PLAYER_MAX_AXIS_SPEED = (
    GAME_CONSTANTS.MAX_VELOCITY_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
)  # 600 px/s

# A target this close is hit by an arrow fired in any direction.
_OVERLAP_PX = GAME_CONSTANTS.PLAYER_RADIUS / 2
# Halvings of the launch speed range; leaves an error well under 0.01 px/s.
_BISECTION_STEPS = 24


def calculate_arrow_speed(power_ratio: float) -> float:
    """Calculate an arrow's launch speed, which grows evenly with the power ratio.

    Args:
        power_ratio: Power level from 0.0 to 1.0.

    Returns:
        Launch speed in pixels per second.
    """
    power_ratio = max(0.0, min(1.0, power_ratio))
    slowest = GAME_CONSTANTS.ARROW_MIN_LAUNCH_SPEED_METERS_PER_SEC
    fastest = GAME_CONSTANTS.ARROW_MAX_LAUNCH_SPEED_METERS_PER_SEC
    return (slowest + power_ratio * (fastest - slowest)) * GAME_CONSTANTS.PX_PER_METER


def wrapped_displacement(
    from_x: float,
    from_y: float,
    to_x: float,
    to_y: float,
    canvas_size_x: float,
    canvas_size_y: float,
) -> tuple[float, float]:
    """The shorter of the direct and the around-the-edge vector, on each axis.

    The server wraps a position at 40 px past each edge, so the wrap period is
    the room size plus 80 px.
    """

    def shorter(delta: float, canvas_size: float) -> float:
        period = canvas_size + 2 * GAME_CONSTANTS.ROOM_WRAP_DISTANCE_PX
        return delta - period * round(delta / period)

    return shorter(to_x - from_x, canvas_size_x), shorter(to_y - from_y, canvas_size_y)


def cap_velocity(velocity: float, cap: float) -> float:
    """A velocity along one axis, limited to a speed."""
    return max(-cap, min(cap, velocity))


def _travel(velocity: float, ticks: int, gravity: float, cap: float) -> float:
    """Distance covered along one axis in `ticks` ticks from a launch velocity."""
    if ticks <= 0:
        return 0.0
    # The first tick moves by the launch velocity, before any cap.
    gain = gravity * TICK_SEC
    capped = cap_velocity(velocity + gain, cap)
    remaining = ticks - 1
    # The velocity grows for `ramp` ticks until gravity brings it to the cap,
    # and stays at the cap for the rest. Without gravity it never grows.
    ramp = remaining
    if gain > 0:
        ramp = min(remaining, int((cap - capped) / gain) + 1)
    ramp_sum = ramp * capped + gain * ramp * (ramp - 1) / 2
    return TICK_SEC * (velocity + ramp_sum + (remaining - ramp) * cap)


def _launch_velocity(
    distance: float, ticks: int, gravity: float, max_speed: float
) -> float | None:
    """An arrow's launch velocity on one axis to cover `distance` in `ticks` ticks.

    Returns None if no velocity within `max_speed` does.
    """
    gain = gravity * TICK_SEC
    # The sum over the ticks solved for the launch velocity. It holds only if
    # no tick after the first one runs into the cap.
    uncapped = distance / (ticks * TICK_SEC) - gain * (ticks - 1) / 2
    if ticks == 1 or (
        abs(uncapped + gain) <= ARROW_MAX_AXIS_SPEED
        and uncapped + gain * (ticks - 1) <= ARROW_MAX_AXIS_SPEED
    ):
        return uncapped if abs(uncapped) <= max_speed else None

    # With the cap, bisect: the distance only grows with the launch velocity.
    def travel(velocity: float) -> float:
        return _travel(velocity, ticks, gravity, ARROW_MAX_AXIS_SPEED)

    low, high = -max_speed, max_speed
    if not travel(low) <= distance <= travel(high):
        return None
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if travel(middle) < distance:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def unit_vector(x: float, y: float) -> tuple[float, float]:
    """The direction of a vector, or straight up if it has none."""
    length = math.hypot(x, y)
    return (x / length, y / length) if length > 0 else (0.0, -1.0)


@dataclass(frozen=True)
class Target:
    """A target's displacement from the shooter, and how it moves.

    Attributes:
        dx: Horizontal displacement from the shooter
        dy: Vertical displacement from the shooter
        velocity_x: Horizontal velocity
        velocity_y: Vertical velocity; counts only while airborne or dashing
        airborne: Whether the target is airborne, so gravity moves it. A
            target that is not stands on something and moves only sideways.
        dashing: Whether the target is dashing, so it keeps its velocity and
            no gravity moves it
    """

    dx: float
    dy: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    airborne: bool = False
    dashing: bool = False

    def after(self, ticks: int) -> tuple[float, float]:
        """The displacement from the shooter's firing position after `ticks` ticks."""
        x = self.dx + _travel(self.velocity_x, ticks, 0.0, PLAYER_MAX_AXIS_SPEED)
        if self.dashing:
            return x, self.dy + _travel(
                self.velocity_y, ticks, 0.0, PLAYER_MAX_AXIS_SPEED
            )
        if not self.airborne:
            return x, self.dy
        fall = _travel(
            self.velocity_y, ticks, PLAYER_GRAVITY_PX_PER_SEC2, PLAYER_MAX_AXIS_SPEED
        )
        return x, self.dy + fall


def solve_aim(
    target: Target, charge_sec: float, max_flight_sec: float
) -> tuple[float, float] | None:
    """The direction to fire in, with the charge held now, to hit a target.

    Takes the first tick at which the arrow is fast enough to be where the
    target then is, which is the flatter of the two arcs.

    Args:
        target: Where the target is and how it moves
        charge_sec: How long the shot has been charged
        max_flight_sec: Longest flight to accept

    Returns:
        A unit vector, or None if no arc reaches the target in time
    """
    speed = _charged_speed(charge_sec)
    if math.hypot(target.dx, target.dy) <= _OVERLAP_PX:
        # Any direction hits; never fire down, into the floor both stand on.
        return unit_vector(target.dx, min(target.dy, 0.0))

    for ticks in range(1, round(max_flight_sec / TICK_SEC) + 1):
        x, y = target.after(ticks)
        vx = _launch_velocity(x, ticks, 0.0, speed)
        vy = _launch_velocity(y, ticks, ARROW_GRAVITY_PX_PER_SEC2, speed)
        if vx is None or vy is None or math.hypot(vx, vy) > speed:
            continue
        # The arrow is a little faster than it needs to be, by less than a tick
        # of flight, which along this aim only brings the hit forward.
        return unit_vector(vx, vy)
    return None


def arc_is_clear(
    state: GameState,
    origin: tuple[float, float],
    direction: tuple[float, float],
    target: Target,
    charge_sec: float,
    max_flight_sec: float,
) -> bool:
    """Whether no block stops an arrow before it meets its target.

    Also true when the flight limit passes with neither met, so it does not
    say that the arrow hits; `solve_aim` answers that.

    Steps the arrow from the shooter's position, wrapped at the room edges as
    the server wraps it. The arrow is a line of its length ahead of its
    position; a block it touches grounds it.

    Args:
        state: The game state, for the blocks and the room size
        origin: The shooter's position
        direction: Unit vector the arrow is fired along
        target: Where the target is and how it moves
        charge_sec: How long the shot has been charged
        max_flight_sec: Flight after which a block no longer matters
    """
    boxes = [block.bounds for block in state.blocks.values()]
    speed = _charged_speed(charge_sec)
    vx, vy = direction[0] * speed, direction[1] * speed
    flown_x = flown_y = 0.0
    x, y = origin
    for ticks in range(1, round(max_flight_sec / TICK_SEC) + 1):
        flown_x += vx * TICK_SEC
        flown_y += vy * TICK_SEC
        x = wrap_position(x + vx * TICK_SEC, state.canvas_size_x)
        y = wrap_position(y + vy * TICK_SEC, state.canvas_size_y)
        vx = cap_velocity(vx, ARROW_MAX_AXIS_SPEED)
        vy = cap_velocity(
            vy + ARROW_GRAVITY_PX_PER_SEC2 * TICK_SEC, ARROW_MAX_AXIS_SPEED
        )
        head_x, head_y = unit_vector(vx, vy)
        head_x *= GAME_CONSTANTS.ARROW_LENGTH_PX
        head_y *= GAME_CONSTANTS.ARROW_LENGTH_PX

        target_x, target_y = target.after(ticks)
        miss = distance_to_segment(
            target_x - flown_x, target_y - flown_y, head_x, head_y
        )
        if miss <= GAME_CONSTANTS.PLAYER_RADIUS:
            return True
        if any(segment_meets_box(x, y, head_x, head_y, box) for box in boxes):
            return False
    return True


def _charged_speed(charge_sec: float) -> float:
    return calculate_arrow_speed(charge_sec / GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC)


def wrap_position(position: float, canvas_size: float) -> float:
    """A position along one axis after the server's wrap at the room's edges."""
    margin = GAME_CONSTANTS.ROOM_WRAP_DISTANCE_PX
    if position < -margin:
        return canvas_size + margin
    if position > canvas_size + margin:
        return -margin
    return position


def distance_to_segment(px: float, py: float, sx: float, sy: float) -> float:
    """Distance from a point to the segment from the origin to (sx, sy)."""
    length_squared = sx * sx + sy * sy
    if length_squared == 0:
        return math.hypot(px, py)
    along = max(0.0, min(1.0, (px * sx + py * sy) / length_squared))
    return math.hypot(px - along * sx, py - along * sy)


def segment_meets_box(
    x: float,
    y: float,
    sx: float,
    sy: float,
    box: tuple[float, float, float, float],
) -> bool:
    """Whether the segment from (x, y) along (sx, sy) touches a bounding box."""
    min_x, min_y, max_x, max_y = box
    enter, leave = 0.0, 1.0
    for start, delta, low, high in ((x, sx, min_x, max_x), (y, sy, min_y, max_y)):
        if delta == 0:
            if not low <= start <= high:
                return False
            continue
        near, far = sorted(((low - start) / delta, (high - start) / delta))
        enter, leave = max(enter, near), min(leave, far)
        if enter > leave:
            return False
    return True

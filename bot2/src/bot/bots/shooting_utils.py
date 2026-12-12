"""Aiming for the rule-based bot: pure functions over the server's arrow flight.

The server moves an object once per 20 ms tick: first by the velocity it had,
then it adds gravity and caps the velocity at 600 px/s on each axis. These
helpers step the same way, so an answer holds for the arrow the server fires.

Coordinates are pixels with y pointing down, and velocities are px/s.
"""

import math
from dataclasses import dataclass

from bot.models import GAME_CONSTANTS, GameState, PlayerState

TICK_SEC = GAME_CONSTANTS.BASE_TICK_DURATION_SEC
GRAVITY_PX_PER_SEC2 = (
    GAME_CONSTANTS.GRAVITY_METERS_PER_SEC2 * GAME_CONSTANTS.PX_PER_METER
)  # 400 px/s^2
MAX_AXIS_SPEED = (
    GAME_CONSTANTS.MAX_VELOCITY_METERS_PER_SEC * GAME_CONSTANTS.PX_PER_METER
)  # 600 px/s

# A target this close is hit by an arrow fired in any direction.
_OVERLAP_PX = GAME_CONSTANTS.PLAYER_RADIUS / 2
# Halvings of the launch speed range; leaves an error well under 0.01 px/s.
_BISECTION_STEPS = 24


def calculate_arrow_speed(power_ratio: float) -> float:
    """Calculate arrow speed for a given power ratio.

    Args:
        power_ratio: Power level from 0.0 to 1.0.

    Returns:
        Arrow speed in pixels per second.
    """
    power_ratio = max(0.0, min(1.0, power_ratio))
    return (
        math.sqrt(
            2
            * power_ratio
            * GAME_CONSTANTS.ARROW_MAX_POWER_NEWTON
            / GAME_CONSTANTS.ARROW_MASS_KG
        )
        * GAME_CONSTANTS.PX_PER_METER
    )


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


def _cap(velocity: float) -> float:
    return max(-MAX_AXIS_SPEED, min(MAX_AXIS_SPEED, velocity))


def _travel(velocity: float, ticks: int, gravity: float) -> float:
    """Distance covered along one axis in `ticks` ticks from a launch velocity."""
    if ticks <= 0:
        return 0.0
    # The first tick moves by the launch velocity, before any cap.
    gain = gravity * TICK_SEC
    capped = _cap(velocity + gain)
    remaining = ticks - 1
    ramp = remaining
    if gain > 0:
        ramp = min(remaining, int((MAX_AXIS_SPEED - capped) / gain) + 1)
    ramp_sum = ramp * capped + gain * ramp * (ramp - 1) / 2
    return TICK_SEC * (velocity + ramp_sum + (remaining - ramp) * MAX_AXIS_SPEED)


def _launch_velocity(
    distance: float, ticks: int, gravity: float, max_speed: float
) -> float | None:
    """The launch velocity on one axis that covers `distance` in `ticks` ticks.

    Returns None if no velocity within `max_speed` does.
    """
    gain = gravity * TICK_SEC
    uncapped = distance / (ticks * TICK_SEC) - gain * (ticks - 1) / 2
    if ticks == 1 or (
        abs(uncapped + gain) <= MAX_AXIS_SPEED
        and uncapped + gain * (ticks - 1) <= MAX_AXIS_SPEED
    ):
        return uncapped if abs(uncapped) <= max_speed else None

    low, high = -max_speed, max_speed
    if not _travel(low, ticks, gravity) <= distance <= _travel(high, ticks, gravity):
        return None
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if _travel(middle, ticks, gravity) < distance:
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
        velocity_y: Vertical velocity; counts only while falling
        falling: Whether the target is airborne, so gravity moves it. A
            target that is not stands on something and moves only sideways.
    """

    dx: float
    dy: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    falling: bool = False

    def after(self, ticks: int) -> tuple[float, float]:
        """The displacement from the shooter's firing position after `ticks` ticks."""
        x = self.dx + _travel(self.velocity_x, ticks, 0.0)
        if not self.falling:
            return x, self.dy
        return x, self.dy + _travel(self.velocity_y, ticks, GRAVITY_PX_PER_SEC2)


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
    if speed <= 0:
        return None
    if math.hypot(target.dx, target.dy) <= _OVERLAP_PX:
        # Any direction hits; never fire down, into the floor both stand on.
        return unit_vector(target.dx, min(target.dy, 0.0))

    for ticks in range(1, round(max_flight_sec / TICK_SEC) + 1):
        x, y = target.after(ticks)
        vx = _launch_velocity(x, ticks, 0.0, speed)
        vy = _launch_velocity(y, ticks, GRAVITY_PX_PER_SEC2, speed)
        if vx is None or vy is None or math.hypot(vx, vy) > speed:
            continue
        # The arrow is a little faster than it needs to be. Spend the surplus
        # along the longer axis, where it only brings the hit forward; scaling
        # both would turn the shot once the velocity cap holds one of them.
        if abs(vx) >= abs(vy):
            vx = math.copysign(math.sqrt(speed**2 - vy**2), vx)
        else:
            vy = math.copysign(math.sqrt(speed**2 - vx**2), vy)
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
    """Whether an arrow meets its target before any block.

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
        x = _wrap(x + vx * TICK_SEC, state.canvas_size_x)
        y = _wrap(y + vy * TICK_SEC, state.canvas_size_y)
        vx, vy = _cap(vx), _cap(vy + GRAVITY_PX_PER_SEC2 * TICK_SEC)
        head_x, head_y = unit_vector(vx, vy)
        head_x *= GAME_CONSTANTS.ARROW_LENGTH_PX
        head_y *= GAME_CONSTANTS.ARROW_LENGTH_PX

        target_x, target_y = target.after(ticks)
        miss = _distance_to_segment(
            target_x - flown_x, target_y - flown_y, head_x, head_y
        )
        if miss <= GAME_CONSTANTS.PLAYER_RADIUS:
            return True
        if any(_segment_meets_box(x, y, head_x, head_y, box) for box in boxes):
            return False
    return True


def _charged_speed(charge_sec: float) -> float:
    return calculate_arrow_speed(charge_sec / GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC)


def _wrap(position: float, canvas_size: float) -> float:
    margin = GAME_CONSTANTS.ROOM_WRAP_DISTANCE_PX
    if position < -margin:
        return canvas_size + margin
    if position > canvas_size + margin:
        return -margin
    return position


def _distance_to_segment(px: float, py: float, sx: float, sy: float) -> float:
    """Distance from a point to the segment from the origin to (sx, sy)."""
    along = max(0.0, min(1.0, (px * sx + py * sy) / (sx * sx + sy * sy)))
    return math.hypot(px - along * sx, py - along * sy)


def _segment_meets_box(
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


def calculate_max_arrow_speed() -> float:
    """Calculate maximum arrow speed at full power.

    Returns:
        Maximum arrow speed in pixels per second.
    """
    return (
        math.sqrt(
            2
            * 1.0
            * GAME_CONSTANTS.ARROW_MAX_POWER_NEWTON
            / GAME_CONSTANTS.ARROW_MASS_KG
        )
        * GAME_CONSTANTS.PX_PER_METER
    )


def calculate_aim_point(
    own_x: float,
    own_y: float,
    target_x: float,
    target_y: float,
    target_dx: float,
    target_dy: float,
    arrow_speed: float,
) -> tuple[float, float]:
    """Calculate the point to aim at to hit a moving target.

    Uses linear prediction: estimates where target will be when arrow arrives.

    Args:
        own_x: Bot current X position.
        own_y: Bot current Y position.
        target_x: Target current X position.
        target_y: Target current Y position.
        target_dx: Target X velocity (pixels per second).
        target_dy: Target Y velocity (pixels per second).
        arrow_speed: Arrow speed in pixels per second.

    Returns:
        Tuple of (aim_x, aim_y) - point to aim at.
    """
    if arrow_speed <= 0:
        return (target_x, target_y)

    # Calculate distance to target
    dx = target_x - own_x
    dy = target_y - own_y
    distance = math.hypot(dx, dy)

    if distance <= 0:
        return (target_x, target_y)

    # Estimate travel time
    travel_time = distance / arrow_speed

    # Predict target position at arrival time
    predicted_x = target_x + target_dx * travel_time
    predicted_y = target_y + target_dy * travel_time

    return (predicted_x, predicted_y)


def compensate_for_gravity(
    own_x: float,
    own_y: float,
    aim_x: float,
    aim_y: float,
    arrow_speed: float,
) -> tuple[float, float]:
    """Adjust aim point upward to compensate for gravity drop.

    Uses simplified ballistic trajectory: y_drop = 0.5 * g * t^2

    Args:
        own_x: Bot current X position.
        own_y: Bot current Y position.
        aim_x: Initial aim X position (from calculate_aim_point).
        aim_y: Initial aim Y position (from calculate_aim_point).
        arrow_speed: Arrow speed in pixels per second.

    Returns:
        Tuple of (adjusted_aim_x, adjusted_aim_y) - gravity-compensated aim point.
    """
    if arrow_speed <= 0:
        return (aim_x, aim_y)

    dx = aim_x - own_x
    dy = aim_y - own_y
    distance = math.hypot(dx, dy)

    if distance <= 0:
        return (aim_x, aim_y)

    # Estimate travel time
    travel_time = distance / arrow_speed

    # Calculate gravity drop during flight
    # In game coordinates, lower Y = higher on screen
    gravity_drop = 0.5 * GRAVITY_PX_PER_SEC2 * travel_time * travel_time

    # Aim higher to compensate (subtract Y since lower Y is higher)
    adjusted_aim_y = aim_y - gravity_drop

    return (aim_x, adjusted_aim_y)


def calculate_optimal_power(distance: float) -> float:
    """Calculate optimal power ratio for a given distance.

    For closer targets, use less power for faster shot.
    For distant targets, use more power for reach.

    Uses default thresholds. For configurable thresholds, use
    calculate_optimal_power_with_config().

    Args:
        distance: Distance to target in pixels.

    Returns:
        Power ratio between 0.0 and 1.0.
    """
    # Default thresholds (kept for backwards compatibility)
    return calculate_optimal_power_with_thresholds(
        distance=distance,
        min_power=0.2,
        close_range=100.0,
        max_range=600.0,
    )


def calculate_optimal_power_with_thresholds(
    distance: float,
    min_power: float,
    close_range: float,
    max_range: float,
) -> float:
    """Calculate optimal power ratio for a given distance with custom thresholds.

    For closer targets, use less power for faster shot.
    For distant targets, use more power for reach.

    Args:
        distance: Distance to target in pixels.
        min_power: Minimum power ratio for close range shots.
        close_range: Distance threshold below which min power is used.
        max_range: Distance threshold above which max power (1.0) is used.

    Returns:
        Power ratio between min_power and 1.0.
    """
    if distance <= close_range:
        return min_power
    elif distance >= max_range:
        return 1.0
    else:
        # Linear interpolation
        ratio = (distance - close_range) / (max_range - close_range)
        return min_power + ratio * (1.0 - min_power)


@dataclass
class ShootingConfig:
    """Configuration for shooting behavior."""

    # Range thresholds (pixels)
    min_shooting_range: float = 50.0  # Too close - don't shoot
    max_shooting_range: float = 500.0  # Too far - don't shoot
    optimal_range: float = 200.0  # Preferred distance

    # Power settings
    min_power_ratio: float = 0.2  # Minimum charge before release
    max_power_ratio: float = 1.0  # Maximum charge

    # Timing
    shot_cooldown_sec: float = 0.5  # Minimum time between shots

    # Aim prediction
    use_lead_prediction: bool = True  # Predict moving target position
    use_gravity_compensation: bool = True  # Compensate for arrow drop

    # Accuracy settings (optional future use)
    aim_noise_factor: float = 0.0  # Add randomness to aim (0 = perfect)

    # Power calculation thresholds (pixels)
    # Used by calculate_optimal_power_with_config()
    close_range_threshold: float = 100.0  # Distance below which min power is used
    max_range_threshold: float = 600.0  # Distance above which max power is used


def should_shoot(
    own_player: PlayerState,
    target: PlayerState,
    config: ShootingConfig,
) -> bool:
    """Decide whether the bot should attempt to shoot.

    Conditions:
    1. Target is within shooting range
    2. Bot has arrows available
    3. Bot is not currently shooting (charging)
    4. Target is alive

    Args:
        own_player: Bot current state.
        target: Target player state.
        config: Shooting configuration.

    Returns:
        True if bot should initiate a shot.
    """
    # Check arrow count
    if own_player.arrow_count <= 0:
        return False

    # Check if already shooting
    if own_player.shooting:
        return False

    # Check if target is alive
    if target.dead:
        return False

    # Calculate distance
    dx = target.x - own_player.x
    dy = target.y - own_player.y
    distance = math.hypot(dx, dy)

    # Check range
    if distance < config.min_shooting_range:
        return False
    if distance > config.max_shooting_range:
        return False

    return True


def should_release_shot(
    own_player: PlayerState,
    target: PlayerState,
    shooting_start_time: float,
    current_time: float,
    config: ShootingConfig,
) -> bool:
    """Decide whether to release a charged shot.

    Release when:
    1. Minimum power achieved
    2. Optimal power reached for distance, OR
    3. Maximum power reached

    Args:
        own_player: Bot current state.
        target: Target player state.
        shooting_start_time: When charging started (seconds).
        current_time: Current time (seconds).
        config: Shooting configuration.

    Returns:
        True if shot should be released.
    """
    # Calculate current power ratio
    charge_time = current_time - shooting_start_time
    power_ratio = min(charge_time / GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC, 1.0)

    # Always release at max power
    if power_ratio >= config.max_power_ratio:
        return True

    # Check if minimum power achieved
    if power_ratio < config.min_power_ratio:
        return False

    # Calculate optimal power for distance using config thresholds
    dx = target.x - own_player.x
    dy = target.y - own_player.y
    distance = math.hypot(dx, dy)
    optimal_power = calculate_optimal_power_with_thresholds(
        distance=distance,
        min_power=config.min_power_ratio,
        close_range=config.close_range_threshold,
        max_range=config.max_range_threshold,
    )

    # Release when we reach optimal power
    return power_ratio >= optimal_power

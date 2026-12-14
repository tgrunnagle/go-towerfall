"""The server's arrow flight, written out separately from the code under test."""

import math

from bot.bots.shooting_utils import Target

TICK_SEC = 0.02
ARROW_GRAVITY = 400.0
PLAYER_GRAVITY = 700.0
ARROW_CAP = 800.0
PLAYER_CAP = 600.0
PLAYER_RADIUS = 20.0
FULL_CHARGE_SEC = 0.8
MIN_LAUNCH_SPEED = 300.0
MAX_LAUNCH_SPEED = 800.0


class _Body:
    """An object the server moves: old velocity first, then gravity and the cap."""

    def __init__(
        self, x: float, y: float, dx: float, dy: float, gravity: float, cap: float
    ) -> None:
        self.x, self.y, self.dx, self.dy = x, y, dx, dy
        self.gravity, self.cap = gravity, cap

    def tick(self) -> None:
        self.x += self.dx * TICK_SEC
        self.y += self.dy * TICK_SEC
        self.dy += self.gravity * TICK_SEC
        self.dx = max(-self.cap, min(self.cap, self.dx))
        self.dy = max(-self.cap, min(self.cap, self.dy))


def closest_pass(
    target: Target, direction: tuple[float, float], charge_sec: float, flight_sec: float
) -> float:
    """How near the fired arrow's position comes to the target, at whole ticks."""
    power = min(charge_sec / FULL_CHARGE_SEC, 1.0)
    speed = MIN_LAUNCH_SPEED + power * (MAX_LAUNCH_SPEED - MIN_LAUNCH_SPEED)
    arrow = _Body(
        0.0, 0.0, direction[0] * speed, direction[1] * speed, ARROW_GRAVITY, ARROW_CAP
    )
    body = _Body(
        target.dx,
        target.dy,
        target.velocity_x,
        target.velocity_y if target.airborne or target.dashing else 0.0,
        PLAYER_GRAVITY if target.airborne and not target.dashing else 0.0,
        PLAYER_CAP,
    )
    nearest = math.inf
    for _ in range(round(flight_sec / TICK_SEC)):
        arrow.tick()
        body.tick()
        nearest = min(nearest, math.hypot(arrow.x - body.x, arrow.y - body.y))
    return nearest

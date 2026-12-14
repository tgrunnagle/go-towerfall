"""The server's arrow flight and player movement, written out separately from the
code under test."""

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
WALK_SPEED = 300.0
JUMP_SPEED = 530.0
DASH_SPEED = 600.0
DASH_SEC = 0.15
DASH_COOLDOWN_SEC = 0.5
ARROW_LENGTH = 20.0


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


class KeyedPlayer(_Body):
    """A player over a floor without walls, moved by the key events it is sent.

    It starts at rest on the floor unless told otherwise: `height` px above it, or
    `dash_left_sec` before the end of a dash.
    """

    def __init__(
        self,
        x: float,
        floor_y: float,
        *,
        height: float = 0.0,
        dx: float = 0.0,
        dy: float = 0.0,
        air_moves: int = 0,
        dash_left_sec: float | None = None,
    ) -> None:
        super().__init__(x, floor_y - height, dx, dy, PLAYER_GRAVITY, PLAYER_CAP)
        self.floor_y = floor_y
        self.now_sec = 0.0
        self.held: set[str] = set()
        self.air_moves = air_moves
        self.dash_end_sec = dash_left_sec
        self.cooldown_until_sec = 0.0
        if dash_left_sec is not None:
            self.cooldown_until_sec = dash_left_sec - DASH_SEC + DASH_COOLDOWN_SEC
        self.dash_presses: list[set[str]] = []

    def send(self, key: str, pressed: bool) -> None:
        """One key event, as the server handles it."""
        if not pressed:
            self.held.discard(key)
        elif key == "space":
            self.dash_presses.append(set(self.held))
            if self.air_moves < 2 and self.now_sec >= self.cooldown_until_sec:
                # Only level dashes: the bot must hold one move key and no other.
                assert len(self.held) == 1
                self.dx, self.dy = math.copysign(DASH_SPEED, self._walk()), 0.0
                self.dash_end_sec = self.now_sec + DASH_SEC
                self.cooldown_until_sec = self.now_sec + DASH_COOLDOWN_SEC
                self.air_moves += 1
            return
        else:
            self.held.add(key)
            if key == "w" and self.air_moves < 2:
                if self.dash_end_sec is not None:
                    # The end rule: a player with an air move left can steer.
                    self.dash_end_sec = None
                    self.dx = self._walk()
                self.dy = -JUMP_SPEED
                self.air_moves += 1
        if key in "ad" and self.dash_end_sec is None and self.air_moves < 2:
            self.dx = self._walk()

    def tick(self) -> None:
        self.now_sec += TICK_SEC
        if self.dash_end_sec is not None and self.now_sec <= self.dash_end_sec:
            self.x += self.dx * TICK_SEC
        elif self.dash_end_sec is not None:
            # Half a tick of dashing, then half of falling by the end rule.
            self.x += self.dx * TICK_SEC / 2
            self.dash_end_sec = None
            self.dx = self._walk() if self.air_moves < 2 else self.dx / 2
            self.x += self.dx * TICK_SEC / 2
            self.dy += self.gravity * TICK_SEC / 2
        else:
            super().tick()
        if self.y >= self.floor_y and self.dy >= 0:
            self.y, self.dy, self.air_moves = self.floor_y, 0.0, 0
            if self.dash_end_sec is None:
                self.dx = self._walk()

    def _walk(self) -> float:
        return WALK_SPEED * (("d" in self.held) - ("a" in self.held))


class FlyingArrow(_Body):
    """An arrow in free flight."""

    def __init__(self, x: float, y: float, dx: float, dy: float) -> None:
        super().__init__(x, y, dx, dy, ARROW_GRAVITY, ARROW_CAP)

    def touches_after_tick(self, player: KeyedPlayer) -> bool:
        """Move one tick; whether the arrow met the player on the way or after."""
        from_x, from_y = self.x, self.y
        self.tick()
        speed = math.hypot(self.dx, self.dy)
        head_x = self.x + self.dx / speed * ARROW_LENGTH
        head_y = self.y + self.dy / speed * ARROW_LENGTH
        points = [
            (ax + (bx - ax) * i / 20, ay + (by - ay) * i / 20)
            for ax, ay, bx, by in (
                (from_x, from_y, self.x, self.y),
                (self.x, self.y, head_x, head_y),
            )
            for i in range(21)
        ]
        return any(
            math.hypot(px - player.x, py - player.y) <= PLAYER_RADIUS
            for px, py in points
        )

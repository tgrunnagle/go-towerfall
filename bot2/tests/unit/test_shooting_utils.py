"""Unit tests for the rule-based bot's aiming, against the server's arrow flight."""

import math

import pytest

from bot.bots.shooting_utils import (
    Target,
    arc_is_clear,
    calculate_arrow_speed,
    solve_aim,
    wrapped_displacement,
)
from bot.models import GameState
from tests.unit.bot_states import make_blocks

TICK_SEC = 0.02
GRAVITY = 400.0
VELOCITY_CAP = 600.0
PLAYER_RADIUS = 20.0
FULL_CHARGE_SEC = 2.0


class _Body:
    """An object the server moves: old velocity first, then gravity and the cap."""

    def __init__(
        self, x: float, y: float, dx: float, dy: float, gravity: float
    ) -> None:
        self.x, self.y, self.dx, self.dy = x, y, dx, dy
        self.gravity = gravity

    def tick(self) -> None:
        self.x += self.dx * TICK_SEC
        self.y += self.dy * TICK_SEC
        self.dy += self.gravity * TICK_SEC
        self.dx = max(-VELOCITY_CAP, min(VELOCITY_CAP, self.dx))
        self.dy = max(-VELOCITY_CAP, min(VELOCITY_CAP, self.dy))


def closest_pass(
    target: Target, direction: tuple[float, float], charge_sec: float, flight_sec: float
) -> float:
    """How near the fired arrow's position comes to the target, at whole ticks."""
    speed = calculate_arrow_speed(charge_sec / FULL_CHARGE_SEC)
    arrow = _Body(0.0, 0.0, direction[0] * speed, direction[1] * speed, GRAVITY)
    body = _Body(
        target.dx,
        target.dy,
        target.velocity_x,
        target.velocity_y if target.falling else 0.0,
        GRAVITY if target.falling else 0.0,
    )
    nearest = math.inf
    for _ in range(round(flight_sec / TICK_SEC)):
        arrow.tick()
        body.tick()
        nearest = min(nearest, math.hypot(arrow.x - body.x, arrow.y - body.y))
    return nearest


def passes(target: Target, flight_sec: float = 0.5) -> list[float]:
    """The closest pass at every charge up to full for which there is an answer."""
    charges = [0.05 * i for i in range(1, 41)]
    return [
        closest_pass(target, direction, charge, flight_sec)
        for charge in charges
        if (direction := solve_aim(target, charge, flight_sec)) is not None
    ]


class TestArrowSpeed:
    def test_speed_follows_power(self) -> None:
        """E = P * power = m v^2 / 2, at 20 px per metre."""
        assert calculate_arrow_speed(1.0) == pytest.approx(math.sqrt(2000) * 20)
        assert calculate_arrow_speed(0.5) == pytest.approx(math.sqrt(1000) * 20)
        assert calculate_arrow_speed(0.0) == 0.0

    def test_power_is_clamped(self) -> None:
        assert calculate_arrow_speed(1.5) == calculate_arrow_speed(1.0)
        assert calculate_arrow_speed(-0.5) == 0.0


class TestWrappedDisplacement:
    """The wrap period is the room size plus 80 px on each axis."""

    @pytest.mark.parametrize(
        ("start", "end", "expected"),
        [
            ((100, 100), (300, 150), (200, 50)),
            ((20, 300), (760, 300), (-140, 0)),
            ((760, 300), (20, 300), (140, 0)),
            ((400, 20), (400, 580), (0, -120)),
        ],
    )
    def test_takes_the_shorter_way_on_each_axis(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        expected: tuple[float, float],
    ) -> None:
        assert wrapped_displacement(*start, *end, 800, 600) == pytest.approx(expected)


class TestSolveAim:
    """Every answer is flown with the server's tick, gravity and velocity cap."""

    @pytest.mark.parametrize("distance", [100.0, 200.0, 280.0])
    @pytest.mark.parametrize("side", [-1, 1])
    def test_hits_still_target(self, distance: float, side: int) -> None:
        """AC1.1"""
        found = passes(Target(dx=side * distance, dy=0.0))
        assert found
        assert max(found) <= PLAYER_RADIUS

    @pytest.mark.parametrize(
        ("target", "flight_sec"),
        [
            # 350 px away after 0.5 s, when the capped arrow has flown 306 px,
            # so only the longer limit of a full charge has an answer.
            pytest.param(Target(200.0, 0.0, velocity_x=300.0), 1.5, id="running away"),
            pytest.param(
                Target(200.0, 0.0, velocity_x=-300.0), 0.5, id="running closer"
            ),
            pytest.param(
                Target(200.0, 0.0, velocity_y=100.0, falling=True), 0.5, id="free fall"
            ),
        ],
    )
    def test_leads_moving_target(self, target: Target, flight_sec: float) -> None:
        """AC1.2"""
        found = passes(target, flight_sec)
        assert found
        assert max(found) <= PLAYER_RADIUS

    @pytest.mark.parametrize(
        "target",
        [
            pytest.param(Target(0.0, -240.0), id="above"),
            pytest.param(Target(0.0, 290.0), id="below"),
            pytest.param(Target(150.0, 280.0), id="below and aside"),
            pytest.param(
                Target(50.0, -250.0, velocity_y=500.0, falling=True), id="falling fast"
            ),
        ],
    )
    def test_models_the_velocity_cap(self, target: Target) -> None:
        """Steep shots run into the cap on the vertical axis."""
        found = passes(target)
        assert found
        assert max(found) <= PLAYER_RADIUS

    def test_long_flight(self) -> None:
        """A full charge reaches much further within 1.5 s."""
        target = Target(dx=700.0, dy=-100.0)
        assert solve_aim(target, FULL_CHARGE_SEC, 0.5) is None
        direction = solve_aim(target, FULL_CHARGE_SEC, 1.5)
        assert direction is not None
        assert closest_pass(target, direction, FULL_CHARGE_SEC, 1.5) <= PLAYER_RADIUS

    def test_no_answer_out_of_reach(self) -> None:
        assert solve_aim(Target(dx=2000.0, dy=0.0), FULL_CHARGE_SEC, 1.5) is None
        assert solve_aim(Target(dx=100.0, dy=0.0), 0.0, 0.5) is None

    def test_overlapping_target_is_not_shot_downward(self) -> None:
        """A downward shot would hit the floor under both players first."""
        assert solve_aim(Target(dx=0.0, dy=0.0), 0.25, 0.5) == (0.0, -1.0)
        assert solve_aim(Target(dx=0.0, dy=5.0), 0.25, 0.5) == (0.0, -1.0)


class TestArcIsClear:
    """A block counts only if the arrow touches it before the target."""

    @staticmethod
    def _clear(origin_x: float, target: Target, *blocks: tuple[float, float]) -> bool:
        state = GameState(
            blocks=make_blocks(*blocks),
            canvas_size_x=800,
            canvas_size_y=600,
        )
        direction = solve_aim(target, FULL_CHARGE_SEC, 0.5)
        assert direction is not None
        return arc_is_clear(
            state, (origin_x, 300.0), direction, target, FULL_CHARGE_SEC, 0.5
        )

    def test_block_between(self) -> None:
        target = Target(dx=200.0, dy=0.0)
        assert self._clear(200.0, target)
        assert not self._clear(200.0, target, (280.0, 280.0))

    def test_block_behind_the_target_or_off_the_arc(self) -> None:
        target = Target(dx=200.0, dy=0.0)
        assert self._clear(200.0, target, (440.0, 280.0), (280.0, 360.0))

    def test_block_past_the_edge(self) -> None:
        """The arc leaves on the left and comes back in on the right."""
        target = Target(dx=-200.0, dy=0.0)
        assert self._clear(20.0, target)
        assert not self._clear(20.0, target, (770.0, 280.0))

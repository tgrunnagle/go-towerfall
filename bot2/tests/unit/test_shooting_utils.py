"""Unit tests for the rule-based bot's aiming, against the server's arrow flight.

AC numbers refer to issue #168.
"""

import math

import numpy as np
import pytest

from bot.bots.shooting_utils import (
    Target,
    arc_is_clear,
    calculate_arrow_speed,
    solve_aim,
)
from bot.geometry import wrapped_displacement
from bot.models import GameState
from tests.unit.arrow_flight import FULL_CHARGE_SEC, PLAYER_RADIUS, closest_pass
from tests.unit.bot_states import make_blocks


def passes(target: Target, flight_sec: float = 0.5) -> list[float]:
    """The closest pass at every charge up to full for which there is an answer."""
    charges = [FULL_CHARGE_SEC * i / 40 for i in range(41)]
    return [
        closest_pass(target, direction, charge, flight_sec)
        for charge in charges
        if (direction := solve_aim(target, charge, flight_sec)) is not None
    ]


class TestArrowSpeed:
    def test_speed_follows_power(self) -> None:
        """#262: evenly from 15 m/s to 40 m/s, at 20 px per metre."""
        assert calculate_arrow_speed(0.0) == pytest.approx(300.0)
        assert calculate_arrow_speed(0.5) == pytest.approx(550.0)
        assert calculate_arrow_speed(1.0) == pytest.approx(800.0)

    def test_power_is_clamped(self) -> None:
        assert calculate_arrow_speed(1.5) == calculate_arrow_speed(1.0)
        assert calculate_arrow_speed(-0.5) == calculate_arrow_speed(0.0)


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
        """AC1.1: at every charge with an answer."""
        found = passes(Target(dx=side * distance, dy=0.0))
        assert found
        assert max(found) <= PLAYER_RADIUS

    @pytest.mark.parametrize(
        ("target", "flight_sec"),
        [
            # 450 px away after 0.5 s, when the fastest arrow has flown 400 px,
            # so only the longer limit of a full charge has an answer.
            pytest.param(Target(300.0, 0.0, velocity_x=300.0), 1.5, id="running away"),
            pytest.param(
                Target(200.0, 0.0, velocity_x=-300.0), 0.5, id="running closer"
            ),
            pytest.param(
                Target(200.0, 0.0, velocity_y=100.0, airborne=True), 0.5, id="free fall"
            ),
            pytest.param(
                Target(200.0, 0.0, velocity_y=-530.0, airborne=True), 1.5, id="jumping"
            ),
            # It falls at the players' cap, which is lower than the arrow's.
            pytest.param(
                Target(500.0, -400.0, velocity_y=600.0, airborne=True),
                1.5,
                id="falling at the cap",
            ),
        ],
    )
    def test_leads_moving_target(self, target: Target, flight_sec: float) -> None:
        """AC1.2: the arrow meets the target where it will be."""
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
                Target(50.0, -250.0, velocity_y=500.0, airborne=True), id="falling fast"
            ),
        ],
    )
    def test_hits_targets_above_and_below(self, target: Target) -> None:
        found = passes(target)
        assert found
        assert max(found) <= PLAYER_RADIUS

    def test_models_the_arrows_velocity_cap(self) -> None:
        """A shot this steep falls at the arrow's cap: without it, it would miss."""
        target = Target(
            360.0, 360.0, velocity_x=-300.0, velocity_y=300.0, airborne=True
        )
        found = passes(target, 1.5)
        assert found
        assert max(found) <= PLAYER_RADIUS

    def test_hits_targets_all_over_the_room(self) -> None:
        """AC2.1 of #262: targets at random, standing, running or airborne."""
        rng = np.random.default_rng(0)
        answers = 0
        for _ in range(3000):
            target = Target(
                dx=rng.uniform(-440.0, 440.0),
                dy=rng.uniform(-340.0, 340.0),
                velocity_x=float(rng.choice([-300.0, 0.0, 300.0])),
                velocity_y=rng.uniform(-530.0, 600.0),
                airborne=bool(rng.integers(2)),
            )
            charge_sec = rng.uniform(0.0, FULL_CHARGE_SEC)
            direction = solve_aim(target, charge_sec, 1.5)
            if direction is None:
                continue
            answers += 1
            # An aim at an overlapping target hits before the arrow moves.
            nearest = min(
                math.hypot(target.dx, target.dy),
                closest_pass(target, direction, charge_sec, 1.5),
            )
            assert nearest <= PLAYER_RADIUS, (target, charge_sec)
        assert answers > 2000

    def test_long_flight(self) -> None:
        """A full charge reaches much further within 1.5 s."""
        target = Target(dx=700.0, dy=-100.0)
        assert solve_aim(target, FULL_CHARGE_SEC, 0.5) is None
        direction = solve_aim(target, FULL_CHARGE_SEC, 1.5)
        assert direction is not None
        assert closest_pass(target, direction, FULL_CHARGE_SEC, 1.5) <= PLAYER_RADIUS

    def test_no_answer_out_of_reach(self) -> None:
        assert solve_aim(Target(dx=2000.0, dy=0.0), FULL_CHARGE_SEC, 1.5) is None
        # A tap flies, but not this far in time.
        assert solve_aim(Target(dx=200.0, dy=0.0), 0.0, 0.5) is None

    def test_overlapping_target_is_not_shot_downward(self) -> None:
        """A downward shot would hit the floor under both players first."""
        assert solve_aim(Target(dx=0.0, dy=0.0), 0.25, 0.5) == (0.0, -1.0)
        assert solve_aim(Target(dx=0.0, dy=5.0), 0.25, 0.5) == (0.0, -1.0)


class TestArcIsClear:
    """A block counts only if the arrow touches it before the target."""

    @staticmethod
    def _clear(
        target: Target,
        *blocks: tuple[float, float],
        origin: tuple[float, float] = (200.0, 300.0),
        charge_sec: float = FULL_CHARGE_SEC,
    ) -> bool:
        state = GameState(
            blocks=make_blocks(*blocks),
            canvas_size_x=800,
            canvas_size_y=600,
        )
        direction = solve_aim(target, charge_sec, 0.5)
        assert direction is not None
        return arc_is_clear(state, origin, direction, target, charge_sec, 0.5)

    def test_block_between(self) -> None:
        target = Target(dx=200.0, dy=0.0)
        assert self._clear(target)
        assert not self._clear(target, (280.0, 280.0))

    def test_block_behind_the_target_or_off_the_arc(self) -> None:
        target = Target(dx=200.0, dy=0.0)
        assert self._clear(target, (440.0, 280.0), (280.0, 360.0))

    def test_block_under_a_curved_arc(self) -> None:
        """A slow shot rises over the straight line and comes down on it again."""
        target = Target(dx=150.0, dy=0.0)
        # The arrow comes down into the first block, and passes below the second.
        # Without gravity it would pass over the first and hit the second.
        assert not self._clear(target, (280.0, 280.0), charge_sec=0.25)
        assert self._clear(target, (280.0, 235.0), charge_sec=0.25)

    def test_uses_the_arrows_velocity_cap(self) -> None:
        """Capped like a player, the arrow would touch other blocks on its way."""
        assert self._clear(Target(dx=200.0, dy=0.0), (340.0, 300.0))
        steep = Target(dx=30.0, dy=240.0)
        assert self._clear(steep, (220.0, 395.0))
        assert not self._clear(steep, (180.0, 430.0))

    def test_moving_target_meets_the_arrow_before_the_block(self) -> None:
        """The target starts behind the block and has run past it by then."""
        block = (350.0, 280.0)
        assert not self._clear(Target(dx=200.0, dy=0.0), block)
        assert self._clear(Target(dx=200.0, dy=0.0, velocity_x=-300.0), block)

    def test_block_past_the_side_edge(self) -> None:
        """The arc leaves on the left and comes back in on the right."""
        target = Target(dx=-200.0, dy=0.0)
        assert self._clear(target, origin=(20.0, 300.0))
        assert not self._clear(target, (770.0, 280.0), origin=(20.0, 300.0))

    def test_block_past_the_top_edge(self) -> None:
        """The arc leaves at the top and comes back in at the bottom."""
        target = Target(dx=0.0, dy=-200.0)
        assert self._clear(target, origin=(200.0, 20.0))
        assert not self._clear(target, (180.0, 550.0), origin=(200.0, 20.0))

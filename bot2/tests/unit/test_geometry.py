"""Unit tests for the geometry of a room whose edges wrap."""

import pytest

from bot.geometry import wrapped_displacement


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

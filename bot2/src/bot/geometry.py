"""Geometry of a room whose edges wrap, for the bots and the observation.

Coordinates are pixels with y pointing down.
"""

from bot.models import GAME_CONSTANTS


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

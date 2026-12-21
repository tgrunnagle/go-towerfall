"""Teams in a match, for the bots and the observation.

In a match with teams no arrow hurts its shooter's teammates, bounced or not.
"""

from collections.abc import Mapping

from bot.models import ArrowState, PlayerState

TEAM_SIZE: int = 2
"""Players per team in the rooms with teams training plays: two against two."""


def are_teammates(a: PlayerState, b: PlayerState) -> bool:
    """Whether two players are of the same team: both have one and it is the same."""
    return a.team is not None and b.team is not None and a.team == b.team


def is_enemy_arrow(
    arrow: ArrowState, own_id: str, players: Mapping[str, PlayerState]
) -> bool:
    """Whether an enemy shot the arrow, from the view of the player `own_id`.

    An enemy is neither the player nor one of its teammates. An arrow whose owner
    is not in `players` (one who left the room, or none) counts as an enemy's.
    """
    if arrow.owner_id == own_id:
        return False
    own = players.get(own_id)
    owner = players.get(arrow.owner_id) if arrow.owner_id is not None else None
    return own is None or owner is None or not are_teammates(own, owner)

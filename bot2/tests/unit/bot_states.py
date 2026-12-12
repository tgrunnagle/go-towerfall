"""Scripted game states for the rule-based bot's unit tests."""

from typing import Any

from bot.models import ArrowState, BlockState, GameState, PlayerState
from tests.unit.fake_training_server import block_state, player_state

START_SEC = 1_700_000_000.0
"""When `charging` presses, on the supplied time base."""

BLOCK_SIZE = 40.0


def make_blocks(*corners: tuple[float, float]) -> dict[str, BlockState]:
    """Square blocks of BLOCK_SIZE at the given top-left corners."""
    return {
        f"b{i}": BlockState.model_validate(block_state(f"b{i}", x, y, BLOCK_SIZE))
        for i, (x, y) in enumerate(corners)
    }


def bot_state(
    *,
    bot: dict[str, Any] | None = None,
    enemy: dict[str, Any] | None = None,
    with_enemy: bool = True,
    blocks: tuple[tuple[float, float], ...] = (),
    grounded_arrow_x: float | None = None,
) -> GameState:
    """A room of 800 x 600 px with the bot ("bot") and, by default, one "enemy".

    Both stand still at y 300, the bot at x 200 and the enemy at x 400.
    `bot` and `enemy` override arguments of `player_state`.
    """
    own = dict(bot or {})
    own.setdefault("x", 200.0)
    players = {"bot": player_state("bot", **own)}
    if with_enemy:
        theirs = dict(enemy or {})
        theirs.setdefault("x", 400.0)
        players["enemy"] = player_state("enemy", **theirs)
    arrows = {}
    if grounded_arrow_x is not None:
        arrows["arrow"] = ArrowState.model_validate(
            {
                "id": "arrow",
                "objectType": "arrow",
                "x": grounded_arrow_x,
                "y": 300.0,
                "dx": 0.0,
                "dy": 0.0,
                "ag": True,
            }
        )
    return GameState(
        players={k: PlayerState.model_validate(v) for k, v in players.items()},
        arrows=arrows,
        blocks=make_blocks(*blocks),
        canvas_size_x=800,
        canvas_size_y=600,
    )


def charging(**fields: Any) -> dict[str, Any]:
    """Fields of a bot that has been charging a shot since START_SEC."""
    return {"shooting": True, "shooting_start_time": START_SEC * 1000} | fields

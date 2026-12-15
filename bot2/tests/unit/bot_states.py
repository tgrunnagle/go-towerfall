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
    more_enemies: tuple[dict[str, Any], ...] = (),
    arrows: tuple[dict[str, Any], ...] = (),
    sim_time_sec: float | None = None,
) -> GameState:
    """A room of 800 x 600 px with the bot ("bot") and, by default, one "enemy".

    Both stand still at y 300, the bot at x 200 and the enemy at x 400.
    `bot`, `enemy` and `more_enemies` override arguments of `player_state`.
    `arrows` override the state of an arrow grounded at (400, 300).
    """
    own = dict(bot or {})
    own.setdefault("x", 200.0)
    players = {"bot": player_state("bot", **own)}
    if with_enemy:
        theirs = dict(enemy or {})
        theirs.setdefault("x", 400.0)
        players["enemy"] = player_state("enemy", **theirs)
    for i, fields in enumerate(more_enemies):
        players[f"enemy-{i}"] = player_state(f"enemy-{i}", **fields)
    return GameState(
        players={k: PlayerState.model_validate(v) for k, v in players.items()},
        arrows={
            f"arrow-{i}": ArrowState.model_validate(
                {
                    "id": f"arrow-{i}",
                    "objectType": "arrow",
                    "x": 400.0,
                    "y": 300.0,
                    "dx": 0.0,
                    "dy": 0.0,
                    "ag": True,
                }
                | fields
            )
            for i, fields in enumerate(arrows)
        },
        blocks=make_blocks(*blocks),
        canvas_size_x=800,
        canvas_size_y=600,
        sim_time_ms=None if sim_time_sec is None else round(sim_time_sec * 1000),
    )


def charging(**fields: Any) -> dict[str, Any]:
    """Fields of a bot that has been charging a shot since START_SEC."""
    return {"shooting": True, "shooting_start_time": START_SEC * 1000} | fields

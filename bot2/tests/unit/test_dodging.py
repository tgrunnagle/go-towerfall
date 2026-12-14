"""Unit tests for the rule-based bot's dodging. AC numbers refer to issue #225."""

from typing import Any

import pytest

from bot.bots import RuleBasedBot, RuleBasedBotConfig
from bot.models import GameState
from tests.unit.arrow_flight import FlyingArrow, KeyedPlayer
from tests.unit.bot_states import START_SEC, bot_state

BOT_X = 400.0
BOT_Y = 300.0
FLOOR = tuple((40.0 * i, BOT_Y + 20.0) for i in range(20))
"""Blocks whose top the bot stands on."""


def arrow_at(dx: float, dy: float, vx: float, vy: float, **fields: Any) -> dict:
    """An enemy arrow in flight, placed relative to the bot."""
    return {
        "x": BOT_X + dx,
        "y": BOT_Y + dy,
        "dx": vx,
        "dy": vy,
        "ag": False,
        "own": "enemy",
    } | fields


LEVEL = arrow_at(-150.0, -5.0, 800.0, 0.0)
"""A level arrow on course to hit, from the left."""


def scene(
    *arrows: dict[str, Any],
    bot: dict[str, Any] | None = None,
    blocks: tuple[tuple[float, float], ...] = (),
    enemy: dict[str, Any] | None = None,
) -> GameState:
    """The bot on the floor; the enemy near enough that it stands and shoots."""
    return bot_state(
        bot={"x": BOT_X, "y": BOT_Y} | (bot or {}),
        enemy=enemy or {"x": BOT_X + 200.0},
        blocks=FLOOR + blocks,
        arrows=arrows,
    )


def keys(bot: RuleBasedBot, state: GameState, now_sec: float = START_SEC) -> list[Any]:
    """The key events of one decision."""
    bot.update_state(state)
    return [event for event in bot.decide(now_sec) if len(event) == 2]


def flies_into_bot(
    arrow: dict[str, Any], ticks_per_decision: int, dodges: bool
) -> tuple[bool, KeyedPlayer]:
    """Whether the arrow hits a bot that decides every few ticks for 0.5 s."""
    bot = RuleBasedBot("bot", RuleBasedBotConfig(dodges=dodges))
    player = KeyedPlayer(BOT_X, BOT_Y)
    flight = FlyingArrow(arrow["x"], arrow["y"], arrow["dx"], arrow["dy"])
    for tick in range(25):
        if tick % ticks_per_decision == 0:
            state = scene(
                arrow
                | {"x": flight.x, "y": flight.y, "dx": flight.dx, "dy": flight.dy},
                bot={
                    "x": player.x,
                    "y": player.y,
                    "dx": player.dx,
                    "dy": player.dy,
                    "jump_count": player.air_moves,
                    "dashing": player.dash_end_sec is not None,
                    "dash_cooldown_until": player.cooldown_until_sec * 1000.0,
                },
            )
            for key, pressed in keys(bot, state, player.now_sec):
                player.send(key, pressed)
        player.tick()
        if flight.touches_after_tick(player):
            return True, player
    return False, player


class TestDodging:
    """The bot's one move gets it out of an arrow's way."""

    @pytest.mark.parametrize("ticks_per_decision", [1, 4], ids=["live", "training"])
    @pytest.mark.parametrize(
        "arrow",
        [
            pytest.param(LEVEL, id="level from the left"),
            pytest.param(arrow_at(150.0, -5.0, -800.0, 0.0), id="level from the right"),
            pytest.param(
                arrow_at(-150.0, -15.0, 500.0, 0.0), id="slow level from the left"
            ),
            pytest.param(
                arrow_at(150.0, -15.0, -500.0, 0.0), id="slow level from the right"
            ),
            pytest.param(arrow_at(0.0, -180.0, 0.0, 600.0), id="straight down"),
            pytest.param(arrow_at(-40.0, -180.0, 150.0, 600.0), id="steep from left"),
            pytest.param(arrow_at(40.0, -180.0, -150.0, 600.0), id="steep from right"),
        ],
    )
    def test_dodges_steep_and_level_arrows(
        self, arrow: dict[str, Any], ticks_per_decision: int
    ) -> None:
        """AC2.1: the arrow hits a bot that does not dodge, and misses one that does."""
        hit, _ = flies_into_bot(arrow, ticks_per_decision, dodges=False)
        assert hit
        hit, player = flies_into_bot(arrow, ticks_per_decision, dodges=True)
        assert not hit
        assert player.dash_presses in ([], [{"a"}], [{"d"}])

    def test_jumps_over_a_level_arrow_and_dashes_from_a_steep_one(self) -> None:
        """A dash cannot outrun a level arrow."""
        assert keys(RuleBasedBot("bot"), scene(LEVEL)) == [("w", True)]
        steep = arrow_at(-40.0, -180.0, 150.0, 600.0)
        assert ("space", True) in keys(RuleBasedBot("bot"), scene(steep))

    def test_dash_holds_only_the_chosen_move_key(self) -> None:
        """W and S would turn the dash diagonal, the other move key around."""
        bot = RuleBasedBot("bot")
        above = {"x": BOT_X + 300.0, "y": 100.0}
        # Walking right, with the usual jump's key still down.
        assert keys(bot, scene(enemy=above)) == [("d", True), ("w", True)]
        steep = arrow_at(40.0, -180.0, -150.0, 600.0)
        flying = {"dy": -50.0, "jump_count": 1}
        wall = ((BOT_X + 80.0, BOT_Y - 20.0),)
        sent = keys(bot, scene(steep, bot=flying, enemy=above, blocks=wall))
        assert sent == [
            ("w", False),
            ("s", False),
            ("d", False),
            ("a", True),
            ("space", True),
        ]
        # The next decision releases the dash key, and does not dodge it again.
        dashing = {"dx": -600.0, "jump_count": 2, "dashing": True}
        sent = keys(bot, scene(steep, bot=dashing, enemy=above))
        assert sent[0] == ("space", False)
        assert ("space", True) not in sent and ("w", True) not in sent

    def test_jump_presses_again_a_key_still_down(self) -> None:
        """The usual jump's key is released first, and after the dodge again."""
        bot = RuleBasedBot("bot")
        above = {"x": BOT_X, "y": 100.0}
        assert keys(bot, scene(enemy=above)) == [("w", True)]
        # The server dropped that jump, or the bot has landed since.
        assert keys(bot, scene(LEVEL, enemy=above)) == [("w", False), ("w", True)]
        assert ("w", False) in keys(bot, scene(LEVEL, enemy=above))

    @pytest.mark.parametrize(("wall_x", "key"), [(80.0, "a"), (-120.0, "d")])
    def test_dashes_away_from_a_near_block(self, wall_x: float, key: str) -> None:
        """Less than 90 px of room on one side closes the dash there."""
        steep = arrow_at(0.0, -180.0, 0.0, 600.0)
        state = scene(steep, blocks=((BOT_X + wall_x, BOT_Y - 20.0),))
        assert (key, True) in keys(RuleBasedBot("bot"), state)

    @pytest.mark.parametrize(
        ("dashed_sec", "expected"), [(0.1, [("w", True)]), (0.0, [])]
    )
    def test_counts_the_dash_in_progress(
        self, dashed_sec: float, expected: list[Any]
    ) -> None:
        """An arrow from behind catches a dash that ends soon, not one just begun."""
        cooldown_until_sec = START_SEC - dashed_sec + 0.5
        dashing = {
            "dx": 600.0,
            "dashing": True,
            "dash_cooldown_until": cooldown_until_sec * 1000.0,
        }
        behind = arrow_at(-215.0, -5.0, 800.0, 0.0)
        assert keys(RuleBasedBot("bot"), scene(behind, bot=dashing)) == expected

    def test_counts_the_wall_that_stops_the_walk(self) -> None:
        """The arrow falls where the wall holds the bot; without it, behind the bot."""
        walking = {"dx": 300.0}
        arrow = arrow_at(10.0, -180.0, 0.0, 600.0)
        wall = ((BOT_X + 30.0, BOT_Y - 20.0),)
        sent = keys(RuleBasedBot("bot"), scene(arrow, bot=walking, blocks=wall))
        assert sent[-2:] == [("a", True), ("space", True)]
        assert keys(RuleBasedBot("bot"), scene(arrow, bot=walking)) == [("d", False)]

    def test_keeps_shooting_while_it_dodges(self) -> None:
        bot = RuleBasedBot("bot")
        bot.update_state(scene(LEVEL))
        assert [e[0] for e in bot.decide(START_SEC)] == ["w", "mouse_left"]

    @pytest.mark.parametrize(
        ("arrow", "bot", "blocks"),
        [
            pytest.param(LEVEL | {"own": "bot"}, {}, (), id="its own"),
            pytest.param(
                LEVEL | {"ag": True, "dx": 0.0, "x": BOT_X - 35.0}, {}, (), id="landed"
            ),
            pytest.param(LEVEL | {"d": True}, {}, (), id="destroyed"),
            pytest.param(arrow_at(-150.0, -5.0, -800.0, 0.0), {}, (), id="flies away"),
            pytest.param(arrow_at(-150.0, -70.0, 800.0, 0.0), {}, (), id="flies over"),
            pytest.param(arrow_at(-350.0, -20.0, 800.0, 0.0), {}, (), id="far away"),
            pytest.param(
                LEVEL, {}, ((BOT_X - 120.0, BOT_Y - 20.0),), id="stopped by a block"
            ),
            pytest.param(LEVEL, {"jump_count": 2}, (), id="no air move left"),
        ],
    )
    def test_does_not_dodge(
        self,
        arrow: dict[str, Any],
        bot: dict[str, Any],
        blocks: tuple[tuple[float, float], ...],
    ) -> None:
        """AC2.2: the bot decides as if the arrow were not there."""
        without = keys(RuleBasedBot("bot"), scene(bot=bot, blocks=blocks))
        assert (
            keys(RuleBasedBot("bot"), scene(arrow, bot=bot, blocks=blocks)) == without
        )

    def test_does_not_dash_during_the_cooldown(self) -> None:
        """AC2.2: the server would drop the press."""
        steep = arrow_at(0.0, -180.0, 0.0, 600.0)
        state = scene(steep, bot={"dash_cooldown_until": (START_SEC + 0.4) * 1000})
        for now_sec in (START_SEC, START_SEC + 0.39):
            assert keys(RuleBasedBot("bot"), state, now_sec) == []
        sent = keys(RuleBasedBot("bot"), state, START_SEC + 0.4)
        assert ("space", True) in sent

    def test_dodges_each_arrow_once(self) -> None:
        bot = RuleBasedBot("bot")
        assert keys(bot, scene(LEVEL)) == [("w", True)]
        # As if the server had dropped the jump: the arrow still threatens it.
        assert keys(bot, scene(LEVEL)) == [("w", False)]
        assert keys(bot, scene(LEVEL)) == []
        assert keys(bot, scene(LEVEL, LEVEL)) == [("w", True)]

    def test_does_nothing_when_no_move_helps(self) -> None:
        """An arrow this near hits whatever the bot does."""
        near = arrow_at(-45.0, -5.0, 800.0, 0.0)
        assert keys(RuleBasedBot("bot"), scene(near)) == []

    def test_dodging_can_be_turned_off(self) -> None:
        bot = RuleBasedBot("bot", RuleBasedBotConfig(dodges=False))
        assert keys(bot, scene(LEVEL)) == []

    def test_dodges_an_arrow_from_across_the_edge(self) -> None:
        """The wrap period is 880 px: the arrow comes round at x -40."""
        state = scene(
            LEVEL | {"x": 815.0}, bot={"x": 60.0}, enemy={"x": 260.0}, blocks=()
        )
        assert keys(RuleBasedBot("bot"), state) == [("w", True)]

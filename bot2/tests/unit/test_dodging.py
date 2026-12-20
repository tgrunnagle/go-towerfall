"""Unit tests for the rule-based bot's dodging. AC numbers refer to issue #225,
unless they name #459."""

from typing import Any

import pytest

from bot.bots import RuleBasedBot, RuleBasedBotConfig
from bot.bots.dodging import Dodge, _path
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
    more_players: tuple[dict[str, Any], ...] = (),
) -> GameState:
    """The bot on the floor; the enemy near enough that it stands and shoots.

    `more_players` are further players, "enemy-0" and on, of any team.
    """
    return bot_state(
        bot={"x": BOT_X, "y": BOT_Y} | (bot or {}),
        enemy=enemy or {"x": BOT_X + 200.0},
        blocks=FLOOR + blocks,
        more_enemies=more_players,
        arrows=arrows,
    )


def keys(bot: RuleBasedBot, state: GameState, now_sec: float = START_SEC) -> list[Any]:
    """The key events of one decision."""
    bot.update_state(state)
    return [event for event in bot.decide(now_sec) if len(event) == 2]


def as_state(player: KeyedPlayer) -> dict[str, Any]:
    """The player as the bot sees it: arguments of `player_state`."""
    return {
        "x": player.x,
        "y": player.y,
        "dx": player.dx,
        "dy": player.dy,
        "jump_count": player.air_moves,
        "dashing": player.dash_end_sec is not None,
        "dash_cooldown_until": player.cooldown_until_sec * 1000.0,
    }


def flies_into_bot(
    arrow: dict[str, Any],
    ticks_per_decision: int,
    dodges: bool,
    start: dict[str, Any] | None = None,
) -> tuple[bool, KeyedPlayer]:
    """Whether the arrow hits a bot that decides every few ticks for 0.5 s."""
    bot = RuleBasedBot("bot", RuleBasedBotConfig(dodges=dodges))
    player = KeyedPlayer(BOT_X, BOT_Y, **(start or {}))
    flight = FlyingArrow(arrow["x"], arrow["y"], arrow["dx"], arrow["dy"])
    for tick in range(25):
        if tick % ticks_per_decision == 0:
            state = scene(
                arrow
                | {"x": flight.x, "y": flight.y, "dx": flight.dx, "dy": flight.dy},
                bot=as_state(player),
            )
            for key, pressed in keys(bot, state, player.now_sec):
                player.send(key, pressed)
        player.tick()
        if flight.touches_after_tick(player):
            return True, player
    return False, player


def assert_path_follows_server(
    start: dict[str, Any], held: str | None, dodge: Dodge | None
) -> None:
    """The simulated path of a move is the one the server's rules give."""
    player = KeyedPlayer(BOT_X, BOT_Y, **start)
    if held is not None:
        player.send(held, True)
    own = scene(bot=as_state(player))
    # `_path` does not check the cooldown, so the double may dash too. Cleared only
    # now: the state above needs it for the dash in progress.
    player.cooldown_until_sec = 0.0
    boxes = [block.bounds for block in own.blocks.values()]
    walk_dx = 300.0 if held else 0.0
    path = _path(own, own.players["bot"], 0.0, walk_dx, boxes, dodge)

    if dodge is Dodge.JUMP:
        player.send("w", True)
    elif dodge is not None:
        player.send("a", False)
        player.send("d", False)
        player.send("a" if dodge is Dodge.DASH_LEFT else "d", True)
        player.send("space", True)
    for x, y in path:
        player.tick()
        assert (x, y) == pytest.approx((player.x, player.y), abs=1.0)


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

    @pytest.mark.parametrize("ticks_per_decision", [1, 4], ids=["live", "training"])
    @pytest.mark.parametrize(
        ("start", "arrow"),
        [
            pytest.param(
                {"height": 60.0, "dy": 50.0, "air_moves": 1},
                arrow_at(0.0, -200.0, 0.0, 600.0),
                id="a dash that commits it",
            ),
            pytest.param(
                {"dx": 600.0, "dash_left_sec": 0.05},
                arrow_at(-200.0, -5.0, 800.0, 0.0),
                id="a dash in progress",
            ),
        ],
    )
    def test_dodges_on_the_move(
        self, start: dict[str, Any], arrow: dict[str, Any], ticks_per_decision: int
    ) -> None:
        hit, _ = flies_into_bot(arrow, ticks_per_decision, dodges=False, start=start)
        assert hit
        hit, _ = flies_into_bot(arrow, ticks_per_decision, dodges=True, start=start)
        assert not hit

    @pytest.mark.parametrize("dodge", [None, *Dodge])
    @pytest.mark.parametrize("held", [None, "d"])
    @pytest.mark.parametrize(
        "start",
        [
            pytest.param({}, id="on the floor"),
            pytest.param({"height": 60.0, "dy": -100.0, "air_moves": 1}, id="rising"),
            pytest.param({"height": 20.0, "dy": 200.0, "air_moves": 1}, id="landing"),
            pytest.param({"dx": 600.0, "dash_left_sec": 0.05}, id="dashing"),
            pytest.param(
                {"height": 60.0, "dx": 600.0, "dash_left_sec": 0.05, "air_moves": 1},
                id="dashing in the air",
            ),
        ],
    )
    def test_simulated_moves_follow_the_server(
        self, start: dict[str, Any], held: str | None, dodge: Dodge | None
    ) -> None:
        """Every move from every start leads where the server's rules take it."""
        assert_path_follows_server(start, held, dodge)

    @pytest.mark.parametrize("held", [None, "d"])
    def test_simulated_landing_gives_the_steering_back(self, held: str | None) -> None:
        """A committed player keeps its speed until it lands, then walks by its keys."""
        committed = {"height": 20.0, "dx": -300.0, "dy": 200.0, "air_moves": 2}
        assert_path_follows_server(committed, held, None)

    @pytest.mark.parametrize(("side", "key"), [(-1.0, "d"), (1.0, "a")])
    def test_takes_the_move_that_leads_furthest_away(
        self, side: float, key: str
    ) -> None:
        """Every move clears this arrow: a jump by 38 px, the dashes by 64 and 107."""
        arrow = arrow_at(side * 100.0, -120.0, -side * 400.0, 400.0)
        sent = keys(RuleBasedBot("bot"), scene(arrow))
        assert sent[-2:] == [(key, True), ("space", True)]

    def test_judges_a_move_over_half_a_second(self) -> None:
        """The jump keeps 55 px away and the dash 46; over 0.4 s the dash does better."""
        arrow = arrow_at(-120.0, -10.0, 500.0, -100.0)
        assert keys(RuleBasedBot("bot"), scene(arrow)) == [("w", True)]

    @pytest.mark.parametrize(("gap", "is_open"), [(89.0, False), (91.0, True)])
    @pytest.mark.parametrize(("side", "key"), [(-1.0, "d"), (1.0, "a")])
    def test_dash_needs_90_px_of_room(
        self, side: float, key: str, gap: float, is_open: bool
    ) -> None:
        """The dash towards the wall is the best move, if it is open."""
        arrow = arrow_at(side * 100.0, -120.0, -side * 400.0, 400.0)
        left = BOT_X + 20.0 + gap if key == "d" else BOT_X - 20.0 - gap - 40.0
        sent = keys(RuleBasedBot("bot"), scene(arrow, blocks=((left, BOT_Y - 20.0),)))
        assert ((key, True) in sent) is is_open

    @pytest.mark.parametrize(
        ("arrows", "expected"),
        [
            pytest.param(
                (arrow_at(-150.0, -200.0, 800.0, 0.0), LEVEL),
                ("w", True),
                id="after a harmless one",
            ),
            pytest.param(
                (
                    arrow_at(-45.0, -5.0, 800.0, 0.0),
                    arrow_at(0.0, -180.0, 0.0, 600.0),
                ),
                ("space", True),
                id="after one no move helps against",
            ),
        ],
    )
    def test_dodges_a_later_arrow(
        self, arrows: tuple[dict[str, Any], ...], expected: tuple[str, bool]
    ) -> None:
        assert expected in keys(RuleBasedBot("bot"), scene(*arrows))

    @pytest.mark.parametrize(
        ("arrow", "expected"),
        [
            pytest.param(
                arrow_at(-150.0, -33.0, 800.0, 0.0), [("w", True)], id="27 px"
            ),
            pytest.param(arrow_at(35.0, -180.0, 0.0, 600.0), [], id="35 px"),
        ],
    )
    def test_dodges_what_comes_within_30_px(
        self, arrow: dict[str, Any], expected: list[Any]
    ) -> None:
        assert keys(RuleBasedBot("bot"), scene(arrow)) == expected

    @pytest.mark.parametrize(
        ("after_sec", "arrow", "walks"),
        [
            pytest.param(0.48, LEVEL, False, id="during the dodge"),
            pytest.param(0.52, LEVEL, True, id="after it"),
            pytest.param(0.1, LEVEL | {"ag": True}, True, id="arrow landed"),
            pytest.param(0.1, LEVEL | {"d": True}, True, id="arrow destroyed"),
        ],
    )
    def test_walks_again_after_a_dodge(
        self, after_sec: float, arrow: dict[str, Any], walks: bool
    ) -> None:
        bot = RuleBasedBot("bot")
        far = {"x": BOT_X + 350.0}
        assert keys(bot, scene(LEVEL, enemy=far)) == [("w", True)]
        sent = keys(bot, scene(arrow, enemy=far), START_SEC + after_sec)
        assert (("d", True) in sent) is walks

    def test_releases_the_dash_keys_when_it_walks_again(self) -> None:
        """The server steers by the held keys, so the dash's may not stay down."""
        bot = RuleBasedBot("bot")
        far = {"x": BOT_X + 350.0}
        steep = arrow_at(0.0, -180.0, 0.0, 600.0)
        assert keys(bot, scene(steep, enemy=far))[-2:] == [("a", True), ("space", True)]
        walking = scene(steep, bot={"dx": -300.0}, enemy=far)
        assert keys(bot, walking, START_SEC + 0.52) == [
            ("space", False),
            ("a", False),
            ("d", True),
        ]

    def test_jumps_over_a_level_arrow_and_dashes_from_a_steep_one(self) -> None:
        """A dash cannot outrun a level arrow this fast."""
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
        """A wall on one side leaves the other."""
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

    def test_does_not_dodge_a_teammates_arrow(self) -> None:
        """#459 AC2.1: a teammate's arrow cannot hit the bot, so it keeps walking
        towards its enemy."""
        bot = {"team": 1}
        enemy = {"x": BOT_X + 350.0, "team": 2}
        mate = ({"x": BOT_X - 300.0, "team": 1},)
        arrow = LEVEL | {"own": "enemy-0"}
        without = keys(RuleBasedBot("bot"), scene(bot=bot, enemy=enemy))
        assert without == [("d", True)]
        sent = keys(
            RuleBasedBot("bot"),
            scene(arrow, bot=bot, enemy=enemy, more_players=mate),
        )
        assert sent == without
        # The same arrow from a player of the other team is dodged.
        theirs = ({"x": BOT_X - 300.0, "team": 2},)
        sent = keys(
            RuleBasedBot("bot"),
            scene(arrow, bot=bot, enemy=enemy, more_players=theirs),
        )
        assert sent == [("w", True)]

    @pytest.mark.parametrize(
        ("owner", "bot", "shooter"),
        [
            pytest.param("enemy-0", {"team": 1}, {"team": 2}, id="the other team"),
            pytest.param("enemy-0", {}, {}, id="no teams"),
            pytest.param("enemy-0", {"team": 1}, {}, id="a shooter of no team"),
            pytest.param("gone", {"team": 1}, {"team": 1}, id="an owner who left"),
            pytest.param("gone", {}, {}, id="an owner who left, no teams"),
            pytest.param(None, {"team": 1}, {"team": 1}, id="no owner"),
        ],
    )
    def test_dodges_enemy_arrows_with_teams(
        self, owner: str | None, bot: dict[str, Any], shooter: dict[str, Any]
    ) -> None:
        """#459 AC2.2: an arrow an enemy shot is dodged as before teams."""
        enemy = {"x": BOT_X + 200.0, "team": 2}
        players = ({"x": BOT_X - 300.0} | shooter,)
        arrow = LEVEL | {"own": owner}
        state = scene(arrow, bot=bot, enemy=enemy, more_players=players)
        assert keys(RuleBasedBot("bot"), state) == [("w", True)]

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

    @pytest.mark.parametrize(
        "distance",
        [
            pytest.param(45.0, id="hits whatever it does"),
            pytest.param(75.0, id="28 px at best"),
        ],
    )
    def test_does_nothing_when_no_move_helps(self, distance: float) -> None:
        """A move has to keep the arrow at least 30 px away."""
        near = arrow_at(-distance, -5.0, 800.0, 0.0)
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

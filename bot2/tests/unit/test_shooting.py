"""Unit tests for the rule-based bot's shooting.

AC numbers refer to issue #168.
"""

import math
from typing import Any

import numpy as np
import pytest

from bot.bots import RuleBasedBot, RuleBasedBotConfig
from bot.bots.base_bot import BotAction
from bot.bots.shooting_utils import Target, unit_vector
from bot.models import GameState
from tests.unit.arrow_flight import FULL_CHARGE_SEC, closest_pass
from tests.unit.bot_states import START_SEC, bot_state, charging

HIT_PX = 10.0
"""A pass this close means the aim was right; a grazing 20 px could be luck."""


def clicks(bot: RuleBasedBot, state: GameState, now_sec: float) -> list[Any]:
    """The mouse events of one decision."""
    bot.update_state(state)
    return [e for e in bot.decide(now_sec) if e[0] == "mouse_left"]


class TestRuleBasedBotShooting:
    """The bot's clicks for scripted states."""

    def test_shoots_at_zero_distance(self) -> None:
        """AC1.3: an arrow aimed at its shooter's own position would not fly."""
        bot = RuleBasedBot("bot")
        state = bot_state(bot=charging(), enemy={"x": 200.0})
        assert clicks(bot, state, START_SEC + 0.24) == []
        [(_, pressed, x, y)] = clicks(bot, state, START_SEC + 0.25)
        assert pressed is False
        assert (x, y) != (200.0, 300.0)

    @pytest.mark.parametrize("y", [-40.0, 0.0, 300.0, 640.0])
    def test_press_point_is_in_room(self, y: float) -> None:
        """AC1.4: the server drops a press outside the room."""
        for x in range(-40, 401, 20):
            [(_, pressed, press_x, press_y)] = clicks(
                RuleBasedBot("bot"), bot_state(bot={"x": float(x), "y": y}), START_SEC
            )
            assert pressed is True
            assert 0 <= press_x <= 800
            assert 0 <= press_y <= 600

    def test_presses_at_any_distance(self) -> None:
        for enemy_x in (200.0, 210.0, 640.0):
            [click] = clicks(
                RuleBasedBot("bot"), bot_state(enemy={"x": enemy_x}), START_SEC
            )
            assert click[1] is True

    def test_dropped_press_is_retried(self) -> None:
        """AC1.5: the charge is what the server reports, not what was sent."""
        bot = RuleBasedBot("bot")
        idle = bot_state()
        assert [c[1] for c in clicks(bot, idle, START_SEC)] == [True]
        for i in range(1, 40):
            assert [c[1] for c in clicks(bot, idle, START_SEC + 0.08 * i)] == [True]

    @pytest.mark.parametrize(
        ("cooldown_left_ms", "pressed"),
        [(None, True), (1000.0, False), (1.0, False), (0.0, True), (-1000.0, True)],
    )
    def test_no_press_during_cooldown(
        self, cooldown_left_ms: float | None, pressed: bool
    ) -> None:
        """#159 AC4.1: no press while the cooldown ends after the supplied time."""
        until = (
            None if cooldown_left_ms is None else START_SEC * 1000 + cooldown_left_ms
        )
        state = bot_state(bot={"shot_cooldown_until": until})
        sent = [click[1] for click in clicks(RuleBasedBot("bot"), state, START_SEC)]
        assert sent == ([True] if pressed else [])

    def test_no_press_without_arrows(self) -> None:
        state = bot_state(bot={"arrow_count": 0})
        assert clicks(RuleBasedBot("bot"), state, START_SEC) == []

    def test_blocked_shot_waits_for_full_charge(self) -> None:
        """AC1.6: a block holds the shot back, but never into the break."""
        bot = RuleBasedBot("bot")
        wall = tuple((280.0, 40.0 * row) for row in range(15))
        clear, blocked = (
            bot_state(bot=charging()),
            bot_state(bot=charging(), blocks=wall),
        )
        released = [
            t / 100
            for t in range(0, 80, 4)
            if clicks(RuleBasedBot("bot"), clear, START_SEC + t / 100)
        ]
        assert released
        for t in range(0, 80, 4):
            assert clicks(bot, blocked, START_SEC + t / 100) == []
        assert [c[1] for c in clicks(bot, blocked, START_SEC + 0.8)] == [False]

    def test_out_of_reach_shot_is_released_at_full_charge(self) -> None:
        """With no arc at all, the shot goes straight at the enemy."""
        # Faster than any player runs: inside the room, only such an enemy gets
        # out of a full charge's reach.
        enemy = {"x": 620.0, "y": 240.0, "dx": 600.0}
        state = bot_state(bot=charging(y=560.0), enemy=enemy)
        bot = RuleBasedBot("bot")
        assert clicks(bot, state, START_SEC + 0.76) == []
        [(_, pressed, x, y)] = clicks(bot, state, START_SEC + 0.8)
        assert pressed is False
        assert unit_vector(x - 200.0, y - 560.0) == pytest.approx(
            unit_vector(420.0, -320.0)
        )

    def test_releases_when_enemy_dies(self) -> None:
        """AC1.7: the arrow goes down, where it can be picked up."""
        bot = RuleBasedBot("bot")
        dead = {"dead": True}
        [(_, pressed, x, y)] = clicks(
            bot, bot_state(bot=charging(), enemy=dead), START_SEC + 0.08
        )
        assert pressed is False
        assert x == 200.0 and y > 300.0
        assert clicks(bot, bot_state(enemy=dead), START_SEC + 0.16) == []
        assert [c[1] for c in clicks(bot, bot_state(), START_SEC + 5.0)] == [True]

    def test_aims_across_the_edge(self) -> None:
        """AC1.8: 140 px to the left across the edge, against 740 px directly."""
        state = bot_state(bot=charging(x=20.0), enemy={"x": 760.0})
        [(_, pressed, x, _y)] = clicks(RuleBasedBot("bot"), state, START_SEC + 1.0)
        assert pressed is False
        assert x < 20.0

    def test_aim_error_is_seeded(self) -> None:
        """AC1.9: the seed decides the error, and changes nothing when there is none."""

        def events(aim_error_deg: float, seed: int) -> list[list[BotAction]]:
            bot = RuleBasedBot(
                "bot",
                RuleBasedBotConfig(aim_error_deg=aim_error_deg),
                np.random.default_rng(seed),
            )
            result = []
            for state, t in (
                (bot_state(), 0.0),
                (bot_state(bot=charging()), 1.0),
                (bot_state(bot=charging()), 1.0),
            ):
                bot.update_state(state)
                result.append(bot.decide(START_SEC + t))
            return result

        assert events(0.0, seed=1) == events(0.0, seed=2)
        assert events(6.0, seed=1) == events(6.0, seed=1)
        first, second = events(6.0, seed=1), events(6.0, seed=2)
        assert first[0] == second[0]
        assert first[1] != second[1]
        # Each shot draws its own error.
        assert first[1] != first[2]

    def test_aim_error_is_in_degrees(self) -> None:
        """The setting is the standard deviation of the shots' rotation."""
        state = bot_state(bot=charging())

        def angle(bot: RuleBasedBot) -> float:
            [(_, _, x, y)] = clicks(bot, state, START_SEC + 1.0)
            return math.degrees(math.atan2(y - 300.0, x - 200.0))

        exact = angle(RuleBasedBot("bot"))
        bot = RuleBasedBot(
            "bot", RuleBasedBotConfig(aim_error_deg=6.0), np.random.default_rng(0)
        )
        errors = [angle(bot) - exact for _ in range(500)]
        assert np.std(errors) == pytest.approx(6.0, rel=0.15)
        assert np.mean(errors) == pytest.approx(0.0, abs=1.0)

    @pytest.mark.parametrize(
        ("enemy", "target"),
        [
            # Above the bot, so that a shot not led sideways misses.
            pytest.param(
                {"x": 250.0, "y": 100.0, "dx": -300.0},
                Target(50.0, -200.0, velocity_x=-300.0),
                id="running left",
            ),
            pytest.param(
                {"x": 150.0, "y": 100.0, "dx": 300.0},
                Target(-50.0, -200.0, velocity_x=300.0),
                id="running right",
            ),
            pytest.param(
                {"dy": -200.0, "jump_count": 1},
                Target(200.0, 0.0, velocity_y=-200.0, airborne=True),
                id="jumping",
            ),
            pytest.param(
                {"x": 480.0, "dy": -530.0, "jump_count": 1},
                Target(280.0, 0.0, velocity_y=-530.0, airborne=True),
                id="just jumped",
            ),
            pytest.param(
                {"dy": 0.0, "jump_count": 1},
                Target(200.0, 0.0, airborne=True),
                id="at the top of a jump",
            ),
            pytest.param(
                {"dy": 200.0},
                Target(200.0, 0.0, velocity_y=200.0, airborne=True),
                id="walked off a ledge",
            ),
            pytest.param({"dy": 28.0}, Target(200.0, 0.0), id="on the ground"),
            pytest.param(
                # Far enough away that gravity, which a dash has none of, matters.
                {
                    "x": 480.0,
                    "dx": -424.0,
                    "dy": -424.0,
                    "jump_count": 1,
                    "dashing": True,
                },
                Target(280.0, 0.0, velocity_x=-424.0, velocity_y=-424.0, dashing=True),
                id="dashing",
            ),
        ],
    )
    def test_leads_the_observed_motion(
        self, enemy: dict[str, Any], target: Target
    ) -> None:
        """The shot hits where the enemy will be, not where it is."""
        charge_sec = 0.76
        [(_, pressed, x, y)] = clicks(
            RuleBasedBot("bot"),
            bot_state(bot=charging(), enemy=enemy),
            START_SEC + charge_sec,
        )
        assert pressed is False
        assert (
            closest_pass(target, unit_vector(x - 200.0, y - 300.0), charge_sec, 0.5)
            <= HIT_PX
        )

    def test_full_charge_takes_a_longer_arc(self) -> None:
        """Past the reach of a 0.5 s flight, a full charge still hits."""
        target = Target(dx=420.0, dy=100.0)
        state = bot_state(bot=charging(), enemy={"x": 620.0, "y": 400.0})
        bot = RuleBasedBot("bot")
        assert clicks(bot, state, START_SEC + 0.76) == []
        [(_, pressed, x, y)] = clicks(bot, state, START_SEC + 0.8)
        assert pressed is False
        direction = unit_vector(x - 200.0, y - 300.0)
        assert closest_pass(target, direction, FULL_CHARGE_SEC, 1.5) <= HIT_PX
        straight = unit_vector(target.dx, target.dy)
        assert closest_pass(target, straight, FULL_CHARGE_SEC, 1.5) > HIT_PX

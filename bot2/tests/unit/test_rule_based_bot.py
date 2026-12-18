"""Unit tests for rule-based bot movement behaviors.

AC numbers refer to issue #168.
"""

from typing import Any
from unittest.mock import AsyncMock

import pytest

from bot.bots import (
    LIVE_RULE_BASED_CONFIG,
    BaseBot,
    RuleBasedBot,
    RuleBasedBotConfig,
    RuleBasedBotRunner,
)
from bot.models import GAME_CONSTANTS, GameState, GameUpdate, PlayerState
from tests.unit.bot_states import START_SEC, bot_state, charging
from tests.unit.fake_training_server import player_state


def _nearest_enemy(bot: RuleBasedBot) -> PlayerState | None:
    own = bot.get_own_player()
    assert bot.current_state is not None and own is not None
    return bot._find_nearest_enemy(bot.current_state, own)


def keys(bot: RuleBasedBot, state: GameState, now_sec: float = START_SEC) -> list[Any]:
    """The key events of one decision."""
    bot.update_state(state)
    return [event for event in bot.decide(now_sec) if len(event) == 2]


class TestBaseBot:
    """Tests for the BaseBot abstract class."""

    @pytest.fixture
    def game_state(self) -> GameState:
        """Create a sample game state with multiple players."""
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot1",
                        "x": 100.0,
                        "y": 200.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-2": {
                        "id": "player-2",
                        "objectType": "player",
                        "name": "Enemy1",
                        "x": 300.0,
                        "y": 200.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 3.14,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-3": {
                        "id": "player-3",
                        "objectType": "player",
                        "name": "Enemy2",
                        "x": 600.0,
                        "y": 200.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 3.14,
                        "rad": 20.0,
                        "h": 50,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 2,
                    },
                },
                "events": [],
            }
        )
        return GameState.from_update(update)

    def test_get_own_player(self, game_state: GameState) -> None:
        """Test BaseBot.get_own_player returns the correct player."""
        bot = RuleBasedBot("player-1")
        bot.update_state(game_state)

        own_player = bot.get_own_player()
        assert own_player is not None
        assert own_player.id == "player-1"
        assert own_player.name == "Bot1"

    def test_get_own_player_returns_none_without_state(self) -> None:
        """Test get_own_player returns None when no state is set."""
        bot = RuleBasedBot("player-1")
        assert bot.get_own_player() is None

    def test_get_enemies(self, game_state: GameState) -> None:
        """Test BaseBot.get_enemies returns only alive enemies."""
        bot = RuleBasedBot("player-1")
        bot.update_state(game_state)

        enemies = bot.get_enemies()
        assert len(enemies) == 2
        assert all(e.id != "player-1" for e in enemies)
        assert all(not e.dead for e in enemies)

    def test_get_enemies_excludes_dead(self, game_state: GameState) -> None:
        """Test get_enemies excludes dead players."""
        game_state.players["player-2"].dead = True

        bot = RuleBasedBot("player-1")
        bot.update_state(game_state)

        enemies = bot.get_enemies()
        assert len(enemies) == 1
        assert enemies[0].id == "player-3"

    def test_get_enemies_returns_empty_without_state(self) -> None:
        """Test get_enemies returns empty list when no state is set."""
        bot = RuleBasedBot("player-1")
        assert bot.get_enemies() == []


class TestRuleBasedBotFindNearestEnemy:
    """Tests for RuleBasedBot._find_nearest_enemy."""

    @pytest.fixture
    def game_state(self) -> GameState:
        """Create a game state with bot and multiple enemies at different distances."""
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot",
                        "x": 100.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-2": {
                        "id": "player-2",
                        "objectType": "player",
                        "name": "NearEnemy",
                        "x": 200.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-3": {
                        "id": "player-3",
                        "objectType": "player",
                        "name": "FarEnemy",
                        "x": 500.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                },
                "events": [],
            }
        )
        return GameState.from_update(update)

    def test_finds_nearest_enemy(self, game_state: GameState) -> None:
        """Bot should target closest enemy."""
        bot = RuleBasedBot("player-1")
        bot.update_state(game_state)

        nearest = _nearest_enemy(bot)
        assert nearest is not None
        assert nearest.id == "player-2"
        assert nearest.name == "NearEnemy"

    def test_finds_nearest_with_diagonal_distance(self) -> None:
        """Bot should find nearest using Euclidean distance."""
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot",
                        "x": 100.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-2": {
                        "id": "player-2",
                        "objectType": "player",
                        "name": "DiagonalClose",
                        "x": 150.0,
                        "y": 150.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-3": {
                        "id": "player-3",
                        "objectType": "player",
                        "name": "HorizontalFar",
                        "x": 200.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                },
                "events": [],
            }
        )
        state = GameState.from_update(update)

        bot = RuleBasedBot("player-1")
        bot.update_state(state)

        # DiagonalClose is at distance sqrt(50^2 + 50^2) ≈ 70.7
        # HorizontalFar is at distance 100
        nearest = _nearest_enemy(bot)
        assert nearest is not None
        assert nearest.id == "player-2"

    def test_returns_none_when_no_enemies(self) -> None:
        """Returns None when no enemies exist."""
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot",
                        "x": 100.0,
                        "y": 100.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                },
                "events": [],
            }
        )
        state = GameState.from_update(update)

        bot = RuleBasedBot("player-1")
        bot.update_state(state)

        assert _nearest_enemy(bot) is None


class TestRuleBasedBotTeams:
    """In a match with teams a bot fights only players that are not teammates.

    AC3.3 of issue #372.
    """

    # The bot and its teammate, nearer than the opponent, on the other side
    TEAMMATE = {"x": 300.0, "team": 1}
    OPPONENT = {"x": 20.0, "team": 2}

    def test_teammates_are_no_enemies(self) -> None:
        bot = RuleBasedBot("bot")
        bot.update_state(
            bot_state(
                bot={"team": 1}, enemy=self.TEAMMATE, more_enemies=(self.OPPONENT,)
            )
        )
        assert [enemy.id for enemy in bot.get_enemies()] == ["enemy-0"]
        nearest = _nearest_enemy(bot)
        assert nearest is not None and nearest.id == "enemy-0"

    def test_does_not_aim_at_a_nearer_teammate(self) -> None:
        bot = RuleBasedBot("bot")
        state = bot_state(
            bot=charging(team=1), enemy=self.TEAMMATE, more_enemies=(self.OPPONENT,)
        )
        released = None
        for i in range(81):
            bot.update_state(state)
            events = [
                e for e in bot.decide(START_SEC + i / 100) if e[0] == "mouse_left"
            ]
            if events and events[0][1] is False:
                released = events[0]
                break
        assert released is not None, "the bot never released its shot"
        _, _, x, _ = released
        assert x < 200.0, "the shot goes left, at the opponent, not at the teammate"

    def test_without_teams_everyone_is_an_enemy(self) -> None:
        bot = RuleBasedBot("bot")
        bot.update_state(bot_state(enemy={"x": 300.0}, more_enemies=({"x": 20.0},)))
        assert sorted(enemy.id for enemy in bot.get_enemies()) == ["enemy", "enemy-0"]
        nearest = _nearest_enemy(bot)
        assert nearest is not None and nearest.id == "enemy"

    def test_the_team_is_parsed(self) -> None:
        assert PlayerState.model_validate(player_state("p", team=2)).team == 2
        assert PlayerState.model_validate(player_state("p")).team is None


class TestRuleBasedBotHorizontalMovement:
    """The bot walks the shorter way, pressing only when it has to."""

    @pytest.mark.parametrize(("enemy_x", "key"), [(700.0, "d"), (100.0, "a")])
    def test_moves_toward_enemy(self, enemy_x: float, key: str) -> None:
        state = bot_state(bot={"x": 400.0}, enemy={"x": enemy_x})
        assert keys(RuleBasedBot("bot"), state) == [(key, True)]

    def test_takes_shorter_way_around(self) -> None:
        """AC2.1: the way past the edge counts, and the edge itself is no reason to turn."""
        state = bot_state(bot={"x": 100.0}, enemy={"x": 700.0})
        assert keys(RuleBasedBot("bot"), state) == [("a", True)]
        # Already walking left, it keeps going past the edge.
        for x in (10.0, -30.0):
            state = bot_state(bot={"x": x, "dx": -300.0}, enemy={"x": 500.0})
            assert keys(RuleBasedBot("bot"), state) == []

    @pytest.mark.parametrize(
        ("dx", "expected"),
        [(0.0, [("d", True)]), (-300.0, [("d", True)]), (300.0, [])],
    )
    def test_presses_again_only_when_stopped(
        self, dx: float, expected: list[Any]
    ) -> None:
        """AC2.2: the observed velocity decides, not the key sent before."""
        bot = RuleBasedBot("bot")
        state = bot_state(bot={"x": 100.0, "dx": dx}, enemy={"x": 500.0})
        assert keys(bot, state) == expected

    def test_presses_again_at_a_wall(self) -> None:
        """A wall zeroes the velocity, on every decision until the bot is past it."""
        bot = RuleBasedBot("bot")
        for _ in range(3):
            state = bot_state(bot={"x": 100.0}, enemy={"x": 500.0})
            assert ("d", True) in keys(bot, state)

    def test_stops_at_the_standoff(self) -> None:
        bot = RuleBasedBot("bot")
        near = {"x": 440.0}
        assert keys(bot, bot_state(bot={"dx": 300.0}, enemy=near)) == [("d", False)]
        assert keys(bot, bot_state(enemy=near)) == []

    @pytest.mark.parametrize("walks", [True, False], ids=["open", "at a wall"])
    @pytest.mark.parametrize(
        "state",
        [{}, {"jump_count": 2}, {"jump_count": 1, "dashing": True}],
        ids=["steering", "committed", "dashing"],
    )
    def test_turning_releases_the_old_key(
        self, state: dict[str, Any], walks: bool
    ) -> None:
        """AC4.2 of #223: the server steers by the keys held, so none may be left."""
        bot = RuleBasedBot("bot")
        right, left = {"x": 500.0}, {"x": 100.0}
        speed = 300.0 if walks else 0.0
        # Rising, so that it does not jump.
        rising = state | {"x": 300.0, "y": 330.0, "dy": -100.0}

        def sent(dx: float, enemy: dict[str, Any]) -> list[Any]:
            # Too far above for a shot from a distance, so the bot walks under it.
            enemy = enemy | {"y": 0.0}
            return keys(bot, bot_state(bot=rising | {"dx": dx}, enemy=enemy))

        assert sent(0.0, right) == [("d", True)]
        assert sent(speed, left) == [("d", False), ("a", True)]
        assert sent(-speed, right) == [("a", False), ("d", True)]
        assert sent(speed, {"x": 300.0}) == [("d", False)]
        assert sent(0.0, {"x": 300.0}) == []

    def test_turning_back_presses_before_the_velocity_catches_up(self) -> None:
        """The observed velocity still comes from a key released since."""
        bot = RuleBasedBot("bot")
        still_left = {"x": 300.0, "dx": -300.0}
        state = bot_state(bot=still_left, enemy={"x": 600.0})
        assert keys(bot, state) == [("d", True)]
        state = bot_state(bot=still_left, enemy={"x": 40.0})
        assert keys(bot, state) == [("d", False), ("a", True)]

    @pytest.mark.parametrize("dx", [300.0, 0.0, -300.0])
    @pytest.mark.parametrize(
        "locked",
        [{"jump_count": 2}, {"jump_count": 1, "dashing": True}],
        ids=["committed", "dashing"],
    )
    def test_committed_bot_does_not_repeat_move_keys(
        self, locked: dict[str, Any], dx: float
    ) -> None:
        """AC4.1 of #223: it cannot steer, so its velocity is no reason to press."""
        bot = RuleBasedBot("bot")
        enemy = {"x": 500.0}
        flying = bot_state(bot=locked | {"x": 100.0, "dx": dx}, enemy=enemy)
        sent = [keys(bot, flying) for _ in range(20)]
        assert sent == [[("d", True)]] + [[]] * 19
        # The server walks by the held key once the bot lands, so there is nothing
        # to send, and the key is still held.
        walking = bot_state(bot={"x": 100.0, "dx": 300.0}, enemy=enemy)
        assert keys(bot, walking) == []
        # If a wall stops it there, it presses again, as any bot that can steer.
        stopped = bot_state(bot={"x": 100.0}, enemy=enemy)
        assert keys(bot, stopped)[0] == ("d", True)

    def test_committed_bot_without_a_goal_sends_nothing(self) -> None:
        """It cannot stop in the air, so it does not try to on every decision."""
        bot = RuleBasedBot("bot")
        state = bot_state(bot={"dx": 300.0, "jump_count": 2}, enemy={"x": 440.0})
        assert [keys(bot, state) for _ in range(3)] == [[]] * 3

    def test_death_forgets_the_held_key(self) -> None:
        """The server releases every key on a death."""
        bot = RuleBasedBot("bot")
        enemy = {"x": 500.0}
        flying = bot_state(bot={"x": 100.0, "jump_count": 2}, enemy=enemy)
        assert keys(bot, flying) == [("d", True)]
        assert keys(bot, bot_state(bot={"dead": True}, enemy=enemy)) == []
        assert keys(bot, flying) == [("d", True)]

    def test_fetches_arrow_when_empty(self) -> None:
        """AC2.4: without arrows, the nearest one matters more than the enemy."""
        empty = {"x": 400.0, "arrow_count": 0}
        enemy = {"x": 700.0}
        state = bot_state(bot=empty, enemy=enemy, arrows=({"x": 100.0},))
        assert keys(RuleBasedBot("bot"), state) == [("a", True)]
        # With an arrow left it goes for the enemy.
        state = bot_state(bot={"x": 400.0}, enemy=enemy, arrows=({"x": 100.0},))
        assert keys(RuleBasedBot("bot"), state) == [("d", True)]

    def test_fetches_arrow_across_the_edge(self) -> None:
        state = bot_state(bot={"x": 50.0, "arrow_count": 0}, arrows=({"x": 750.0},))
        assert keys(RuleBasedBot("bot"), state) == [("a", True)]

    @pytest.mark.parametrize(
        ("bot_x", "arrows"),
        [
            pytest.param(
                400.0, ({"x": 450.0, "ag": False}, {"x": 250.0}), id="one in flight"
            ),
            # 280 px wrapped against 400 px.
            pytest.param(100.0, ({"x": 500.0}, {"x": 700.0}), id="across the edge"),
            pytest.param(400.0, ({"x": 600.0}, {"x": 300.0}), id="nearest"),
        ],
    )
    def test_fetches_nearest_grounded_arrow(
        self, bot_x: float, arrows: tuple[dict[str, Any], ...]
    ) -> None:
        """Each time, the arrow to fetch is to the left."""
        for order in (arrows, arrows[::-1]):
            state = bot_state(bot={"x": bot_x, "arrow_count": 0}, arrows=order)
            assert keys(RuleBasedBot("bot"), state) == [("a", True)]

    def test_goes_for_the_enemy_nearest_across_the_edge(self) -> None:
        """280 px wrapped against 400 px."""
        state = bot_state(
            bot={"x": 100.0}, enemy={"x": 500.0}, more_enemies=({"x": 700.0},)
        )
        assert keys(RuleBasedBot("bot"), state) == [("a", True)]

    def test_approaches_inside_the_standoff_without_a_clear_shot(self) -> None:
        wall = tuple((280.0, 40.0 * row) for row in range(15))
        assert keys(RuleBasedBot("bot"), bot_state(blocks=wall)) == [("d", True)]
        assert keys(RuleBasedBot("bot"), bot_state()) == []

    @pytest.mark.parametrize(
        ("x", "expected"), [(100.0, [("d", True)]), (390.0, []), (700.0, [("a", True)])]
    )
    def test_moves_to_center_without_enemies(
        self, x: float, expected: list[Any]
    ) -> None:
        state = bot_state(bot={"x": x}, with_enemy=False)
        assert keys(RuleBasedBot("bot"), state) == expected

    def test_center_comes_from_the_canvas_size(self) -> None:
        state = bot_state(bot={"x": 390.0}, with_enemy=False)
        state.canvas_size_x = 1600
        assert keys(RuleBasedBot("bot"), state) == [("d", True)]


class TestRuleBasedBotJumping:
    """The server jumps on every key-down it gets while a jump is left."""

    def test_jumps_twice_in_one_flight(self) -> None:
        """AC2.3: the second jump waits until the first stops rising."""
        bot = RuleBasedBot("bot")
        flight = [(0, 0.0)]  # on the ground
        flight += [(1, -368.0 + 32 * i) for i in range(12)]  # up to the top
        flight += [(1, 16.0)]  # falling, one jump left
        flight += [(2, -368.0 + 32 * i) for i in range(12)]
        flight += [(2, 16.0 + 32 * i) for i in range(12)]  # falling, none left
        presses = []
        for jump_count, dy in flight:
            own = {"y": 500.0, "jump_count": jump_count, "dy": dy}
            sent = [e for e in keys(bot, bot_state(bot=own, enemy={"y": 300.0}))]
            assert all(key == "w" for key, _ in sent)
            presses += [(jump_count, down) for _, down in sent]
        # The press shows as a higher jump count in the next state.
        assert presses == [(0, True), (1, False), (1, True), (2, False)]

    def test_no_jump_for_an_enemy_slightly_above(self) -> None:
        state = bot_state(bot={"y": 350.0}, enemy={"y": 300.0})
        assert keys(RuleBasedBot("bot"), state) == []

    @pytest.mark.parametrize("dy", [-25.0, -45.0, -100.0])
    def test_jumps_for_an_arrow_out_of_reach(self, dy: float) -> None:
        """An arrow stuck in a wall stays there, so an empty bot has to jump.

        The bot does not walk closer than 20 px to the side, where even 25 px
        above is 32 px away, and touching an arrow takes 30 px.
        """
        state = bot_state(
            bot={"arrow_count": 0}, arrows=({"x": 220.0, "y": 300.0 + dy},)
        )
        assert keys(RuleBasedBot("bot"), state) == [("w", True)]

    def test_no_jump_for_an_arrow_on_the_ground(self) -> None:
        state = bot_state(bot={"arrow_count": 0}, arrows=({"x": 205.0, "y": 315.0},))
        assert keys(RuleBasedBot("bot"), state) == []

    def test_jumps_when_blocked(self) -> None:
        """Standing still after a decision to walk means a wall."""
        bot = RuleBasedBot("bot")
        state = bot_state(bot={"x": 100.0}, enemy={"x": 500.0})
        assert keys(bot, state) == [("d", True)]
        assert keys(bot, state) == [("d", True), ("w", True)]
        assert keys(bot, state) == [("d", True), ("w", False)]

    def test_no_jump_while_walking(self) -> None:
        bot = RuleBasedBot("bot")
        for _ in range(3):
            state = bot_state(bot={"x": 100.0, "dx": 300.0}, enemy={"x": 500.0})
            assert keys(bot, state) == []


class TestRuleBasedBotDecideActions:
    """The whole decision: movement and shooting together."""

    def test_resumes_after_respawn(self) -> None:
        """AC2.5: nothing is sent while dead, and nothing is remembered from before."""
        bot = RuleBasedBot("bot")
        far = {"x": 500.0, "y": 200.0}
        alive = bot_state(bot={"x": 100.0}, enemy=far)
        bot.update_state(alive)
        first = bot.decide(START_SEC)
        assert [event[:2] for event in first] == [
            ("d", True),
            ("w", True),
            ("mouse_left", True),
        ]
        bot.update_state(bot_state(bot={"x": 100.0, "dead": True}, enemy=far))
        assert bot.decide(START_SEC + 1) == []
        bot.update_state(alive)
        assert bot.decide(START_SEC + 6) == first

    def test_no_events_before_spawning(self) -> None:
        bot = RuleBasedBot("bot")
        assert bot.decide(START_SEC) == []
        bot.update_state(GameState())
        assert bot.decide(START_SEC) == []

    async def test_decide_actions_uses_the_states_sim_time(self) -> None:
        bot = RuleBasedBot("bot")
        assert await bot.decide_actions() == []
        for held_sec, want in ((0.1, []), (2.0, [("mouse_left", False)])):
            bot.update_state(
                bot_state(bot=charging(), sim_time_sec=START_SEC + held_sec)
            )
            assert [e[:2] for e in await bot.decide_actions()] == want


class TestRuleBasedBotConfig:
    """The reference config, the live config, and what the fields change."""

    def test_reference_config_is_pinned(self) -> None:
        """AC2.3 of #169; dodging since #225."""
        config = RuleBasedBotConfig()
        # Every recorded `rule_based` win rate was measured against these values:
        # changing one makes those win rates incomparable with later ones.
        assert config.min_charge_sec == 0.25
        assert config.aim_error_deg == 0.0
        assert config.standoff_px == 250.0
        assert config.dodges is True

    def test_live_config(self) -> None:
        assert LIVE_RULE_BASED_CONFIG == RuleBasedBotConfig(
            min_charge_sec=0.6, aim_error_deg=6.0, standoff_px=250.0
        )

    def test_standoff_affects_behavior(self) -> None:
        state = bot_state(enemy={"x": 400.0})
        near = RuleBasedBot("bot", RuleBasedBotConfig(standoff_px=100.0))
        assert keys(near, state) == [("d", True)]
        assert keys(RuleBasedBot("bot"), state) == []


class TestRuleBasedBotImports:
    """Tests for correct module imports."""

    def test_bots_module_exports(self) -> None:
        """Test that bots module exports correct classes."""
        from bot.bots import (
            BaseBot,
            RuleBasedBot,
            RuleBasedBotConfig,
            RuleBasedBotRunner,
        )

        assert BaseBot is not None
        assert RuleBasedBot is not None
        assert RuleBasedBotConfig is not None
        assert RuleBasedBotRunner is not None

    def test_basebot_is_abstract(self) -> None:
        """Test that BaseBot cannot be instantiated directly."""
        from abc import ABC

        assert issubclass(BaseBot, ABC)

    def test_rule_based_bot_extends_base(self) -> None:
        """Test that RuleBasedBot extends BaseBot."""
        assert issubclass(RuleBasedBot, BaseBot)


class TestRuleBasedBot:
    """The bot times its shots against the time it is given."""

    @staticmethod
    def _clicks(actions: list) -> list[bool]:
        return [a[1] for a in actions if a[0] == "mouse_left"]

    @pytest.mark.parametrize("min_charge_sec", [0.25, 0.7])
    def test_charge_duration_uses_supplied_time(self, min_charge_sec: float) -> None:
        """The shot is released after its minimum charge of supplied time."""
        bot = RuleBasedBot("bot", RuleBasedBotConfig(min_charge_sec=min_charge_sec))
        bot.update_state(bot_state(bot=charging(), enemy={"x": 240.0}))
        # Many decisions, at whatever wall-clock speed, short of the duration.
        for i in range(10):
            assert self._clicks(bot.decide(START_SEC + min_charge_sec * i / 10)) == []
        assert self._clicks(bot.decide(START_SEC + min_charge_sec)) == [False]

    def test_dropped_press_is_not_tracked(self) -> None:
        """#159 AC4.2: a dropped press is never released, and is pressed again."""
        bot = RuleBasedBot("bot", RuleBasedBotConfig(min_charge_sec=0.25))
        bot.update_state(bot_state(enemy={"x": 240.0}))
        assert self._clicks(bot.decide(START_SEC)) == [True]

        # The server dropped it, for a cooldown with one second left. Long
        # enough after the press for a release, nothing is sent.
        cooldown = {"shot_cooldown_until": (START_SEC + 1.0) * 1000}
        bot.update_state(bot_state(bot=cooldown, enemy={"x": 240.0}))
        assert self._clicks(bot.decide(START_SEC + 0.9)) == []
        assert self._clicks(bot.decide(START_SEC + 1.0)) == [True]


class TestRuleBasedBotRunner:
    """The live runner forwards every event, at most once per server tick."""

    async def test_live_runner_passes_sim_time(self) -> None:
        """The live runner's shots charge and release on the server's sim time."""
        client = AsyncMock(player_id="bot")
        runner = RuleBasedBotRunner(client)

        def clicks() -> list[bool]:
            return [c.args[1] for c in client.send_mouse_input.await_args_list]

        await runner.on_game_state(bot_state(sim_time_sec=START_SEC))
        assert clicks() == [True]
        await runner.on_game_state(
            bot_state(bot=charging(), sim_time_sec=START_SEC + 0.1)
        )
        assert clicks() == [True]
        full_charge_sec = START_SEC + GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC
        await runner.on_game_state(
            bot_state(bot=charging(), sim_time_sec=full_charge_sec)
        )
        assert clicks() == [True, False]

    async def test_state_without_sim_time_raises(self) -> None:
        """The bot does not fall back to a clock of its own."""
        runner = RuleBasedBotRunner(AsyncMock(player_id="bot"))
        with pytest.raises(ValueError, match="no sim time"):
            await runner.on_game_state(bot_state())

    async def test_bot_plays_the_runners_config(self) -> None:
        """The reference config would release at 0.3 s."""
        client = AsyncMock(player_id="bot")
        runner = RuleBasedBotRunner(client, RuleBasedBotConfig(min_charge_sec=0.6))

        async def on_state_at(sim_time_sec: float) -> None:
            await runner.on_game_state(
                bot_state(bot=charging(), enemy={"x": 240.0}, sim_time_sec=sim_time_sec)
            )

        await on_state_at(START_SEC + 0.3)
        client.send_mouse_input.assert_not_awaited()
        await on_state_at(START_SEC + 0.6)
        client.send_mouse_input.assert_awaited_once()

    async def test_forwards_repeated_keys(self) -> None:
        """No change filter: a key pressed again at a wall is sent again."""
        client = AsyncMock(player_id="bot")
        runner = RuleBasedBotRunner(client)
        for i in range(3):
            await runner.on_game_state(
                bot_state(
                    bot={"x": 100.0, "dy": -100.0},
                    enemy={"x": 500.0},
                    sim_time_sec=START_SEC + 0.04 * i,
                )
            )
        assert [c.args for c in client.send_keyboard_input.await_args_list] == [
            ("d", True)
        ] * 3

    async def test_skips_states_within_one_tick(self) -> None:
        """Also one that was overtaken by the state decided on."""
        client = AsyncMock(player_id="bot")
        runner = RuleBasedBotRunner(client)
        for at_sec, sends in ((0.0, 1), (0.019, 1), (0.02, 2), (0.01, 2), (0.04, 3)):
            await runner.on_game_state(bot_state(sim_time_sec=START_SEC + at_sec))
            assert client.send_mouse_input.await_count == sends

    async def test_reset_decides_at_once(self) -> None:
        client = AsyncMock(player_id="bot")
        runner = RuleBasedBotRunner(client)
        await runner.on_game_state(bot_state(sim_time_sec=START_SEC))
        runner.reset()
        await runner.on_game_state(bot_state(sim_time_sec=START_SEC))
        assert client.send_mouse_input.await_count == 2

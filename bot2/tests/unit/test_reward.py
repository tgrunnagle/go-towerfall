"""Unit tests for the reward function module.

Tests cover:
- RewardConfig dataclass initialization and defaults
- StandardRewardFunction initialization and configuration
- Reset method behavior with and without initial stats
- Reward calculation for kills, deaths, and timestep penalty
- Delta-based reward tracking across multiple steps
- Edge cases (multiple kills/deaths in one step, None stats)
"""

import dataclasses
import json
import random
from pathlib import Path
from typing import Any

import pytest

from bot.gym.reward import RewardConfig, StandardRewardFunction
from bot.models import PlayerStatsDTO
from bot.training.lineups.spec import LineupSpecError, load_spec
from bot.training.orchestrator_config import OrchestratorConfig
from tests.unit.training.lineup_specs import spec_values

ARROWS_HELD = RewardConfig(
    death_penalty=0.0, timestep_penalty=0.0, arrows_held_reward=0.05
)
"""0.05 for each of the first two arrows held, and nothing for anything else."""


def make_player_stats(**overrides: Any) -> PlayerStatsDTO:
    """Create a PlayerStatsDTO for testing."""
    data: dict[str, Any] = {
        "playerId": "player-456",
        "playerName": "TestPlayer",
        "kills": 0,
        "deaths": 0,
    }
    data.update(overrides)
    return PlayerStatsDTO.model_validate(data)


class TestRewardConfig:
    """Tests for RewardConfig dataclass."""

    def test_default_values(self) -> None:
        """Test RewardConfig has correct default values."""
        config = RewardConfig()

        assert config.kill_reward == 1.0
        assert config.death_penalty == -1.0
        assert config.timestep_penalty == -0.001

    def test_custom_values(self) -> None:
        """Test RewardConfig accepts custom values."""
        config = RewardConfig(
            kill_reward=2.0,
            death_penalty=-0.5,
            timestep_penalty=-0.01,
        )

        assert config.kill_reward == 2.0
        assert config.death_penalty == -0.5
        assert config.timestep_penalty == -0.01

    def test_zero_values(self) -> None:
        """Test RewardConfig accepts zero values."""
        config = RewardConfig(
            kill_reward=0.0,
            death_penalty=0.0,
            timestep_penalty=0.0,
        )

        assert config.kill_reward == 0.0
        assert config.death_penalty == 0.0
        assert config.timestep_penalty == 0.0

    def test_positive_death_penalty(self) -> None:
        """Test RewardConfig allows positive death_penalty (for experimentation)."""
        config = RewardConfig(death_penalty=0.5)

        assert config.death_penalty == 0.5


class TestStandardRewardFunctionInit:
    """Tests for StandardRewardFunction initialization."""

    def test_default_config(self) -> None:
        """Test initialization with default configuration."""
        reward_fn = StandardRewardFunction()

        assert reward_fn.config.kill_reward == 1.0
        assert reward_fn.config.death_penalty == -1.0
        assert reward_fn.config.timestep_penalty == -0.001

    def test_custom_config(self) -> None:
        """Test initialization with custom configuration."""
        config = RewardConfig(kill_reward=5.0)
        reward_fn = StandardRewardFunction(config)

        assert reward_fn.config.kill_reward == 5.0

    def test_initial_tracking_state(self) -> None:
        """Test initial tracking state is zeroed."""
        reward_fn = StandardRewardFunction()

        stats = reward_fn.get_episode_stats()
        assert stats["prev_kills"] == 0
        assert stats["prev_deaths"] == 0

    def test_get_config(self) -> None:
        """Test get_config returns the configuration."""
        config = RewardConfig(kill_reward=3.0)
        reward_fn = StandardRewardFunction(config)

        returned_config = reward_fn.get_config()
        assert returned_config is config


class TestStandardRewardFunctionReset:
    """Tests for StandardRewardFunction reset method."""

    def test_reset_with_stats(self) -> None:
        """Test reset initializes tracking from stats."""
        reward_fn = StandardRewardFunction()
        stats = make_player_stats(kills=5, deaths=2)

        reward_fn.reset(stats)

        episode_stats = reward_fn.get_episode_stats()
        assert episode_stats["prev_kills"] == 5
        assert episode_stats["prev_deaths"] == 2

    def test_reset_with_none(self) -> None:
        """Test reset with None resets to zero."""
        reward_fn = StandardRewardFunction()
        # First set some values
        reward_fn.reset(make_player_stats(kills=10, deaths=5))

        # Then reset with None
        reward_fn.reset(None)

        episode_stats = reward_fn.get_episode_stats()
        assert episode_stats["prev_kills"] == 0
        assert episode_stats["prev_deaths"] == 0

    def test_reset_clears_previous_state(self) -> None:
        """Test reset clears any previous tracking state."""
        reward_fn = StandardRewardFunction()

        # Simulate some steps
        reward_fn.reset(make_player_stats(kills=0, deaths=0))
        reward_fn.calculate(make_player_stats(kills=3, deaths=1))

        # Now reset with new initial values
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        episode_stats = reward_fn.get_episode_stats()
        assert episode_stats["prev_kills"] == 0
        assert episode_stats["prev_deaths"] == 0


class TestStandardRewardFunctionCalculate:
    """Tests for reward calculation."""

    def test_reward_for_single_kill(self) -> None:
        """Test reward for a single kill."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=1, deaths=0))

        # +1.0 for kill, -0.001 timestep
        assert reward == pytest.approx(1.0 - 0.001, abs=0.0001)

    def test_reward_for_single_death(self) -> None:
        """Test penalty for a single death."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=0, deaths=1))

        # -1.0 for death, -0.001 timestep
        assert reward == pytest.approx(-1.0 - 0.001, abs=0.0001)

    def test_timestep_penalty_only(self) -> None:
        """Test only timestep penalty when no kills/deaths."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=0, deaths=0))

        assert reward == pytest.approx(-0.001, abs=0.0001)

    def test_kill_and_death_same_step(self) -> None:
        """Test reward when both kill and death occur in same step."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=1, deaths=1))

        # +1.0 kill, -1.0 death, -0.001 timestep = -0.001
        assert reward == pytest.approx(-0.001, abs=0.0001)

    def test_multiple_kills_single_step(self) -> None:
        """Test reward for multiple kills in one step (e.g., double kill)."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=3, deaths=0))

        # 3 * 1.0 = 3.0, -0.001 timestep
        assert reward == pytest.approx(3.0 - 0.001, abs=0.0001)

    def test_delta_based_tracking(self) -> None:
        """Test that rewards are delta-based, not absolute."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=5, deaths=2))

        # Stats show 6 kills, 2 deaths (1 new kill, 0 new deaths)
        reward = reward_fn.calculate(make_player_stats(kills=6, deaths=2))

        # Only +1.0 for the new kill
        assert reward == pytest.approx(1.0 - 0.001, abs=0.0001)

    def test_consecutive_steps_tracking(self) -> None:
        """Test correct tracking across consecutive steps."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        # Step 1: get a kill
        reward1 = reward_fn.calculate(make_player_stats(kills=1, deaths=0))
        assert reward1 == pytest.approx(1.0 - 0.001, abs=0.0001)

        # Step 2: no change
        reward2 = reward_fn.calculate(make_player_stats(kills=1, deaths=0))
        assert reward2 == pytest.approx(-0.001, abs=0.0001)

        # Step 3: die
        reward3 = reward_fn.calculate(make_player_stats(kills=1, deaths=1))
        assert reward3 == pytest.approx(-1.0 - 0.001, abs=0.0001)

        # Step 4: get another kill
        reward4 = reward_fn.calculate(make_player_stats(kills=2, deaths=1))
        assert reward4 == pytest.approx(1.0 - 0.001, abs=0.0001)

    def test_calculate_with_none_stats(self) -> None:
        """Test calculate returns only timestep penalty when stats are None."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(None)

        assert reward == pytest.approx(-0.001, abs=0.0001)

    def test_none_stats_does_not_update_tracking(self) -> None:
        """Test that None stats doesn't update internal tracking."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(kills=5, deaths=2))

        # Calculate with None
        reward_fn.calculate(None)

        # Tracking should still be at initial values
        stats = reward_fn.get_episode_stats()
        assert stats["prev_kills"] == 5
        assert stats["prev_deaths"] == 2


class TestStandardRewardFunctionCustomConfig:
    """Tests with custom reward configurations."""

    def test_custom_kill_reward(self) -> None:
        """Test reward with custom kill reward value."""
        config = RewardConfig(kill_reward=5.0)
        reward_fn = StandardRewardFunction(config)
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=1, deaths=0))

        assert reward == pytest.approx(5.0 - 0.001, abs=0.0001)

    def test_custom_death_penalty(self) -> None:
        """Test reward with custom death penalty value."""
        config = RewardConfig(death_penalty=-2.0)
        reward_fn = StandardRewardFunction(config)
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=0, deaths=1))

        assert reward == pytest.approx(-2.0 - 0.001, abs=0.0001)

    def test_custom_timestep_penalty(self) -> None:
        """Test reward with custom timestep penalty."""
        config = RewardConfig(timestep_penalty=-0.01)
        reward_fn = StandardRewardFunction(config)
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=0, deaths=0))

        assert reward == pytest.approx(-0.01, abs=0.0001)

    def test_zero_timestep_penalty(self) -> None:
        """Test reward with zero timestep penalty."""
        config = RewardConfig(timestep_penalty=0.0)
        reward_fn = StandardRewardFunction(config)
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        reward = reward_fn.calculate(make_player_stats(kills=1, deaths=0))

        assert reward == pytest.approx(1.0, abs=0.0001)

    def test_asymmetric_kill_death_values(self) -> None:
        """Test with asymmetric kill/death values."""
        config = RewardConfig(kill_reward=2.0, death_penalty=-0.5)
        reward_fn = StandardRewardFunction(config)
        reward_fn.reset(make_player_stats(kills=0, deaths=0))

        # Kill and death in same step
        reward = reward_fn.calculate(make_player_stats(kills=1, deaths=1))

        # 2.0 - 0.5 - 0.001 = 1.499
        assert reward == pytest.approx(1.499, abs=0.0001)

    def test_stomp_earns_the_kill_reward_by_default(self) -> None:
        reward_fn = StandardRewardFunction(RewardConfig(kill_reward=3.0))
        reward_fn.reset(make_player_stats())

        reward = reward_fn.calculate(make_player_stats(kills=1, stompKills=1))

        assert reward == pytest.approx(3.0 - 0.001)

    def test_custom_stomp_kill_reward(self) -> None:
        """Only stomps earn it, and a stomp pays out once."""
        reward_fn = StandardRewardFunction(RewardConfig(stomp_kill_reward=0.2))
        reward_fn.reset(make_player_stats(kills=4, stompKills=2))

        arrow = reward_fn.calculate(make_player_stats(kills=5, stompKills=2))
        stomp = reward_fn.calculate(make_player_stats(kills=6, stompKills=3))
        idle = reward_fn.calculate(make_player_stats(kills=6, stompKills=3))
        both = reward_fn.calculate(make_player_stats(kills=8, stompKills=4))

        assert [arrow, stomp, idle, both] == pytest.approx(
            [0.999, 0.199, -0.001, 1.199]
        )

    def test_stomps_past_the_credited_kills_earn_nothing(self) -> None:
        reward_fn = StandardRewardFunction(RewardConfig(stomp_kill_reward=0.2))
        reward_fn.reset(make_player_stats())

        reward = reward_fn.calculate(make_player_stats(kills=1, stompKills=2))

        assert reward == pytest.approx(0.199)


class TestStandardRewardFunction:
    """The rewards for items and arrows, and the defaults."""

    def test_item_pickups_earn_their_reward(self) -> None:
        """AC2.1 of #461: each new item pays once, on top of the penalty."""
        reward_fn = StandardRewardFunction(RewardConfig(item_pickup_reward=0.1))
        reward_fn.reset(make_player_stats(itemPickups=1))

        rewards = [
            reward_fn.calculate(make_player_stats(itemPickups=items))
            for items in (2, 2, 5)
        ]

        assert rewards == pytest.approx([0.1 - 0.001, -0.001, 0.3 - 0.001])

    def test_arrows_held(self) -> None:
        """AC1.1 of #506: only the first two arrows held pay, and losing one takes
        its reward back. A caught arrow counts as a picked-up one."""
        reward_fn = StandardRewardFunction(ARROWS_HELD)
        reward_fn.reset(make_player_stats(), 4)

        lost = [reward_fn.calculate(make_player_stats(), n) for n in (3, 2, 1, 0)]
        gained = [
            reward_fn.calculate(make_player_stats(arrowPickups=1), 1),
            reward_fn.calculate(make_player_stats(arrowPickups=1, catches=1), 2),
            reward_fn.calculate(make_player_stats(arrowPickups=2, catches=1), 3),
        ]

        assert lost == pytest.approx([0, 0, -0.05, -0.05])
        assert gained == pytest.approx([0.05, 0.05, 0])

    def test_arrows_held_change_by_several_in_a_step(self) -> None:
        reward_fn = StandardRewardFunction(ARROWS_HELD)
        reward_fn.reset(make_player_stats(), 4)

        rewards = [reward_fn.calculate(make_player_stats(), n) for n in (0, 3)]

        assert rewards == pytest.approx([-0.1, 0.1])

    def test_a_respawns_arrows_earn_nothing(self) -> None:
        """The count starts again from what the player holds after a death, whether it
        respawns in the same step or lies dead for some."""
        reward_fn = StandardRewardFunction(ARROWS_HELD)
        reward_fn.reset(make_player_stats(), 0)
        assert reward_fn.calculate(make_player_stats(deaths=1), 4) == 0
        assert reward_fn.calculate(make_player_stats(deaths=1), 1) == -0.05

        reward_fn.reset(make_player_stats(), 0)
        dead = make_player_stats(deaths=1)
        assert [reward_fn.calculate(dead, n) for n in (None, None, 4, 3)] == [0] * 4
        assert reward_fn.calculate(dead, 1) == -0.05

    @pytest.mark.parametrize("cap", [1, 2, 4])
    def test_arrows_held_never_profits(self, cap: int) -> None:
        """AC1.2 of #506: whatever an episode that starts with 4 arrows does, the
        arrows-held rewards sum to 0 or less."""
        rng = random.Random(506)  # noqa: S311  a test's game, not a secret
        config = dataclasses.replace(ARROWS_HELD, arrows_held_cap=cap)
        paid = 0
        for _ in range(500):
            reward_fn = StandardRewardFunction(config)
            reward_fn.reset(make_player_stats(), 4)
            held, dead, deaths, total = 4, False, 0, 0.0
            for _ in range(rng.randint(1, 120)):
                event = rng.choice(["shoot", "take", "take two", "die", "respawn"])
                if event == "respawn" and dead:
                    held, dead = 4, False
                elif not dead and event == "shoot":
                    held = max(0, held - 1)
                elif not dead and event.startswith("take"):
                    held = min(4, held + (2 if event == "take two" else 1))
                elif not dead and event == "die" and rng.random() < 0.3:
                    # The rooms respawn at once, or keep the dead for a while
                    deaths += 1
                    held, dead = 4, rng.random() < 0.5
                reward = reward_fn.calculate(
                    make_player_stats(deaths=deaths), None if dead else held
                )
                paid += reward > 0
                total += reward
                assert total <= 1e-9
        assert paid > 100, "the sequences must earn the reward too"

    def test_self_landings_cost(self) -> None:
        reward_fn = StandardRewardFunction(
            RewardConfig(timestep_penalty=0.0, self_landing_penalty=-0.02)
        )
        reward_fn.reset(make_player_stats(), 4)

        rewards = [reward_fn.calculate(make_player_stats(), 4, n) for n in (0, 1, 2)]

        assert rewards == pytest.approx([0, -0.02, -0.04])

    def test_defaults_unchanged(self, tmp_path: Path) -> None:
        """AC1.5 of #506: by default a step pays its kills, deaths and time and nothing
        for arrows or items, and a config with a removed key is refused naming it."""
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats(), 4)
        steps = [
            # (kills, deaths, arrow pickups, items, arrows held, self-landings), reward
            ((0, 0, 0, 0, 0, 1), -0.001),
            ((0, 0, 3, 1, 3, 0), -0.001),
            ((2, 0, 3, 1, 2, 2), 1.999),
            ((2, 1, 3, 1, 4, 0), -1.001),
            ((3, 2, 4, 2, None, 0), -0.001),
        ]
        for (kills, deaths, arrows, items, held, landings), expected in steps:
            current = make_player_stats(
                kills=kills, deaths=deaths, arrowPickups=arrows, itemPickups=items
            )
            assert reward_fn.calculate(current, held, landings) == expected

        for name in (
            "arrow_pickup_reward",
            "arrow_pickup_reward_limit",
            "arrow_pickup_reward_window_sec",
        ):
            with pytest.raises(TypeError, match=name):
                OrchestratorConfig.from_dict({name: 1})
            for block in ("one_v_one_reward", "free_for_all_reward", "team_reward"):
                path = tmp_path / "spec.yaml"
                path.write_text(json.dumps(spec_values(**{block: {name: 1}})))
                with pytest.raises(LineupSpecError, match=rf"{block}\.{name}"):
                    load_spec(path)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("arrows_held_reward", -0.05),
            ("arrows_held_reward", float("nan")),
            ("arrows_held_reward", float("inf")),
            ("arrows_held_cap", 0),
            ("self_landing_penalty", 0.02),
            ("self_landing_penalty", float("nan")),
            ("self_landing_penalty", float("-inf")),
            ("self_landing_radius_px", 0.0),
            ("self_landing_radius_px", float("nan")),
            ("self_landing_radius_px", float("inf")),
        ],
    )
    def test_invalid_arrow_rewards_are_refused(self, field: str, value: Any) -> None:
        with pytest.raises(ValueError, match=field):
            RewardConfig(**{field: value})


class TestImports:
    """Tests for module imports."""

    def test_import_from_bot_gym(self) -> None:
        """Test importing reward classes from bot.gym."""
        from bot.gym import RewardConfig, RewardFunction, StandardRewardFunction

        assert RewardConfig is not None
        assert RewardFunction is not None
        assert StandardRewardFunction is not None

    def test_import_from_reward_module(self) -> None:
        """Test importing directly from reward module."""
        from bot.gym.reward import RewardConfig, StandardRewardFunction

        assert RewardConfig is not None
        assert StandardRewardFunction is not None

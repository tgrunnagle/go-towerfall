"""Unit tests for the reward function module.

Tests cover:
- RewardConfig dataclass initialization and defaults
- StandardRewardFunction initialization and configuration
- Reset method behavior with and without initial stats
- Reward calculation for kills, deaths, and timestep penalty
- Delta-based reward tracking across multiple steps
- Edge cases (multiple kills/deaths in one step, None stats)
"""

from typing import Any

import pytest

from bot.gym.reward import RewardConfig, StandardRewardFunction
from bot.models import PlayerStatsDTO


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

    def test_pickups_earn_their_rewards(self) -> None:
        """AC2.1 of #461: each new pickup pays once, on top of the penalty."""
        reward_fn = StandardRewardFunction(
            RewardConfig(arrow_pickup_reward=0.05, item_pickup_reward=0.1)
        )
        reward_fn.reset(make_player_stats(arrowPickups=2, itemPickups=1))
        picked_up = make_player_stats(arrowPickups=3, itemPickups=2)

        assert reward_fn.calculate(picked_up, 80) == pytest.approx(0.15 - 0.001)
        assert reward_fn.calculate(picked_up, 10_000) == pytest.approx(-0.001)
        three_items = make_player_stats(arrowPickups=3, itemPickups=5)
        assert reward_fn.calculate(three_items, 10_080) == pytest.approx(0.3 - 0.001)

    def test_pickups_earn_nothing_by_default(self) -> None:
        reward_fn = StandardRewardFunction()
        reward_fn.reset(make_player_stats())

        reward = reward_fn.calculate(make_player_stats(arrowPickups=1, itemPickups=1))

        assert reward == -0.001

    @pytest.mark.parametrize(
        ("limit", "window_sec", "pickups", "rewarded"),
        [
            # AC2.6 of #461
            (1, 3.0, {0: 1, 1000: 1, 2900: 1, 3100: 1}, {0: 1, 3100: 1}),
            (1, 3.0, {0: 2}, {0: 1}),
            # A rewarded pickup leaves the window exactly its length later
            (1, 3.0, {0: 1, 2980: 1, 3000: 1}, {0: 1, 3000: 1}),
            (1, 0.28, {0: 1, 280: 1}, {0: 1, 280: 1}),
            # The window slides over each rewarded pickup by itself
            (2, 3.0, {0: 1, 2000: 1, 2500: 1, 3000: 2}, {0: 1, 2000: 1, 3000: 1}),
            (2, 3.0, {0: 3, 3000: 1}, {0: 2, 3000: 1}),
        ],
    )
    def test_arrow_pickup_window(
        self,
        limit: int,
        window_sec: float,
        pickups: dict[int, int],
        rewarded: dict[int, int],
    ) -> None:
        """Pickups past the limit in a sliding window of sim time earn nothing, and
        each episode starts with an empty window."""
        reward_fn = StandardRewardFunction(
            RewardConfig(
                timestep_penalty=0.0,
                arrow_pickup_reward=1.0,
                arrow_pickup_reward_limit=limit,
                arrow_pickup_reward_window_sec=window_sec,
            )
        )
        # The rooms' clock goes on over a reset
        for episode_start_ms in (1000, 1000 + max(pickups)):
            reward_fn.reset(make_player_stats())
            total = 0
            earned = {}
            for at_ms, count in pickups.items():
                total += count
                reward = reward_fn.calculate(
                    make_player_stats(arrowPickups=total), episode_start_ms + at_ms
                )
                if reward:
                    earned[at_ms] = reward
            assert earned == rewarded

    def test_rewarded_arrow_pickup_needs_the_sim_time(self) -> None:
        reward_fn = StandardRewardFunction(RewardConfig(arrow_pickup_reward=1.0))
        reward_fn.reset(make_player_stats())

        with pytest.raises(ValueError, match="sim time"):
            reward_fn.calculate(make_player_stats(arrowPickups=1))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("arrow_pickup_reward_limit", 0),
            ("arrow_pickup_reward_window_sec", 0.0),
            ("arrow_pickup_reward_window_sec", float("nan")),
        ],
    )
    def test_invalid_arrow_pickup_window_is_refused(
        self, field: str, value: Any
    ) -> None:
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

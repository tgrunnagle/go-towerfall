"""Tests for how an evaluation's opponents are labelled."""

import pytest

from bot.training.registry.model_metadata import OpponentEvaluation, seats_label


class TestSeatsLabel:
    @pytest.mark.parametrize(
        ("seats", "label"),
        [
            (["rule_based"], "rule_based"),
            (["rule_based", "rule_based"], "rule_based x2"),
            (["ppo_gen_001", "ppo_gen_002"], "ppo_gen_001 + ppo_gen_002"),
        ],
    )
    def test_label(self, seats: list[str], label: str) -> None:
        assert seats_label(seats) == label


class TestOpponentLabel:
    @pytest.mark.parametrize(
        ("opponent", "num_opponents", "label"),
        [
            ("rule_based", 1, "rule_based"),
            ("rule_based", 2, "rule_based x2"),
            ("ppo_gen_001,ppo_gen_002", 2, "ppo_gen_001 + ppo_gen_002"),
            # As the CLI prints `--opponent rule_based,rule_based`.
            ("rule_based,rule_based", 2, "rule_based x2"),
        ],
    )
    def test_label_matches_the_cli(
        self, opponent: str, num_opponents: int, label: str
    ) -> None:
        evaluation = OpponentEvaluation(
            opponent=opponent,
            num_opponents=num_opponents,
            episodes=1,
            wins=1,
            losses=0,
            draws=0,
            win_rate=1.0,
            win_rate_low=0.2,
            win_rate_high=1.0,
        )
        assert evaluation.opponent_label == label

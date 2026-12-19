"""Tests for how an evaluation's opponents are labelled."""

import pytest

from bot.training.registry.model_metadata import (
    OpponentEvaluation,
    PlayCounts,
    seats_label,
)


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


PLAY = {
    "wins_by_arrow": 3,
    "wins_by_stomp": 1,
    "losses_by_arrow": 2,
    "losses_by_stomp": 0,
    "trades": 0,
    "avg_catches": 0.0,
    "avg_shots": 1.0,
    "avg_dashes": 0.5,
}


class TestPlayCounts:
    """Losses to a death nobody was credited with (#423)."""

    def test_metadata_before_losses_by_other_reads_zero(self) -> None:
        assert PlayCounts.model_validate(PLAY).losses_by_other == 0

    def test_describe_names_other_only_when_there_are_some(self) -> None:
        assert "losses 2 by arrow and 0 by stomp, 0 trades" in (
            PlayCounts.model_validate(PLAY).describe()
        )
        assert "losses 2 by arrow, 0 by stomp and 4 by other, 0 trades" in (
            PlayCounts.model_validate({**PLAY, "losses_by_other": 4}).describe()
        )

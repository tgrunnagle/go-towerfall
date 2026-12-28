"""Tests for how an evaluation's opponents are labelled, and for a champion's
fields."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from bot.training.registry import ModelRegistry
from bot.training.registry.model_metadata import (
    ModelMetadata,
    OpponentEvaluation,
    PlayCounts,
    seats_label,
)
from tests.unit.registry_models import add_sb3_model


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
    """Losses to a death nobody was credited with (#423), and pickups (#461)."""

    def test_pickups_default_to_zero_and_are_described_when_there_are_some(
        self,
    ) -> None:
        old = PlayCounts.model_validate(PLAY)
        assert (old.avg_arrow_pickups, old.avg_item_pickups) == (0, 0)
        assert old.describe().endswith("0.50 dashes")
        new = PlayCounts.model_validate({**PLAY, "avg_arrow_pickups": 1.5})
        assert new.describe().endswith(
            "0.50 dashes, 1.50 arrow pickups, 0.00 item pickups"
        )
        items_only = PlayCounts.model_validate({**PLAY, "avg_item_pickups": 0.25})
        assert items_only.describe().endswith(
            "0.50 dashes, 0.00 arrow pickups, 0.25 item pickups"
        )

    @pytest.mark.parametrize("field", ["avg_arrow_pickups", "avg_item_pickups"])
    def test_negative_pickups_are_refused(self, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            PlayCounts.model_validate({**PLAY, field: -0.1})

    def test_metadata_before_losses_by_other_reads_zero(self) -> None:
        assert PlayCounts.model_validate(PLAY).losses_by_other == 0

    def test_describe_names_other_only_when_there_are_some(self) -> None:
        assert "losses 2 by arrow and 0 by stomp, 0 trades" in (
            PlayCounts.model_validate(PLAY).describe()
        )
        assert "losses 2 by arrow, 0 by stomp and 4 by other, 0 trades" in (
            PlayCounts.model_validate({**PLAY, "losses_by_other": 4}).describe()
        )


class TestModelMetadata:
    """A champion's difficulty and number (#426)."""

    def test_champion_fields(self, tmp_path: Path) -> None:
        """AC2.1: a champion reads back with both fields, metadata written before
        them loads with both None, and an unknown difficulty fails validation."""
        registry = ModelRegistry(tmp_path / "registry")
        champion = add_sb3_model(registry, difficulty="medium", champion=2)
        other = add_sb3_model(registry)

        read = registry.get_metadata(champion)
        assert (read.difficulty, read.champion) == ("medium", 2)
        [listed, _] = registry.list_models()
        assert (listed.difficulty, listed.champion) == ("medium", 2)
        _, loaded = registry.get_sb3_model(champion, device="cpu")
        assert (loaded.difficulty, loaded.champion) == ("medium", 2)

        file = tmp_path / "registry" / "models" / other / "metadata.json"
        entry = json.loads(file.read_text())
        old = {k: v for k, v in entry.items() if k not in ("difficulty", "champion")}
        file.write_text(json.dumps(old))
        before = registry.get_metadata(other)
        assert (before.difficulty, before.champion) == (None, None)

        with pytest.raises(ValidationError, match="difficulty"):
            ModelMetadata.model_validate({**entry, "difficulty": "expert"})
        with pytest.raises(ValidationError, match="champion"):
            ModelMetadata.model_validate({**entry, "champion": -1})

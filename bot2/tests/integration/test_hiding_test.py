"""Integration tests for the hiding test against a real server (#503).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
A small untrained model plays a few matches against itself.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from bot.cli.main import app
from bot.cli.utils.output import console
from bot.training.registry import ModelRegistry
from tests.conftest import requires_server
from tests.unit.registry_models import add_sb3_model


def _hiding_test(
    server_url: str, registry: ModelRegistry, model_id: str, report: Path
) -> tuple[str, dict[str, Any]]:
    """Run the command as AC1.1 names it; its output and its report."""
    result = CliRunner().invoke(
        app,
        [
            "model",
            "hiding-test",
            model_id,
            "--group",
            "items",
            "--episodes",
            "16",
            "--seed",
            "3",
            "--registry",
            str(registry.registry_path),
            "--server",
            server_url,
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    return result.output, json.loads(report.read_text())


def _table_rows(output: str, group: str) -> list[list[str]]:
    """A group's row in each of the two tables."""
    return [
        [cell.strip() for cell in line.split("│")[1:-1]]
        for line in output.splitlines()
        if line.strip("│ ").startswith(f"{group} ")
    ]


@pytest.mark.integration
class TestHidingTestIntegration:
    @requires_server
    def test_table_and_report_agree_and_a_seed_repeats(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.1: the table and the report hold a `nothing` and an `items` row of 16
        matches each, with the same numbers, at the 80 columns of redirected output.
        AC1.4: a second run with the same seed,
        model and settings reports the same numbers. The registry is unchanged."""
        monkeypatch.setattr(console, "_width", 80)
        monkeypatch.setattr(console, "_height", 50)
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, decision_ticks=12)
        before = [m.model_dump() for m in registry.list_models()]

        output, report = _hiding_test(
            server_url, registry, model_id, tmp_path / "first.json"
        )

        assert [g["group"] for g in report["groups"]] == ["nothing", "items"]
        assert len(report["settings"]["maps"]) == 8
        for g in report["groups"]:
            assert g["matches"] == 16
            assert g["wins"] + g["losses"] + g["draws"] == 16
            low, high = g["interval"]
            difference, bounds = "", ""
            if g["group"] != "nothing":
                difference = f"{100 * g['difference']:+.1f}"
                bounds = " to ".join(
                    f"{100 * b:+.1f}" for b in g["difference_interval"]
                )
            assert _table_rows(output, g["group"]) == [
                [
                    g["group"],
                    "16",
                    f"{100 * g['decisive_win_rate']:.1f}",
                    f"{100 * low:.1f} to {100 * high:.1f}",
                    difference,
                    bounds,
                ],
                [
                    g["group"],
                    f"{g['median_match_sec']:.1f} s",
                    f"{g['step_limit_share']:.1%}",
                    f"{g['item_pickups_per_min']:.2f}",
                    f"{g['item_in_room_share']:.1%}",
                    f"{g['item_held_share']:.1%}",
                ],
            ]
            # Real matches, half of whose scenarios drop items
            assert g["median_match_sec"] > 0
            assert 0 < g["item_in_room_share"] < 1

        again_output, again = _hiding_test(
            server_url, registry, model_id, tmp_path / "second.json"
        )
        assert again == report
        assert again_output == output
        assert [m.model_dump() for m in registry.list_models()] == before

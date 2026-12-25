"""Integration tests for the hiding test against a real server (#503), and for the
kill-target matches that it and the champion gate play (#505).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
A small untrained model plays a few matches against itself.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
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


SHIPPED_MODELS = Path(__file__).resolve().parents[2] / "models"


@pytest.mark.integration
class TestKillTargetCommands:
    """AC3.2 of #505: both commands play kill-target matches."""

    @requires_server
    def test_gate_plays_the_kill_target_cell(
        self, server_url: str, tmp_path: Path
    ) -> None:
        """A shipped model is gated on the one before it, with targets low enough
        that the gate reaches its last cell and plays its 16 matches."""
        config = tmp_path / "gate.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "thresholds": {"rule_based": 0},
                    "episodes": {"rule_based": 8},
                    "combinations": {
                        "generations": 1,
                        "targets": [[0]],
                        "episodes": 8,
                    },
                    "kill_target": {"kills": 2, "threshold": 0, "episodes": 16},
                    "num_envs": 8,
                }
            ),
            encoding="utf-8",
        )
        report_path = tmp_path / "gate.json"
        result = CliRunner().invoke(
            app,
            [
                *("model", "gate", "ppo_gen_002", "--previous", "ppo_gen_001"),
                *("--config", str(config), "--report", str(report_path)),
                *("--registry", str(SHIPPED_MODELS), "--server", server_url),
            ],
        )

        assert result.exit_code == 0, result.output
        report = json.loads(report_path.read_text())
        assert [c["name"] for c in report["cells"]] == [
            "rule-based",
            "vs 1: g-1",
            "kill target",
        ]
        cell = report["cells"][-1]
        assert (cell["opponents"], cell["kill_target"]) == (["ppo_gen_001"], 2)
        assert cell["wins"] + cell["losses"] + cell["draws"] == 16
        assert cell["wins"] + cell["losses"] > 0

    @requires_server
    def test_hiding_test_plays_to_a_kill_target(
        self, server_url: str, tmp_path: Path
    ) -> None:
        """The command as the criterion names it exits 0, and its output and report
        name the format."""
        report_path = tmp_path / "hiding.json"
        result = CliRunner().invoke(
            app,
            [
                *("model", "hiding-test", "ppo_gen_002", "--kill-target", "2"),
                *("--group", "items", "--episodes", "8"),
                *("--registry", str(SHIPPED_MODELS), "--server", server_url),
                *("--report", str(report_path)),
            ],
        )

        assert result.exit_code == 0, result.output
        assert "8 per group, first to 2" in result.output
        report = json.loads(report_path.read_text())
        assert report["settings"]["match_format"] == "first to 2"
        assert report["settings"]["max_episode_steps"] == 1_500
        assert [g["group"] for g in report["groups"]] == ["nothing", "items"]
        for group in report["groups"]:
            assert group["matches"] == 8
            assert group["wins"] + group["losses"] > 0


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

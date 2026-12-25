"""Tests for `bot model hiding-test` on a fake training server (#503)."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from bot.cli.commands import model as model_cli
from bot.cli.main import app
from bot.cli.utils.output import console
from bot.gym import SteppedVecEnv
from bot.observation.input_groups import INPUT_GROUPS
from bot.training.hiding_test import GroupResult, GroupRow
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    """A registry of one untrained model, ppo_gen_000."""
    registry = ModelRegistry(tmp_path / "registry")
    add_sb3_model(registry)
    return registry


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeTrainingServer:
    """The fake server every env of the command talks to."""
    server = FakeTrainingServer()
    server.layouts = {"default": server.layouts["default"]}

    def env_on_fake_server(*args: Any, **kwargs: Any) -> SteppedVecEnv:
        return SteppedVecEnv(*args, transport=server.transport, **kwargs)

    monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
    monkeypatch.setattr(console, "_width", 80)
    monkeypatch.setattr(console, "_height", 50)
    return server


def _run(registry: ModelRegistry, model_id: str, *options: str) -> Result:
    return CliRunner().invoke(
        app,
        [
            "model",
            "hiding-test",
            model_id,
            "--registry",
            str(registry.registry_path),
            "--server",
            "http://fake",
            *options,
        ],
    )


class TestHidingTestCommand:
    @pytest.mark.parametrize(
        ("model_id", "options", "named"),
        [
            ("ppo_gen_000", ["--group", "items", "--group", "walls"], "walls"),
            ("ppo_gen_007", [], "ppo_gen_007"),
            ("ppo_gen_000", ["--episodes", "0"], "at least 1, got 0"),
            ("ppo_gen_000", ["--episodes", "-3"], "at least 1, got -3"),
        ],
    )
    def test_refusals(
        self,
        registry: ModelRegistry,
        server: FakeTrainingServer,
        model_id: str,
        options: list[str],
        named: str,
    ) -> None:
        """AC1.5: an unknown group, an unknown model ID or --episodes below 1 exits
        non-zero naming the value, before anything is sent to the server."""
        result = _run(registry, model_id, *options)

        assert result.exit_code != 0
        assert named in " ".join(result.output.split())
        assert server.requests == []

    def test_a_model_that_does_not_fit_the_step_is_refused(
        self, tmp_path: Path, server: FakeTrainingServer
    ) -> None:
        registry = ModelRegistry(tmp_path / "other")
        model_id = add_sb3_model(registry, decision_ticks=6)

        result = _run(registry, model_id)

        assert result.exit_code == 1
        assert "every 6 ticks" in " ".join(result.output.split())
        assert server.requests == []

    def test_settings_reach_the_rooms_and_the_report(
        self, registry: ModelRegistry, server: FakeTrainingServer, tmp_path: Path
    ) -> None:
        """The item drop interval is set in every room with items, --num-envs bounds
        the rooms played at once, and the report holds the settings."""
        report = tmp_path / "reports" / "hiding.json"
        # Every match ends on its first step, a win.
        for room in range(100):
            server.kill_opponent(room)

        result = _run(
            registry,
            "ppo_gen_000",
            *("--group", "hazards", "--episodes", "4", "--num-envs", "2"),
            *("--seed", "7", "--item-drop-interval-sec", "3"),
            *("--report", str(report)),
        )

        assert result.exit_code == 0, result.output
        created = [b for path, b in server.requests if path == "/api/createGame"]
        # Four matches of the default map's four scenarios, for each of two groups
        assert len(created) == 8
        assert [b.get("itemDropIntervalSec") for b in created].count(3) == 4
        rooms_per_step = {len(body["rooms"]) for body in server.step_requests()}
        assert max(rooms_per_step) == 2
        written = json.loads(report.read_text())
        assert written["model_id"] == "ppo_gen_000"
        assert written["seed"] == 7
        assert written["settings"] == {
            "episodes": 4,
            "num_envs": 2,
            "item_drop_interval_sec": 3,
            "ticks_per_step": 4,
            "max_episode_steps": 750,
            "maps": ["default"],
        }
        assert [(g["group"], g["wins"]) for g in written["groups"]] == [
            ("nothing", 4),
            ("hazards", 4),
        ]

    def test_kill_target_matches(
        self, registry: ModelRegistry, server: FakeTrainingServer, tmp_path: Path
    ) -> None:
        """--kill-target plays matches with respawns to that many kills, at their own
        step limit and without sudden death; the header and the report name it."""
        report = tmp_path / "hiding.json"
        # Two kills in every match's first step
        for room in range(100):
            server.kill_opponent(room)
            server.kill_opponent(room)

        result = _run(
            registry,
            "ppo_gen_000",
            *("--group", "hazards", "--episodes", "4", "--kill-target", "2"),
            *("--report", str(report)),
        )

        assert result.exit_code == 0, result.output
        assert "4 per group, first to 2" in result.output
        created = [b for path, b in server.requests if path == "/api/createGame"]
        assert created
        assert not any(b.get("suddenDeath") for b in created)
        written = json.loads(report.read_text())
        assert written["settings"]["match_format"] == "first to 2"
        assert written["settings"]["kill_target"] == 2
        assert written["settings"]["max_episode_steps"] == 1_500
        assert [g["wins"] for g in written["groups"]] == [4, 4]

    def test_a_run_that_fails_exits_1(
        self, registry: ModelRegistry, server: FakeTrainingServer, tmp_path: Path
    ) -> None:
        server.step_status = 500
        report = tmp_path / "hiding.json"

        result = _run(registry, "ppo_gen_000", "--report", str(report))

        assert result.exit_code == 1
        assert "The hiding test failed" in result.output
        assert not report.exists()

    def test_a_report_that_cannot_be_written_exits_1_after_the_tables(
        self, registry: ModelRegistry, server: FakeTrainingServer, tmp_path: Path
    ) -> None:
        file = tmp_path / "file"
        file.write_text("not a directory")
        for room in range(2):
            server.kill_opponent(room)

        result = _run(
            registry,
            "ppo_gen_000",
            *("--group", "items", "--episodes", "1"),
            *("--report", str(file / "hiding.json")),
        )

        assert result.exit_code == 1
        output = result.output
        assert "Cannot write the report" in output
        assert 0 <= output.find("Hiding Test") < output.index("Cannot write the report")
        assert 0 <= output.find("How Much the Mechanics Came Up")

    def test_the_widest_rows_fit_80_columns(
        self, server: FakeTrainingServer, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """At the 80 columns of redirected output, no group's numbers are cut short
        or wrapped, even the widest that 1,792 matches give."""
        rows = [
            GroupRow(
                GroupResult(
                    group, 1_792, 0, 0, (0.9979, 1.0), 60.0, 1.0, 12.34, 1.0, 1.0
                ),
                -0.5011,
                (-0.5243, -0.4777),
            )
            for group in INPUT_GROUPS
        ]

        console.print(model_cli._hiding_test_table(rows))
        console.print(model_cli._mechanics_table(rows))

        output = capsys.readouterr().out
        assert "…" not in output
        for group in INPUT_GROUPS:
            assert [
                [cell.strip() for cell in line.split("│")[1:-1]]
                for line in output.splitlines()
                if line.strip("│ ").startswith(f"{group} ")
            ] == [
                [group, "1792", "100.0", "99.8 to 100.0", "-50.1", "-52.4 to -47.8"],
                [group, "60.0 s", "100.0%", "12.34", "100.0%", "100.0%"],
            ]

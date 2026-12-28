"""Tests for `bot model balance` on a fake training server (#482)."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from bot.cli.commands import model as model_cli
from bot.cli.main import app
from bot.cli.utils.output import console
from bot.gym import SteppedVecEnv
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model

runner = CliRunner()

SMALL = (
    "episodes: {episodes}\n"
    "scenarios: {{maps: [default]}}\n"
    "num_envs: 1\n"
    "max_episode_steps: 3\n"
)
"""A balance config of few short episodes on one map, one room per side."""

Script = Callable[[FakeTrainingServer, int, bool], None]
"""Scripts a room's deaths before each step, from whether the harder bot is the
agent."""


def harder_wins(server: FakeTrainingServer, room: int, harder_is_agent: bool) -> None:
    if harder_is_agent:
        server.kill_opponent(room)
    else:
        server.kill_agent(room)


def harder_loses(server: FakeTrainingServer, room: int, harder_is_agent: bool) -> None:
    harder_wins(server, room, not harder_is_agent)


def agent_wins(server: FakeTrainingServer, room: int, harder_is_agent: bool) -> None:
    server.kill_opponent(room)


def nobody_dies(server: FakeTrainingServer, room: int, harder_is_agent: bool) -> None:
    pass


@pytest.fixture
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the CLI's tables 200 columns wide, so no cell is cut short."""
    monkeypatch.setattr(console, "_width", 200)
    monkeypatch.setattr(console, "_height", 50)


def _champions(registry: ModelRegistry) -> dict[str, str]:
    """An easy, a medium and a hard champion 0, each at its own interval."""
    return {
        difficulty: add_sb3_model(
            registry, difficulty=difficulty, champion=0, decision_ticks=ticks
        )
        for difficulty, ticks in (("easy", 12), ("medium", 8), ("hard", 4))
    }


def _fake_server(
    monkeypatch: pytest.MonkeyPatch,
    script: Script,
    server: FakeTrainingServer | None = None,
    on_env: Callable[[int], None] | None = None,
) -> FakeTrainingServer:
    """Every env on one fake server. Each pairing plays one env per side, the
    harder bot's first; the script scripts each room's deaths before each step.
    on_env is called with each env's number as it is made, from 0, not counting
    the env that reads the maps."""
    server = server or FakeTrainingServer()
    real_env = SteppedVecEnv
    made = [0]

    class ScriptedEnv(real_env):
        def __init__(self, *args: Any, harder_is_agent: bool, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._harder_is_agent = harder_is_agent

        def step_wait(self) -> Any:
            for room in self._rooms:
                script(server, server.room_index(room.room_id), self._harder_is_agent)
            return super().step_wait()

    def env_on_fake_server(*args: Any, **kwargs: Any) -> SteppedVecEnv:
        if "room_scenarios" not in kwargs:
            return real_env(*args, transport=server.transport, **kwargs)
        number = made[0]
        made[0] += 1
        if on_env is not None:
            on_env(number)
        return ScriptedEnv(
            *args,
            transport=server.transport,
            harder_is_agent=number % 2 == 0,
            **kwargs,
        )

    monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
    return server


def _balance(registry: ModelRegistry, config: Path, *options: str) -> Result:
    return runner.invoke(
        app,
        [
            "model",
            "balance",
            "--config",
            str(config),
            "--registry",
            str(registry.registry_path),
            "--server",
            "http://fake",
            *options,
        ],
    )


def _flat(result: Result) -> str:
    return " ".join(result.stdout.split())


def _row(stdout: str, pairing: str) -> list[str]:
    line = next(line for line in stdout.splitlines() if f"│ {pairing} " in line)
    return [cell.strip() for cell in line.split("│")[1:-1]]


@pytest.mark.usefixtures("wide_console")
class TestModelBalance:
    def test_exit_codes_and_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.4: all on target exits 0 with balanced true; one too_low or
        inconclusive pairing exits 1 with balanced false; the report holds the
        output's counts, verdicts and recommendations; the next step printed fits
        the result."""
        registry = ModelRegistry(tmp_path / "champions")
        ids = _champions(registry)
        before = [m.model_dump() for m in registry.list_models()]

        # Every pairing on target: bands of [0, 1] hold any rate.
        balanced = tmp_path / "balanced.yaml"
        balanced.write_text(
            SMALL.format(episodes=4)
            + "targets: {medium_easy: 0.5, hard_medium: 0.5, hard_easy: 0.5}\n"
            + "tolerance: 0.5\n"
        )
        server = _fake_server(monkeypatch, agent_wins)
        report = tmp_path / "out" / "balanced.json"
        result = _balance(registry, balanced, "--report", str(report))
        assert result.exit_code == 0, result.stdout
        for pairing in ("medium-easy", "hard-medium", "hard-easy"):
            assert f"{pairing}: on_target" in result.stdout
            assert _row(result.stdout, pairing)[2:6] == ["4", "2", "2", "0"]
        assert "nothing needs to change" in result.stdout
        written = json.loads(report.read_text())
        assert written["balanced"] is True
        assert [p["verdict"] for p in written["pairings"]] == ["on_target"] * 3
        assert written["recommendations"] == {"contradictory": False, "actions": []}
        assert set(written["models"]) == {"easy", "medium", "hard"}
        assert written["models"]["hard"]["model_id"] == ids["hard"]
        assert set(written["signals"]) == {"easy", "medium", "hard"}
        # Every room was closed.
        assert server.rooms and all(room.closed for room in server.rooms)

        # One too_low pairing: medium loses every episode against easy.
        too_low = tmp_path / "too_low.yaml"
        too_low.write_text(SMALL.format(episodes=16) + "targets: {medium_easy: 0.9}\n")
        _fake_server(monkeypatch, harder_loses)
        report = tmp_path / "too_low.json"
        result = _balance(registry, too_low, "--report", str(report))
        assert result.exit_code == 1, result.stdout
        assert _row(result.stdout, "medium-easy")[1:6] == [
            f"{ids['medium']} vs {ids['easy']}",
            "16",
            "0",
            "16",
            "0",
        ]
        assert _row(result.stdout, "medium-easy")[-1] == "too_low"
        output = _flat(result)
        # Easy and medium tie: easy is named first, medium as the alternative.
        assert (
            f"Recommendation: downgrade easy: {ids['easy']} (easy champion 0) is "
            "too strong, and there is no earlier champion" in output
        )
        assert f"Alternative: train medium: {ids['medium']}" in output
        assert "Change one difficulty as recommended" in output
        written = json.loads(report.read_text())
        assert written["balanced"] is False
        (pairing,) = written["pairings"]
        assert (pairing["wins"], pairing["losses"], pairing["draws"]) == (0, 16, 0)
        assert pairing["episodes"] == 16
        assert pairing["verdict"] == "too_low"
        assert pairing["as_harder"] == {"wins": 0, "losses": 8, "draws": 0}
        assert pairing["as_easier"] == {"wins": 8, "losses": 0, "draws": 0}
        actions = written["recommendations"]["actions"]
        assert [(a["difficulty"], a["action"], a["alternative"]) for a in actions] == [
            ("easy", "downgrade", False),
            ("medium", "train", True),
        ]
        assert actions[0]["earlier_champion"] is None
        assert actions[0]["text"] in output
        signals = re.search(r"Signals: easy ([+-][\d.]+), medium ([+-][\d.]+)", output)
        assert signals is not None
        assert [float(s) for s in signals.groups()] == pytest.approx(
            [written["signals"]["easy"], written["signals"]["medium"]], abs=0.005
        )
        assert set(written["models"]) == {"easy", "medium"}

        # One inconclusive pairing: only draws.
        _fake_server(monkeypatch, nobody_dies)
        report = tmp_path / "inconclusive.json"
        result = _balance(registry, too_low, "--report", str(report))
        assert result.exit_code == 1, result.stdout
        assert "medium-easy: inconclusive" in result.stdout
        assert _row(result.stdout, "medium-easy")[2:6] == ["16", "0", "0", "16"]
        assert "Raise episodes" in result.stdout
        assert "Recommendation" not in result.stdout
        written = json.loads(report.read_text())
        assert written["balanced"] is False
        assert written["pairings"][0]["verdict"] == "inconclusive"
        assert written["pairings"][0]["draws"] == 16
        assert written["recommendations"] == {"contradictory": False, "actions": []}

        # The evaluation registered nothing and changed no model.
        assert [m.model_dump() for m in registry.list_models()] == before

    def test_errors_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.6: each error exits 2 before any room is created, naming its
        cause."""
        registry = ModelRegistry(tmp_path / "champions")
        plain = add_sb3_model(registry)
        ids = _champions(registry)
        no_hard = ModelRegistry(tmp_path / "no-hard")
        add_sb3_model(no_hard, difficulty="easy", champion=0)
        add_sb3_model(no_hard, difficulty="medium", champion=0)
        six = ModelRegistry(tmp_path / "six")
        add_sb3_model(six, difficulty="easy", champion=0, decision_ticks=6)
        add_sb3_model(six, difficulty="medium", champion=0)

        def config(name: str, text: str) -> Path:
            path = tmp_path / f"{name}.yaml"
            path.write_text(text)
            return path

        good = config("good", SMALL.format(episodes=2))
        medium_easy = config(
            "medium-easy", SMALL.format(episodes=2) + "targets: {medium_easy: 0.75}\n"
        )
        server = _fake_server(monkeypatch, harder_wins)
        cases: list[tuple[ModelRegistry, Path, list[str], list[str]]] = [
            (no_hard, good, [], ["No hard champion", "hard-medium, hard-easy"]),
            (registry, good, ["--hard", "ppo_gen_099"], ["'ppo_gen_099' is not in"]),
            (
                registry,
                good,
                ["--hard", ids["medium"]],
                [f"{ids['medium']} is not a hard champion (medium champion 0)"],
            ),
            (
                registry,
                good,
                ["--easy", plain],
                [f"{plain} is not a easy champion (not a champion)"],
            ),
            (
                registry,
                medium_easy,
                ["--hard", ids["hard"]],
                ["no configured pairing plays hard"],
            ),
            (six, medium_easy, [], ["decides every 6 ticks", "4 ticks per step"]),
            (
                registry,
                tmp_path / "missing.yaml",
                [],
                ["Cannot read the balance config", "missing.yaml"],
            ),
            (
                registry,
                config("unknown", "bogus: 1\n"),
                [],
                ["bogus", "Extra inputs are not permitted"],
            ),
            (
                registry,
                config("yaml", "targets: [\n"),
                [],
                ["not valid YAML"],
            ),
            (
                registry,
                config("map", "scenarios: {maps: [keep]}\n"),
                [],
                ["Cannot set up the balance evaluation", "keep not among the server's"],
            ),
            (
                registry,
                config("odd", "episodes: 3\n"),
                [],
                ["episodes", "must be even"],
            ),
            (registry, config("empty", "targets: {}\n"), [], ["names no pairing"]),
            (
                registry,
                config("band", "targets: {hard_easy: 0.98}\n"),
                [],
                ["targets.hard_easy", "leaves [0, 1]"],
            ),
        ]
        for case_registry, path, options, messages in cases:
            result = _balance(case_registry, path, *options)
            assert result.exit_code == 2, (messages, result.stdout)
            output = _flat(result)
            for message in messages:
                assert message in output, (message, output)
        # No error came after a room was created.
        assert server.rooms == []

    def test_failure_during_the_run_keeps_the_printed_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.6: a server that fails during the run exits 2, and the pairings
        already printed stay; no report is written."""
        registry = ModelRegistry(tmp_path / "champions")
        _champions(registry)
        config = tmp_path / "balance.yaml"
        config.write_text(SMALL.format(episodes=2))
        server = FakeTrainingServer()

        def fail_second_pairing(number: int) -> None:
            if number == 2:
                server.step_status = 500

        _fake_server(monkeypatch, harder_wins, server, fail_second_pairing)
        report = tmp_path / "balance.json"
        result = _balance(registry, config, "--report", str(report))

        assert result.exit_code == 2, result.stdout
        assert "medium-easy: inconclusive" in result.stdout
        assert "hard-medium:" not in result.stdout
        assert "The balance evaluation failed" in result.stdout
        assert not report.exists()

    def test_unwritable_report_exits_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.6: a report that cannot be written exits 2, after the results are
        printed."""
        registry = ModelRegistry(tmp_path / "champions")
        _champions(registry)
        config = tmp_path / "balance.yaml"
        config.write_text(SMALL.format(episodes=2))
        _fake_server(monkeypatch, harder_wins)
        blocker = tmp_path / "a-file"
        blocker.write_text("")

        result = _balance(registry, config, "--report", str(blocker / "balance.json"))

        assert result.exit_code == 2, result.stdout
        assert "│ hard-easy " in result.stdout
        assert "Cannot write the report" in result.stdout

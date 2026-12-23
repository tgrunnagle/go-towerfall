"""Integration test for the balance evaluation against a real server (#482).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
Untrained champions of three intervals play a few short episodes per pairing.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from bot.cli.commands import model as model_cli
from bot.cli.main import app
from bot.gym import SteppedVecEnv
from bot.training.registry import Difficulty, ModelRegistry
from tests.conftest import requires_server
from tests.unit.registry_models import add_sb3_model


def _training_room_ids(server_url: str) -> set[str]:
    sessions = httpx.get(f"{server_url}/api/training/sessions", timeout=10.0).json()
    return {session["roomId"] for session in sessions["sessions"]}


@pytest.mark.integration
class TestBalanceIntegration:
    @requires_server
    def test_plays_every_pairing(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.5: three registered champions of different intervals play every
        configured pairing on a real server; the report has a result for each, no
        room stays open, and the registry is unchanged."""
        registry = ModelRegistry(tmp_path / "champions")
        champions: list[tuple[Difficulty, int]] = [
            ("easy", 24),
            ("medium", 12),
            ("hard", 4),
        ]
        ids = {
            difficulty: add_sb3_model(
                registry,
                seed=seed,
                difficulty=difficulty,
                champion=0,
                decision_ticks=ticks,
            )
            for seed, (difficulty, ticks) in enumerate(champions)
        }
        before = [m.model_dump() for m in registry.list_models()]
        config = tmp_path / "balance.yaml"
        config.write_text(
            "episodes: 4\n"
            "scenarios: {maps: [default, foundry]}\n"
            "num_envs: 2\n"
            "max_episode_steps: 40\n"
        )
        created: list[str] = []

        class RecordingEnv(SteppedVecEnv):
            def _create_room(self, *args: Any, **kwargs: Any) -> Any:
                room = super()._create_room(*args, **kwargs)
                created.append(room.room_id)
                return room

        monkeypatch.setattr(model_cli, "SteppedVecEnv", RecordingEnv)
        report = tmp_path / "balance.json"

        result = CliRunner().invoke(
            app,
            [
                "model",
                "balance",
                "--config",
                str(config),
                "--registry",
                str(registry.registry_path),
                "--server",
                server_url,
                "--report",
                str(report),
            ],
        )

        assert result.exit_code in (0, 1), result.stdout
        written = json.loads(report.read_text())
        assert [p["pairing"] for p in written["pairings"]] == [
            "medium-easy",
            "hard-medium",
            "hard-easy",
        ]
        for pairing in written["pairings"]:
            assert pairing["harder_model"] == ids[pairing["harder"]]
            assert pairing["easier_model"] == ids[pairing["easier"]]
            assert pairing["episodes"] == 4
            assert pairing["wins"] + pairing["losses"] + pairing["draws"] == 4
            assert pairing["verdict"] in {
                "on_target",
                "too_high",
                "too_low",
                "inconclusive",
            }
        assert {d: m["decision_ticks"] for d, m in written["models"].items()} == {
            "easy": 24,
            "medium": 12,
            "hard": 4,
        }
        assert written["balanced"] is (result.exit_code == 0)
        # Every pairing created rooms on the server, and none is left open.
        assert created
        assert not set(created) & _training_room_ids(server_url)
        assert [m.model_dump() for m in registry.list_models()] == before

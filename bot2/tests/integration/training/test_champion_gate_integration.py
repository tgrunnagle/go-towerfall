"""Integration test of a champion gate of combinations against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
A shipped model is gated on the one before it, with targets low enough that every
kind of cell is played: 1v1, free-for-alls and 2v2.
"""

from pathlib import Path

import pytest

from bot.training.champion_gate import (
    ChampionGate,
    GateConfig,
    load_gate_player,
    server_layouts,
)
from bot.training.registry import ModelRegistry
from tests.conftest import requires_server

SHIPPED_MODELS = Path(__file__).resolve().parents[3] / "models"
EPISODES = 8


@pytest.mark.integration
class TestChampionGateIntegration:
    @requires_server
    def test_plays_every_combination(self, server_url: str) -> None:
        """Each cell plays its rooms to the end on the server: every episode has an
        outcome, and some are decided."""
        config = GateConfig.model_validate(
            {
                "thresholds": {"rule_based": 0},
                "episodes": {"rule_based": EPISODES},
                "combinations": {
                    "generations": 1,
                    "targets": [[0], [0], [0]],
                    "team_targets": [0],
                    "episodes": EPISODES,
                },
                "scenarios": {"maps": ["default"]},
                "num_envs": 4,
            }
        )
        model, old = "ppo_gen_002", "ppo_gen_001"
        registry = ModelRegistry(SHIPPED_MODELS)
        player = load_gate_player(registry, model, [old], config, server_url)
        gate = ChampionGate(config, server_layouts(server_url), player)

        result = gate.run(model, [old])

        assert result.passed
        assert [(c.cell.name, c.cell.opponents, c.cell.team) for c in result.cells] == [
            ("rule-based", ("rule_based",), False),
            ("vs 1: g-1", (old,), False),
            ("vs 2: g-1 g-1", (old, old), False),
            ("vs 3: g-1 g-1 g-1", (old, old, old), False),
            ("2v2: g-1 g-1", (old, old), True),
        ]
        for cell in result.cells:
            assert cell.wins + cell.losses + cell.draws == EPISODES, cell.cell.name
            assert cell.wins + cell.losses > 0, cell.cell.name

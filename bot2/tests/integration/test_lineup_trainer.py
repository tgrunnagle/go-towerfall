"""Integration tests for the lineup trainer against a real server (issue #388).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
Worker processes step stepped rooms on it, in a registry of untrained models of the
current spaces (no trained one is committed since #422).
"""

from pathlib import Path

import pytest
import yaml

from bot.training.lineups.spec import load_spec
from bot.training.lineups.trainer import LineupTrainer
from bot.training.registry import ModelRegistry
from tests.conftest import requires_server
from tests.unit.registry_models import add_sb3_model

ROOMS = 2
N_STEPS = 40
"""Steps per room in a rollout; episodes last at most 30, so each room finishes one."""


@pytest.mark.integration
class TestLineupTrainer:
    @requires_server
    def test_lineups_step_rooms_in_workers(
        self, server_url: str, tmp_path: Path
    ) -> None:
        """AC2.5: a 1v1 and a two-seat free-for-all lineup each finish an episode."""
        registry = tmp_path / "registry"
        models = ModelRegistry(registry)
        assert add_sb3_model(models, seed=0) == "ppo_gen_000"
        assert add_sb3_model(models, seed=1) == "ppo_gen_001"
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(
                {
                    "init_model_id": "ppo_gen_001",
                    "seed": 388,
                    "rooms_per_worker": ROOMS,
                    "planned_steps": 75_000_000,
                    "stop_step": 75_000_000,
                    "max_episode_steps": 30,
                    "learning_rate": {"start": 3.0e-4},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": N_STEPS, "batch_size": 80},
                    "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
                    "snapshot_interval": 10**9,
                    "checkpoint_interval": 10**9,
                    "lineups": [
                        [["rule_based"]],
                        [["ppo_gen_000"], ["ppo_gen_001", "rule_based_varied"]],
                    ],
                }
            ),
            encoding="utf-8",
        )
        rollout = N_STEPS * ROOMS * 2
        trainer = LineupTrainer(
            load_spec(spec_path),
            registry_path=registry,
            out_dir=tmp_path / "out",
            server_url=server_url,
            stop_after=2 * rollout,
            device="cpu",
        )
        result = trainer.run()

        assert trainer.steps == trainer.start_steps + 2 * rollout
        assert len(result.episodes) == 2
        assert all(episodes >= 1 for episodes in result.episodes), result.episodes
        assert result.snapshots == []
        assert result.checkpoint is not None and result.checkpoint.is_file()
        assert trainer.env is not None
        assert not any(process.is_alive() for process in trainer.env.processes)

"""Integration tests for the lineup trainer, and the champion pipeline that runs it,
against a real server (issues #388 and #504).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
Worker processes step stepped rooms on it, in a registry of untrained models of the
current spaces.
"""

import logging
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bot.training.champion_pipeline import (
    CHAMPIONS_DIR,
    ChampionPipeline,
    PipelineConfig,
    PipelineExit,
    lineup_trainer_factory,
)
from bot.training.lineups import trainer as trainer_module
from bot.training.lineups.spec import load_spec
from bot.training.lineups.trainer import LineupTrainer
from bot.training.registry import ModelRegistry
from tests.conftest import requires_server
from tests.unit.registry_models import add_sb3_model

TRAIN_LINEUPS = Path(__file__).resolve().parents[2] / "scripts/train_lineups.py"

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

    @requires_server
    def test_kill_target_lineups_train(
        self,
        server_url: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC2.1, AC2.2 of #505: `train_lineups.py` trains on a kill-target 1v1, a
        kill-target free-for-all and a one-life lineup, takes a snapshot and exits 0.
        Its log labels the formats, a kill-target episode has more than one death, and
        sudden death is dealt to the one-life rooms only."""
        registry = tmp_path / "registry"
        assert add_sb3_model(ModelRegistry(registry), seed=0) == "ppo_gen_000"
        n_steps = 200
        rollout = n_steps * ROOMS * 3
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(
                {
                    "init_model_id": "ppo_gen_000",
                    "seed": 505,
                    "rooms_per_worker": ROOMS,
                    "planned_steps": 75_000_000,
                    "stop_step": 75_000_000,
                    "learning_rate": {"start": 3.0e-4},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": n_steps, "batch_size": 100, "n_epochs": 1},
                    "snapshot_interval": rollout,
                    "checkpoint_interval": 10**9,
                    "eval_episodes": 2,
                    "scenarios": {"maps": ["default"], "sudden_death": "either"},
                    # Every episode takes a new card.
                    "scenario_episodes": 1,
                    "lava_delay_sec": 5,
                    "kill_target": {"kills": 3, "max_episode_steps": 400},
                    "lineups": [
                        {"seats": [["rule_based"]], "kill_target": True},
                        {
                            "seats": [["latest"], ["rule_based"]],
                            "kill_target": True,
                        },
                        [["rule_based"]],
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Every finished training episode, by lineup.
        episodes: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        on_step = LineupTrainer.on_step

        def recording_on_step(
            trainer: LineupTrainer, dones: np.ndarray, infos: list[dict[str, Any]]
        ) -> bool:
            for i in np.flatnonzero(dones):
                episodes[int(i) // ROOMS].append(infos[i]["episode"])
            return on_step(trainer, dones, infos)

        monkeypatch.setattr(LineupTrainer, "on_step", recording_on_step)
        monkeypatch.setattr(trainer_module, "LOG_INTERVAL_ROLLOUTS", 1)
        caplog.set_level(logging.INFO, logger=trainer_module.__name__)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(TRAIN_LINEUPS),
                str(spec_path),
                *("--url", server_url),
                *("--registry", str(registry)),
                *("--out", str(tmp_path / "out")),
                *("--stop-after", str(4 * rollout)),
                *("--device", "cpu"),
            ],
        )
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(TRAIN_LINEUPS), run_name="__main__")
        assert exit_info.value.code == 0

        # The snapshots after the starting model, at the first three rollouts' ends.
        assert len(ModelRegistry(registry).list_models()) == 4
        won = [r.getMessage() for r in caplog.records if "% won," in r.getMessage()]
        for label in (
            "first to 3: rule_based",
            "first to 3: latest + rule_based",
            "rule_based",
        ):
            assert any(m.endswith(f"steps: {label}") for m in won), won

        for lineup in (0, 1):
            assert max(e["deaths"] for e in episodes[lineup]) > 1, episodes[lineup]
        assert max(e["deaths"] for e in episodes[2]) == 1
        dealt = [{e["scenario"]["sudden_death"] for e in episodes[k]} for k in range(3)]
        assert dealt == [{False}, {False}, {True, False}]

    @requires_server
    def test_pipeline_snapshots_record_the_recipe(
        self, server_url: str, tmp_path: Path
    ) -> None:
        """AC1.4 of #504: a short pipeline run from a new network registers a snapshot
        whose metadata on disk holds the config's recipe version and fingerprint, and
        the champion it becomes, by a gate that any result passes, keeps them."""
        episodes = 2
        config = PipelineConfig.model_validate(
            {
                "recipe_version": 3,
                "difficulties": [{"name": "easy", "decision_steps": 6}],
                "champions_per_lineage": 1,
                "budget_decisions": 10_000,
                "scenarios": {"maps": ["default"]},
                "gate": {
                    "thresholds": dict.fromkeys(
                        ("rule_based", "crowd", "per_map", "per_switch"), 0
                    ),
                    "episodes": {
                        "rule_based": episodes,
                        "rule_based_main": 8,
                        "crowd": episodes,
                    },
                    "num_envs": 2,
                },
                "challenger": {
                    "network": {"hidden_sizes": [16, 16]},
                    "rooms_per_worker": ROOMS,
                    "learning_rate": {"start": 3.0e-4},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": N_STEPS, "batch_size": 80},
                    "max_episode_steps": 30,
                    "snapshot_interval": 1,
                },
            }
        )
        pipeline = ChampionPipeline(
            config,
            tmp_path,
            lineup_trainer_factory(server_url, "cpu"),
            difficulty="easy",
        )

        assert pipeline.run() == PipelineExit.COMPLETE

        recipe = config.recipe("easy")
        assert recipe.version == 3
        scratch = pipeline.run_dir(0) / "registry"
        for registry in (scratch, tmp_path / CHAMPIONS_DIR):
            [metadata] = ModelRegistry(registry).list_models()
            assert metadata.recipe == recipe
            assert metadata.hyperparameters["network"]["hidden_sizes"] == [16, 16]
        assert [r and r.fingerprint for r in pipeline.lineage.recipes] == [
            recipe.fingerprint
        ]

    @pytest.mark.slow
    @requires_server
    def test_team_lineup_trains_and_evaluates(
        self,
        server_url: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC3.3, AC4.3 (#460): a 1v1 and a 2v2 lineup train, log a win rate each,
        and register a snapshot evaluated in 2v2 rooms too."""
        registry = tmp_path / "registry"
        models = ModelRegistry(registry)
        assert add_sb3_model(models, seed=0) == "ppo_gen_000"
        spec_path = tmp_path / "spec.yaml"
        rollout = N_STEPS * ROOMS * 2
        spec_path.write_text(
            yaml.safe_dump(
                {
                    "init_model_id": "ppo_gen_000",
                    "seed": 460,
                    "rooms_per_worker": ROOMS,
                    "planned_steps": 75_000_000,
                    "stop_step": 75_000_000,
                    "max_episode_steps": 30,
                    "learning_rate": {"start": 3.0e-4},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": N_STEPS, "batch_size": 80},
                    "snapshot_interval": 2 * rollout,
                    "checkpoint_interval": 10**9,
                    "eval_episodes": 4,
                    "extra_evaluations": [
                        {
                            "opponent": "rule_based",
                            "num_opponents": 2,
                            "teammate": "latest",
                        }
                    ],
                    "lineups": [
                        [["rule_based"]],
                        {
                            "teammates": [["latest"]],
                            "opponents": [["ppo_gen_000"], ["rule_based_varied"]],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Log every rollout's win rates, not every 50th.
        monkeypatch.setattr(trainer_module, "LOG_INTERVAL_ROLLOUTS", 1)
        caplog.set_level(logging.INFO, logger=trainer_module.__name__)
        trainer = LineupTrainer(
            load_spec(spec_path),
            registry_path=registry,
            out_dir=tmp_path / "out",
            server_url=server_url,
            stop_after=3 * rollout,
            device="cpu",
        )
        result = trainer.run()

        assert all(episodes >= 1 for episodes in result.episodes), result.episodes
        [snapshot] = result.snapshots
        assert snapshot.hyperparameters["team_reward"]["teammate_kill_reward"] == 0.25
        team_eval = snapshot.evaluations[-1]
        assert team_eval.opponent_label == "rule_based x2 with latest"
        assert team_eval.episodes == 4
        assert team_eval.wins + team_eval.losses + team_eval.draws == 4
        assert 0.0 <= team_eval.win_rate <= 1.0
        logged = [r.getMessage() for r in caplog.records]
        won = [m for m in logged if "% won," in m]
        assert any(m.endswith("steps: rule_based") for m in won), logged
        assert any(
            m.endswith("steps: 2v2: ppo_gen_000 + rule_based_varied with latest")
            for m in won
        ), logged
        assert any("Evaluation vs rule_based x2 with latest" in m for m in logged)

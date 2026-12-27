"""Integration tests for the lineup trainer, and the champion pipeline that runs it,
against a real server (issues #388, #504 and #507).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose` sets it).
Worker processes step stepped rooms on it, in a registry of untrained models of the
current spaces.
"""

import copy
import logging
import runpy
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import MultiCategoricalDistribution

from bot.config import NetworkConfig
from bot.slot_network import SlotExtractor
from bot.training.champion_pipeline import (
    CHAMPIONS_DIR,
    ChampionPipeline,
    PipelineConfig,
    PipelineExit,
    lineup_trainer_factory,
)
from bot.training.imitation import ImitationPPO, imitation_loss
from bot.training.imitation_labels import AIMED, NO_AIM
from bot.training.lineups import trainer as trainer_module
from bot.training.lineups.spec import load_spec
from bot.training.lineups.trainer import LineupTrainer
from bot.training.lineups.vec_env import LineupVecEnv
from bot.training.lineups.worker import SnapshotUpdate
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
    def test_slot_network_trains_and_resumes(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.1 of #507: a new slot network trains against an MLP model and its own
        snapshots, registers a snapshot that is a slot network, and goes on from its
        checkpoint."""
        registry = tmp_path / "registry"
        models = ModelRegistry(registry)
        mlp = add_sb3_model(models, seed=0)
        rollout = N_STEPS * ROOMS * 2
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(
                {
                    "network": {
                        "kind": "slots",
                        "hidden_sizes": [16, 16],
                        "activation": "relu",
                    },
                    "seed": 507,
                    "rooms_per_worker": ROOMS,
                    "planned_steps": 75_000_000,
                    "stop_step": 75_000_000,
                    "max_episode_steps": 30,
                    "learning_rate": {"start": 3.0e-4},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": N_STEPS, "batch_size": 80},
                    "snapshot_interval": rollout,
                    "checkpoint_interval": 10**9,
                    "eval_episodes": 2,
                    # The pool seat plays the newest snapshot, once there is one.
                    "opponent_sampling": {
                        "latest": 1.0,
                        "earlier": 0.0,
                        "rule_based": 0.0,
                    },
                    "lineups": [[[mlp]], [["pool"]]],
                }
            ),
            encoding="utf-8",
        )
        # Every model whose weights a worker is sent as a snapshot, with its network
        published: dict[str, bool] = {}
        send_snapshot = LineupVecEnv.send_snapshot

        def recording(env: LineupVecEnv, update: SnapshotUpdate) -> None:
            published[update.model_id] = update.weights.slots is not None
            send_snapshot(env, update)

        monkeypatch.setattr(LineupVecEnv, "send_snapshot", recording)

        def run(rollouts: int, resume: Path | None = None) -> LineupTrainer:
            trainer = LineupTrainer(
                load_spec(spec_path),
                registry_path=registry,
                out_dir=tmp_path / "out",
                server_url=server_url,
                stop_after=rollouts * rollout,
                resume=resume,
                device="cpu",
            )
            result = trainer.run()
            assert all(episodes >= 1 for episodes in result.episodes), result.episodes
            return trainer

        # Each learner's steps and weights as its run starts
        loaded: list[tuple[int, dict[str, torch.Tensor]]] = []
        load_learner = LineupTrainer._load_learner

        def loading(trainer: LineupTrainer, *args: Any) -> PPO:
            learner = load_learner(trainer, *args)
            weights = copy.deepcopy(learner.policy.state_dict())
            loaded.append((learner.num_timesteps, weights))
            return learner

        monkeypatch.setattr(LineupTrainer, "_load_learner", loading)

        first = run(3)
        assert first.steps == 3 * rollout
        # At the ends of the first two rollouts; the third plays the second snapshot
        own = ["ppo_gen_001", "ppo_gen_002"]
        assert published == dict.fromkeys(own, True)
        assert first.latest == own[-1]
        for model_id in own:
            model, metadata = models.get_sb3_model(model_id, device="cpu")
            assert isinstance(model.policy.pi_features_extractor, SlotExtractor)
            network = NetworkConfig.model_validate(metadata.hyperparameters["network"])
            assert (network.kind, network.hidden_sizes) == ("slots", [16, 16])
        assert first.learner is not None
        kept = first.learner.policy.state_dict()

        resumed = run(5, resume=tmp_path / "out" / f"checkpoint_{first.steps}.zip")
        # It starts with the first run's steps and weights, encoders included
        steps, weights = loaded[-1]
        assert (len(loaded), steps) == (2, first.steps)
        assert weights.keys() == kept.keys()
        for name, value in kept.items():
            assert torch.equal(weights[name], value), name
        assert resumed.steps == 5 * rollout
        assert resumed.latest is not None and resumed.latest > own[-1]
        assert resumed.learner is not None
        after = resumed.learner.policy.state_dict()
        # No item drops in such short episodes, so the items' encoder does not train.
        for part in ("players", "arrows", "patches"):
            name = f"pi_features_extractor.{part}.0.weight"
            assert not torch.equal(kept[name], after[name]), f"{part} did not train"

    @requires_server
    def test_new_network_imitates_the_rule_based_bot(
        self, server_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#513: with `imitation` a new network comes to choose what the rule-based bot
        would, on rooms of a real match, each lineup's split over two workers that share
        two server addresses. Then the labels stop and it goes on as plain PPO."""
        ModelRegistry(tmp_path / "registry")
        rooms = 8
        rollout = N_STEPS * rooms * 4
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(
            yaml.safe_dump(
                {
                    "network": {
                        "kind": "slots",
                        "hidden_sizes": [64, 64],
                        "activation": "relu",
                    },
                    "imitation": {"steps": 20 * rollout, "fade_steps": rollout},
                    "seed": 513,
                    "rooms_per_worker": rooms,
                    "workers_per_lineup": 2,
                    "planned_steps": 75_000_000,
                    "stop_step": 75_000_000,
                    "max_episode_steps": 150,
                    "learning_rate": {"start": 1.0e-3},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": N_STEPS, "batch_size": 320},
                    "snapshot_interval": 10**9,
                    "checkpoint_interval": 10**9,
                    "lineups": [
                        [["rule_based"]],
                        [["rule_based_varied"], ["rule_based_varied"]],
                    ],
                }
            ),
            encoding="utf-8",
        )
        # Per update with labels: the loss on them before it, and the labels' kinds
        losses: list[float] = []
        kinds: set[int] = set()
        train = ImitationPPO._train_with_labels

        def recording(learner: ImitationPPO, labels: Any, *args: Any) -> None:
            kinds.update(np.unique(labels[..., -1]).tolist())
            batches = list(learner._minibatches(labels))
            with torch.no_grad():
                losses.append(
                    float(
                        np.mean(
                            [
                                imitation_loss(
                                    cast(
                                        MultiCategoricalDistribution,
                                        learner.policy.get_distribution(
                                            data.observations
                                        ),
                                    ),
                                    batch,
                                ).item()
                                for data, batch in batches
                            ]
                        )
                    )
                )
            train(learner, labels, *args)

        monkeypatch.setattr(ImitationPPO, "_train_with_labels", recording)
        trainer = LineupTrainer(
            load_spec(spec_path),
            registry_path=tmp_path / "registry",
            out_dir=tmp_path / "out",
            server_url=[server_url, server_url],
            stop_after=22 * rollout,
            device="cpu",
        )
        result = trainer.run()

        assert trainer.steps == 22 * rollout
        assert len(losses) == 21
        assert {NO_AIM, AIMED} <= kinds, "the bot walked and also shot"
        # An untrained policy is at the log of the choices, about 7.6 in all
        assert losses[0] > 6.0
        assert losses[-1] < 0.6 * losses[0], losses
        assert trainer.learner is not None and trainer.learner.imitation is None
        assert all(episodes >= 1 for episodes in result.episodes), result.episodes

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

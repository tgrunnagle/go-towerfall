"""Unit tests for the lineup trainer's snapshots and resume (issue #388, scenario 3).

Workers are real processes on `FakeTrainingServer`; evaluations play scripted
episodes. The learner starts at 0 steps, rollouts are 400 steps and snapshots are
due every 1,000.

Tests cover:
- Snapshots on the interval, their evaluations and metadata
- Resuming: the next snapshot, `latest` and the schedules
- A failed evaluation, and the missed snapshot taken on resume
- The committed registry, refused before any worker starts
- A new network, and the champion gate at each snapshot: stopping at a pass, and a
  gate cut short taken again on resume (#427)
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bot.gym import SteppedVecEnv, stepped_env
from bot.models import RoomSettings
from bot.training.lineups.numpy_policy import export_weights
from bot.training.lineups.spec import LineupSpecError, load_spec
from bot.training.lineups.trainer import (
    COMMITTED_REGISTRY_DIR,
    CommittedRegistryError,
    LineupRunResult,
    LineupTrainer,
    stepped_eval_env_factory,
)
from bot.training.registry import ModelMetadata, ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.gate_fakes import (
    GATE_EPISODES,
    ScriptedGates,
    gate_layouts,
    small_gate,
    write_stop,
)
from tests.unit.training.lineup_fakes import layers_digest, read_records
from tests.unit.training.lineup_helpers import (
    ScriptedEvaluations,
    make_trainer,
    record_updates,
)
from tests.unit.training.lineup_specs import (
    EVAL_EPISODES,
    ROLLOUT,
    make_registry,
    write_fresh_spec,
    write_spec,
)

_BOT2 = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[LineupRunResult, Path]:
    """One run of 3,600 steps; its result and directory."""
    directory = tmp_path_factory.mktemp("run")
    return make_trainer(directory).run(), directory


def new_models(directory: Path) -> list[ModelMetadata]:
    """The models registered after the starting model."""
    return ModelRegistry(directory / "registry").list_models()[1:]


def gated_trainer(
    directory: Path,
    gates: ScriptedGates,
    gate: dict[str, Any] | None = None,
    **options: Any,
) -> LineupTrainer:
    """A trainer of a new network on an empty registry, whose snapshots pass a
    scripted champion 0 gate as `gates` says."""
    ModelRegistry(directory / "registry")
    return make_trainer(
        directory,
        spec=write_fresh_spec(
            directory / "spec.yaml",
            gate={"config": gate or small_gate(), "previous": []},
        ),
        gate_player_factory=gates,
        gate_layouts=gate_layouts,
        **options,
    )


class TestLineupTrainer:
    def test_snapshot_records_decision_ticks(self, tmp_path: Path) -> None:
        """AC2.1: a run of 3 decision steps (of the rooms' 4 ticks) takes snapshots
        that decide every 12 ticks, and evaluates them at 3 decision steps."""
        evaluations = ScriptedEvaluations()
        result = make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", decision_steps=3),
            evaluations=evaluations,
            stop_after=1600,
        ).run()
        assert [m.decision_ticks for m in result.snapshots] == [12]
        stored = ModelRegistry(tmp_path / "registry").get_metadata("ppo_gen_001")
        assert stored.decision_ticks == 12
        assert [spec.decision_steps for spec in evaluations.specs] == [3, 3, 3]
        # The default evaluation environment steps at that interval too.
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert env.decision_steps == 3
        env.close()

    def test_room_settings_reach_workers_and_evaluations(self, tmp_path: Path) -> None:
        """A spec's room settings create every worker's rooms and every
        evaluation's (#423)."""
        settings = {
            "map_types": ["foundry", "default"],
            "item_drops": True,
            "sudden_death": True,
            "lava_delay_sec": 30,
            "disabled_features": ["spikes"],
        }
        evaluations = ScriptedEvaluations()
        records = tmp_path / "records"
        records.mkdir()
        make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", **settings),
            evaluations=evaluations,
            record_dir=records,
            stop_after=1600,
        ).run()
        expected = load_spec(tmp_path / "spec.yaml").spec.room_settings
        assert expected.maps == ("foundry", "default")
        written = read_records(records, "settings")
        assert sorted(written) == [0, 1]
        assert all(entries == [expected.model_dump()] for entries in written.values())
        assert evaluations.specs
        assert all(spec.room_settings == expected for spec in evaluations.specs)
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert env.room_settings == expected
        env.close()

    def test_scenarios_reach_workers_and_evaluations(self, tmp_path: Path) -> None:
        """A spec's scenarios and scenario_episodes reach every worker's rooms and
        every evaluation's, and the run counts its episodes' scenarios (#425)."""
        evaluations = ScriptedEvaluations()
        records = tmp_path / "records"
        records.mkdir()
        result = make_trainer(
            tmp_path,
            spec=write_spec(
                tmp_path / "spec.yaml",
                scenarios={"spikes": "off"},
                scenario_episodes=2,
                item_kinds=["bomb"],
            ),
            evaluations=evaluations,
            record_dir=records,
            stop_after=1600,
        ).run()
        spec = load_spec(tmp_path / "spec.yaml").spec
        expected = spec.scenario_settings
        assert expected is not None
        assert expected.item_kinds == ["bomb"]
        written = read_records(records, "scenarios")
        assert sorted(written) == [0, 1]
        assert all(
            entries == [{"scenarios": expected.model_dump(), "scenario_episodes": 2}]
            for entries in written.values()
        )
        assert evaluations.specs
        assert all(
            (s.scenarios, s.scenario_episodes, s.room_settings)
            == (expected, 2, RoomSettings())
            for s in evaluations.specs
        )
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert (env.scenarios, env.scenario_episodes) == (expected, 2)
        env.close()
        # The fake server's two maps both played, never with spikes on Foundry.
        assert {s.map_type for s in result.scenarios} == {"default", "foundry"}
        assert all(s.spikes for s in result.scenarios if s.map_type == "default")
        assert not any(s.spikes for s in result.scenarios if s.map_type == "foundry")
        assert sum(result.scenarios.values()) == sum(result.episodes)

    def test_kill_target_lineups(self, tmp_path: Path) -> None:
        """A kill-target 1v1 and free-for-all beside a one-life lineup: each worker's
        rooms end, reward and draw as its format says, the run's result labels the
        lineups, and the snapshot records the block."""
        records = tmp_path / "records"
        records.mkdir()
        result = make_trainer(
            tmp_path,
            spec=write_spec(
                tmp_path / "spec.yaml",
                kill_target={"kills": 2, "max_episode_steps": 9},
                lineups=[
                    {"seats": [["latest"]], "kill_target": True},
                    {"seats": [["pool"], ["rule_based"]], "kill_target": True},
                    [["rule_based"]],
                ],
                scenarios={"maps": ["default"], "sudden_death": "either"},
                lava_delay_sec=5,
                ppo={"n_steps": 100, "batch_size": 100, "n_epochs": 1},
            ),
            record_dir=records,
            stop_after=1800,
        ).run()

        assert result.lineups == [
            "first to 2: latest",
            "first to 2: pool + rule_based",
            "rule_based",
        ]
        ends = [r[0] for _, r in sorted(read_records(records, "episode_end").items())]
        assert [
            (e["target_kills"], e["any_player"], e["max_deaths"], e["max_timesteps"])
            for e in ends
        ] == [(2, True, None, 9), (2, True, None, 9), (None, False, 1, 5)]
        rewards = [r[0] for _, r in sorted(read_records(records, "reward").items())]
        assert [r["win_reward"] for r in rewards] == [1.0, 1.0, 0.0]
        drawn = [r[0] for _, r in sorted(read_records(records, "scenarios").items())]
        assert [
            (d["scenarios"]["spec"]["sudden_death"], d["scenarios"]["lava_delay_sec"])
            for d in drawn
        ] == [("off", None), ("off", None), ("either", 5)]
        [snapshot] = result.snapshots
        assert snapshot.hyperparameters["kill_target"]["kills"] == 2

    def test_lineups_share_workers_and_servers(self, tmp_path: Path) -> None:
        """Each lineup's rooms are split over workers_per_lineup workers with seeds of
        their own, the workers are shared over the servers in turn, and an episode
        counts for its lineup whichever worker played it."""
        records = tmp_path / "records"
        records.mkdir()
        trainer = make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", workers_per_lineup=2),
            record_dir=records,
            server_url=["http://fake-a", "http://fake-b"],
            stop_after=ROLLOUT,
        )
        result = trainer.run()

        workers = [w for _, [w] in sorted(read_records(records, "worker").items())]
        assert [w["url"] for w in workers] == ["http://fake-a", "http://fake-b"] * 2
        assert [w["opponents"] for w in workers] == [1, 1, 2, 2]
        assert len({w["seed"] for w in workers}) == 4
        assert len(result.lineups) == len(result.episodes) == 2
        rooms = trainer.spec.rooms_per_worker
        before = list(result.episodes)
        # One episode ends in the last room of each lineup's second worker
        dones = np.zeros(4 * rooms, dtype=bool)
        dones[[2 * rooms - 1, 4 * rooms - 1]] = True
        episode = {"episode": {"outcome": "win"}}
        trainer.on_step(dones, [episode if done else {} for done in dones])
        assert result.episodes == [before[0] + 1, before[1] + 1]

    @pytest.mark.parametrize(
        ("rooms", "servers", "fits"),
        [
            (62, 1, True),  # 2 x 2 x 62 + 8 for the gate = 256
            (63, 1, False),
            (128, 2, False),  # 256 on each, and the gate's 8 on the last
            (124, 2, True),
            (128, 3, True),  # 256, 128 and 128 + 8
        ],
    )
    def test_rooms_must_fit_the_servers(
        self, tmp_path: Path, rooms: int, servers: int, fits: bool
    ) -> None:
        """A run whose workers and gate need more rooms than a server holds is
        refused before any worker starts, not at its first snapshot."""
        trainer = make_trainer(
            tmp_path,
            spec=write_spec(
                tmp_path / "spec.yaml",
                workers_per_lineup=2,
                rooms_per_worker=rooms,
                gate={"config": {**small_gate(), "num_envs": 8}, "previous": []},
            ),
            server_url=[f"http://fake-{i}" for i in range(servers)],
        )
        if fits:
            trainer._check_server_rooms()
            return
        with pytest.raises(LineupSpecError, match="rooms_per_worker: .*at most 256"):
            trainer.run()
        assert trainer.env is None

    def test_progress_lines_count_kills_and_deaths(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """#506: the progress line of each lineup gives its win rate, kills, deaths
        and length apart from the others'."""
        trainer = make_trainer(tmp_path, stop_after=ROLLOUT)
        trainer.run()
        for recent in trainer._recent:
            recent.clear()

        def finished(outcome: str, kills: int, deaths: int, steps: int) -> Any:
            return {
                "episode": {
                    "outcome": outcome,
                    "kills": kills,
                    "deaths": deaths,
                    "l": steps,
                }
            }

        # Rooms 0 and 1 play `latest`, rooms 2 and 3 the free-for-all
        trainer.on_step(
            np.array([True, True, True, False]),
            [
                finished("win", 5, 2, 700),
                finished("loss", 4, 5, 900),
                finished("draw", 1, 3, 1500),
                {},
            ],
        )
        with caplog.at_level("INFO"):
            trainer._log_progress()

        assert [line.split() for line in caplog.messages[1:3]] == [
            "50.0% won, 4.50 kills, 3.50 deaths, 800 steps: latest".split(),
            "0.0% won, 1.00 kills, 3.00 deaths, 1500 steps: ppo_gen_000 + pool".split(),
        ]

    def test_team_lineup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC3.5, AC3.4, AC4.2: a team lineup whose only latest is its teammate
        seat plays the latest weights there, its rooms are 2v2 with team_reward,
        its snapshots record team_reward and the 2v2 evaluation under the name
        `rule_based x2 with latest`, and two runs with one seed draw alike."""
        team = {
            "teammates": [["latest"]],
            "opponents": [["rule_based"], ["rule_based_varied"]],
        }
        extra = {"opponent": "rule_based", "num_opponents": 2, "teammate": "latest"}
        runs = []
        for name in ("first", "second"):
            directory = tmp_path / name
            records = directory / "records"
            records.mkdir(parents=True)
            evaluations = ScriptedEvaluations()
            result = make_trainer(
                directory,
                spec=write_spec(
                    directory / "spec.yaml",
                    lineups=[[["rule_based"]], team],
                    extra_evaluations=[extra],
                ),
                evaluations=evaluations,
                record_dir=records,
                stop_after=1600,
            ).run()
            runs.append((result, read_records(records, "draws"), evaluations))

        result, draws, evaluations = runs[0]
        assert all(episodes > 0 for episodes in result.episodes)
        # The teammate seat is seat 2, after the two opponent seats, and played
        # the latest model, the starting one and then the snapshot, with its
        # registered weights.
        teammate_draws = [d for d in draws[1] if d["seat"] == 2]
        assert {d["model"] for d in teammate_draws} == {"ppo_gen_000", "ppo_gen_001"}
        registry = ModelRegistry(tmp_path / "first" / "registry")
        for draw in teammate_draws:
            policy = registry.get_sb3_model(draw["model"], device="cpu")[0].policy
            assert draw["digest"] == layers_digest(export_weights(policy).layers)
        assert {d["seat"] for d in draws[1]} == {0, 1, 2}
        assert runs[1][1] == draws

        # The team worker's rooms score with team_reward, the 1v1 worker's with
        # one_v_one_reward.
        rewards = read_records(tmp_path / "first" / "records", "reward")
        assert [r["teammate_kill_reward"] for [r] in (rewards[0], rewards[1])] == [
            0.0,
            0.25,
        ]
        assert rewards[1][0]["kill_reward"] == 1.0

        [snapshot] = result.snapshots
        assert snapshot.hyperparameters["team_reward"] == {
            "kill_reward": 1.0,
            "death_penalty": -1.0,
            "timestep_penalty": -0.001,
            "stomp_kill_reward": None,
            "win_reward": 0.0,
            "teammate_kill_reward": 0.25,
            "item_pickup_reward": 0.0,
            "arrows_held_reward": 0.0,
            "arrows_held_cap": 2,
            "self_landing_penalty": 0.0,
            "self_landing_radius_px": 60.0,
        }
        assert snapshot.hyperparameters["one_v_one_reward"]["teammate_kill_reward"] == 0
        by_label = {e.opponent_label: e for e in snapshot.evaluations}
        assert list(by_label) == [
            "rule_based",
            "ppo_gen_000",
            "rule_based x2 with latest",
        ]
        team_eval = by_label["rule_based x2 with latest"]
        assert (team_eval.opponent, team_eval.num_opponents, team_eval.teammate) == (
            "rule_based",
            2,
            "latest",
        )
        assert team_eval.episodes == EVAL_EPISODES
        assert team_eval.wins + team_eval.losses + team_eval.draws == EVAL_EPISODES
        stored = ModelRegistry(tmp_path / "first" / "registry").get_metadata(
            snapshot.model_id
        )
        assert stored.evaluations[2].opponent_label == "rule_based x2 with latest"

        # The evaluation asked for 2v2 rooms with the latest model as teammate,
        # and the default factory builds them: the learner and the teammate on
        # one team, the two rule-based opponents on the other.
        spec = evaluations.specs[2]
        assert (spec.teammate, len(spec.opponents)) == ("latest", 2)
        assert spec.teammate_player is not None
        assert all(s.teammate is None for s in evaluations.specs[:2])
        server = FakeTrainingServer()
        monkeypatch.setattr(
            stepped_env, "CoalescingTransport", lambda: server.transport
        )
        env = stepped_eval_env_factory("http://fake")(spec)
        assert isinstance(env, SteppedVecEnv)
        assert env.teammate is spec.teammate_player
        env.reset()
        for i in range(env.num_envs):
            players = env.game_state(i).players
            mate = env.teammate_id(i)
            assert mate is not None
            team_of = players[env.agent_id(i)].team
            assert players[mate].team == team_of
            assert all(players[p].team != team_of for p in env.opponent_ids(i))
        env.close()

    def test_new_network(self, tmp_path: Path) -> None:
        """AC1.1: a spec without init_model_id trains a new 64 x 64 tanh network
        from step 0, on an empty registry, with a stationary seat; its snapshots
        record that network."""
        import torch.nn as nn

        ModelRegistry(tmp_path / "registry")
        evaluations = ScriptedEvaluations()
        records = tmp_path / "records"
        records.mkdir()
        trainer = make_trainer(
            tmp_path,
            spec=write_fresh_spec(tmp_path / "spec.yaml"),
            evaluations=evaluations,
            record_dir=records,
        )
        result = trainer.run()
        assert trainer.start_steps == 0
        assert trainer.learner is not None
        assert trainer.learner.policy_kwargs["net_arch"] == [64, 64]
        assert trainer.learner.policy_kwargs["activation_fn"] is nn.Tanh
        # A new network's own n_steps, from the spec.
        assert trainer.learner.n_steps == 100
        assert [m.model_id for m in result.snapshots] == [
            "ppo_gen_000",
            "ppo_gen_001",
            "ppo_gen_002",
        ]
        first, second, _ = result.snapshots
        assert [m.training_metrics.total_timesteps for m in result.snapshots] == [
            1200,
            2000,
            3200,
        ]
        assert first.hyperparameters["network"]["hidden_sizes"] == [64, 64]
        assert first.hyperparameters["network"]["activation"] == "tanh"
        # No latest before the first snapshot: rule_based only, then the latest.
        assert first.opponent_model_id is None
        assert [e.opponent for e in first.evaluations] == ["rule_based"]
        assert [e.opponent for e in second.evaluations] == ["rule_based", "ppo_gen_000"]
        # The stationary seat played worker 0's episodes, and drew no policy.
        draws = read_records(records, "draws")[0]
        assert draws and {d["model"] for d in draws} == {"stationary"}

        # Resumed, its snapshots are every model of its spec in the registry.
        assert result.checkpoint is not None
        resumed = make_trainer(
            tmp_path,
            spec=tmp_path / "spec.yaml",
            evaluations=evaluations,
            resume=result.checkpoint,
            stop_after=4000,
        )
        resumed.run()
        assert resumed.latest == "ppo_gen_002"

    def test_stops_at_passing_snapshot(self, tmp_path: Path) -> None:
        """AC1.3: a gate that fails the first snapshot and passes the second
        registers both with the gate's evaluations, writes both reports, and stops
        after the second with a checkpoint; the result names the second."""
        gates = ScriptedGates([False, True])
        evaluations = ScriptedEvaluations()
        result = gated_trainer(tmp_path, gates, evaluations=evaluations).run()
        # The gate replaces the snapshot evaluations.
        assert evaluations.specs == []
        assert gates.decision_steps == [1, 1]
        registry = ModelRegistry(tmp_path / "registry")
        first, second = registry.list_models()
        assert [first.model_id, second.model_id] == ["ppo_gen_000", "ppo_gen_001"]
        assert [m.model_id for m in result.snapshots] == ["ppo_gen_000", "ppo_gen_001"]
        assert result.passed is not None
        assert result.passed.model_id == "ppo_gen_001"
        assert not result.stopped
        assert result.checkpoint == tmp_path / "out" / "checkpoint_2000.zip"
        assert result.checkpoint.is_file()
        assert second.training_metrics.total_timesteps == 2000

        # The first failed at the rule-based cell: one evaluation, all lost.
        assert [(e.opponent, e.num_opponents) for e in first.evaluations] == [
            ("rule_based", 1)
        ]
        assert first.evaluations[0].episodes == GATE_EPISODES
        assert first.evaluations[0].losses == GATE_EPISODES
        assert first.training_metrics.win_rate == 0.0
        # The second passed: the rule-based cell and the crowd.
        assert [(e.opponent, e.num_opponents) for e in second.evaluations] == [
            ("rule_based", 1),
            ("rule_based", 2),
        ]
        assert second.evaluations[0].wins == GATE_EPISODES
        assert second.training_metrics.win_rate == 1.0
        assert second.opponent_model_id == "ppo_gen_000"

        reports = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in (tmp_path / "out" / "gates").glob("*.json")
        }
        assert sorted(reports) == ["ppo_gen_000", "ppo_gen_001"]
        assert reports["ppo_gen_000"]["result"] == "fail"
        assert reports["ppo_gen_000"]["cells"][0]["name"] == "rule-based"
        assert reports["ppo_gen_001"]["result"] == "pass"
        assert reports["ppo_gen_001"]["model_id"] == "ppo_gen_001"
        assert reports["ppo_gen_001"]["not_run"] == []

    def test_team_gate_evaluations(self, tmp_path: Path) -> None:
        """A gate with 2v2 cells records the free-for-all and the 2v2 against the
        same pair apart, each with its own episodes, and `itself` as the teammate
        of the 2v2 only."""
        combinations = {
            "generations": 1,
            "targets": [[0.5], [0.3]],
            "team_targets": [0.5],
            "episodes": GATE_EPISODES,
        }
        gate = {
            "config": small_gate(combinations=combinations),
            "previous": ["ppo_gen_000"],
        }
        gates = ScriptedGates([True])
        result = make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", gate=gate),
            gate_player_factory=gates,
            gate_layouts=gate_layouts,
        ).run()

        assert result.passed is not None
        assert [
            (e.opponent, e.num_opponents, e.teammate, e.episodes)
            for e in result.passed.evaluations
        ] == [
            ("rule_based", 1, None, GATE_EPISODES),
            ("ppo_gen_000", 1, None, GATE_EPISODES),
            ("ppo_gen_000", 2, None, GATE_EPISODES),
            ("ppo_gen_000", 2, "itself", GATE_EPISODES),
        ]

    def test_kill_target_gate_evaluation(self, tmp_path: Path) -> None:
        """AC3.1 of #505: the snapshot records the kill-target cell apart from the
        one-life cell against the same champion, each with its own episodes."""
        gate = {
            "config": small_gate(
                combinations={
                    "generations": 1,
                    "targets": [[0.5]],
                    "episodes": GATE_EPISODES,
                },
                kill_target={"kills": 3, "threshold": 0.3, "episodes": 6},
            ),
            "previous": ["ppo_gen_000"],
        }
        result = make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", gate=gate),
            gate_player_factory=ScriptedGates([True]),
            gate_layouts=gate_layouts,
        ).run()

        assert result.passed is not None
        assert [
            (e.opponent_label, e.kill_target, e.episodes, e.wins)
            for e in result.passed.evaluations
        ] == [
            ("rule_based", None, GATE_EPISODES, GATE_EPISODES),
            ("ppo_gen_000", None, GATE_EPISODES, GATE_EPISODES),
            ("ppo_gen_000, first to 3", 3, 6, 6),
        ]

    def test_gate_cut_short_is_retaken(self, tmp_path: Path) -> None:
        """AC1.4: a run stopped during a snapshot's gate registers nothing; on
        resume it takes that snapshot and gates it before the next rollout."""
        out = tmp_path / "out"
        out.mkdir()
        gates = ScriptedGates([True], on_play=write_stop(out))
        stopped = gated_trainer(tmp_path, gates).run()
        assert stopped.stopped
        assert stopped.snapshots == []
        assert stopped.passed is None
        assert ModelRegistry(tmp_path / "registry").list_models() == []
        assert not (out / "gates").exists() or not list((out / "gates").iterdir())
        assert stopped.checkpoint == out / "checkpoint_1200.zip"

        (out / "STOP").unlink()
        gates = ScriptedGates([True])
        resumed = gated_trainer(tmp_path, gates, resume=stopped.checkpoint).run()
        # Taken before the next rollout: still at the checkpoint's step.
        assert [m.training_metrics.total_timesteps for m in resumed.snapshots] == [1200]
        assert resumed.passed is not None
        assert resumed.passed.model_id == "ppo_gen_000"
        assert resumed.checkpoint == out / "checkpoint_1200.zip"
        assert (out / "gates" / "ppo_gen_000.json").is_file()

    def test_gate_stop_before_a_map(self, tmp_path: Path) -> None:
        """A STOP written while a cell plays its first of two maps is seen before
        the second map: nothing is registered and no later map is played."""
        out = tmp_path / "out"
        out.mkdir()
        gates = ScriptedGates([True], on_play=write_stop(out))
        stopped = gated_trainer(tmp_path, gates).run()
        assert stopped.stopped
        assert ModelRegistry(tmp_path / "registry").list_models() == []
        assert gates.calls == [[("rule_based",)]]

    def test_gate_stop_after_the_last_cell(self, tmp_path: Path) -> None:
        """A STOP written while the last opponent cell (the crowd, on one map)
        plays is seen once that cell is judged, as no cell player call is left
        to see it: the gate that would have passed registers nothing."""
        out = tmp_path / "out"
        out.mkdir()
        gates = ScriptedGates([True], on_play=write_stop(out, at_call=1))
        gate = small_gate(scenarios={"maps": ["default"]})
        stopped = gated_trainer(tmp_path, gates, gate=gate).run()
        assert stopped.stopped
        assert stopped.passed is None
        assert ModelRegistry(tmp_path / "registry").list_models() == []
        assert not (out / "gates").exists() or not list((out / "gates").iterdir())
        # Both opponent cells played their one map; only on_cell could see it.
        assert gates.calls == [[("rule_based",), ("rule_based", "rule_based")]]

    def test_stop_file_outside_out_dir(self, tmp_path: Path) -> None:
        """A stop file elsewhere stops a run at its next step, as the pipeline's
        STOP does, and a STOP in out_dir does not."""
        stop = tmp_path / "pipeline" / "STOP"
        stop.parent.mkdir()
        out = tmp_path / "out"
        out.mkdir()
        (out / "STOP").write_text("")
        ModelRegistry(tmp_path / "registry")
        trainer = make_trainer(
            tmp_path,
            spec=write_fresh_spec(tmp_path / "spec.yaml"),
            stop_file=stop,
            stop_after=800,
        )
        result = trainer.run()
        # It ran to its stop step, the STOP in out_dir ignored.
        assert not result.stopped
        assert result.checkpoint == out / "checkpoint_800.zip"

        stop.write_text("")
        resumed = make_trainer(
            tmp_path,
            spec=tmp_path / "spec.yaml",
            stop_file=stop,
            resume=result.checkpoint,
            stop_after=4000,
        ).run()
        assert resumed.stopped
        assert resumed.snapshots == []
        # One step of its first rollout, of 4 rooms.
        assert resumed.checkpoint == out / "checkpoint_804.zip"

    def test_snapshots_on_interval(self, run: tuple[LineupRunResult, Path]) -> None:
        """AC3.1: three new generations at 1,200, 2,000 and 3,200 steps."""
        result, directory = run
        models = new_models(directory)
        assert [m.model_id for m in models] == [
            "ppo_gen_001",
            "ppo_gen_002",
            "ppo_gen_003",
        ]
        assert [m.training_metrics.total_timesteps for m in models] == [
            1200,
            2000,
            3200,
        ]
        assert [m.model_id for m in result.snapshots] == [m.model_id for m in models]
        assert result.checkpoint == directory / "out" / "checkpoint_3600.zip"
        assert result.checkpoint.is_file()
        assert all(episodes > 0 for episodes in result.episodes)

    def test_snapshot_evaluations_recorded(
        self, run: tuple[LineupRunResult, Path]
    ) -> None:
        """AC3.2: rule_based, the latest model, and each extra evaluation."""
        _, directory = run
        latest = "ppo_gen_000"
        for model in new_models(directory):
            evaluations = model.evaluations
            assert [(e.opponent, e.num_opponents) for e in evaluations] == [
                ("rule_based", 1),
                (latest, 1),
                ("ppo_gen_000", 2),
            ]
            for e in evaluations:
                assert e.episodes == EVAL_EPISODES
                assert e.wins + e.losses + e.draws == e.episodes
            assert model.opponent_model_id == latest
            latest = model.model_id

    def test_metadata_records_the_spec(self, run: tuple[LineupRunResult, Path]) -> None:
        """AC3.3: episodes and duration trained, and the spec's name and SHA-256."""
        _, directory = run
        spec = load_spec(directory / "spec.yaml")
        for model in new_models(directory):
            assert model.training_metrics.total_episodes > 0
            assert model.training_duration_seconds > 0
            assert model.hyperparameters["lineup_spec"] == {
                "name": "spec",
                "sha256": spec.sha256,
            }
            assert model.hyperparameters["core"]["n_steps"] == 100
            assert model.notes == "A test run."
            # #412: its rooms step at the default 4 ticks
            assert model.decision_ticks == 4

    def test_resume_continues_snapshots_and_schedules(
        self, tmp_path: Path, run: tuple[LineupRunResult, Path]
    ) -> None:
        """AC3.4: the next snapshot, after the second; schedules as if never stopped."""
        _, uninterrupted = run
        with pytest.MonkeyPatch.context() as monkeypatch:
            full = record_updates(monkeypatch)
            make_trainer(tmp_path / "full").run()

        stopped = make_trainer(tmp_path, stop_after=2400).run()
        assert [m.training_metrics.total_timesteps for m in stopped.snapshots] == [
            1200,
            2000,
        ]
        assert stopped.checkpoint == tmp_path / "out" / "checkpoint_2400.zip"

        with pytest.MonkeyPatch.context() as monkeypatch:
            resumed_updates = record_updates(monkeypatch)
            trainer = make_trainer(tmp_path, resume=stopped.checkpoint)
            resumed = trainer.run()
        assert [m.model_id for m in resumed.snapshots] == ["ppo_gen_003"]
        third = resumed.snapshots[0]
        assert third.training_metrics.total_timesteps == 3200
        assert third.opponent_model_id == "ppo_gen_002"
        assert third.evaluations[1].opponent == "ppo_gen_002"

        first_resumed = resumed_updates[0]
        assert first_resumed.timesteps == 2800
        at_that_step = next(u for u in full if u.timesteps == 2800)
        assert first_resumed.lr == pytest.approx(at_that_step.lr, rel=1e-12)
        assert first_resumed.ent_coef == pytest.approx(at_that_step.ent_coef, rel=1e-12)
        # And both follow the spec's schedules from the starting model's 0 steps.
        assert at_that_step.ent_coef == pytest.approx(
            0.003 + 0.007 * (1 - 2400 / 10_000)
        )
        assert at_that_step.lr == pytest.approx(3e-4 * (1 - 2800 / 10_000))
        assert new_models(uninterrupted)[-1].training_metrics.total_timesteps == 3200

    def test_latest_is_this_runs(self, tmp_path: Path) -> None:
        """`latest` starts at the starting model, though the registry holds a later
        generation, and a resumed run's is its own last snapshot."""
        registry = make_registry(tmp_path / "registry")
        later = add_sb3_model(registry, seed=4)
        first = make_trainer(tmp_path, stop_after=1600).run()
        [snapshot] = first.snapshots
        assert snapshot.model_id != later
        assert snapshot.opponent_model_id == "ppo_gen_000"
        assert snapshot.evaluations[1].opponent == "ppo_gen_000"

        assert first.checkpoint is not None
        resumed = make_trainer(tmp_path, stop_after=2400, resume=first.checkpoint).run()
        [second] = resumed.snapshots
        assert second.training_metrics.total_timesteps == 2000
        assert second.opponent_model_id == snapshot.model_id

    def test_failed_evaluation_snapshot_taken_on_resume(self, tmp_path: Path) -> None:
        """AC3.5: nothing registered, a checkpoint, an error; the snapshot on resume."""
        with pytest.raises(RuntimeError, match="evaluation room lost"):
            make_trainer(tmp_path, evaluations=ScriptedEvaluations(fail=1)).run()
        assert new_models(tmp_path) == []
        checkpoint = tmp_path / "out" / "checkpoint_1200.zip"
        assert checkpoint.is_file()

        evaluations = ScriptedEvaluations()
        trainer = make_trainer(
            tmp_path, evaluations=evaluations, resume=checkpoint, stop_after=1600
        )
        result = trainer.run()
        # Taken before the next rollout: still at the checkpoint's step.
        assert [m.training_metrics.total_timesteps for m in result.snapshots] == [1200]
        assert [m.model_id for m in new_models(tmp_path)] == ["ppo_gen_001"]

    def test_failed_evaluation_stops_the_script(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.5: a failed evaluation escapes the script's main, so it exits non-zero."""
        import importlib.util

        path = _BOT2 / "scripts" / "train_lineups.py"
        spec = importlib.util.spec_from_file_location("train_lineups", path)
        assert spec is not None and spec.loader is not None
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)

        built: list[LineupTrainer] = []
        received: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def failing_trainer(*args: Any, **kwargs: Any) -> LineupTrainer:
            received.append((args, kwargs))
            built.append(
                make_trainer(tmp_path, evaluations=ScriptedEvaluations(fail=1))
            )
            return built[-1]

        monkeypatch.setattr(
            "bot.training.lineups.trainer.LineupTrainer", failing_trainer
        )
        # main limits the process's torch threads, which is not for the other tests.
        monkeypatch.setattr("torch.set_num_threads", lambda threads: None)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_lineups.py",
                str(write_spec(tmp_path / "spec.yaml")),
                "--url",
                "http://fake",
                "--registry",
                str(tmp_path / "registry"),
                "--out",
                str(tmp_path / "out"),
                "--init-model-id",
                "ppo_gen_000",
                "--stop-after",
                "3000",
                "--resume",
                str(tmp_path / "checkpoint.zip"),
                "--device",
                "cpu",
            ],
        )
        with pytest.raises(RuntimeError, match="evaluation room lost"):
            script.main()
        assert len(built) == 1
        # The arguments reach the trainer.
        [(args, kwargs)] = received
        assert args[0].name == "spec"
        assert kwargs == {
            "registry_path": tmp_path / "registry",
            "out_dir": tmp_path / "out",
            "server_url": ["http://fake"],
            "init_model_id": "ppo_gen_000",
            "stop_after": 3000,
            "resume": tmp_path / "checkpoint.zip",
            "device": "cpu",
        }
        assert new_models(tmp_path) == []
        assert (tmp_path / "out" / "checkpoint_1200.zip").is_file()

    def test_failed_worker_exits_non_zero(self, tmp_path: Path) -> None:
        """The script exits non-zero, naming the worker, when a worker fails."""
        spec = write_spec(tmp_path / "spec.yaml")
        make_registry(tmp_path / "registry")
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_lineups.py"),
                str(spec),
                "--url",
                "http://127.0.0.1:9",
                "--registry",
                str(tmp_path / "registry"),
                "--out",
                str(tmp_path / "out"),
                "--device",
                "cpu",
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "Worker 0 failed" in result.stderr

    @pytest.mark.parametrize(
        "path",
        [
            COMMITTED_REGISTRY_DIR,
            Path(os.path.relpath(COMMITTED_REGISTRY_DIR)),
            COMMITTED_REGISTRY_DIR / ".." / "models",
            Path(str(COMMITTED_REGISTRY_DIR) + os.sep),
        ],
        ids=["absolute", "relative", "dotted", "trailing-separator"],
    )
    def test_committed_registry_is_refused(
        self, tmp_path: Path, path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.6: bot2/models/, the shipped models, is refused before any worker
        starts."""
        started: list[Any] = []
        monkeypatch.setattr(
            "bot.training.lineups.trainer.LineupVecEnv",
            lambda *args, **kwargs: started.append(args),
        )
        with pytest.raises(CommittedRegistryError, match="registry of your own"):
            LineupTrainer(
                load_spec(write_spec(tmp_path / "spec.yaml")),
                registry_path=path,
                out_dir=tmp_path / "out",
                server_url="http://fake",
            ).run()
        assert started == []

    def test_committed_registry_is_refused_by_the_script(self, tmp_path: Path) -> None:
        """AC3.6: from bot2/, `--registry models` fails with the message."""
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_lineups.py"),
                str(write_spec(tmp_path / "spec.yaml")),
                "--url",
                "http://127.0.0.1:9",
                "--registry",
                "models",
                "--out",
                str(tmp_path / "out"),
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 2
        assert "registry of your own" in result.stderr
        assert not (tmp_path / "out").exists()

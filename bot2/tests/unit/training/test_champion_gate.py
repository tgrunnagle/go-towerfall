"""Unit tests for the champion gate, over scripted evaluations and a fake eval env."""

import itertools
import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvIndices,
    VecEnvObs,
    VecEnvStepReturn,
)

from bot.controls import CONTROL_DIMS
from bot.gym.opponents import Opponent, stationary_opponent
from bot.gym.termination import TerminationConfig
from bot.models.scenarios import Scenario, ScenarioSpec
from bot.observation.egocentric import EgocentricObservationBuilder
from bot.training.champion_gate import (
    ChampionGate,
    EnvCellPlayer,
    GateCell,
    GateConfig,
    GateConfigError,
    GateKillTarget,
    GateResult,
    deal_rooms,
    judge,
    load_gate_config,
    load_gate_player,
    split_episodes,
)
from bot.training.opponent_pool import DecisionIntervalError
from bot.training.policy_rollout import PolicyEvaluation, wilson_interval
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model
from tests.unit.test_stepped_env import make_env

MAPS: tuple[str, ...] = (
    "default",
    "foundry",
    "hourglass",
    "keep",
    "sky_islands",
    "switchback",
    "tower_1",
)
"""The seven maps the issue's numbers are worked out for, whatever maps ship
later."""

LAYOUTS: dict[str, list[str]] = {
    m: ["....", "JSCB"] if m == "foundry" else ["....", "BBBB"] for m in MAPS
}
"""The seven maps: the Foundry has every hazard, the others none."""

P = ("ppo_gen_003", "ppo_gen_002", "ppo_gen_001")
"""Three previous champions, newest first."""


def _ticks(c: int, share: float) -> bool:
    """Whether the c-th of a run of trials is a success, spreading a share of
    successes evenly over the run, so that any first n trials hold the share's
    nearest whole number of successes."""
    return math.floor((c + 1) * share + 0.5) > math.floor(c * share + 0.5)


class ScriptedPlayer:
    """Plays a cell's rooms with outcomes from a script, spread evenly over each
    map's episodes, and records each call.

    Each opponent list has a decisive win rate and a draw share; `per_map`
    replaces the decisive win rate of one opponent list on one map, and
    `per_switch` in the scenarios with one switch on (True) or off (False).
    """

    def __init__(
        self,
        rates: dict[tuple[str, ...], tuple[float, float]],
        per_map: dict[tuple[tuple[str, ...], str], float] | None = None,
        per_switch: dict[tuple[tuple[str, ...], str, bool], float] | None = None,
    ) -> None:
        self.rates = rates
        self.per_map = per_map or {}
        self.per_switch = per_switch or {}
        self.calls: list[tuple[tuple[str, ...], list[list[Scenario]], int]] = []
        self._counts: dict[tuple[tuple[str, ...], str, float], list[int]] = {}

    def _rate(
        self, opponents: tuple[str, ...], scenario: Scenario, win: float
    ) -> float:
        if (opponents, scenario.map_type) in self.per_map:
            return self.per_map[(opponents, scenario.map_type)]
        for (who, switch, side), rate in self.per_switch.items():
            if who == opponents and getattr(scenario, switch) == side:
                return rate
        return win

    def __call__(
        self,
        opponents: tuple[str, ...],
        rooms: list[list[Scenario]],
        seed: int,
        team: bool = False,
        kill_target: GateKillTarget | None = None,
    ) -> PolicyEvaluation:
        self.calls.append((opponents, rooms, seed))
        if team:
            opponents = ("2v2", *opponents)
        if kill_target is not None:
            opponents = (f"first to {kill_target.kills}", *opponents)
        win, draw = self.rates[opponents]
        evaluation = PolicyEvaluation()
        for room in rooms:
            for scenario in room:
                rate = self._rate(opponents, scenario, win)
                key = (opponents, scenario.map_type, rate)
                count = self._counts.setdefault(key, [0, 0])
                if _ticks(count[0], draw):
                    outcome = "draw"
                else:
                    outcome = "win" if _ticks(count[1], rate) else "loss"
                    count[1] += 1
                count[0] += 1
                _append(evaluation, outcome, scenario)
        return evaluation


def _append(evaluation: PolicyEvaluation, outcome: str, scenario: Scenario) -> None:
    evaluation.rewards.append(0.0)
    evaluation.lengths.append(1)
    evaluation.kills.append(int(outcome == "win"))
    evaluation.deaths.append(int(outcome == "loss"))
    evaluation.outcomes.append(outcome)
    evaluation.causes.append(None if outcome == "draw" else "arrow")
    evaluation.trades.append(False)
    evaluation.catches.append(0)
    evaluation.shots.append(0)
    evaluation.dashes.append(0)
    evaluation.arrow_pickups.append(0)
    evaluation.item_pickups.append(0)
    evaluation.scenarios.append(scenario.as_info())


PASSING = {
    ("rule_based",): (0.95, 0.0),
    (P[0],): (0.75, 0.1),
    (P[1],): (0.75, 0.1),
    (P[2],): (0.75, 0.1),
    (P[0], P[0]): (0.6, 0.0),
    (P[0], P[1]): (0.6, 0.0),
    ("rule_based", "rule_based"): (0.6, 0.0),
}


def _run(
    player: Callable[..., PolicyEvaluation],
    previous: Sequence[str] = P,
    config: GateConfig | None = None,
) -> GateResult:
    gate = ChampionGate(config or GateConfig(), LAYOUTS, player)
    return gate.run("ppo_gen_004", previous)


def _names(result: GateResult) -> list[str]:
    return [r.cell.name for r in result.cells]


class TestGateConfig:
    """The gate config and its checks."""

    def test_defaults(self) -> None:
        config = GateConfig()
        assert config.thresholds.rule_based == 0.80
        assert config.thresholds.previous == 0.55
        assert config.episodes.previous == 3_584
        assert config.episodes.rule_based_main == 3_584
        assert config.episodes.crowd == 224

    def test_validation(self, tmp_path: Path) -> None:
        """AC1.6: an unknown key, a threshold outside [0, 1] and an episode count
        of 0 are refused, naming the field."""
        file = tmp_path / "gate.yaml"
        cases = {
            "colour: red\n": "colour",
            "thresholds:\n  previous: 1.2\n": "thresholds.previous",
            "thresholds:\n  crowd: -0.1\n": "thresholds.crowd",
            "episodes:\n  older: 0\n": "episodes.older",
            "thresholds:\n  shade: 0.5\n": "thresholds.shade",
        }
        for text, field in cases.items():
            file.write_text(text)
            with pytest.raises(GateConfigError, match=field.replace(".", r"\.")):
                load_gate_config(file)

    def test_reads_a_file(self, tmp_path: Path) -> None:
        file = tmp_path / "gate.yaml"
        file.write_text(
            "thresholds:\n  previous: 0.6\n"
            "episodes:\n  previous: 56\n"
            "scenarios:\n  spikes: on\n  maps: [default, foundry]\n"
            "num_envs: 8\n"
        )
        config = load_gate_config(file)
        assert config.thresholds.previous == 0.6
        assert config.thresholds.older == 0.55
        assert config.episodes.previous == 56
        assert config.scenarios == ScenarioSpec(
            spikes="on", maps=["default", "foundry"]
        )
        assert config.num_envs == 8
        file.write_text("")
        assert load_gate_config(file) == GateConfig()
        file.write_text("thresholds: [")
        with pytest.raises(GateConfigError, match="not valid YAML"):
            load_gate_config(file)


COMBINATIONS: dict[str, Any] = {
    "generations": 3,
    "targets": [[0.55, 0.56, 0.58], [0.38, 0.39, 0.40], [0.28, 0.29, 0.30]],
    "episodes": 224,
}


class TestChampionGate:
    """The gate's cells, their order, and where it stops."""

    def test_all_cells_pass(self) -> None:
        """AC1.1: three previous champions, every cell passing: 6 opponent cells,
        7 per-map cells and 10 per-switch cells."""
        result = _run(ScriptedPlayer(PASSING))

        assert result.passed
        assert result.not_run == []
        assert all(r.outcome == "pass" for r in result.cells)
        names = _names(result)
        assert names[:6] == [
            "rule-based",
            "previous",
            "older",
            "older",
            "crowd",
            "mixed crowd",
        ]
        assert [r.cell.opponents for r in result.cells[:6]] == [
            ("rule_based",),
            (P[0],),
            (P[1],),
            (P[2],),
            (P[0], P[0]),
            (P[0], P[1]),
        ]
        assert names[6:13] == [f"map {m}" for m in sorted(MAPS)]
        assert names[13:] == [
            f"{s} {side}"
            for s in (
                "item_drops",
                "sudden_death",
                "jump_pads",
                "spikes",
                "crumbling_platforms",
            )
            for side in ("on", "off")
        ]
        by_name = {r.cell.name: r for r in result.cells}
        # The main cell's episodes are split among the per-map and per-switch
        # cells: 512 per map, 1,792 per side of items and sudden death, and 256
        # per side of a hazard, which only the Foundry has.
        assert [by_name[f"map {m}"].episodes for m in MAPS] == [512] * 7
        assert by_name["item_drops on"].episodes == 1_792
        assert by_name["sudden_death off"].episodes == 1_792
        assert by_name["spikes on"].episodes == 256
        assert by_name["jump_pads off"].episodes == 256
        assert by_name["crowd"].cell.rate_kind == "win"
        assert by_name["previous"].cell.rate_kind == "decisive"
        report = result.to_dict()
        assert report["result"] == "pass"
        assert len(report["cells"]) == 23

    def test_stops_at_first_failing_cell(self) -> None:
        """AC1.2: a previous cell at a decisive 0.60 over 3,584 episodes with 10%
        draws passes, its lower bound about 0.58; at 0.56 it fails, its lower bound
        about 0.54, and no later cell runs."""
        passing = _run(ScriptedPlayer({**PASSING, (P[0],): (0.60, 0.1)}))
        previous = passing.cells[1]
        assert previous.cell.name == "previous"
        assert previous.episodes == 3_584
        assert previous.draws == pytest.approx(358, abs=8)
        assert previous.rate == pytest.approx(0.60, abs=0.005)
        assert previous.lower_bound == pytest.approx(0.58, abs=0.005)
        assert previous.outcome == "pass"

        player = ScriptedPlayer({**PASSING, (P[0],): (0.56, 0.1)})
        failing = _run(player)
        assert not failing.passed
        assert _names(failing) == ["rule-based", "previous"]
        previous = failing.cells[1]
        assert previous.rate == pytest.approx(0.56, abs=0.005)
        assert previous.lower_bound == pytest.approx(0.54, abs=0.005)
        assert previous.outcome == "fail"
        assert len(failing.not_run) == 21
        assert failing.not_run[0].name == "older"
        # Nothing after the previous cell was played.
        assert {opponents for opponents, _, _ in player.calls} == {
            ("rule_based",),
            (P[0],),
        }
        assert failing.to_dict()["result"] == "fail"

    def test_per_map_cell_fails(self) -> None:
        """AC1.3: the opponent cells pass, but the Foundry's 512 episodes of the
        main cell, at a decisive 0.45, fail the Foundry per-map cell."""
        player = ScriptedPlayer(PASSING, per_map={((P[0],), "foundry"): 0.45})
        result = _run(player)

        assert not result.passed
        assert [r.outcome for r in result.cells[:6]] == ["pass"] * 6
        failed = result.cells[-1]
        assert failed.cell.name == "map foundry"
        assert failed.episodes == 512
        assert failed.rate == pytest.approx(0.45, abs=0.005)
        assert failed.outcome == "fail"
        assert _names(result)[-2] == "map default"
        assert result.not_run[0].name == "map hourglass"

    def test_episodes_spread_over_scenarios(self) -> None:
        """AC1.4: the previous cell's 3,584 episodes are 512 per map, each map
        played in an eval env of its own; the Foundry's 512 are 16 per scenario,
        each other map's 128 per scenario."""
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        player = EnvCellPlayer(
            ZeroPolicy(),
            1,
            _stationary,
            GateConfig(),
            "http://fake",
            env_factory,
        )
        played: dict[tuple[str, ...], PolicyEvaluation] = {}

        def recording(
            opponents: tuple[str, ...],
            rooms: list[list[Scenario]],
            seed: int,
            team: bool = False,
            kill_target: GateKillTarget | None = None,
        ) -> PolicyEvaluation:
            evaluation = player(
                opponents, rooms, seed, team=team, kill_target=kill_target
            )
            played.setdefault(opponents, PolicyEvaluation())
            for name in vars(evaluation):
                getattr(played[opponents], name).extend(getattr(evaluation, name))
            return evaluation

        result = _run(recording)

        assert result.passed
        main = played[(P[0],)]
        assert main.episodes == 3_584
        scenarios = [Scenario.from_info(s) for s in main.scenarios if s]
        assert Counter(s.map_type for s in scenarios) == {m: 512 for m in MAPS}
        per_scenario = Counter(scenarios)
        foundry = [n for s, n in per_scenario.items() if s.map_type == "foundry"]
        assert sorted(foundry) == [16] * 32
        others = [n for s, n in per_scenario.items() if s.map_type != "foundry"]
        assert sorted(others) == [128] * 24
        # Every eval env plays one map, in at most num_envs rooms.
        for env in envs:
            assert len({s.map_type for r in env.rooms for s in r}) == 1
            assert env.num_envs == min(16, sum(len(r) for r in env.rooms))
        assert all(env.closed for env in envs)

    def test_champion_zero_and_skipped_side(self) -> None:
        """AC1.5: champion 0's main cell is the rule-based cell at 3,584 episodes,
        its crowd two rule_based, with no previous, older or mixed crowd cell; with
        spikes on, the spikes switch's off side is skipped."""
        config = GateConfig(scenarios=ScenarioSpec(spikes="on"))
        player = ScriptedPlayer(PASSING)
        result = _run(player, previous=(), config=config)

        assert result.passed
        names = _names(result)
        assert names[:2] == ["rule-based", "crowd"]
        assert not {"previous", "older", "mixed crowd"} & set(names)
        assert result.cells[0].episodes == 3_584
        assert result.cells[1].cell.opponents == ("rule_based", "rule_based")
        by_name = {r.cell.name: r for r in result.cells}
        assert by_name["map foundry"].episodes == 512
        assert by_name["spikes off"].outcome == "skipped"
        assert by_name["spikes off"].episodes == 0
        assert by_name["spikes on"].outcome == "pass"
        assert by_name["spikes on"].episodes == 512
        assert by_name["jump_pads on"].episodes == 256
        assert len(names) == 2 + 7 + 10

    def test_decision_intervals(self, tmp_path: Path) -> None:
        """AC1.7: a gated model of 12 decision ticks plays at 3 decision steps in
        rooms of 4 ticks per step; a previous champion of 6 decision ticks is
        refused before any room is created, naming the model and both values."""
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry, decision_ticks=12)
        six = add_sb3_model(registry, decision_ticks=6)
        eight = add_sb3_model(registry, decision_ticks=8)
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        config = GateConfig()
        with pytest.raises(DecisionIntervalError) as refused:
            load_gate_player(
                registry, gated, [eight, six], config, "http://fake", env_factory
            )
        message = str(refused.value)
        assert f"'{six}' decides every 6 ticks" in message
        assert "4 ticks per step" in message
        assert envs == []

        player = load_gate_player(
            registry, gated, [eight], config, "http://fake", env_factory
        )
        assert player.decision_steps == 3
        rooms = deal_rooms("default", [Scenario("default", False, False)], 4, 2, 0)
        player((eight,), rooms, 0)
        player(("rule_based", eight), rooms, 0)
        assert [(e.ticks_per_step, e.decision_steps) for e in envs] == [(4, 3)] * 2
        assert [len(e.opponents) for e in envs] == [1, 2]

    def test_previous_must_be_playable(self) -> None:
        gate = ChampionGate(GateConfig(), LAYOUTS, ScriptedPlayer(PASSING))
        for previous, message in [
            (("a", "b", "c", "d"), "at most 3"),
            (("a", "a"), "named twice"),
            (("ppo_gen_004",), "its own previous"),
            (("",), "empty name"),
        ]:
            with pytest.raises(ValueError, match=message):
                gate.run("ppo_gen_004", previous)

    def test_crowd_cell_counts_draws_against_the_win_rate(self) -> None:
        """A crowd cell's rate is wins over all its episodes: half drawn and 0.6
        of the rest won is a win rate of 0.30, which fails 0.40 although its
        decisive win rate would pass, and no later cell runs."""
        result = _run(ScriptedPlayer({**PASSING, (P[0], P[0]): (0.6, 0.5)}))

        assert not result.passed
        crowd = result.cells[-1]
        assert crowd.cell.name == "crowd"
        assert crowd.draws == pytest.approx(112, abs=4)
        assert crowd.rate == pytest.approx(0.30, abs=0.02)
        assert crowd.lower_bound < 0.40
        assert wilson_interval(crowd.wins, crowd.wins + crowd.losses)[0] > 0.40
        assert crowd.outcome == "fail"
        assert result.not_run[0].name == "mixed crowd"

    def test_per_switch_cell_fails(self) -> None:
        """The main cell passes, but its episodes with sudden death on, at a
        decisive 0.45, fail that side's per-switch cell."""
        player = ScriptedPlayer(
            {**PASSING, (P[0],): (0.85, 0.1)},
            per_switch={((P[0],), "sudden_death", True): 0.45},
        )
        result = _run(player)

        assert not result.passed
        failed = result.cells[-1]
        assert failed.cell.name == "sudden_death on"
        assert failed.episodes == 1_792
        assert failed.rate == pytest.approx(0.45, abs=0.01)
        assert failed.outcome == "fail"
        assert all(r.outcome == "pass" for r in result.cells[:-1])
        assert [c.name for c in result.not_run][0] == "sudden_death off"

    def test_lower_bound_at_the_threshold_passes(self) -> None:
        evaluation = PolicyEvaluation()
        scenario = Scenario("default", False, False)
        for outcome in ["win"] * 60 + ["loss"] * 40:
            _append(evaluation, outcome, scenario)
        low = wilson_interval(60, 100)[0]
        at = GateCell("previous", (P[0],), "decisive", low, 100)
        above = GateCell("previous", (P[0],), "decisive", low + 1e-9, 100)
        assert judge(at, evaluation).outcome == "pass"
        assert judge(above, evaluation).outcome == "fail"

    def test_gated_model_interval_must_fit_the_step(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry, decision_ticks=6)
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        with pytest.raises(DecisionIntervalError) as refused:
            load_gate_player(
                registry, gated, [], GateConfig(), "http://fake", env_factory
            )
        assert f"'{gated}' decides every 6 ticks" in str(refused.value)
        assert "4 ticks per step" in str(refused.value)
        assert envs == []

    def test_a_cell_without_decisive_episodes_fails(self) -> None:
        result = _run(ScriptedPlayer({**PASSING, ("rule_based",): (0.0, 1.0)}))
        assert _names(result) == ["rule-based"]
        assert result.cells[0].draws == 224
        assert result.cells[0].outcome == "fail"

    @pytest.mark.parametrize("base", [{}, {"combinations": COMBINATIONS}])
    def test_kill_target_cell(self, base: dict[str, Any]) -> None:
        """AC3.1 of #505: with kill_target, a gate with previous champions, of either
        kind, ends with a 1v1 to that many kills against the newest, on the gate's
        scenarios without sudden death. Its result is in the report, and a rate below
        its threshold fails the gate. Champion 0's plan does not change."""
        block = {"kills": 3, "threshold": 0.55, "episodes": 448}
        plain, config = GateConfig(**base), GateConfig(**base, kill_target=block)

        def plan(gate_config: GateConfig, previous: Sequence[str]) -> list[GateCell]:
            return ChampionGate(gate_config, LAYOUTS, ScriptedPlayer({})).plan(previous)

        assert plain.kill_target is None
        *cells, last = plan(config, P)
        assert cells == plan(plain, P)
        assert (last.opponents, last.rate_kind, last.threshold, last.episodes) == (
            (P[0],),
            "decisive",
            0.55,
            448,
        )
        assert last.label == f"{P[0]}, first to 3"
        assert plan(config, []) == plan(plain, [])

        def run(rate: float) -> tuple[GateResult, ScriptedPlayer]:
            player = ScriptedPlayer(
                {**_combined_rates(P), ("first to 3", P[0]): (rate, 0.0)}
            )
            return _run(player, config=config), player

        passed, player = run(0.7)
        assert passed.passed
        report = passed.to_dict()["cells"][-1]
        assert (report["name"], report["kill_target"], report["max_episode_steps"]) == (
            "kill target",
            3,
            1_500,
        )
        assert (report["episodes"], report["value"]) == (
            448,
            pytest.approx(0.7, abs=0.01),
        )
        assert not any("kill_target" in c for c in passed.to_dict()["cells"][:-1])
        # The last cell's rooms, one call per map
        dealt = [
            s for _, rooms, _ in player.calls[-len(MAPS) :] for r in rooms for s in r
        ]
        assert len(dealt) == 448
        assert {s.sudden_death for s in dealt} == {False}
        assert {s.item_drops for s in dealt} == {True, False}
        others = [
            s for _, rooms, _ in player.calls[: -len(MAPS)] for r in rooms for s in r
        ]
        assert {s.sudden_death for s in others} == {True, False}

        failed, _ = run(0.5)
        assert not failed.passed
        assert failed.cells[-1].cell == last
        assert failed.not_run == []

    @pytest.mark.parametrize("previous", [[], P])
    def test_rule_based_kill_target_cell(self, previous: list[str]) -> None:
        """#513: with a rule_based threshold every model, champion 0 too, also has to
        win kill-target matches against the rule-based bot: a model that wins one life
        but not the matches fails."""
        block = {"kills": 3, "rule_based": 0.6, "episodes": 64}
        config = GateConfig(kill_target=block)
        gate = ChampionGate(config, LAYOUTS, ScriptedPlayer({}))
        cells = [c for c in gate.plan(previous) if c.kill_target is not None]
        assert [(c.name, c.opponents, c.threshold, c.episodes) for c in cells] == [
            ("rule-based kill target", ("rule_based",), 0.6, 64),
            *([("kill target", (P[0],), 0.55, 64)] if previous else []),
        ]

        def run(rate: float) -> GateResult:
            rates = {
                cell.opponents: (0.95, 0.0)
                for cell in gate.plan(previous)
                if cell.kill_target is None
            }
            rates[("first to 3", "rule_based")] = (rate, 0.0)
            if previous:
                rates[("first to 3", P[0])] = (0.95, 0.0)
            return _run(ScriptedPlayer(rates), previous=previous, config=config)

        assert run(0.95).passed
        failed = run(0.3)
        assert not failed.passed
        assert failed.cells[-1].cell == cells[0]
        assert failed.not_run == cells[1:]

    def test_kill_target_rooms_respawn(self) -> None:
        """The cell's rooms play to its kills, at its own step limit."""
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        target = GateKillTarget(kills=4, max_episode_steps=900)
        player = EnvCellPlayer(
            CountingPolicy(), 1, _stationary, GateConfig(), "http://fake", env_factory
        )
        rooms = deal_rooms("default", [Scenario("default", False, False)], 2, 1, 0)
        player((P[0],), rooms, 0, kill_target=target)
        player((P[0],), rooms, 0)

        to_target, one_life = (env.kwargs for env in envs)
        assert to_target["termination_config"] == TerminationConfig.kill_target(4, 900)
        assert to_target["max_episode_steps"] == 900
        assert one_life["termination_config"] == TerminationConfig.one_life(750)


class TestDealing:
    def test_split_episodes(self) -> None:
        """A remainder goes to the first maps."""
        assert split_episodes(10, ["a", "b", "c"]) == {"a": 4, "b": 3, "c": 3}
        assert split_episodes(2, ["a", "b", "c"]) == {"a": 1, "b": 1, "c": 0}

    def test_deal_rooms_round_robin(self) -> None:
        scenarios = [
            Scenario("default", i, d) for i in (True, False) for d in (True, False)
        ]
        rooms = deal_rooms("default", scenarios, 10, 4, seed=3)
        assert [len(r) for r in rooms] == [3, 3, 2, 2]
        # A pile holds each scenario once: two full piles and two more cards.
        counts = Counter(s for r in rooms for s in r)
        assert sorted(counts.values()) == [2, 2, 3, 3]
        # Each room's cards are grouped by scenario, in the scenarios' order.
        order = {s: i for i, s in enumerate(scenarios)}
        assert all([order[s] for s in r] == sorted(order[s] for s in r) for r in rooms)
        assert len(deal_rooms("default", scenarios, 2, 4, seed=3)) == 2


class ZeroPolicy:
    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        return np.zeros((len(observation), len(CONTROL_DIMS)), dtype=np.int64), None


class CountingPolicy(ZeroPolicy):
    """A `ZeroPolicy` that counts its forward passes."""

    calls = 0

    def predict(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, Any]:
        self.calls += 1
        return super().predict(*args, **kwargs)


def _stationary(name: str, seed: int) -> Opponent:
    return stationary_opponent


class FakeScenarioEnv(VecEnv):
    """Ends every room's episode on every step, a win, in the room's scenario
    for that episode; records what it was made with."""

    def __init__(
        self,
        *,
        num_envs: int,
        room_scenarios: list[list[Scenario]],
        ticks_per_step: int,
        decision_steps: int,
        opponent: Opponent,
        extra_opponents: Sequence[Opponent],
        **kwargs: Any,
    ) -> None:
        self.rooms = room_scenarios
        self.ticks_per_step = ticks_per_step
        self.decision_steps = decision_steps
        self.opponents = [opponent, *extra_opponents]
        self.kwargs = kwargs
        self.closed = False
        self._episodes = [0] * num_envs
        self._size = EgocentricObservationBuilder().size
        super().__init__(
            num_envs,
            EgocentricObservationBuilder().observation_space(),
            spaces.MultiDiscrete(list(CONTROL_DIMS)),
        )

    def _obs(self) -> np.ndarray:
        return np.zeros((self.num_envs, self._size), dtype=np.float32)

    def reset(self) -> VecEnvObs:
        return self._obs()

    def step_async(self, actions: np.ndarray) -> None:
        pass

    def step_wait(self) -> VecEnvStepReturn:
        infos: list[dict[str, Any]] = []
        for i, room in enumerate(self.rooms):
            scenario = room[min(self._episodes[i], len(room) - 1)]
            self._episodes[i] += 1
            infos.append(
                {
                    "episode": {
                        "r": 1.0,
                        "l": 1,
                        "outcome": "win",
                        "scenario": scenario.as_info(),
                    }
                }
            )
        dones = np.ones(self.num_envs, dtype=np.bool_)
        return self._obs(), np.ones(self.num_envs, dtype=np.float32), dones, infos

    def close(self) -> None:
        self.closed = True

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        return [None] * self.num_envs

    def set_attr(
        self, attr_name: str, value: Any, indices: VecEnvIndices = None
    ) -> None:
        raise NotImplementedError

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(
        self, wrapper_class: type, indices: VecEnvIndices = None
    ) -> list[bool]:
        return [False] * self.num_envs


def _combined_rates(previous: Sequence[str]) -> dict[tuple[str, ...], Any]:
    """Every combination of the previous champions, won 0.75 of the time."""
    return {
        ("rule_based",): (0.95, 0.0),
        **{
            combination: (0.75, 0.0)
            for count in (1, 2, 3)
            for combination in itertools.combinations_with_replacement(previous, count)
        },
    }


class TestCombinationGate:
    """A gate of every combination of 1 to n opponents of the last m generations."""

    def test_plays_every_combination(self) -> None:
        """1 to 3 opponents from 3 generations: 3 + 6 + 10 combinations after the
        rule-based cell, each at the target of its size and newest opponent, and no
        per-map or per-switch cell."""
        player = ScriptedPlayer(_combined_rates(P))
        result = _run(player, config=GateConfig(combinations=COMBINATIONS))

        assert result.passed
        cells = [r.cell for r in result.cells]
        assert cells[0].opponents == ("rule_based",)
        assert {c.opponents: (c.rate_kind, c.threshold) for c in cells[1:]} == {
            (P[0],): ("decisive", 0.55),
            (P[1],): ("decisive", 0.56),
            (P[2],): ("decisive", 0.58),
            (P[0], P[0]): ("win", 0.38),
            (P[0], P[1]): ("win", 0.38),
            (P[0], P[2]): ("win", 0.38),
            (P[1], P[1]): ("win", 0.39),
            (P[1], P[2]): ("win", 0.39),
            (P[2], P[2]): ("win", 0.40),
            (P[0], P[0], P[0]): ("win", 0.28),
            (P[0], P[0], P[1]): ("win", 0.28),
            (P[0], P[0], P[2]): ("win", 0.28),
            (P[0], P[1], P[1]): ("win", 0.28),
            (P[0], P[1], P[2]): ("win", 0.28),
            (P[0], P[2], P[2]): ("win", 0.28),
            (P[1], P[1], P[1]): ("win", 0.29),
            (P[1], P[1], P[2]): ("win", 0.29),
            (P[1], P[2], P[2]): ("win", 0.29),
            (P[2], P[2], P[2]): ("win", 0.30),
        }
        assert len(cells) == 20
        assert all(r.episodes == 224 for r in result.cells)
        assert {who for who, _, _ in player.calls} == {c.opponents for c in cells}

    def test_one_weak_combination_fails(self) -> None:
        """A model that passes everything but three of the oldest generation fails,
        by the lower bound: 0.33 is above the 0.30 target, its bound is not."""
        rates = _combined_rates(P)
        rates[(P[2],) * 3] = (0.33, 0.0)
        result = _run(
            ScriptedPlayer(rates),
            config=GateConfig(combinations=COMBINATIONS),
        )

        assert not result.passed
        failed = result.cells[-1]
        assert failed.cell.opponents == (P[2],) * 3
        assert failed.rate > failed.cell.threshold > failed.lower_bound

    def test_team_cells(self) -> None:
        """With team targets, every pair of the last generations is also played
        2v2, judged apart from the free-for-all against the same pair."""
        two = {
            "generations": 2,
            "targets": [[0.55, 0.56], [0.38, 0.39]],
            "team_targets": [0.55, 0.57],
        }
        rates = _combined_rates(P[:2])
        rates |= {
            ("2v2", P[0], P[0]): (0.7, 0.0),
            ("2v2", P[0], P[1]): (0.7, 0.0),
            ("2v2", P[1], P[1]): (0.58, 0.0),
        }
        result = _run(
            ScriptedPlayer(rates),
            config=GateConfig(combinations=two),
        )

        teams = [r for r in result.cells if r.cell.team]
        assert [
            (r.cell.opponents, r.cell.rate_kind, r.cell.threshold, r.outcome)
            for r in teams
        ] == [
            ((P[0], P[0]), "decisive", 0.55, "pass"),
            ((P[0], P[1]), "decisive", 0.55, "pass"),
            ((P[1], P[1]), "decisive", 0.57, "fail"),
        ]
        assert not result.passed
        assert [c["name"] for c in result.to_dict()["cells"] if c.get("team")] == [
            "2v2: g-1 g-1",
            "2v2: g-1 g-2",
            "2v2: g-2 g-2",
        ]

    def test_team_rooms_judge_the_whole_team(self) -> None:
        """A 2v2 cell's rooms judge the whole team, and its teammate plays the gated
        policy at the gated model's interval; a free-for-all's do neither."""
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        policy = CountingPolicy()
        config = GateConfig(ticks_per_step=4)
        player = EnvCellPlayer(
            policy, 3, _stationary, config, "http://fake", env_factory
        )
        rooms = deal_rooms("default", [Scenario("default", False, False)], 2, 1, 0)
        player((P[0], P[1]), rooms, 0, team=True)
        player((P[0], P[1]), rooms, 0)

        team, free_for_all = (env.kwargs for env in envs)
        assert team["termination_config"] == TerminationConfig.last_team_standing(
            2, config.max_episode_steps
        )
        assert team["termination_config"].whole_team
        assert not free_for_all["termination_config"].whole_team
        assert "teammate" not in free_for_all

        # 3 steps of 4 ticks of 20 ms: a decision every 240 ms of an episode.
        game = make_env(FakeTrainingServer(), 1)
        game.reset()
        decided = []
        for sim_time_ms in range(0, 560, 80):
            policy.calls = 0
            team["teammate"]([game.game_state(0)], [game.agent_id(0)], [sim_time_ms])
            if policy.calls:
                decided.append(sim_time_ms)
        assert decided == [0, 240, 480]

    def test_fewer_generations(self) -> None:
        """Only the newest m champions are combined, and those that exist."""
        two = {**COMBINATIONS, "generations": 2, "targets": [[0.5, 0.6], [0.3, 0.4]]}
        gate = ChampionGate(
            GateConfig(combinations=two),
            LAYOUTS,
            ScriptedPlayer({}),
        )
        assert [c.opponents for c in gate.plan(P)[1:]] == [
            (P[0],),
            (P[1],),
            (P[0], P[0]),
            (P[0], P[1]),
            (P[1], P[1]),
        ]
        assert [c.opponents for c in gate.plan(P[:1])[1:]] == [(P[0],), (P[0], P[0])]
        # Champion 0 has nothing to combine: the gate it has without combinations.
        assert gate.plan([]) == ChampionGate(
            GateConfig(), LAYOUTS, ScriptedPlayer({})
        ).plan([])

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"targets": [[0.5, 0.5]]}, r"targets\[0\]: 1 opponent"),
            ({"targets": []}, "targets"),
            ({"targets": [[0.5] * 3] * 4}, "targets"),
            ({"targets": [[0.5, 0.5, 1.5]]}, "targets"),
            ({"generations": 4}, "generations"),
            ({"team_targets": [0.5]}, "team_targets"),
            ({"episodes": 0}, "episodes"),
        ],
    )
    def test_validation(self, change: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            GateConfig.model_validate({"combinations": {**COMBINATIONS, **change}})

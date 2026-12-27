"""Unit tests for the champion pipeline (issues #427, #474 and #504).

Challenger runs are fakes (`pipeline_fakes`): each registers scripted snapshots
in its scratch registry, writes their gate reports and checkpoints, and passes,
spends its budget, stops or is killed as a test says. The champions registry is a
temporary directory. Pipelines of different difficulties that run at once do so
in processes of their own, so the file locks work as in production, and meet at
files rather than sleeps.

Tests cover:
- The pipeline config, what it refuses, and the run seeds
- Each run's spec: its lineups, starting model, decision steps and gate
- A pipeline of one difficulty: promotion, chaining from champion to champion,
  and how its lineage ends
- Pipelines of different difficulties in one output directory, at once
- Resume: a champion registered and not recorded, a run killed mid-way, STOP,
  the lock that refuses a second pipeline of a difficulty, and the state refused
- The recipe: what records it, and which changes to it a start refuses
"""

import functools
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import filelock
import pytest
import yaml
from pydantic import ValidationError
from stable_baselines3.common.vec_env import VecEnv
from typer.testing import CliRunner

from bot.cli.main import app
from bot.cli.utils.output import console
from bot.config import NetworkConfig
from bot.gym.opponents import StationaryOpponent
from bot.gym.reward import RewardConfig, StandardRewardFunction
from bot.models import PlayerStatsDTO
from bot.models.scenarios import Scenario
from bot.training.champion_gate import (
    ChampionGate,
    EnvCellPlayer,
    GateConfig,
    GateKillTarget,
)
from bot.training.champion_pipeline import (
    CHAMPIONS_DIR,
    LINEAGE_FILE,
    LOCK_FILE,
    SEQUENTIAL_PIPELINE_FILE,
    SPEC_FILE,
    ChallengerRun,
    ChampionPipeline,
    PipelineConfig,
    PipelineConfigError,
    PipelineExit,
    PipelineLockedError,
    PipelineStateError,
    PromotionError,
    TrainerFactory,
    lineup_trainer_factory,
    load_pipeline_config,
)
from bot.training.lineups.spec import (
    LineupSpec,
    Rewards,
    TeamRewards,
)
from bot.training.lineups.trainer import (
    GATES_DIR,
    STOP_FILE,
    LineupTrainer,
)
from bot.training.policy_rollout import Policy, PolicyEvaluation
from bot.training.recipe import recipe_settings
from bot.training.registry import (
    Difficulty,
    ModelMetadata,
    ModelRegistry,
    RecipeVersion,
)
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.gate_fakes import (
    ScriptedGates,
    gate_layouts,
    small_gate,
    write_stop,
)
from tests.unit.training.lineup_fakes import fake_worker_env
from tests.unit.training.lineup_specs import fresh_spec_values
from tests.unit.training.pipeline_fakes import (
    SNAPSHOT_STEPS,
    FakeTrainers,
    Killed,
    Plan,
    join_processes,
    start_pipeline_process,
    wait_for_file,
)

_BOT2 = Path(__file__).resolve().parents[3]


def template() -> dict[str, Any]:
    """The test lineup spec, without the fields the pipeline sets."""
    values = fresh_spec_values()
    for name in ("lineups", "seed", "planned_steps", "stop_step"):
        del values[name]
    return values


def config_values(
    difficulties: tuple[str, ...] = ("easy",),
    champions_per_lineage: int = 3,
    **overrides: Any,
) -> dict[str, Any]:
    steps = {"easy": 6, "medium": 3, "hard": 1}
    values: dict[str, Any] = {
        "recipe_version": 1,
        "difficulties": [{"name": d, "decision_steps": steps[d]} for d in difficulties],
        "champions_per_lineage": champions_per_lineage,
        "budget_decisions": 1000,
        "gate": small_gate(),
        "challenger": template(),
    }
    values.update(overrides)
    return values


def make_config(**options: Any) -> PipelineConfig:
    return PipelineConfig.model_validate(config_values(**options))


ALL = ("easy", "medium", "hard")
"""Every difficulty, as a config lists them."""


def run_pipeline(
    out: Path,
    trainers: TrainerFactory,
    difficulty: str = "easy",
    resume: bool = False,
    **options: Any,
) -> tuple[PipelineExit, ChampionPipeline]:
    """Run one difficulty's pipeline in this process, on a config listing
    `difficulties` (every one by default when the difficulty is not easy)."""
    if difficulty != "easy":
        options.setdefault("difficulties", ALL)
    pipeline = ChampionPipeline(
        make_config(**options),
        out,
        trainers,
        difficulty=difficulty,
        resume=resume,
    )
    return pipeline.run(), pipeline


def champions(out: Path) -> list[ModelMetadata]:
    return ModelRegistry(out / CHAMPIONS_DIR).list_models()


def lineage(out: Path, difficulty: str = "easy") -> dict[str, Any]:
    return json.loads((out / difficulty / LINEAGE_FILE).read_text(encoding="utf-8"))


def expected_recipes(
    champions: int, difficulty: Difficulty = "easy"
) -> list[dict[str, Any]]:
    """The recipes lineage.json holds after a test pipeline's champions: the config's
    version, one fingerprint, and each run's settings, whose spec names a network for
    champion 0 only."""
    config = make_config(difficulties=ALL)
    recipe = config.recipe(difficulty).model_dump()
    settings = recipe_settings(config.recipe_spec(difficulty))
    later = {name: value for name, value in settings.items() if name != "network"}
    return [{**recipe, "settings": later if k else settings} for k in range(champions)]


def forget_recipes(out: Path, difficulty: str = "easy") -> None:
    """Make a difficulty's lineage, runs and champions ones written before recipes
    were recorded."""
    files = [out / difficulty / LINEAGE_FILE, *out.glob("**/metadata.json")]
    for path in files:
        values = json.loads(path.read_text(encoding="utf-8"))
        values.pop("recipes", None)
        values.pop("recipe", None)
        path.write_text(json.dumps(values), encoding="utf-8")
    for path in (out / difficulty).glob(f"*/{SPEC_FILE}"):
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        del values["recipe"]
        path.write_text(yaml.safe_dump(values), encoding="utf-8")


def ship_models(directory: Path) -> tuple[ModelRegistry, list[str]]:
    """A registry of three different shipped models at easy's interval, and their
    IDs."""
    shipped = ModelRegistry(directory / "shipped")
    ids = [
        add_sb3_model(
            shipped, generation=generation, seed=generation, decision_ticks=24
        )
        for generation in range(3)
    ]
    return shipped, ids


def start_models_pipeline(
    out: Path,
    trainers: TrainerFactory,
    shipped: ModelRegistry,
    start_models: list[str],
    resume: bool = False,
) -> ChampionPipeline:
    """An easy pipeline of 4 champions that begins with these shipped models."""
    values = config_values(champions_per_lineage=4)
    values["difficulties"][0]["start_models"] = start_models
    return ChampionPipeline(
        PipelineConfig.model_validate(values),
        out,
        trainers,
        difficulty="easy",
        resume=resume,
        shipped_models=shipped.registry_path,
    )


def forget_start_models(out: Path) -> None:
    """Make easy's lineage.json one written before start models were recorded."""
    state = lineage(out)
    del state["start_models"]
    (out / "easy" / LINEAGE_FILE).write_text(json.dumps(state), encoding="utf-8")


def run_script(*args: str, timeout: float = 300) -> subprocess.CompletedProcess[str]:
    """`scripts/train_pipeline.py` with these arguments, against no server."""
    return subprocess.run(  # noqa: S603  argv is the interpreter, the script and test paths
        [sys.executable, str(_BOT2 / "scripts" / "train_pipeline.py"), *args],
        cwd=_BOT2,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class ScriptHere:
    """`scripts/train_pipeline.py` run in this process, on fake runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        import torch

        # The script tunes the process; keep this one as it is.
        monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
        monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: None)
        self._monkeypatch = monkeypatch
        self._config = tmp_path / "pipeline.yaml"

    def __call__(
        self, values: dict[str, Any], out: Path, trainers: TrainerFactory, *flags: str
    ) -> int:
        """The script's exit code for an easy pipeline of a config's values."""
        import bot.training.champion_pipeline as champion_pipeline

        self._config.write_text(yaml.safe_dump(values), encoding="utf-8")
        argv = ["train_pipeline.py", str(self._config), "--difficulty", "easy"]
        argv += ["--url", "http://fake", "--out", str(out), *flags]
        self._monkeypatch.setattr(
            champion_pipeline, "lineup_trainer_factory", lambda url, device: trainers
        )
        self._monkeypatch.setattr(sys, "argv", argv)
        spec = importlib.util.spec_from_file_location(
            "train_pipeline", _BOT2 / "scripts" / "train_pipeline.py"
        )
        assert spec is not None and spec.loader is not None
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        return script.main()


@pytest.fixture
def script_here(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ScriptHere:
    return ScriptHere(monkeypatch, tmp_path)


class TestPipelineConfig:
    @pytest.mark.parametrize(
        ("change", "field"),
        [
            (lambda v: v.update(colour="red"), "colour"),
            (
                lambda v: v["difficulties"].append(
                    {"name": "brutal", "decision_steps": 2}
                ),
                "difficulties.1.name",
            ),
            (
                lambda v: v["difficulties"].append(
                    {"name": "easy", "decision_steps": 2}
                ),
                "difficulties[1].name: easy is listed more than once",
            ),
            (
                lambda v: v["difficulties"][0].update(decision_steps=13),
                "difficulties[0].decision_steps: 13",
            ),
            (
                lambda v: v["difficulties"][0].update(colour="red"),
                "difficulties.0.colour",
            ),
            (
                lambda v: v["difficulties"][0].update(
                    gate={"thresholds": {"previous": 2}}
                ),
                "difficulties[0].gate",
            ),
            (lambda v: v["gate"].update(colour="red"), "gate.colour"),
            (lambda v: v["challenger"].update(lineups=[]), "challenger.lineups"),
            (lambda v: v["challenger"].update(seed=1), "challenger.seed"),
            (lambda v: v["challenger"].update(recipe={}), "challenger.recipe"),
            (
                lambda v: v["challenger"].update(init_model_id="ppo_gen_000"),
                "challenger.init_model_id",
            ),
            (
                lambda v: v["difficulties"][0].update(start_models=["a", "a"]),
                "difficulties[0].start_models: a model is listed twice",
            ),
            (
                lambda v: v["difficulties"][0].update(start_models=list("abcd")),
                "difficulties[0].start_models: 4 models",
            ),
            (
                lambda v: v["challenger"].update(colour="red"),
                "challenger: 1 validation",
            ),
            (lambda v: v["challenger"].update(colour="red"), "colour"),
            (lambda v: v["challenger"].pop("network"), "network"),
            (lambda v: v.update(champions_per_lineage=0), "champions_per_lineage"),
        ],
    )
    def test_validation(
        self, tmp_path: Path, change: Callable[[dict[str, Any]], Any], field: str
    ) -> None:
        """AC2.7: an unknown key, a difficulty outside easy, medium and hard, a
        repeated difficulty, or 4 x decision_steps above 50 is refused, naming
        the field, before any room is created."""
        values = config_values(("easy",))
        change(values)
        path = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(values), encoding="utf-8")
        with pytest.raises(PipelineConfigError) as error:
            load_pipeline_config(path)
        assert field in str(error.value)
        assert str(path) in str(error.value)

    @pytest.mark.parametrize("version", [None, 0, -1, 1.5, "1", True])
    def test_recipe_version_required(self, tmp_path: Path, version: Any) -> None:
        """AC2.4 of #504: a config without recipe_version, or with one that is not an
        integer from 1, is refused naming the field."""
        values = config_values()
        del values["recipe_version"]
        if version is not None:
            values["recipe_version"] = version
        path = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(values), encoding="utf-8")
        with pytest.raises(PipelineConfigError) as error:
            load_pipeline_config(path)
        assert "1 validation error" in str(error.value)
        assert "\nrecipe_version\n" in str(error.value)

    def test_decision_steps_bound(self) -> None:
        """AC2.7: 12 steps of 4 ticks (48) fits in 50; 13 does not."""
        values = config_values(("easy",))
        values["difficulties"][0]["decision_steps"] = 12
        assert (
            PipelineConfig.model_validate(values).difficulty("easy").decision_ticks
            == 48
        )
        values["difficulties"][0]["decision_steps"] = 13
        with pytest.raises(ValueError, match=r"difficulties\[0\]\.decision_steps: 13"):
            PipelineConfig.model_validate(values)

    def test_exit_codes(self) -> None:
        """The script's exit codes, as its docstring and the docs give them."""
        assert [int(code) for code in PipelineExit] == [0, 1, 2, 3]
        assert PipelineExit.COMPLETE == 0
        assert PipelineExit.FAILED_LINEAGE == 1
        assert PipelineExit.ERROR == 2
        assert PipelineExit.STOPPED == 3

    def test_committed_config_loads(self) -> None:
        """bot2/config/pipeline.yaml is the issue's pipeline."""
        config = load_pipeline_config(_BOT2 / "config" / "pipeline.yaml")
        assert [(d.name, d.decision_steps) for d in config.difficulties] == [
            ("easy", 6),
            ("medium", 3),
            ("hard", 1),
        ]
        assert [d.decision_ticks for d in config.difficulties] == [24, 12, 4]
        assert config.champions_per_lineage == 5
        assert config.budget_decisions == 30_000_000
        spec = config.challenger_spec("easy", 0, [], 0)
        assert spec.stop_step == spec.planned_steps == 30_000_000

    @pytest.mark.parametrize(
        ("name", "version", "gamma", "network", "rule_based", "servers"),
        [
            (
                "pipeline",
                2,
                None,
                NetworkConfig(kind="mlp", hidden_sizes=[256, 256], activation="tanh"),
                None,
                1,
            ),
            (
                "mechanics",
                3,
                0.998,
                NetworkConfig(kind="slots", hidden_sizes=[256, 256], activation="relu"),
                0.55,
                4,
            ),
        ],
    )
    def test_committed_configs(
        self,
        name: str,
        version: int,
        gamma: float | None,
        network: NetworkConfig,
        rule_based: float | None,
        servers: int,
    ) -> None:
        """AC2.1 of #506: the runs of champion 0 and of a later one play the new
        mix, with its rewards, and the later one's gate has the kill-target cell.

        AC3.2 of #507: they hold the network, discount and learning rate that its
        comparison selected, under the recipe version of those values.
        A gamma of None is `PPOConfig`'s."""
        config = load_pipeline_config(_BOT2 / "config" / f"{name}.yaml")
        assert config.recipe_version == version
        kill_target = GateKillTarget(
            kills=5,
            threshold=0.55,
            rule_based=rule_based,
            episodes=448,
            max_episode_steps=1_500,
        )
        for difficulty in config.difficulties:
            assert config.recipe_spec(difficulty.name).network == network
            for champion in (0, 3):
                previous = [f"ppo_gen_{i:03d}" for i in range(champion)]
                spec = config.challenger_spec(difficulty.name, champion, previous, 0)
                assert spec.ppo.gamma == gamma
                assert (spec.learning_rate.start, spec.learning_rate.floor) == (
                    3e-4,
                    0.1,
                )
                assert spec.kill_target is not None
                assert spec.kill_target.model_dump() == {
                    "kills": 5,
                    "max_episode_steps": 1_500,
                    "reward": {
                        "kill_reward": 1.0,
                        "death_penalty": -1.0,
                        "win_reward": 1.0,
                        "timestep_penalty": -0.002,
                        "stomp_kill_reward": None,
                        "teammate_kill_reward": 0.0,
                        "item_pickup_reward": 0.02,
                        "arrows_held_reward": 0.05,
                        "arrows_held_cap": 2,
                        "self_landing_penalty": -0.02,
                        "self_landing_radius_px": 60.0,
                    },
                }
                assert spec.item_drop_interval_sec == 3
                # The other formats keep their rewards
                assert spec.one_v_one_reward == Rewards()
                assert spec.free_for_all_reward == Rewards(
                    kill_reward=0.3, win_reward=1.0
                )
                assert spec.team_reward == TeamRewards()
                assert spec.gate is not None
                assert spec.gate.config.kill_target == kill_target
                on_last = (
                    len(spec.lineups)
                    * spec.workers_per_lineup
                    // servers
                    * spec.rooms_per_worker
                )
                assert on_last + spec.gate.config.num_envs <= 256, "a server's rooms"

    def test_mechanics_config(self) -> None:
        """#513: config/mechanics.yaml trains one lineage of three champions, the easy,
        medium and hard bots. Champion 0 starts by imitating the rule-based bot, every
        champion has to beat it in one life and first to 5, and a later one every
        combination of those before it."""
        config = load_pipeline_config(_BOT2 / "config" / "mechanics.yaml")
        [hard] = config.difficulties
        assert (hard.name, hard.decision_ticks, hard.start_models) == ("hard", 4, [])
        assert config.champions_per_lineage == 3

        lineage = ["ppo_gen_000", "ppo_gen_001"]
        for champion in range(3):
            previous = lineage[:champion]
            spec = config.challenger_spec("hard", champion, previous, 1000)
            assert (spec.imitation is None) == (champion > 0)
            assert spec.gate is not None
            cells = ChampionGate(
                spec.gate.config, gate_layouts(), lambda *a, **k: PolicyEvaluation()
            ).plan(spec.gate.previous)
            played = {
                (c.opponents, c.team, c.kills): c.threshold
                for c in cells
                if c.episodes is not None
            }
            assert played[("rule_based",), False, None] == 0.80
            assert played[("rule_based",), False, 5] == 0.55
            for model_id in previous:
                assert played[(model_id,), False, None] >= 0.55
                assert played[(model_id,) * 3, False, None] >= 0.28
                assert ((model_id,) * 2, True, None) in played

    @pytest.mark.parametrize(
        ("difficulty", "fingerprint"),
        [
            (
                "easy",
                "9a6c7317f4622b3eac9c27f4f2bc7723e59112fccb9e24126eb2e0b7dd723cc8",
            ),
            (
                "medium",
                "e62ec2d4629df7fa3e102e62b529296c70e534a6bfe59381ceff2c62c6f394e1",
            ),
            (
                "hard",
                "6724710a8d6953bc1663d5d3cc08bacacd18c555187db0f8932cf547041ac219",
            ),
        ],
    )
    def test_version_1_keeps_its_fingerprint(
        self, difficulty: Difficulty, fingerprint: str
    ) -> None:
        """AC2.1 of #506: a config that keeps the version 1 mix has the fingerprint it
        had before the reward settings changed, so its lineage can go on.

        The criterion names config/generations.yaml, which the repository has never
        held. These are the recipe's values that config/pipeline.yaml had at version
        1, kept here so that later changes to that file do not matter."""
        config = PipelineConfig.model_validate(
            {
                "recipe_version": 1,
                "difficulties": [
                    {"name": "easy", "decision_steps": 6},
                    {"name": "medium", "decision_steps": 3},
                    {"name": "hard", "decision_steps": 1},
                ],
                "challenger": {
                    "network": {"hidden_sizes": [256, 256], "activation": "tanh"},
                    "learning_rate": {"start": 3.0e-4, "floor": 0.1},
                    "entropy": {"start": 0.01, "end": 0.003},
                    "ppo": {"n_steps": 256, "batch_size": 4096, "n_epochs": 4},
                    "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
                    "max_episode_steps": 750,
                    "scenario_episodes": 20,
                },
            }
        )
        assert config.recipe(difficulty).fingerprint == fingerprint

    @pytest.mark.parametrize(
        "listed",
        [("easy", "medium", "hard"), ("medium",), ("hard", "medium")],
    )
    def test_run_seed(self, listed: tuple[str, ...]) -> None:
        """AC1.5: medium champion 2's run has seed + 1002 whatever difficulties
        the config lists, and in what order."""
        config = make_config(difficulties=listed, seed=7)
        assert config.run_seed("medium", 2) == 7 + 1002
        assert config.challenger_spec("medium", 2, ["a", "b"], 0).seed == 7 + 1002

    def test_committed_config_seeds(self) -> None:
        """AC1.5: with the committed config every seed is what the order of its
        list gave before: 1000 per difficulty before it, plus the champion."""
        config = load_pipeline_config(_BOT2 / "config" / "pipeline.yaml")
        for index, difficulty in enumerate(config.difficulties):
            for champion in range(config.champions_per_lineage):
                assert (
                    config.run_seed(difficulty.name, champion)
                    == config.seed + 1000 * index + champion
                )

    def test_gate_overrides(self) -> None:
        """A difficulty's gate overrides lay over the pipeline's gate, for it
        only, and every gate draws the pipeline's scenarios."""
        values = config_values(("easy", "hard"), scenarios={"spikes": "off"})
        values["difficulties"][0]["gate"] = {"thresholds": {"rule_based": 0.7}}
        config = PipelineConfig.model_validate(values)
        easy, hard = config.gate_config("easy"), config.gate_config("hard")
        assert easy.thresholds.rule_based == 0.7
        assert easy.thresholds.previous == 0.55
        assert hard.thresholds.rule_based == 0.80
        assert easy.episodes.previous == small_gate()["episodes"]["previous"]
        assert easy.scenarios.spikes == hard.scenarios.spikes == "off"
        spec = config.challenger_spec("easy", 0, [], 0)
        assert spec.scenarios is not None and spec.scenarios.spikes == "off"


class TestKillTargetReward:
    """What a match of the committed configs returns."""

    @pytest.mark.parametrize("name", ["pipeline", "mechanics"])
    def test_stalling_loses(self, name: str) -> None:
        """AC2.2 of #506: a match stalled to the 120 s limit with every item taken
        returns less than one lost 4 to 5 in 60 s with the same rate of items, and
        less than one level at 4 to 4 after 60 s."""
        config = load_pipeline_config(_BOT2 / "config" / f"{name}.yaml")
        kill_target = config.recipe_spec("hard").kill_target
        assert kill_target is not None
        reward = RewardConfig(**kill_target.reward.model_dump())
        step_sec = 0.08

        def match_return(seconds: int, kills: int, deaths: int) -> float:
            """The return of a match with an item every 3 s, its kills and deaths in
            its last steps, and never fewer than two arrows held."""
            reward_fn = StandardRewardFunction(reward)
            counts = {"playerId": "p", "playerName": "", "kills": 0, "deaths": 0}
            reward_fn.reset(PlayerStatsDTO.model_validate(counts), 4)
            steps = round(seconds / step_sec)
            total = 0.0
            for step in range(1, steps + 1):
                left = steps - step
                counts["kills"] = max(0, kills - left)
                counts["deaths"] = max(0, deaths - left)
                counts["itemPickups"] = math.floor(step * step_sec / 3 + 1e-9)
                stats = PlayerStatsDTO.model_validate(counts)
                total += reward_fn.calculate(stats, 4)
            return total

        limit = kill_target.max_episode_steps * step_sec
        stalled = match_return(round(limit), 0, 0)
        lost = match_return(60, 4, 5)
        level = match_return(60, 4, 4)
        assert [stalled, lost, level] == pytest.approx([-2.2, -2.1, -1.1])
        assert stalled < lost < level


class TestChampionPipeline:
    def test_lineups(self) -> None:
        """Champion 0's spec has the four lineups and no init_model_id; champion
        3's has the five, with champions 2, 1 and 0 in its champion seat."""
        config = make_config()
        zero = config.challenger_spec("easy", 0, [], 0)
        assert zero.init_model_id is None
        assert zero.network is not None
        assert zero.lineups == [
            [["stationary"]],
            [["rule_based"]],
            [["rule_based_varied"]],
            [["rule_based_varied"], ["rule_based_varied"]],
        ]
        assert zero.gate is not None and zero.gate.previous == []

        lineage = ["ppo_gen_000", "ppo_gen_004", "ppo_gen_009"]
        three = config.challenger_spec("easy", 3, lineage, 5000)
        assert three.init_model_id == "ppo_gen_009"
        assert three.network is None
        assert three.lineups == [
            [["latest"]],
            [["ppo_gen_009", "ppo_gen_004", "ppo_gen_000"]],
            [["pool"]],
            [["rule_based_varied"]],
            [["ppo_gen_009"], ["pool"]],
        ]
        assert three.gate is not None
        assert three.gate.previous == ["ppo_gen_009", "ppo_gen_004", "ppo_gen_000"]
        # The budget is counted from its start, which is where its schedules end.
        assert three.stop_step == three.planned_steps == 6000
        # Champion 5 plays the newest three only.
        five = config.challenger_spec(
            "easy", 5, [f"ppo_gen_00{i}" for i in range(5)], 0
        )
        assert five.lineups[1] == [["ppo_gen_004", "ppo_gen_003", "ppo_gen_002"]]

    def test_imitation_is_champion_0s(self) -> None:
        """With imitation, champion 0 plays the rule-based bot for one life in place of
        a stationary target, and a later champion, which starts from a model, does not
        imitate."""
        values = config_values()
        values["challenger"]["imitation"] = {"steps": 100, "fade_steps": 100}
        config = PipelineConfig.model_validate(values)
        zero, one = (config.challenger_spec("easy", k, ["gen_0"], 0) for k in (0, 1))
        assert zero.imitation is not None and zero.imitation.end == 200
        assert zero.lineups[0] == [["rule_based"]]
        assert one.imitation is None

    def test_later_budget(self) -> None:
        """later_budget_decisions is the budget, and the schedules' length, of every
        run after champion 0."""
        config = PipelineConfig.model_validate(
            config_values(budget_decisions=1000, later_budget_decisions=300)
        )
        zero = config.challenger_spec("easy", 0, [], 0)
        assert zero.stop_step == zero.planned_steps == 1000
        one = config.challenger_spec("easy", 1, ["gen_0"], 700)
        assert one.stop_step == one.planned_steps == 1000
        two = config.challenger_spec("easy", 2, ["gen_0", "gen_1"], 900)
        assert two.stop_step == two.planned_steps == 1200

    COMBINATIONS = {"generations": 2, "targets": [[0.5, 0.5]], "episodes": 8}

    @staticmethod
    def _specs(
        kill_target: dict[str, Any] | None = None,
        combinations: dict[str, Any] | None = None,
    ) -> list[LineupSpec]:
        """The specs of champions 0, 1 and 3."""
        values = config_values()
        if kill_target is not None:
            values["challenger"]["kill_target"] = kill_target
        if combinations is not None:
            values["gate"]["combinations"] = combinations
        config = PipelineConfig.model_validate(values)
        lineage = ["gen_0", "gen_1", "gen_2"]
        return [config.challenger_spec("easy", k, lineage, 0) for k in (0, 1, 3)]

    def test_kill_target_lineups(self) -> None:
        """AC2.4 of #505: with a kill_target block, a run plays every lineup to the
        kill target but the formats its gate plays, and a gate with combinations
        gives it eight lineups. Without the block nothing changes."""

        def formats(spec: LineupSpec) -> tuple[list[str], list[str]]:
            """The labels of the lineups to the kill target, and of the others."""
            labels = spec.lineup_labels()
            prefix = "first to 3: "
            return (
                [n.removeprefix(prefix) for n in labels if n.startswith(prefix)],
                [n for n in labels if not n.startswith(prefix)],
            )

        zero, one, three = self._specs({"kills": 3}, self.COMBINATIONS)
        assert formats(zero) == (
            ["stationary", "rule_based", "rule_based_varied"],
            ["rule_based_varied + rule_based_varied"],
        )
        assert formats(three) == (
            ["latest", "pool", "rule_based_varied", "gen_2 + pool"],
            [
                "gen_2/gen_1/gen_0",
                "rule_based",
                "gen_2 + gen_1 + pool",
                "2v2: gen_2 + pool with latest",
            ],
        )
        # With one previous champion, it plays both of the crowd's champion seats.
        assert formats(one)[1] == [
            "gen_0",
            "rule_based",
            "gen_0 + gen_0 + pool",
            "2v2: gen_0 + pool with latest",
        ]

        zero, _, three = self._specs({"kills": 3})
        assert formats(zero)[1] == ["rule_based_varied + rule_based_varied"]
        assert formats(three) == (
            ["latest", "pool", "rule_based_varied"],
            ["gen_2/gen_1/gen_0", "gen_2 + pool"],
        )

        plain = [
            ["latest"],
            ["gen_2", "gen_1", "gen_0"],
            ["pool"],
            ["rule_based_varied"],
        ]
        for combinations in (None, self.COMBINATIONS):
            spec = self._specs(None, combinations)[-1]
            assert spec.kill_target is None
            assert spec.lineups == [
                *([seat] for seat in plain),
                [["gen_2"], ["pool"]],
            ]

    @pytest.mark.parametrize("name", ["pipeline", "mechanics"])
    def test_gate_keeps_live_item_timing(self, name: str) -> None:
        """AC2.3 of #506: the challenger's rooms drop an item every 3 s, and no cell of
        its gate asks for an interval, so its rooms keep the server's 10 s."""
        config = load_pipeline_config(_BOT2 / "config" / f"{name}.yaml")
        previous = ["ppo_gen_002", "ppo_gen_001", "ppo_gen_000"]
        spec = config.challenger_spec("hard", 3, previous[::-1], 0)
        assert spec.scenario_settings is not None
        assert spec.scenario_settings.item_drop_interval_sec == 3
        assert spec.kill_target_scenario_settings is not None
        assert spec.kill_target_scenario_settings.item_drop_interval_sec == 3

        class RoomsAskedFor(Exception):
            """Ends a cell once its rooms' settings are known."""

        def env_factory(**settings: Any) -> VecEnv:
            raise RoomsAskedFor(settings)

        assert spec.gate is not None
        gate = spec.gate.config
        assert "item_drop_interval_sec" not in GateConfig.model_fields
        player = EnvCellPlayer(
            policy=Mock(spec=Policy),
            decision_steps=3,
            opponent=lambda _name, _seed: StationaryOpponent(),
            config=gate,
            server_url="http://test",
            env_factory=env_factory,
        )
        scenario = Scenario("default", True, False, True, True, True)
        plan = ChampionGate(gate, gate_layouts(), player).plan(previous)
        played = [cell for cell in plan if cell.episodes is not None]
        assert any(cell.kill_target for cell in played)
        for cell in played:
            with pytest.raises(RoomsAskedFor) as asked:
                player(cell.opponents, [[scenario]], 0, cell.team, cell.kill_target)
            [settings] = asked.value.args
            assert settings["room_scenarios"] == [[scenario]]
            # These alone could carry an item interval into the rooms
            assert not {"scenarios", "room_settings"} & settings.keys()

    def test_kill_target_block_refuses_sudden_death(self) -> None:
        """A pipeline whose scenarios all have sudden death cannot have the block."""
        values = config_values(scenarios={"sudden_death": "on"})
        values["challenger"]["kill_target"] = {}
        with pytest.raises(ValidationError, match="scenarios.sudden_death: on"):
            PipelineConfig.model_validate(values)

    def test_start_models_begin_the_lineage(self, tmp_path: Path) -> None:
        """A lineage with start models trains from the newest of them, gated on
        combinations of the last generations, and each new champion joins the
        opponents of the next."""
        shipped = ModelRegistry(tmp_path / "shipped")
        ids = [
            add_sb3_model(shipped, generation=generation, decision_ticks=24)
            for generation in range(3)
        ]
        values = config_values(champions_per_lineage=5)
        values["difficulties"][0]["start_models"] = ids
        values["gate"]["combinations"] = {
            "generations": 3,
            "targets": [[0.5] * 3, [0.3] * 3, [0.2] * 3],
            "team_targets": [0.5] * 3,
        }
        trainers = FakeTrainers()
        out = tmp_path / "out"
        pipeline = ChampionPipeline(
            PipelineConfig.model_validate(values),
            out,
            trainers,
            difficulty="easy",
            shipped_models=shipped.registry_path,
        )
        assert pipeline.run() == PipelineExit.COMPLETE

        assert [run.champion for run in trainers.runs] == [3, 4]
        assert [(m.difficulty, m.champion) for m in champions(out)] == [
            ("easy", k) for k in range(5)
        ]
        three, four = (run.spec_file.spec for run in trainers.runs)
        assert three.init_model_id == ids[2]
        assert three.gate is not None and three.gate.previous == ids[::-1]
        newest = ["ppo_gen_003", ids[2], ids[1]]
        assert four.init_model_id == "ppo_gen_003"
        assert four.gate is not None and four.gate.previous == newest
        assert four.gate.config.combinations == three.gate.config.combinations
        assert four.gate.config.combinations is not None
        assert four.lineups[1] == [newest]
        # The shipped registry is only read.
        assert [m.champion for m in shipped.list_models()] == [None] * 3

    @pytest.mark.parametrize(
        ("models", "message"),
        [
            (["ppo_gen_007"], "ppo_gen_007 is not in"),
            (["ppo_gen_000"], "every 4 ticks"),
            (["ppo_gen_001", "ppo_gen_007"], "ppo_gen_007 is not in"),
            (["ppo_gen_001", "ppo_gen_000"], "every 4 ticks"),
        ],
    )
    def test_start_models_are_checked(
        self, tmp_path: Path, models: list[str], message: str
    ) -> None:
        """A start model that is not shipped, or decides at another interval than
        the difficulty, is refused before anything is copied or trained, also when
        a valid one is listed before it."""
        shipped = ModelRegistry(tmp_path / "shipped")
        add_sb3_model(shipped, generation=0, decision_ticks=4)
        add_sb3_model(shipped, generation=1, decision_ticks=24)
        values = config_values()
        values["difficulties"][0]["start_models"] = models
        trainers = FakeTrainers()
        pipeline = ChampionPipeline(
            PipelineConfig.model_validate(values),
            tmp_path / "out",
            trainers,
            difficulty="easy",
            shipped_models=shipped.registry_path,
        )
        with pytest.raises(PipelineStateError, match=message):
            pipeline.run()
        assert trainers.runs == []
        assert champions(tmp_path / "out") == []
        assert not (tmp_path / "out" / "easy" / LINEAGE_FILE).exists()

    def test_start_models_are_copied_once(self, tmp_path: Path) -> None:
        """A second pipeline on the same output directory copies nothing again,
        with --resume and with lineage.json removed to train further."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        trainers = FakeTrainers({("easy", 3): Plan([False], end="stop")})
        first = start_models_pipeline(out, trainers, shipped, ids)
        assert first.run() == PipelineExit.STOPPED
        held = champions(out)
        assert [m.champion for m in held] == [0, 1, 2]
        assert lineage(out)["start_models"] == ids

        for resume in (True, False):
            if not resume:
                (out / "easy" / LINEAGE_FILE).unlink()
            trainers = FakeTrainers({("easy", 3): Plan([False], end="stop")})
            again = start_models_pipeline(out, trainers, shipped, ids, resume=resume)
            assert again.run() == PipelineExit.STOPPED
            assert [run.champion for run in trainers.runs] == [3]
            assert champions(out) == held

    def test_cut_short_start_is_finished(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pipeline killed after copying one start model of three copies the
        other two on --resume."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        register_copy = ModelRegistry.register_copy

        def killed_at_the_second(self: ModelRegistry, *args: Any, **kwargs: Any) -> str:
            if kwargs["champion"] == 1:
                raise Killed
            return register_copy(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ModelRegistry, "register_copy", killed_at_the_second)
            with pytest.raises(Killed):
                start_models_pipeline(out, FakeTrainers(), shipped, ids).run()
        assert [m.champion for m in champions(out)] == [0]

        trainers = FakeTrainers()
        resumed = start_models_pipeline(out, trainers, shipped, ids, resume=True)
        assert resumed.run() == PipelineExit.COMPLETE
        assert [m.champion for m in champions(out)] == [0, 1, 2, 3]
        assert [run.champion for run in trainers.runs] == [3]

    @pytest.mark.parametrize("recorded", [True, False])
    @pytest.mark.parametrize("passes", [[], [True]])
    def test_start_models_added_on_resume_are_refused(
        self, tmp_path: Path, passes: list[bool], recorded: bool
    ) -> None:
        """Start models added to a lineage that began without them are refused,
        copying nothing, whether it has a champion 0 or is still training it, and
        also if its lineage.json was written before start models were recorded."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        plans = {("easy", len(passes)): Plan([False], end="stop")}
        first = start_models_pipeline(out, FakeTrainers(plans), shipped, [])
        assert first.run() == PipelineExit.STOPPED
        held = champions(out)
        assert len(held) == len(passes)
        if not recorded:
            forget_start_models(out)
        before = lineage(out)

        trainers = FakeTrainers()
        with pytest.raises(PipelineStateError, match="start_models"):
            start_models_pipeline(out, trainers, shipped, ids, resume=True).run()
        assert trainers.runs == []
        assert champions(out) == held
        assert lineage(out) == before

    @pytest.mark.parametrize("change", [[0, 1], [0, 2, 1], []])
    def test_changed_start_models_are_refused(
        self, tmp_path: Path, change: list[int]
    ) -> None:
        """A list shortened, reordered or removed on --resume is refused, naming the
        one the lineage began with."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        plans = {("easy", 3): Plan([False], end="stop")}
        start_models_pipeline(out, FakeTrainers(plans), shipped, ids).run()
        held = champions(out)

        with pytest.raises(PipelineStateError, match="began with") as error:
            start_models_pipeline(
                out, FakeTrainers(), shipped, [ids[i] for i in change], resume=True
            ).run()
        assert str(ids) in str(error.value)
        assert champions(out) == held

    def test_other_champions_are_not_start_models(self, tmp_path: Path) -> None:
        """Without a lineage.json, a champion the registry holds that is not a copy
        of the start model at its number is refused, copying nothing."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        plans = {("easy", 1): Plan([False], end="stop")}
        start_models_pipeline(out, FakeTrainers(plans), shipped, []).run()
        held = champions(out)
        assert [m.champion for m in held] == [0]
        (out / "easy" / LINEAGE_FILE).unlink()

        with pytest.raises(PipelineStateError, match="is not a copy of ppo_gen_000"):
            start_models_pipeline(out, FakeTrainers(), shipped, ids).run()
        assert champions(out) == held

    def test_unrecorded_start_models_are_accepted(self, tmp_path: Path) -> None:
        """A lineage.json written before start models were recorded goes on when
        its first champions are copies of the listed models, and records them."""
        shipped, ids = ship_models(tmp_path)
        out = tmp_path / "out"
        plans = {("easy", 3): Plan([False], end="stop")}
        start_models_pipeline(out, FakeTrainers(plans), shipped, ids).run()
        forget_start_models(out)

        trainers = FakeTrainers()
        resumed = start_models_pipeline(out, trainers, shipped, ids, resume=True)
        assert resumed.run() == PipelineExit.COMPLETE
        assert [run.champion for run in trainers.runs] == [3]
        assert lineage(out)["start_models"] == ids

    def test_promotes_and_chains(self, tmp_path: Path) -> None:
        """A run whose second snapshot passes is promoted as champion 1; the next
        run starts from it, with champions 0 and 1 in its scratch registry."""
        trainers = FakeTrainers({("easy", 0): Plan([True])})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.COMPLETE
        promoted = champions(tmp_path)
        assert [(m.difficulty, m.champion) for m in promoted] == [
            ("easy", 0),
            ("easy", 1),
            ("easy", 2),
        ]
        zero, one, _ = promoted
        assert [r.champion for r in trainers.runs] == [0, 1, 2]
        first, second, third = trainers.runs
        assert first.spec_file.spec.init_model_id is None
        assert trainers.registered_at_start[0] == []
        # Champion 1's run started from champion 0, which its registry held.
        assert second.spec_file.spec.init_model_id == zero.model_id
        assert trainers.registered_at_start[1] == [zero.model_id]
        # Its second snapshot passed; champion 2's run starts from it.
        assert one.training_metrics.total_timesteps == 3 * SNAPSHOT_STEPS
        assert third.spec_file.spec.init_model_id == one.model_id
        assert sorted(trainers.registered_at_start[2]) == sorted(
            [zero.model_id, one.model_id]
        )
        assert third.spec_file.name == "easy-champion-2"
        assert third.directory == tmp_path / "easy" / "challenger-2"
        assert third.registry_path == tmp_path / "easy" / "challenger-2" / "registry"
        assert third.stop_file == tmp_path / "easy" / STOP_FILE
        written = yaml.safe_load((third.directory / "spec.yaml").read_text())
        assert written["init_model_id"] == one.model_id
        assert lineage(tmp_path) == {
            "champions": [m.model_id for m in promoted],
            "end": "complete",
            "start_models": [],
            "recipes": expected_recipes(3),
        }

    def test_trains_one_difficulty(self, tmp_path: Path) -> None:
        """AC1.1: a medium pipeline on a config listing easy, medium and hard runs
        only medium challenger runs, and creates no easy/ or hard/ directory. A
        difficulty the config does not list is refused, writing nothing."""
        trainers = FakeTrainers()
        code, pipeline = run_pipeline(
            tmp_path, trainers, "medium", difficulties=ALL, champions_per_lineage=2
        )
        assert code == PipelineExit.COMPLETE
        assert [(r.difficulty, r.champion) for r in trainers.runs] == [
            ("medium", 0),
            ("medium", 1),
        ]
        assert sorted(p.name for p in tmp_path.iterdir()) == [CHAMPIONS_DIR, "medium"]
        assert not (tmp_path / "easy").exists()
        assert not (tmp_path / "hard").exists()
        assert {m.difficulty for m in champions(tmp_path)} == {"medium"}
        assert pipeline.lineage.champions == lineage(tmp_path, "medium")["champions"]

        out = tmp_path / "out"
        with pytest.raises(PipelineConfigError, match="hard is not listed"):
            ChampionPipeline(
                make_config(difficulties=("easy", "medium")),
                out,
                FakeTrainers(),
                difficulty="hard",
            )
        assert not out.exists()

    def test_lineups_stay_in_difficulty(self, tmp_path: Path) -> None:
        """AC1.2: with an easy lineage already in the same --out, a medium run's
        lineups and scratch registry name only medium champions, its spec has
        decision_steps 3, and its champion has decision_ticks 12."""
        code, _ = run_pipeline(
            tmp_path, FakeTrainers(), "easy", difficulties=ALL, champions_per_lineage=2
        )
        assert code == PipelineExit.COMPLETE
        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, "medium", champions_per_lineage=2)
        assert code == PipelineExit.COMPLETE
        easy = set(lineage(tmp_path, "easy")["champions"])
        medium = lineage(tmp_path, "medium")["champions"]
        assert len(easy) == len(medium) == 2
        [run] = [r for r in trainers.runs if r.champion == 1]
        spec = run.spec_file.spec
        assert spec.decision_steps == 3
        named = {name for lineup in spec.lineups for seat in lineup for name in seat}
        assert medium[0] in named
        assert not named & easy
        assert spec.gate is not None and spec.gate.previous == [medium[0]]
        # Its scratch registry holds only medium champions.
        held = {m.model_id for m in ModelRegistry(run.registry_path).list_models()}
        assert medium[0] in held and not held & easy
        by_id = {m.model_id: m for m in champions(tmp_path)}
        assert [by_id[m].decision_ticks for m in medium] == [12, 12]
        assert {by_id[m].decision_ticks for m in easy} == {24}
        assert {by_id[m].difficulty for m in medium} == {"medium"}

    def test_lineage_ends(self, tmp_path: Path) -> None:
        """AC1.3: a lineage that ends failed exits 1; one that ends plateau after
        champion 0, or complete, exits 0; a stopped one exits 3. Each is one
        pipeline, of its own difficulty, in one --out."""
        plans = {("easy", 1): Plan([False, False]), ("medium", 0): Plan([False])}
        results = {}
        for difficulty in ALL:
            trainers = FakeTrainers(plans)
            code, _ = run_pipeline(
                tmp_path,
                trainers,
                difficulty,
                difficulties=ALL,
                champions_per_lineage=2,
            )
            results[difficulty] = (code, [r.champion for r in trainers.runs])
        assert results == {
            "easy": (PipelineExit.COMPLETE, [0, 1]),
            "medium": (PipelineExit.FAILED_LINEAGE, [0]),
            "hard": (PipelineExit.COMPLETE, [0, 1]),
        }
        assert PipelineExit.FAILED_LINEAGE == 1
        assert lineage(tmp_path, "easy")["end"] == "plateau"
        assert len(lineage(tmp_path, "easy")["champions"]) == 1
        assert lineage(tmp_path, "medium") == {
            "champions": [],
            "end": "failed",
            "start_models": [],
            "recipes": [],
        }
        assert lineage(tmp_path, "hard")["end"] == "complete"
        assert len(lineage(tmp_path, "hard")["champions"]) == 2

        other = tmp_path / "other"
        code, _ = run_pipeline(
            other, FakeTrainers({("easy", 0): Plan([False], end="stop")})
        )
        assert code == PipelineExit.STOPPED == 3
        assert lineage(other) == {
            "champions": [],
            "end": None,
            "start_models": [],
            "recipes": [],
        }

    def test_promotion(self, tmp_path: Path) -> None:
        """The champions registry holds medium champion 2 with its tags, and its
        gate report; easy and medium champions, from pipelines of their own in
        one --out, have different IDs; a second promotion of one difficulty and
        number is refused."""
        run_pipeline(tmp_path, FakeTrainers(), "easy", difficulties=ALL)
        code, pipeline = run_pipeline(tmp_path, FakeTrainers(), "medium")
        assert code == PipelineExit.COMPLETE
        promoted = champions(tmp_path)
        assert len({m.model_id for m in promoted}) == len(promoted) == 6
        [two] = [m for m in promoted if (m.difficulty, m.champion) == ("medium", 2)]
        assert two.model_id == pipeline.lineage.champions[2]
        assert two.decision_ticks == 12
        assert two.notes is not None
        assert "promoted from snapshot" in two.notes
        assert "medium/challenger-2" in two.notes
        assert str(tmp_path) not in two.notes
        report = tmp_path / CHAMPIONS_DIR / "medium-2.json"
        assert json.loads(report.read_text())["result"] == "pass"
        # The snapshot's evaluations and training carry over.
        source = ModelRegistry(tmp_path / "medium" / "challenger-2" / "registry")
        [snapshot] = [
            m
            for m in source.list_models()
            if m.hyperparameters.get("lineup_spec", {}).get("name")
            == "medium-champion-2"
            and m.training_metrics.win_rate == 1.0
        ]
        assert two.training_metrics == snapshot.training_metrics
        assert two.evaluations == snapshot.evaluations
        easy = set(lineage(tmp_path, "easy")["champions"])
        assert not easy & set(pipeline.lineage.champions)

        with pytest.raises(PromotionError, match="medium champion 2 is already"):
            pipeline._promote(ModelRegistry(tmp_path / CHAMPIONS_DIR), 2, snapshot)
        assert len(champions(tmp_path)) == 6

    def test_difficulties_run_in_parallel(self, tmp_path: Path) -> None:
        """AC2.1: easy and medium pipelines in separate processes on one --out,
        each of whose register_copy calls waits until the other difficulty's
        call for the same champion has started, so the two overlap; both exit
        0, the champions registry holds every champion of both, with distinct
        IDs and the right tags, and each lineage.json lists exactly its own."""
        meet = tmp_path / "meet"
        meet.mkdir()
        out = tmp_path / "out"
        values = config_values(ALL, champions_per_lineage=3)
        pair: dict[Difficulty, Difficulty] = {"easy": "medium", "medium": "easy"}
        processes = [
            start_pipeline_process(
                values, out, difficulty, promote_with=(meet, pair[difficulty])
            )
            for difficulty in pair
        ]
        assert join_processes(*processes) == [0, 0]
        # Every promotion of both met its peer's at the call.
        assert sorted(p.name for p in meet.iterdir()) == sorted(
            f"{d}-promote-{k}" for d in pair for k in range(3)
        )
        promoted = champions(out)
        assert len({m.model_id for m in promoted}) == len(promoted) == 6
        assert sorted((m.difficulty, m.champion) for m in promoted) == [
            (d, k) for d in ("easy", "medium") for k in range(3)
        ]
        for difficulty in pair:
            own = sorted(
                (m for m in promoted if m.difficulty == difficulty),
                key=lambda m: m.champion or 0,
            )
            assert lineage(out, difficulty) == {
                "champions": [m.model_id for m in own],
                "end": "complete",
                "start_models": [],
                "recipes": expected_recipes(3, difficulty),
            }
            for k in range(3):
                assert (out / CHAMPIONS_DIR / f"{difficulty}-{k}.json").is_file()
        assert not (out / "hard").exists()

    def test_resume(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC2.4: a medium pipeline killed after registering champion 1 and before
        writing medium/lineage.json adopts it on --resume and does not register
        it twice, with easy champions registered after the kill; one killed
        during a run resumes it from its newest checkpoint."""
        register_copy = ModelRegistry.register_copy
        calls: list[tuple[str | None, int | None]] = []

        def killed_after(self: ModelRegistry, *args: Any, **kwargs: Any) -> str:
            model_id = register_copy(self, *args, **kwargs)
            number = (kwargs.get("difficulty"), kwargs.get("champion"))
            calls.append(number)
            if number == ("medium", 1):
                raise Killed
            return model_id

        monkeypatch.setattr(ModelRegistry, "register_copy", killed_after)
        with pytest.raises(Killed):
            run_pipeline(tmp_path, FakeTrainers(), "medium")
        # Registered, and not recorded.
        assert [(m.difficulty, m.champion) for m in champions(tmp_path)] == [
            ("medium", 0),
            ("medium", 1),
        ]
        assert len(lineage(tmp_path, "medium")["champions"]) == 1

        # An easy pipeline on the same --out registers its champions after the kill.
        code, _ = run_pipeline(tmp_path, FakeTrainers(), "easy", difficulties=ALL)
        assert code == PipelineExit.COMPLETE

        # Without --resume, medium is refused.
        with pytest.raises(PipelineStateError, match="--resume"):
            run_pipeline(tmp_path, FakeTrainers(), "medium")

        # Champion 2's run is killed after its first checkpoints.
        trainers = FakeTrainers({("medium", 2): Plan([False, False], end="kill")})
        with pytest.raises(Killed):
            run_pipeline(tmp_path, trainers, "medium", resume=True)
        assert [r.champion for r in trainers.runs] == [2]
        medium = [m for m in champions(tmp_path) if m.difficulty == "medium"]
        assert lineage(tmp_path, "medium")["champions"] == [m.model_id for m in medium]
        run_dir = tmp_path / "medium" / "challenger-2"
        # Champion 1 at 400 steps; snapshots at 500 and 600, a checkpoint at 700.
        newest = run_dir / f"checkpoint_{7 * SNAPSHOT_STEPS}.zip"
        assert newest.is_file()

        trainers = FakeTrainers({("medium", 2): Plan([True])})
        code, _ = run_pipeline(tmp_path, trainers, "medium", resume=True)
        assert code == PipelineExit.COMPLETE
        [resumed] = trainers.runs
        assert resumed.resume == newest
        # Its snapshots from before the kill are still in its registry.
        assert len(trainers.registered_at_start[0]) == 2 + 2
        assert sorted(
            (m.difficulty, m.champion) for m in champions(tmp_path)
        ) == sorted((d, k) for d in ("easy", "medium") for k in range(3))
        assert [c for c in calls if c[0] == "medium"] == [
            ("medium", 0),
            ("medium", 1),
            ("medium", 2),
        ]
        medium = [m for m in champions(tmp_path) if m.difficulty == "medium"]
        assert lineage(tmp_path, "medium")["champions"] == [m.model_id for m in medium]
        assert lineage(tmp_path, "easy")["champions"] == [
            m.model_id for m in champions(tmp_path) if m.difficulty == "easy"
        ]

    def test_resume_without_a_current_run(self, tmp_path: Path) -> None:
        """--resume on an --out without the difficulty's lineage starts champion
        0 fresh; on a lineage that has ended it runs nothing and exits with the
        lineage's code: 0 for complete and plateau, 1 for failed."""
        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path / "empty", trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert [(r.champion, r.resume) for r in trainers.runs] == [
            (0, None),
            (1, None),
            (2, None),
        ]

        out = tmp_path / "ended"
        plans = {("easy", 1): Plan([False]), ("medium", 0): Plan([False])}
        for difficulty in ALL:
            run_pipeline(
                out,
                FakeTrainers(plans),
                difficulty,
                difficulties=ALL,
                champions_per_lineage=2,
            )
        ends = {}
        for difficulty in ALL:
            trainers = FakeTrainers()
            code, _ = run_pipeline(
                out,
                trainers,
                difficulty,
                resume=True,
                difficulties=ALL,
                champions_per_lineage=2,
            )
            assert trainers.runs == []
            ends[difficulty] = (lineage(out, difficulty)["end"], code)
        assert ends == {
            "easy": ("plateau", PipelineExit.COMPLETE),
            "medium": ("failed", PipelineExit.FAILED_LINEAGE),
            "hard": ("complete", PipelineExit.COMPLETE),
        }

    def test_stop_and_resume(self, tmp_path: Path) -> None:
        """AC2.3: with easy and medium running at once, <out>/medium/STOP stops
        the medium run, which saves a checkpoint and exits 3, and the easy run
        goes on to exit 0; once the file is removed, --resume continues medium
        from that checkpoint and loses no champion. A STOP left in place, or a
        <out>/STOP, is refused."""
        meet = tmp_path / "meet"
        meet.mkdir()
        out = tmp_path / "out"
        stop = out / "medium" / STOP_FILE
        values = config_values(ALL, champions_per_lineage=2)
        easy = start_pipeline_process(
            values,
            out,
            "easy",
            # Its last run ends only once the medium STOP is there.
            {("easy", 1): Plan(signal=meet / "easy", wait_for=(stop,))},
        )
        medium = start_pipeline_process(
            values,
            out,
            "medium",
            {("medium", 1): Plan([False], end="stop_file", signal=meet / "medium")},
        )
        try:
            wait_for_file(meet / "easy")
            wait_for_file(meet / "medium")
            stop.write_text("", encoding="utf-8")
        finally:
            codes = join_processes(easy, medium, expected=(0, 3))
        assert codes == [PipelineExit.COMPLETE, PipelineExit.STOPPED]
        assert lineage(out, "easy")["end"] == "complete"
        assert len(lineage(out, "easy")["champions"]) == 2
        assert len(lineage(out, "medium")["champions"]) == 1
        assert lineage(out, "medium")["end"] is None
        # Champion 0 at 200 steps; a failing snapshot at 300, a checkpoint at 400.
        checkpoint = out / "medium" / "challenger-1" / "checkpoint_400.zip"
        assert checkpoint.is_file()

        with pytest.raises(PipelineStateError, match="remove it first"):
            run_pipeline(out, FakeTrainers(), "medium", resume=True)
        stop.unlink()
        (out / STOP_FILE).write_text("", encoding="utf-8")
        with pytest.raises(PipelineStateError) as error:
            run_pipeline(out, FakeTrainers(), "medium", resume=True)
        assert str(out / STOP_FILE) in str(error.value)
        assert str(stop) in str(error.value)
        (out / STOP_FILE).unlink()

        trainers = FakeTrainers()
        code, _ = run_pipeline(
            out, trainers, "medium", resume=True, champions_per_lineage=2
        )
        assert code == PipelineExit.COMPLETE
        [resumed] = trainers.runs
        assert (resumed.champion, resumed.resume) == (1, checkpoint)
        assert resumed.stop_file == stop
        assert len(lineage(out, "medium")["champions"]) == 2
        assert len(champions(out)) == 4

    def test_passed_run_is_promoted_on_resume(self, tmp_path: Path) -> None:
        """A run that passed, killed before its promotion, is promoted on resume
        without training again."""

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        pipeline = ChampionPipeline(
            make_config(), tmp_path, FakeTrainers(), difficulty="easy"
        )
        pipeline._promote = kill_promotion  # type: ignore[method-assign]
        with pytest.raises(Killed):
            pipeline.run()
        assert champions(tmp_path) == []

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert [r.champion for r in trainers.runs] == [1, 2]
        assert len(champions(tmp_path)) == 3

    def test_interrupted_run_stops_the_pipeline(self, tmp_path: Path) -> None:
        """A run ended by Ctrl+C stops the pipeline, which exits 3."""
        trainers = FakeTrainers({("easy", 0): Plan([False], end="interrupt")})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.STOPPED == 3
        assert lineage(tmp_path) == {
            "champions": [],
            "end": None,
            "start_models": [],
            "recipes": [],
        }

    def test_run_without_checkpoint_starts_again(self, tmp_path: Path) -> None:
        """On --resume, a current run that saved no checkpoint starts again in a
        fresh directory."""
        trainers = FakeTrainers({("easy", 1): Plan([False], end="kill")})
        with pytest.raises(Killed):
            run_pipeline(tmp_path, trainers)
        run_dir = tmp_path / "easy" / "challenger-1"
        for checkpoint in run_dir.glob("checkpoint_*.zip"):
            checkpoint.unlink()
        (run_dir / "leftover.txt").write_text("from the attempt before")

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        first = trainers.runs[0]
        assert (first.champion, first.resume) == (1, None)
        assert not (run_dir / "leftover.txt").exists()
        # Its registry holds champion 0 again, and not the old attempt's snapshot.
        assert len(trainers.registered_at_start[0]) == 1

    def test_run_stopped_at_its_stop_step_spends_its_budget(
        self, tmp_path: Path
    ) -> None:
        """On --resume, a run whose newest checkpoint is at its stop step ends its
        lineage as if it had spent its budget, without training."""
        # Champion 0 at 200 steps; champion 1's stop step is 1,200: nine failing
        # snapshots, then a STOP with its checkpoint at 1,200.
        trainers = FakeTrainers({("easy", 1): Plan([False] * 9, end="stop")})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.STOPPED
        assert (tmp_path / "easy" / "challenger-1" / "checkpoint_1200.zip").is_file()

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs == []
        assert lineage(tmp_path)["end"] == "plateau"

    def test_unreadable_state_is_refused(self, tmp_path: Path) -> None:
        """AC2.5: a pipeline whose <difficulty>/lineage.json exists is refused
        without --resume, and another difficulty's is not in its way; a
        lineage.json that does not parse is refused, naming the file; an --out
        holding a sequential pipeline.json is refused, naming the file, with no
        run started, and the script exits 2."""
        done = tmp_path / "done"
        run_pipeline(done, FakeTrainers(), "easy", difficulties=ALL)
        with pytest.raises(PipelineStateError) as error:
            run_pipeline(done, FakeTrainers(), "easy", difficulties=ALL)
        assert str(done / "easy" / LINEAGE_FILE) in str(error.value)
        assert "--resume" in str(error.value)
        code, _ = run_pipeline(done, FakeTrainers(), "medium")
        assert code == PipelineExit.COMPLETE

        unreadable = tmp_path / "unreadable"
        (unreadable / "easy").mkdir(parents=True)
        path = unreadable / "easy" / LINEAGE_FILE
        path.write_text('{"champions": 3}', encoding="utf-8")
        with pytest.raises(PipelineStateError, match="cannot be read") as error:
            run_pipeline(unreadable, FakeTrainers(), resume=True)
        assert str(path) in str(error.value)

        sequential = tmp_path / "sequential"
        sequential.mkdir()
        (sequential / SEQUENTIAL_PIPELINE_FILE).write_text(
            '{"lineages": {}, "current": null}', encoding="utf-8"
        )
        for resume in (False, True):
            trainers = FakeTrainers()
            with pytest.raises(PipelineStateError, match="earlier version") as error:
                run_pipeline(sequential, trainers, resume=resume)
            assert str(sequential / SEQUENTIAL_PIPELINE_FILE) in str(error.value)
            assert trainers.runs == []
        assert sorted(p.name for p in sequential.iterdir()) == [
            SEQUENTIAL_PIPELINE_FILE
        ]

        config = tmp_path / "pipeline.yaml"
        config.write_text(yaml.safe_dump(config_values()), encoding="utf-8")
        result = run_script(
            str(config),
            "--difficulty",
            "easy",
            "--url",
            "http://127.0.0.1:9",
            "--out",
            str(sequential),
        )
        assert result.returncode == PipelineExit.ERROR
        assert "earlier version" in result.stderr
        assert SEQUENTIAL_PIPELINE_FILE in result.stderr

    def test_with_the_lineup_trainer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default trainer factory builds a LineupTrainer on the run's
        registry, spec, checkpoint and STOP file: a real champion 0 run passes its
        gate, registers in its scratch registry under its spec's name and is
        promoted; a stop before promotion promotes on --resume without
        training again; and the difficulty's STOP stops a real run."""
        fakes: dict[str, Any] = {
            "worker_env_factory": functools.partial(fake_worker_env),
            "gate_layouts": gate_layouts,
        }
        gates = ScriptedGates([True])
        factory = lineup_trainer_factory(
            "http://fake", "cpu", gate_player_factory=gates, **fakes
        )
        runs: list[ChallengerRun] = []

        def recording(run: ChallengerRun) -> Any:
            runs.append(run)
            trainer = factory(run)
            assert isinstance(trainer, LineupTrainer)
            return trainer

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        pipeline = ChampionPipeline(
            make_config(champions_per_lineage=1, budget_decisions=3000),
            tmp_path,
            recording,
            difficulty="easy",
        )
        monkeypatch.setattr(pipeline, "_promote", kill_promotion)
        with pytest.raises(Killed):
            pipeline.run()
        [run] = runs
        scratch = ModelRegistry(run.registry_path).list_models()
        assert [m.hyperparameters["lineup_spec"]["name"] for m in scratch] == [
            "easy-champion-0"
        ]
        assert scratch[0].decision_ticks == 24
        config = make_config(champions_per_lineage=1, budget_decisions=3000)
        assert scratch[0].recipe == config.recipe("easy")
        assert gates.decision_steps == [6]
        assert (run.directory / GATES_DIR / f"{scratch[0].model_id}.json").is_file()
        # Four lineups of two rooms: rollouts of 800, so the first snapshot at 1,600.
        assert (run.directory / "checkpoint_1600.zip").is_file()

        code, _ = run_pipeline(
            tmp_path,
            recording,
            resume=True,
            champions_per_lineage=1,
            budget_decisions=3000,
        )
        assert code == PipelineExit.COMPLETE
        assert len(runs) == 1
        [champion] = champions(tmp_path)
        assert (champion.difficulty, champion.champion) == ("easy", 0)
        assert champion.recipe == config.recipe("easy")

        # The network a real run records is the one a later start is held to.
        values = config_values(champions_per_lineage=2, recipe_version=2)
        values["challenger"]["network"] = {"hidden_sizes": [32], "activation": "tanh"}
        with pytest.raises(
            PipelineStateError, match=r"hidden_sizes \[64, 64\] -> \[32\]"
        ):
            ChampionPipeline(
                PipelineConfig.model_validate(values),
                tmp_path,
                recording,
                difficulty="easy",
                resume=True,
            ).run()
        assert len(runs) == 1

        # A STOP in the difficulty's directory stops the real run of the next
        # champion, which is outside the run's own directory.
        other = tmp_path / "other"
        gates = ScriptedGates([False], on_play=write_stop(other / "easy"))
        factory = lineup_trainer_factory(
            "http://fake", "cpu", gate_player_factory=gates, **fakes
        )
        code, _ = run_pipeline(
            other, factory, champions_per_lineage=1, budget_decisions=3000
        )
        assert code == PipelineExit.STOPPED
        run_dir = other / "easy" / "challenger-0"
        assert (other / "easy" / STOP_FILE).is_file()
        assert not (run_dir / STOP_FILE).exists()
        assert ModelRegistry(run_dir / "registry").list_models() == []
        assert (run_dir / "checkpoint_1600.zip").is_file()

    def test_second_pipeline_is_refused(self, tmp_path: Path) -> None:
        """AC2.2: while a medium pipeline holds its lock, a second medium pipeline
        on the same --out is refused, naming medium, and an easy one runs."""
        (tmp_path / "medium").mkdir()
        lock = filelock.FileLock(str(tmp_path / "medium" / LOCK_FILE))
        trainers = FakeTrainers()
        with lock:
            with pytest.raises(PipelineLockedError, match="Another medium pipeline"):
                run_pipeline(tmp_path, trainers, "medium")
            assert trainers.runs == []
            code, _ = run_pipeline(tmp_path, FakeTrainers(), "easy", difficulties=ALL)
            assert code == PipelineExit.COMPLETE
        assert not (tmp_path / "medium" / LINEAGE_FILE).exists()

    def test_script_refuses_a_bad_config(self, tmp_path: Path) -> None:
        """The script exits 2 on a bad config, before any room."""
        values = config_values()
        values["difficulties"][0]["decision_steps"] = 13
        config = tmp_path / "pipeline.yaml"
        config.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = run_script(
            str(config),
            "--difficulty",
            "easy",
            "--url",
            "http://127.0.0.1:9",
            "--out",
            str(tmp_path / "out"),
        )
        assert result.returncode == PipelineExit.ERROR
        assert "difficulties[0].decision_steps" in result.stderr
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        ("plans", "code", "end"),
        [
            ({}, PipelineExit.COMPLETE, "complete"),
            ({("easy", 0): Plan([False])}, PipelineExit.FAILED_LINEAGE, "failed"),
        ],
    )
    def test_script_reports_its_lineage(
        self,
        tmp_path: Path,
        script_here: ScriptHere,
        capsys: pytest.CaptureFixture[str],
        plans: dict[tuple[str, int], Plan],
        code: PipelineExit,
        end: str,
    ) -> None:
        """The script, run in this process on fake runs, prints its one lineage's
        champions and end and exits with the lineage's code."""
        out = tmp_path / "out"
        values = config_values(ALL, champions_per_lineage=2)
        assert script_here(values, out, FakeTrainers(plans)) == code
        champion_ids = lineage(out)["champions"]
        printed = capsys.readouterr().out.strip().splitlines()[-1]
        assert printed == (
            f"easy: champions {', '.join(champion_ids) or 'none'}; {end}"
        )

    def test_script_refuses_an_invalid_difficulty(self, tmp_path: Path) -> None:
        """--difficulty outside easy, medium and hard exits 2 with argparse's
        message, before the config is read."""
        out = tmp_path / "out"
        result = run_script(
            str(tmp_path / "missing.yaml"),
            "--difficulty",
            "nightmare",
            "--url",
            "http://127.0.0.1:9",
            "--out",
            str(out),
        )
        assert result.returncode == 2
        assert "invalid choice: 'nightmare'" in result.stderr
        assert not out.exists()

    def test_script_refuses_an_unlisted_difficulty(self, tmp_path: Path) -> None:
        """AC1.4: --difficulty hard on a config listing only easy and medium exits
        2, naming hard and the config file, and writes nothing to --out; a run of
        a listed difficulty then starts there without --resume. Without
        --difficulty the script exits 2 with argparse's usage message."""
        values = config_values(("easy", "medium"))
        config = tmp_path / "pipeline.yaml"
        config.write_text(yaml.safe_dump(values), encoding="utf-8")
        out = tmp_path / "out"
        server = ("--url", "http://127.0.0.1:9", "--out", str(out))
        result = run_script(str(config), "--difficulty", "hard", *server)
        assert result.returncode == PipelineExit.ERROR
        assert "hard" in result.stderr
        assert str(config) in result.stderr
        assert not out.exists()

        result = run_script(str(config), *server)
        assert result.returncode == 2
        assert result.stderr.startswith("usage:")
        assert "--difficulty" in result.stderr
        assert not out.exists()

        code, _ = run_pipeline(
            out, FakeTrainers(), "medium", difficulties=("easy", "medium")
        )
        assert code == PipelineExit.COMPLETE
        assert not (out / "hard").exists()

    def test_champions_carry_the_recipe(self, tmp_path: Path) -> None:
        """AC1.1 of #504: champions 0 and 1 carry the config's version and one
        fingerprint, as every snapshot of their runs does, although the runs' seeds,
        steps and lineups differ."""
        trainers = FakeTrainers()
        code, pipeline = run_pipeline(
            tmp_path, trainers, champions_per_lineage=2, recipe_version=7
        )
        assert code == PipelineExit.COMPLETE
        zero, one = champions(tmp_path)
        assert zero.recipe is not None and zero.recipe.version == 7
        assert zero.recipe == one.recipe == pipeline.config.recipe("easy")

        first, second = (run.spec_file.spec for run in trainers.runs)
        assert first.seed != second.seed
        assert first.stop_step != second.stop_step
        assert first.lineups != second.lineups
        assert first.recipe == second.recipe == zero.recipe
        for run in trainers.runs:
            snapshots = ModelRegistry(run.registry_path).list_models()
            assert len(snapshots) >= 2
            assert {m.recipe for m in snapshots} == {zero.recipe}
        # Another difficulty decides at another interval, so has another recipe.
        config = make_config(difficulties=ALL)
        assert config.recipe("easy").fingerprint != config.recipe("hard").fingerprint

    @pytest.mark.parametrize(
        ("change", "run", "message"),
        [
            pytest.param({}, "unfinished", None, id="same"),
            pytest.param({}, "none", None, id="same-no-run"),
            pytest.param(
                {"learning_rate": {"start": 1.0e-3}},
                "unfinished",
                "learning_rate.start: 0.0003 -> 0.001",
                id="other-settings",
            ),
            pytest.param(
                {"learning_rate": {"start": 1.0e-3}},
                "none",
                "learning_rate.start: 0.0003 -> 0.001",
                id="other-settings-no-run",
            ),
            pytest.param(
                {"recipe_version": 2}, "none", "2 is lower than 3", id="lower"
            ),
            pytest.param(
                {"recipe_version": 2, "learning_rate": {"start": 1.0e-3}},
                "unfinished",
                "2 is lower than 3",
                id="lower-other-settings",
            ),
            pytest.param(
                {"recipe_version": 4, "learning_rate": {"start": 1.0e-3}},
                "none",
                None,
                id="higher",
            ),
            pytest.param(
                {"recipe_version": 4, "learning_rate": {"start": 1.0e-3}},
                "unfinished",
                "challenger-1",
                id="higher-unfinished",
            ),
            pytest.param(
                {"network": {"hidden_sizes": [64, 128]}},
                "none",
                "network: hidden_sizes [64, 64] -> [64, 128]",
                id="network",
            ),
            pytest.param(
                {"recipe_version": 4, "network": {"hidden_sizes": [64, 128]}},
                "none",
                "network: hidden_sizes [64, 64] -> [64, 128]",
                id="higher-network",
            ),
            pytest.param(
                {"learning_rate": {"start": 1.0e-3}},
                "unversioned",
                None,
                id="before-versions",
            ),
            pytest.param(
                {"network": {"hidden_sizes": [64, 128]}},
                "unversioned",
                "network: hidden_sizes [64, 64] -> [64, 128]",
                id="before-versions-network",
            ),
        ],
    )
    def test_recipe_changes(
        self,
        tmp_path: Path,
        script_here: ScriptHere,
        capsys: pytest.CaptureFixture[str],
        change: dict[str, Any],
        run: str,
        message: str | None,
    ) -> None:
        """AC2.1 of #504: what a start with each kind of changed recipe gives, on a
        lineage of version 3 with a champion 0 and champion 1's run unfinished, not
        there, or unversioned with the whole lineage. A refusal exits 2 with no run
        started and lineage.json unchanged."""
        out = tmp_path / "out"
        run_pipeline(
            out,
            FakeTrainers({("easy", 1): Plan([False], end="stop")}),
            recipe_version=3,
        )
        run_dir = out / "easy" / "challenger-1"
        if run == "none":
            shutil.rmtree(run_dir)
        elif run == "unversioned":
            forget_recipes(out)
        [champion] = champions(out)
        path = out / "easy" / LINEAGE_FILE
        before = path.read_bytes()

        values = config_values(recipe_version=change.get("recipe_version", 3))
        for name in ("learning_rate", "network"):
            values["challenger"][name].update(change.get(name, {}))
        trainers = FakeTrainers()
        code = script_here(values, out, trainers, "--resume")

        if message is not None:
            assert code == PipelineExit.ERROR == 2
            error = capsys.readouterr().err
            assert message in error
            # Raising the version would not help until the run is finished.
            advised = f"or raise recipe_version once the run in {run_dir} is finished"
            same_version = "recipe_version" not in change and "network" not in change
            assert (advised in error) == (same_version and run == "unfinished")
            assert trainers.runs == []
            assert path.read_bytes() == before
            assert champions(out) == [champion]
            return
        assert code == PipelineExit.COMPLETE
        assert [r.champion for r in trainers.runs] == [1, 2]
        assert (trainers.runs[0].resume is None) == (run == "none")
        recipe = PipelineConfig.model_validate(values).recipe("easy")
        held = [m.recipe for m in champions(out)]
        assert held[0] == champion.recipe
        assert held[1] == (None if run == "unversioned" else recipe)
        assert held[2] == recipe
        assert [
            r and RecipeVersion(version=r["version"], fingerprint=r["fingerprint"])
            for r in lineage(out)["recipes"]
        ] == held

    @pytest.mark.parametrize(
        ("version", "episode_steps", "message"),
        [
            (2, 6, None),
            (2, 7, "max_episode_steps: 6 -> 7"),
            (1, 5, "1 is lower than 2"),
            (3, 6, "run unfinished"),
        ],
    )
    def test_unfinished_run_is_held_to_its_own_recipe(
        self, tmp_path: Path, version: int, episode_steps: int, message: str | None
    ) -> None:
        """A run begun under a raised version is compared by its own recipe, not by
        that of the champion before it."""
        run_pipeline(tmp_path, FakeTrainers({("easy", 1): Plan([False], end="stop")}))
        shutil.rmtree(tmp_path / "easy" / "challenger-1")
        code, _ = run_pipeline(
            tmp_path,
            FakeTrainers({("easy", 1): Plan([False], end="stop")}),
            resume=True,
            recipe_version=2,
            challenger={**template(), "max_episode_steps": 6},
        )
        assert code == PipelineExit.STOPPED

        options: dict[str, Any] = {
            "resume": True,
            "recipe_version": version,
            "challenger": {**template(), "max_episode_steps": episode_steps},
        }
        trainers = FakeTrainers()
        if message is not None:
            with pytest.raises(PipelineStateError, match=message):
                run_pipeline(tmp_path, trainers, **options)
            assert trainers.runs == []
            return
        code, _ = run_pipeline(tmp_path, trainers, **options)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs[0].resume is not None
        assert [m.recipe and m.recipe.version for m in champions(tmp_path)] == [1, 2, 2]

    @pytest.mark.parametrize(
        ("change", "version", "message"),
        [
            ({"max_episode_steps": 6}, 1, "max_episode_steps: 5 -> 6"),
            ({"network": {"hidden_sizes": [32]}}, 1, "network.hidden_sizes: "),
            ({"max_episode_steps": 6}, 2, "challenger-0"),
        ],
    )
    def test_unfinished_champion_0_is_held_to_its_recipe(
        self, tmp_path: Path, change: dict[str, Any], version: int, message: str
    ) -> None:
        """Champion 0's unfinished run, with no champion before it, refuses a changed
        setting, its network too, and a higher version, naming its directory."""
        plans = {("easy", 0): Plan([False], end="stop")}
        run_pipeline(tmp_path, FakeTrainers(plans))
        before = lineage(tmp_path)
        trainers = FakeTrainers()
        with pytest.raises(PipelineStateError, match=message):
            run_pipeline(
                tmp_path,
                trainers,
                resume=True,
                recipe_version=version,
                challenger={**template(), **change},
            )
        assert trainers.runs == []
        assert lineage(tmp_path) == before

    @pytest.mark.parametrize("passed", [False, True])
    def test_unversioned_champion_0_run_keeps_its_network(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: bool
    ) -> None:
        """A changed network is refused while champion 0's run from before recipes is
        unfinished, or passed and not promoted, though it records no recipe and there
        is no champion; else champion 1 would record a network it does not have. The
        run goes on once the network is restored."""

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        if passed:
            with monkeypatch.context() as patch:
                patch.setattr(ChampionPipeline, "_promote", kill_promotion)
                with pytest.raises(Killed):
                    run_pipeline(tmp_path, FakeTrainers())
        else:
            plans = {("easy", 0): Plan([False], end="stop")}
            run_pipeline(tmp_path, FakeTrainers(plans))
        forget_recipes(tmp_path)
        before = (tmp_path / "easy" / LINEAGE_FILE).read_bytes()

        trainers = FakeTrainers()
        challenger = {**template(), "network": {"hidden_sizes": [64, 128]}}
        with pytest.raises(
            PipelineStateError, match=r"hidden_sizes \[64, 64\] -> \[64, 128\]"
        ):
            run_pipeline(tmp_path, trainers, resume=True, challenger=challenger)
        assert trainers.runs == []
        assert (tmp_path / "easy" / LINEAGE_FILE).read_bytes() == before

        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert [m.recipe is None for m in champions(tmp_path)] == [True, False, False]

    def test_network_without_a_kind_is_an_mlp(self, tmp_path: Path) -> None:
        """A lineage whose network was recorded before there were kinds goes on with an
        mlp, and refuses a slot network."""
        network = {"hidden_sizes": [64, 64], "activation": "relu"}
        pipeline = ChampionPipeline(
            make_config(challenger={**template(), "network": network}),
            tmp_path,
            FakeTrainers(),
            difficulty="easy",
        )
        pipeline._check_network(network, "a champion")
        slots = ChampionPipeline(
            make_config(
                challenger={**template(), "network": {"kind": "slots", **network}}
            ),
            tmp_path,
            FakeTrainers(),
            difficulty="easy",
        )
        with pytest.raises(PipelineStateError, match='kind "mlp" -> "slots"'):
            slots._check_network(network, "a champion")

    def test_changed_default_is_refused(self, tmp_path: Path) -> None:
        """A recorded fingerprint that differs though every setting has its recorded
        value, as after a default changed in the code, is refused saying so."""
        run_pipeline(tmp_path, FakeTrainers(), champions_per_lineage=1)
        path = tmp_path / "easy" / LINEAGE_FILE
        state = lineage(tmp_path)
        state["recipes"][0]["fingerprint"] = "0" * 64
        path.write_text(json.dumps(state), encoding="utf-8")
        with pytest.raises(PipelineStateError, match="a default changed in the code"):
            run_pipeline(tmp_path, FakeTrainers(), resume=True)

    def test_refusal_names_the_change(self, tmp_path: Path) -> None:
        """AC2.2 of #504: a learning rate changed from 1.5e-4 to 3.0e-4 under one
        version is refused naming the setting and both values, and nothing that did
        not change; so are a setting removed, back at its default, and one set."""
        values = config_values()
        values["challenger"]["learning_rate"]["start"] = 1.5e-4
        plans = {("easy", 1): Plan([False], end="stop")}

        def pipeline(trainers: FakeTrainers, resume: bool = False) -> ChampionPipeline:
            return ChampionPipeline(
                PipelineConfig.model_validate(values),
                tmp_path,
                trainers,
                difficulty="easy",
                resume=resume,
            )

        assert pipeline(FakeTrainers(plans)).run() == PipelineExit.STOPPED
        values["challenger"]["learning_rate"]["start"] = 3.0e-4
        with pytest.raises(PipelineStateError) as error:
            pipeline(FakeTrainers(), resume=True).run()
        assert "version 1: learning_rate.start: 0.00015 -> 0.0003. " in str(error.value)

        values["challenger"]["learning_rate"]["start"] = 1.5e-4
        del values["challenger"]["free_for_all_reward"]["kill_reward"]
        values["scenarios"] = {"spikes": "off"}
        with pytest.raises(PipelineStateError) as error:
            pipeline(FakeTrainers(), resume=True).run()
        assert (
            "version 1: free_for_all_reward.kill_reward: 0.3 -> 1.0; "
            'scenarios.spikes: "either" -> "off". '
        ) in str(error.value)

    def test_resumes_an_unversioned_lineage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.3 of #504: a lineage written before recipes were recorded resumes from
        its newest checkpoint, keeps its champions, and lists them as unversioned,
        the resumed run's too, whose settings nothing recorded; the next champion
        records the recipe."""
        plans = {("easy", 1): Plan([False, False], end="stop")}
        code, _ = run_pipeline(tmp_path, FakeTrainers(plans))
        assert code == PipelineExit.STOPPED
        forget_recipes(tmp_path)
        [zero] = champions(tmp_path)
        assert zero.recipe is None
        assert "recipes" not in lineage(tmp_path)

        trainers = FakeTrainers()
        code, pipeline = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        run_dir = tmp_path / "easy" / "challenger-1"
        # Champion 0 at 200 steps; snapshots at 300 and 400, a checkpoint at 500.
        assert trainers.runs[0].resume == run_dir / "checkpoint_500.zip"
        held = champions(tmp_path)
        assert held[0] == zero
        assert lineage(tmp_path)["champions"] == [m.model_id for m in held]
        assert lineage(tmp_path)["recipes"] == [None, None, expected_recipes(3)[2]]
        assert held[2].recipe == pipeline.config.recipe("easy")

        monkeypatch.setattr(console, "_width", 200)
        monkeypatch.setattr(console, "_height", 50)
        registry = str(tmp_path / CHAMPIONS_DIR)
        listed = CliRunner().invoke(app, ["model", "list", "--registry", registry])
        lines = listed.stdout.splitlines()

        def cells(text: str) -> list[str]:
            """The cells of the table's first line that has a text."""
            line = next(line for line in lines if text in line)
            return [cell.strip() for cell in re.split("[│┃]", line)]

        column = cells("Model ID").index("Recipe")
        versions = [cells(m.model_id)[column] for m in held]
        assert versions == ["unversioned", "unversioned", "1"]

    def test_passed_run_keeps_its_recipe(self, tmp_path: Path) -> None:
        """A run that passed and was not promoted is not unfinished: with a higher
        version it is promoted under the recipe it trained with, and the next
        champion records the new one. Without one, a changed setting is refused."""

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        pipeline = ChampionPipeline(
            make_config(), tmp_path, FakeTrainers(), difficulty="easy"
        )
        pipeline._promote = kill_promotion  # type: ignore[method-assign]
        with pytest.raises(Killed):
            pipeline.run()

        challenger = {**template(), "max_episode_steps": 6}
        trainers = FakeTrainers()
        with pytest.raises(PipelineStateError, match="max_episode_steps: 5 -> 6"):
            run_pipeline(tmp_path, trainers, resume=True, challenger=challenger)
        assert trainers.runs == []

        code, _ = run_pipeline(
            tmp_path, trainers, resume=True, challenger=challenger, recipe_version=2
        )
        assert code == PipelineExit.COMPLETE
        assert [r.champion for r in trainers.runs] == [1, 2]
        assert [m.recipe and m.recipe.version for m in champions(tmp_path)] == [1, 2, 2]
        assert lineage(tmp_path)["recipes"][0] == expected_recipes(1)[0]

    def test_ended_lineage_has_no_unfinished_run(self, tmp_path: Path) -> None:
        """A lineage that ended at a spent budget keeps its last run's checkpoint, and
        still completes under a higher version, with no run."""
        run_pipeline(tmp_path, FakeTrainers({("easy", 1): Plan([False])}))
        before = lineage(tmp_path)
        assert before["end"] == "plateau"
        assert list(tmp_path.glob("easy/challenger-1/checkpoint_*.zip"))

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True, recipe_version=2)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs == []
        assert lineage(tmp_path) == before

    def test_run_without_checkpoint_is_not_unfinished(self, tmp_path: Path) -> None:
        """A run that saved no checkpoint, which starts again on --resume, does not
        stand in the way of a higher version, nor of a changed setting that no
        champion was trained with."""
        with pytest.raises(Killed):
            run_pipeline(tmp_path, FakeTrainers({("easy", 0): Plan([], end="kill")}))
        for checkpoint in tmp_path.glob("easy/challenger-0/checkpoint_*.zip"):
            checkpoint.unlink()
        challenger = {**template(), "max_episode_steps": 6}
        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True, challenger=challenger)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs[0].spec_file.spec.max_episode_steps == 6

    @pytest.mark.parametrize("runs_kept", [True, False])
    def test_removed_lineage_is_held_to_its_champions(
        self, tmp_path: Path, runs_kept: bool
    ) -> None:
        """With lineage.json removed, to train a complete lineage further, its
        champions' recipe is read from the registry, and its settings from their
        runs where those are still there."""
        run_pipeline(tmp_path, FakeTrainers(), champions_per_lineage=1)
        (tmp_path / "easy" / LINEAGE_FILE).unlink()
        if not runs_kept:
            shutil.rmtree(tmp_path / "easy" / "challenger-0")
        challenger = {**template(), "max_episode_steps": 6}
        trainers = FakeTrainers()
        change = "max_episode_steps: 5 -> 6" if runs_kept else "were not recorded"
        with pytest.raises(PipelineStateError, match=change):
            run_pipeline(tmp_path, trainers, challenger=challenger)
        assert trainers.runs == []
        assert not (tmp_path / "easy" / LINEAGE_FILE).exists()

        code, _ = run_pipeline(tmp_path, trainers, champions_per_lineage=2)
        assert code == PipelineExit.COMPLETE
        assert [r.champion for r in trainers.runs] == [1]

    @pytest.mark.parametrize(
        ("version", "network", "message"),
        [
            (1, [32], r"hidden_sizes \[64, 64\] -> \[32\]"),
            (1, [64, 64], "1 is lower than 2"),
            (2, [64, 64], "were not recorded"),
            (3, [64, 64], None),
        ],
    )
    def test_start_models_are_held_to_their_recipe(
        self, tmp_path: Path, version: int, network: list[int], message: str | None
    ) -> None:
        """Start models are a lineage's first champions: one of another network, or
        whose recipe the config does not follow, is refused before it is copied."""
        shipped = ModelRegistry(tmp_path / "shipped")
        ids = [
            add_sb3_model(
                shipped,
                seed=seed,
                decision_ticks=24,
                recipe=RecipeVersion(version=2, fingerprint="0" * 64),
                hyperparameters={"network": {"hidden_sizes": [64, 64]}},
            )
            for seed in range(2)
        ]
        values = config_values(recipe_version=version)
        values["difficulties"][0]["start_models"] = ids
        values["challenger"]["network"]["hidden_sizes"] = network
        out = tmp_path / "out"
        trainers = FakeTrainers()
        pipeline = ChampionPipeline(
            PipelineConfig.model_validate(values),
            out,
            trainers,
            difficulty="easy",
            shipped_models=shipped.registry_path,
        )
        if message is not None:
            with pytest.raises(PipelineStateError, match=message):
                pipeline.run()
            assert trainers.runs == []
            assert champions(out) == []
            assert not (out / "easy" / LINEAGE_FILE).exists()
            return
        assert pipeline.run() == PipelineExit.COMPLETE
        assert [m.recipe and m.recipe.version for m in champions(out)] == [2, 2, 3]

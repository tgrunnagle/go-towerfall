"""Unit tests for lineup specs and seats (issue #388, scenario 1).

Tests cover:
- The learning-rate and entropy schedules
- The specs that are refused, and the field each message names
- Who plays a seat, and that each draw depends only on what it should
- A new network in place of a starting model, and stationary seats (#427)
"""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bot.config import NetworkConfig
from bot.controls import CONTROL_DIMS
from bot.gym import SteppedVecEnv, opponents
from bot.gym.model_opponent import ModelOpponent
from bot.gym.reward import RewardConfig
from bot.models import RoomSettings, ScenarioSpec
from bot.training.champion_pipeline import load_pipeline_config
from bot.training.lineups import seats
from bot.training.lineups.seats import PoolState, SeatChooser
from bot.training.lineups.spec import (
    EntropySchedule,
    LearningRateSchedule,
    LineupSpec,
    LineupSpecError,
    Rewards,
    TeamLineup,
    TeamRewards,
    check_spec,
    lineup_label,
    load_spec,
    opponent_seats,
    plays_kill_target,
    teammate_seats,
)
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.fixed_spaces_env import FixedSpacesEnv
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.lineup_specs import fresh_spec_values, spec_values


class TestSchedules:
    """The schedules fall from the starting model's steps to the planned steps."""

    START_STEPS = 28_000_000
    PLANNED_STEPS = 70_000_000

    @pytest.mark.parametrize(
        ("steps", "learning_rate"),
        [
            (28_000_000, 3.0e-4),  # at the starting model's steps
            (20_000_000, 3.0e-4),  # before them: at most start
            (49_000_000, 1.5e-4),  # half way
            (65_800_000, 3.0e-5),  # 10% left: at the floor
            (70_000_000, 3.0e-5),  # at the planned steps: the floor, not 0
            (80_000_000, 3.0e-5),  # past them
        ],
    )
    def test_learning_rate(self, steps: int, learning_rate: float) -> None:
        schedule = LearningRateSchedule(start=3.0e-4, floor=0.1)
        assert schedule.value(
            steps, self.START_STEPS, self.PLANNED_STEPS
        ) == pytest.approx(learning_rate)

    def test_learning_rate_without_floor_reaches_zero(self) -> None:
        schedule = LearningRateSchedule(start=3.0e-4, floor=0.0)
        assert schedule.value(
            self.PLANNED_STEPS, self.START_STEPS, self.PLANNED_STEPS
        ) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("steps", "entropy"),
        [
            (28_000_000, 0.01),
            (20_000_000, 0.01),
            (49_000_000, 0.0065),
            (70_000_000, 0.003),
        ],
    )
    def test_entropy(self, steps: int, entropy: float) -> None:
        schedule = EntropySchedule(start=0.01, end=0.003)
        assert schedule.value(
            steps, self.START_STEPS, self.PLANNED_STEPS
        ) == pytest.approx(entropy)


class TestLineupSpec:
    @pytest.fixture
    def registry(self, tmp_path: Path) -> ModelRegistry:
        """ppo_gen_000 starts at 1,000 steps; ppo_gen_001 is relu; ppo_gen_002 is
        built for other observations, ppo_gen_003 for other controls."""
        registry = ModelRegistry(tmp_path / "registry")
        add_sb3_model(registry, total_timesteps=1000)
        add_sb3_model(registry)
        add_sb3_model(registry, env=FixedSpacesEnv(observation_size=100))
        # Registered with tanh by the helper; make ppo_gen_001 relu.
        import torch.nn as nn
        from stable_baselines3 import PPO

        model = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            device="cpu",
            n_steps=8,
            batch_size=8,
            policy_kwargs={"net_arch": [16], "activation_fn": nn.ReLU},
        )
        model.save(registry.registry_path / "models" / "ppo_gen_001" / "model.zip")
        add_sb3_model(registry, env=FixedSpacesEnv(action_dims=[3, 2, 2, 3, 16]))
        return registry

    @pytest.mark.parametrize(
        ("overrides", "field", "message"),
        [
            (
                {"lineups": [[["rule_based", "rule_based_varied"]]]},
                "lineups[0][0]",
                "only one of rule_based and rule_based_varied",
            ),
            (
                {"lineups": [[["rule_based", "pool"]]]},
                "lineups[0][0]",
                "pool counts as rule_based_varied",
            ),
            ({"lineups": [[]]}, "lineups[0]", "at least one seat"),
            ({"lineups": [[[]]]}, "lineups[0][0]", "at least one opponent"),
            ({"lineups": []}, "lineups", "at least 1 item"),
            ({"stop_step": 20_000}, "stop_step", "exceeds planned_steps"),
            ({"unknown": 1}, "unknown", "Extra inputs are not permitted"),
            (
                {"one_v_one_reward": {"arrows_held_reward": -0.05}},
                "one_v_one_reward.arrows_held_reward",
                "greater than or equal to 0",
            ),
            (
                {"free_for_all_reward": {"self_landing_penalty": 0.02}},
                "free_for_all_reward.self_landing_penalty",
                "less than or equal to 0",
            ),
            (
                {"team_reward": {"self_landing_penalty": float("-inf")}},
                "team_reward.self_landing_penalty",
                "finite number",
            ),
            (
                {"one_v_one_reward": {"arrows_held_cap": 0}},
                "one_v_one_reward.arrows_held_cap",
                "greater than or equal to 1",
            ),
            (
                {"team_reward": {"self_landing_radius_px": 0}},
                "team_reward.self_landing_radius_px",
                "greater than 0",
            ),
        ],
    )
    def test_invalid_files_are_refused(
        self, tmp_path: Path, overrides: dict[str, Any], field: str, message: str
    ) -> None:
        """AC1.2: what the file alone settles is refused as it loads."""
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
        with pytest.raises(LineupSpecError) as error:
            load_spec(path)
        assert field in str(error.value)
        assert message in str(error.value)

    @pytest.mark.parametrize(
        ("overrides", "field", "message"),
        [
            (
                {"map_type": "foundry", "map_types": ["default"]},
                "map_type and map_types",
                "set one of them",
            ),
            (
                {"disabled_features": ["spikes", "lava"]},
                "disabled_features",
                "'lava' is not a feature",
            ),
            (
                {"disabled_features": ["awards"]},
                "disabled_features",
                "'awards' is not a feature",
            ),
            (
                {"disabled_features": ["spikes", "spikes"]},
                "disabled_features",
                "listed more than once",
            ),
            ({"item_kinds": ["bomb"]}, "item_kinds", "needs item_drops"),
            (
                {"item_drops": True, "item_kinds": ["sword"]},
                "item_kinds",
                "'sword' is not an item kind",
            ),
            (
                {"item_drop_interval_sec": 5},
                "item_drop_interval_sec",
                "needs item_drops",
            ),
            ({"lava_delay_sec": 30}, "lava_delay_sec", "needs sudden_death"),
            (
                {"sudden_death": True, "lava_delay_sec": 61},
                "lava_delay_sec",
                "less than or equal to 60",
            ),
            ({"map_types": []}, "map_types", "at least 1 item"),
        ],
    )
    def test_room_settings_validation(
        self, tmp_path: Path, overrides: dict[str, Any], field: str, message: str
    ) -> None:
        """AC1.2: room settings that break a rule are refused, naming the field."""
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
        with pytest.raises(LineupSpecError) as error:
            load_spec(path)
        assert field in str(error.value)
        assert message in str(error.value)

    def test_room_settings(self, tmp_path: Path) -> None:
        """A spec's room settings, apart from the rest; map_type means a list of one."""
        path = tmp_path / "spec.yaml"
        path.write_text(
            yaml.safe_dump(
                spec_values(
                    map_types=["foundry", "default"],
                    item_drops=True,
                    sudden_death=True,
                    lava_delay_sec=30,
                    disabled_features=["spikes"],
                )
            ),
            encoding="utf-8",
        )
        settings = load_spec(path).spec.room_settings
        assert settings.maps == ("foundry", "default")
        assert settings.create_fields() == {
            "itemDrops": True,
            "suddenDeath": True,
            "lavaDelaySec": 30,
            "disabledFeatures": ["spikes"],
        }
        path.write_text(yaml.safe_dump(spec_values(map_type="keep")), encoding="utf-8")
        assert load_spec(path).spec.room_settings.maps == ("keep",)
        path.write_text(yaml.safe_dump(spec_values()), encoding="utf-8")
        default = load_spec(path).spec.room_settings
        assert (default.maps, default.create_fields()) == (("default",), {})

    @pytest.mark.parametrize(
        ("overrides", "field", "message"),
        [
            (
                {"scenarios": {}, "map_types": ["keep"]},
                "scenarios and map_types",
                "set one of them",
            ),
            (
                {"scenarios": {}, "map_type": "keep"},
                "scenarios and map_type",
                "set one of them",
            ),
            (
                {"scenarios": {}, "item_drops": True, "sudden_death": False},
                "scenarios and item_drops, sudden_death",
                "set one of them",
            ),
            (
                {"scenarios": {}, "disabled_features": ["spikes"]},
                "scenarios and disabled_features",
                "set one of them",
            ),
            (
                {"scenarios": {"spikes": "sometimes"}},
                "scenarios.spikes",
                "Input should be 'on', 'off' or 'either'",
            ),
            (
                {"scenarios": {"item_drops": 1}},
                "scenarios.item_drops",
                "Input should be 'on', 'off' or 'either'",
            ),
            (
                {"scenarios": {"maps": ["foundry", "lava_lake"]}},
                "maps",
                "'lava_lake' is not a map",
            ),
            (
                {"scenarios": {}, "scenario_episodes": 0},
                "scenario_episodes",
                "greater than or equal to 1",
            ),
            ({"scenario_episodes": 5}, "scenario_episodes", "needs scenarios"),
            (
                {"scenarios": {"item_drops": "off"}, "item_kinds": ["bomb"]},
                "item_kinds",
                "needs scenarios.item_drops on or either",
            ),
            (
                {"scenarios": {"sudden_death": "off"}, "lava_delay_sec": 10},
                "lava_delay_sec",
                "needs scenarios.sudden_death on or either",
            ),
            (
                {"scenarios": {}, "item_kinds": ["sword"]},
                "item_kinds",
                "'sword' is not an item kind",
            ),
        ],
    )
    def test_scenarios_validation(
        self, tmp_path: Path, overrides: dict[str, Any], field: str, message: str
    ) -> None:
        """AC1.5 (#425): scenarios with map_types (or another fixed setting it
        replaces), a switch value other than on, off or either, an unknown map,
        or scenario_episodes 0 is refused, naming the field."""
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
        with pytest.raises(LineupSpecError) as error:
            load_spec(path)
        assert field in str(error.value)
        assert message in str(error.value)

    def test_scenarios(self, tmp_path: Path) -> None:
        """A spec's scenarios block, read from YAML with bare on and off, and the
        item and lava settings that apply to its scenarios."""
        path = tmp_path / "spec.yaml"
        text = yaml.safe_dump(
            spec_values(item_kinds=["bomb", "shield"], lava_delay_sec=20)
        )
        path.write_text(
            text
            + "scenarios:\n  maps: [foundry, keep]\n  item_drops: on\n"
            + "  spikes: off\n",
            encoding="utf-8",
        )
        spec = load_spec(path).spec
        settings = spec.scenario_settings
        assert settings is not None
        assert settings.spec == ScenarioSpec(
            maps=["foundry", "keep"], item_drops="on", spikes="off"
        )
        assert settings.item_kinds == ["bomb", "shield"]
        assert settings.lava_delay_sec == 20
        assert spec.scenario_episodes == 20
        assert spec.room_settings == RoomSettings()
        path.write_text(yaml.safe_dump(spec_values()), encoding="utf-8")
        assert load_spec(path).spec.scenario_settings is None

    @pytest.mark.parametrize(
        ("decision_steps", "message"),
        [
            (0, "greater than or equal to 1"),
            (13, "decision every 52 ticks, above the 50"),
        ],
    )
    def test_decision_steps_bounds(
        self, tmp_path: Path, decision_steps: int, message: str
    ) -> None:
        """AC1.7: 0 decision steps, or a decision past 50 ticks, is refused and
        named."""
        path = tmp_path / "spec.yaml"
        path.write_text(
            yaml.safe_dump(spec_values(decision_steps=decision_steps)),
            encoding="utf-8",
        )
        with pytest.raises(LineupSpecError) as error:
            load_spec(path)
        assert "decision_steps" in str(error.value)
        assert message in str(error.value)

    def test_decision_steps_default_and_bound(self, tmp_path: Path) -> None:
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values()), encoding="utf-8")
        assert load_spec(path).spec.decision_steps == 1
        path.write_text(
            yaml.safe_dump(spec_values(decision_steps=12)), encoding="utf-8"
        )
        spec = load_spec(path).spec
        assert (spec.decision_steps, spec.decision_ticks) == (12, 48)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"lineups": [[["ppo_gen_004"]]]},
            {"extra_evaluations": [{"opponent": "ppo_gen_004"}]},
        ],
    )
    def test_model_interval_not_multiple_of_step_refused(
        self, tmp_path: Path, registry: ModelRegistry, overrides: dict[str, Any]
    ) -> None:
        """A model whose interval the rooms' 4-tick steps do not divide cannot play
        a seat or an evaluation; the refusal names the model and both values."""
        add_sb3_model(registry, decision_ticks=6)
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
        with pytest.raises(LineupSpecError) as error:
            check_spec(load_spec(path).spec, registry)
        message = str(error.value)
        assert "'ppo_gen_004'" in message
        assert "every 6 ticks" in message
        assert "4 ticks per step" in message

    @pytest.mark.parametrize(
        ("overrides", "options", "field", "message"),
        [
            (
                {"lineups": [[["ppo_gen_009"]]]},
                {},
                "lineups[0][0]",
                "'ppo_gen_009' is not in the registry",
            ),
            (
                {"init_model_id": "ppo_gen_009"},
                {},
                "init_model_id",
                "not in the registry",
            ),
            (
                {},
                {"init_model_id": "ppo_gen_009"},
                "init_model_id",
                "not in the registry",
            ),
            (
                {"extra_evaluations": [{"opponent": "ppo_gen_009"}]},
                {},
                "extra_evaluations[0].opponent",
                "not in the registry",
            ),
            (
                {"lineups": [[["ppo_gen_002"]]]},
                {},
                "lineups[0][0]",
                "observation size 100",
            ),
            (
                {"lineups": [[["pool"], ["ppo_gen_003"]]]},
                {},
                "lineups[0][1]",
                "action dims [3, 2, 2, 3, 16], the learner [3, 2, 2, 2, 3, 16]",
            ),
            ({"stop_step": 1000}, {}, "stop_step", "above the 1,000 steps"),
            ({}, {"stop_after": 0}, "stop_step", "above the 1,000 steps"),
            ({}, {"stop_after": 9001}, "stop_step", "at most planned_steps"),
        ],
    )
    def test_invalid_specs_are_refused(
        self,
        tmp_path: Path,
        registry: ModelRegistry,
        overrides: dict[str, Any],
        options: dict[str, Any],
        field: str,
        message: str,
    ) -> None:
        """AC1.2: a spec that does not fit the run's registry is refused."""
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
        spec = load_spec(path).spec
        with pytest.raises(LineupSpecError) as error:
            check_spec(spec, registry, **options)
        assert str(error.value).startswith(field)
        assert message in str(error.value)

    def test_valid_spec_passes(self, tmp_path: Path, registry: ModelRegistry) -> None:
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values()), encoding="utf-8")
        loaded = load_spec(path)
        start = check_spec(loaded.spec, registry)
        assert start is not None
        assert start.model_id == "ppo_gen_000"
        assert loaded.name == "spec"
        assert len(loaded.sha256) == 64

    def _write(self, tmp_path: Path, values: dict[str, Any]) -> Path:
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(values), encoding="utf-8")
        return path

    @pytest.mark.parametrize(
        ("values", "field", "message"),
        [
            (
                spec_values(network={"hidden_sizes": [64, 64]}),
                "network",
                "refused together with init_model_id",
            ),
            (
                fresh_spec_values(lineups=[[["rule_based"]], [["latest"]]]),
                "lineups[1][0]",
                "latest needs init_model_id",
            ),
            (
                fresh_spec_values(extra_evaluations=[{"opponent": "latest"}]),
                "extra_evaluations[0].opponent",
                "latest needs init_model_id",
            ),
            (
                fresh_spec_values(network=None),
                "network",
                "required without init_model_id",
            ),
            (
                fresh_spec_values(network={"hidden_sizes": [64], "activation": "gelu"}),
                "network.activation",
                "Input should be",
            ),
        ],
    )
    def test_new_network_refusals(
        self, tmp_path: Path, values: dict[str, Any], field: str, message: str
    ) -> None:
        """AC1.1: a spec with init_model_id and network, or latest without
        init_model_id, or neither, is refused naming the field."""
        with pytest.raises(LineupSpecError) as error:
            load_spec(self._write(tmp_path, values))
        assert field in str(error.value)
        assert message in str(error.value)

    def test_new_network(self, tmp_path: Path) -> None:
        """AC1.1: a spec without init_model_id takes a network, and checks its
        models against the current observation, from step 0."""
        spec = load_spec(self._write(tmp_path, fresh_spec_values())).spec
        assert spec.init_model_id is None
        assert spec.network is not None
        assert spec.network.hidden_sizes == [64, 64]
        assert spec.network.activation == "tanh"
        registry = ModelRegistry(tmp_path / "registry")
        assert check_spec(spec, registry) is None
        # From step 0: --stop-after counts from there.
        assert check_spec(spec, registry, stop_after=500) is None
        with pytest.raises(LineupSpecError, match="above the 0 steps of a new network"):
            check_spec(spec, registry, stop_after=0)
        # --init-model-id cannot stand in for a spec's new network.
        add_sb3_model(registry)
        with pytest.raises(LineupSpecError, match="^network: refused together"):
            check_spec(spec, registry, init_model_id="ppo_gen_000")

        # A model it names must read the learner's observation.
        add_sb3_model(registry, env=FixedSpacesEnv(observation_size=100))
        named = load_spec(
            self._write(
                tmp_path,
                fresh_spec_values(lineups=[[["ppo_gen_000"]], [["ppo_gen_001"]]]),
            )
        ).spec
        with pytest.raises(LineupSpecError, match=r"^lineups\[1\]\[0\]: .*observation"):
            check_spec(named, registry)

    @pytest.mark.parametrize(
        "network",
        [
            {"hidden_sizes": [16], "activation": "relu"},
            {"kind": "slots", "hidden_sizes": [16], "activation": "relu"},
        ],
    )
    def test_networks_may_differ(
        self, tmp_path: Path, registry: ModelRegistry, network: dict[str, Any]
    ) -> None:
        """A run may mix kinds and activations: a learner of another network plays
        tanh and relu models, in a seat and in an evaluation."""
        models = ["ppo_gen_000", "ppo_gen_001"]
        for values in (
            fresh_spec_values(network=network, lineups=[[models]]),
            spec_values(
                lineups=[[models], self.TEAM_LINEUP],
                extra_evaluations=[
                    {
                        "opponent": "ppo_gen_001",
                        "num_opponents": 2,
                        "teammate": "ppo_gen_001",
                    }
                ],
            ),
        ):
            check_spec(load_spec(self._write(tmp_path, values)).spec, registry)

    def test_network_base_spec(self) -> None:
        """AC2.1 of #507: config/network_base.yaml is champion 0's run of
        config/mechanics.yaml with a new 256 x 256 tanh network, but for its gate, its
        recipe and how often it saves, and trains 20,000,000 decisions."""
        config = Path(__file__).resolve().parents[3] / "config"
        spec = load_spec(config / "network_base.yaml").spec
        assert spec.init_model_id is None
        assert spec.network == NetworkConfig(hidden_sizes=[256, 256], activation="tanh")
        assert spec.decision_ticks == 12
        assert (spec.ppo.gamma, spec.ppo.gae_lambda) == (0.995, 0.975)
        assert spec.learning_rate.start == 3.0e-4
        assert spec.planned_steps == spec.stop_step == 20_000_000
        assert spec.gate is None

        champion_0 = load_pipeline_config(config / "mechanics.yaml").challenger_spec(
            "hard", 0, [], 0
        )
        differs = {
            name
            for name in LineupSpec.model_fields
            if getattr(spec, name) != getattr(champion_0, name)
        }
        # The run seed counts the difficulty, as config/pipeline.yaml says.
        assert differs == {"gate", "recipe", "seed", "snapshot_interval"}

    def test_stationary_seat(self, tmp_path: Path) -> None:
        """AC1.2: a stationary seat sends no events; [stationary, rule_based] is a
        valid seat, and [rule_based, rule_based_varied] is still refused."""
        spec = load_spec(
            self._write(
                tmp_path,
                spec_values(
                    lineups=[[["stationary", "rule_based"]], [["stationary"]]],
                    extra_evaluations=[],
                ),
            )
        ).spec
        # stationary names no registry model.
        assert spec.named_models() == [("init_model_id", "ppo_gen_000")]
        with pytest.raises(LineupSpecError, match="only one of rule_based"):
            load_spec(
                self._write(
                    tmp_path,
                    spec_values(lineups=[[["rule_based", "rule_based_varied"]]]),
                )
            )

        # The seat's name is the one ModelOpponent sends nothing for.
        assert seats.STATIONARY == opponents.STATIONARY == "stationary"
        seat = SeatChooser(
            ["stationary", "rule_based"], seed=0, worker=0, seat=0, pool=PoolState()
        )
        assert {seat(0, episode) for episode in range(40)} == {"stationary", None}

        # The opponent sends nothing in an episode that drew it, and never asks
        # for a policy.
        def no_policy(model_id: str) -> Any:
            raise AssertionError(f"loaded {model_id}")

        server = FakeTrainingServer()
        opponent = ModelOpponent(no_policy, lambda env, episode: "stationary")
        env = SteppedVecEnv(
            num_envs=2,
            http_url="http://fake",
            transport=server.transport,
            opponent=opponent,
        )
        env.reset()
        for _ in range(5):
            env.step(np.zeros((2, len(CONTROL_DIMS)), dtype=np.int64))
            for room in range(2):
                entry = server.step_requests()[-1]["rooms"][room]
                assert entry.get("actions", {}).get(env.opponent_id(room), []) == []
        env.close()

    TEAM_LINEUP = {"teammates": [["latest"]], "opponents": [["pool"], ["rule_based"]]}

    def test_team_lineup_loads(self, tmp_path: Path, registry: ModelRegistry) -> None:
        """AC3.1: a team lineup loads beside lists of seats; its teammate seat
        counts for latest, the pool and the models the spec names, and its
        reward is team_reward."""
        spec = load_spec(
            self._write(
                tmp_path,
                spec_values(
                    lineups=[
                        [["rule_based"]],
                        {
                            "teammates": [["ppo_gen_000", "rule_based_varied"]],
                            "opponents": [["pool"], ["rule_based"]],
                        },
                    ],
                    extra_evaluations=[],
                ),
            )
        ).spec
        team = spec.lineups[1]
        assert isinstance(team, TeamLineup)
        assert team.teammates == [["ppo_gen_000", "rule_based_varied"]]
        assert team.opponents == [["pool"], ["rule_based"]]
        assert opponent_seats(team) == [["pool"], ["rule_based"]]
        assert teammate_seats(team) == [["ppo_gen_000", "rule_based_varied"]]
        assert teammate_seats(spec.lineups[0]) == []
        assert spec.named_models() == [
            ("init_model_id", "ppo_gen_000"),
            ("lineups[1].teammates[0]", "ppo_gen_000"),
        ]
        assert spec.uses_pool()
        assert not spec.uses_latest()
        assert lineup_label(team) == (
            "2v2: pool + rule_based with ppo_gen_000/rule_based_varied"
        )
        assert lineup_label(spec.lineups[0]) == "rule_based"
        assert spec.team_reward.teammate_kill_reward == 0.25
        assert {
            **spec.team_reward.model_dump(),
            "teammate_kill_reward": 0.0,
        } == spec.one_v_one_reward.model_dump()
        check_spec(spec, registry)

        only_team_latest = load_spec(
            self._write(
                tmp_path,
                spec_values(lineups=[[["rule_based"]], self.TEAM_LINEUP]),
            )
        ).spec
        assert only_team_latest.uses_latest()

    def test_existing_specs_load_unchanged(self, tmp_path: Path) -> None:
        """AC3.1: lists of seats load as they did, to the same lists."""
        for values in (spec_values(), fresh_spec_values()):
            spec = load_spec(self._write(tmp_path, values)).spec
            assert spec.lineups == values["lineups"]
            assert all(isinstance(lineup, list) for lineup in spec.lineups)
            assert spec.team_reward == TeamRewards()
            assert spec.team_reward.model_dump() == {
                **Rewards().model_dump(),
                "teammate_kill_reward": 0.25,
            }

    def test_item_and_arrow_rewards_reach_the_rooms_reward(
        self, tmp_path: Path
    ) -> None:
        """#461, #506: a spec's item and arrow settings are `RewardConfig`'s, in any room kind."""
        settings = {
            "item_pickup_reward": 0.1,
            "arrows_held_reward": 0.05,
            "arrows_held_cap": 3,
            "self_landing_penalty": -0.02,
            "self_landing_radius_px": 40.0,
        }
        spec = load_spec(
            self._write(
                tmp_path,
                spec_values(free_for_all_reward=settings, team_reward=settings),
            )
        ).spec
        assert RewardConfig(**spec.one_v_one_reward.model_dump()) == RewardConfig()
        assert RewardConfig(**spec.free_for_all_reward.model_dump()) == RewardConfig(
            **settings
        )
        assert RewardConfig(**spec.team_reward.model_dump()) == RewardConfig(
            **settings, teammate_kill_reward=0.25
        )

    def test_partial_team_reward_keeps_the_teammate_kill_default(
        self, tmp_path: Path
    ) -> None:
        """A team_reward that sets other fields keeps teammate_kill_reward 0.25;
        one that sets it keeps the value given."""
        spec = load_spec(
            self._write(tmp_path, spec_values(team_reward={"kill_reward": 2.0}))
        ).spec
        assert (
            spec.team_reward.kill_reward,
            spec.team_reward.teammate_kill_reward,
        ) == (
            2.0,
            0.25,
        )
        spec = load_spec(
            self._write(tmp_path, spec_values(team_reward={"teammate_kill_reward": 0}))
        ).spec
        assert spec.team_reward.teammate_kill_reward == 0.0

    @pytest.mark.parametrize(
        ("lineup", "message"),
        [
            (
                {"opponents": [["pool"], ["rule_based"]]},
                "lineups[1]: a team lineup is 2v2: it needs 1 teammate seat and 2 "
                "opponent seats, got 0 and 2",
            ),
            (
                {
                    "teammates": [["latest"], ["pool"]],
                    "opponents": [["pool"], ["rule_based"]],
                },
                "got 2 and 2",
            ),
            (
                {"teammates": [["latest"]], "opponents": [["pool"]]},
                "got 1 and 1",
            ),
            (
                {"teammates": [["latest"]], "opponents": [["pool"], []]},
                "lineups[1].opponents[1]: a seat needs at least one opponent",
            ),
            (
                {
                    "teammates": [["rule_based", "pool"]],
                    "opponents": [["pool"], ["rule_based"]],
                },
                "lineups[1].teammates[0]: a seat can hold only one of",
            ),
            (
                {
                    "teamates": [["latest"]],
                    "opponents": [["pool"], ["rule_based"]],
                },
                "lineups.1.team.teamates",
            ),
            ({"teammates": [["latest"]]}, "lineups.1.team.opponents"),
        ],
    )
    def test_team_lineup_refusals(
        self, tmp_path: Path, lineup: dict[str, Any], message: str
    ) -> None:
        """AC3.2: a team lineup that is not 2v2, or has a misspelt key, is refused
        naming the lineup."""
        with pytest.raises(LineupSpecError) as error:
            load_spec(
                self._write(tmp_path, spec_values(lineups=[[["latest"]], lineup]))
            )
        assert message in str(error.value)

    KILL_TARGET_LINEUP = {"seats": [["latest"], ["pool"]], "kill_target": True}

    def test_kill_target_lineup(self, tmp_path: Path) -> None:
        """A lineup of seats written as a mapping plays to the spec's kill target if
        it says so; its label names the format, and its seats count as any do."""
        spec = load_spec(
            self._write(
                tmp_path,
                spec_values(
                    kill_target={},
                    lineups=[
                        self.KILL_TARGET_LINEUP,
                        {"seats": [["ppo_gen_000"]]},
                        [["rule_based"]],
                    ],
                    extra_evaluations=[],
                ),
            )
        ).spec
        assert [plays_kill_target(lineup) for lineup in spec.lineups] == [
            True,
            False,
            False,
        ]
        assert spec.lineup_labels() == [
            "first to 5: latest + pool",
            "ppo_gen_000",
            "rule_based",
        ]
        assert [opponent_seats(lineup) for lineup in spec.lineups] == [
            [["latest"], ["pool"]],
            [["ppo_gen_000"]],
            [["rule_based"]],
        ]
        assert spec.uses_latest() and spec.uses_pool()
        assert ("lineups[1].seats[0]", "ppo_gen_000") in spec.named_models()

        target = spec.kill_target
        assert target is not None
        assert (target.kills, target.max_episode_steps) == (5, 1_500)
        assert RewardConfig(**target.reward.model_dump()) == RewardConfig(
            kill_reward=1.0,
            death_penalty=-1.0,
            win_reward=1.0,
            timestep_penalty=-0.001,
        )
        partial = LineupSpec.model_validate(
            spec_values(kill_target={"reward": {"kill_reward": 0.5}})
        )
        assert partial.kill_target is not None
        assert partial.kill_target.reward.win_reward == 1.0

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            pytest.param(
                {"scenarios": {"sudden_death": "on"}},
                "scenarios.sudden_death: on, but lineups[1] plays to a kill target",
                id="scenarios-sudden-death",
            ),
            pytest.param(
                {"sudden_death": True},
                "sudden_death: on, but lineups[1] plays to a kill target",
                id="fixed-sudden-death",
            ),
            pytest.param(
                {
                    "lineups": [
                        [["latest"]],
                        {
                            "teammates": [["latest"]],
                            "opponents": [["pool"], ["rule_based"]],
                            "kill_target": True,
                        },
                    ]
                },
                "kill_target: a 2v2 lineup cannot play to a kill target",
                id="team",
            ),
            pytest.param(
                {"lineups": [{"seat": [["latest"]], "kill_target": True}]},
                "seats: missing; a kill-target lineup is {seats: [seat, ...]",
                id="misspelt-seats",
            ),
            pytest.param(
                {"kill_target": None},
                "lineups[1].kill_target: needs the spec's kill_target block",
                id="no-block",
            ),
            pytest.param(
                {"kill_target": {"kills": 0}}, "kill_target.kills", id="no-kills"
            ),
        ],
    )
    def test_kill_target_refusals(
        self, tmp_path: Path, overrides: dict[str, Any], message: str
    ) -> None:
        """AC2.3: each is refused, naming the field."""
        values = spec_values(
            **{
                "kill_target": {"kills": 5},
                "lineups": [[["latest"]], self.KILL_TARGET_LINEUP],
                **overrides,
            }
        )
        with pytest.raises(LineupSpecError) as error:
            load_spec(self._write(tmp_path, values))
        assert message in str(error.value)

    def test_kill_target_scenarios_have_no_sudden_death(self) -> None:
        """The kill-target rooms' scenarios are the spec's with sudden death off and
        no lava delay, which would be refused; the other rooms keep both."""
        spec = LineupSpec.model_validate(
            spec_values(
                kill_target={},
                lineups=[self.KILL_TARGET_LINEUP, [["latest"]]],
                scenarios={"maps": ["default"], "item_drops": "on"},
                lava_delay_sec=5,
                item_drop_interval_sec=3,
            )
        )
        rooms, target_rooms = spec.scenario_settings, spec.kill_target_scenario_settings
        assert rooms is not None and target_rooms is not None
        assert (rooms.spec.sudden_death, rooms.lava_delay_sec) == ("either", 5)
        assert (target_rooms.spec.sudden_death, target_rooms.lava_delay_sec) == (
            "off",
            None,
        )
        assert target_rooms.item_drop_interval_sec == 3
        assert target_rooms.spec.maps == ["default"]

    def test_team_latest_needs_init_model_id(self, tmp_path: Path) -> None:
        with pytest.raises(LineupSpecError, match=r"lineups\[1\]\.teammates\[0\]"):
            load_spec(
                self._write(
                    tmp_path,
                    fresh_spec_values(lineups=[[["rule_based"]], self.TEAM_LINEUP]),
                )
            )

    def test_team_evaluation(self, tmp_path: Path, registry: ModelRegistry) -> None:
        """AC4.1: an extra evaluation with a teammate loads with num_opponents 2,
        and is refused with 1, naming the evaluation; its teammate model is
        checked as an opponent's is."""
        extra = {"opponent": "rule_based", "num_opponents": 2, "teammate": "latest"}
        spec = load_spec(
            self._write(tmp_path, spec_values(extra_evaluations=[extra]))
        ).spec
        assert spec.extra_evaluations[0].teammate == "latest"
        # A keyword teammate names no model.
        assert all("teammate" not in f for f, _ in spec.named_models())

        with pytest.raises(LineupSpecError) as error:
            load_spec(
                self._write(
                    tmp_path,
                    spec_values(extra_evaluations=[{**extra, "num_opponents": 1}]),
                )
            )
        assert "extra_evaluations[0]: teammate makes its rooms 2v2" in str(error.value)
        assert "num_opponents 2, got 1" in str(error.value)

        with pytest.raises(LineupSpecError, match=r"extra_evaluations\[0\]\.teammate"):
            load_spec(
                self._write(tmp_path, fresh_spec_values(extra_evaluations=[extra]))
            )


class TestSeat:
    def test_draw_proportions_and_determinism(self) -> None:
        """AC1.3: a seat draws each name in proportion; draws depend on their inputs."""
        pool = PoolState(["ppo_gen_000", "ppo_gen_001", "ppo_gen_002"], "ppo_gen_002")
        seat = SeatChooser(
            ["ppo_gen_001", "ppo_gen_001", "rule_based_varied"],
            seed=1,
            worker=0,
            seat=0,
            pool=pool,
        )
        draws = Counter(
            seat(env, episode) for env in range(10) for episode in range(1000)
        )
        assert set(draws) == {"ppo_gen_001", None}
        assert draws["ppo_gen_001"] / 10_000 == pytest.approx(2 / 3, abs=0.02)

        def pool_seat(index: int, worker: int = 0, seed: int = 1) -> SeatChooser:
            return SeatChooser(
                ["pool"], seed=seed, worker=worker, seat=index, pool=pool
            )

        first, second = pool_seat(0), pool_seat(1)
        starts = [(env, episode) for env in range(4) for episode in range(500)]
        a = [first(*start) for start in starts]
        # Another chooser with the same inputs draws the same, whatever came before.
        assert [pool_seat(0)(*start) for start in reversed(starts)] == a[::-1]
        # Two pool seats of one room draw independently: they agree about as often
        # as two independent draws from the pool's shares would.
        b = [second(*start) for start in starts]
        agree = np.mean([x == y for x, y in zip(a, b, strict=True)])
        # latest 0.5, two earlier 0.15 each, rule-based 0.2.
        expected = 0.5**2 + 2 * 0.15**2 + 0.2**2
        assert agree == pytest.approx(expected, abs=0.05)
        assert a != [pool_seat(0, worker=1)(*start) for start in starts]
        assert a != [pool_seat(0, seed=2)(*start) for start in starts]
        shares = Counter(a)
        assert shares[None] / len(a) == pytest.approx(0.2, abs=0.03)
        assert shares["ppo_gen_002"] / len(a) == pytest.approx(0.5, abs=0.03)

        # The pool's draws change only with the snapshots registered.
        pool.model_ids.append("ppo_gen_003")
        pool.latest = "ppo_gen_003"
        after = [first(*start) for start in starts]
        assert "ppo_gen_003" in after and "ppo_gen_002" in after
        assert [x is None for x in after] == [x is None for x in a]

    def test_latest_is_the_pool_states_latest(self) -> None:
        pool = PoolState(["ppo_gen_000"], "ppo_gen_000")
        seat = SeatChooser(["latest"], seed=0, worker=0, seat=0, pool=pool)
        assert seat(0, 0) == "ppo_gen_000"
        pool.latest = "ppo_gen_004"
        assert seat(0, 0) == "ppo_gen_004"

    def test_empty_pool_plays_the_rule_based_bot(self) -> None:
        seat = SeatChooser(["pool"], seed=0, worker=0, seat=0, pool=PoolState())
        assert {seat(0, episode) for episode in range(20)} == {None}


class TestSeatChooser:
    def test_teammate_seat_draws_independently(self) -> None:
        """AC3.4: the teammate seat, drawn as the seat after the two opponent
        seats, draws apart from an opponent seat listing the same entries, and
        the same seed draws the same."""
        names = ["ppo_gen_000", "ppo_gen_001", "rule_based"]
        pool = PoolState(["ppo_gen_000", "ppo_gen_001"], "ppo_gen_001")

        def chooser(seat: int, seed: int = 5) -> SeatChooser:
            return SeatChooser(names, seed=seed, worker=1, seat=seat, pool=pool)

        starts = [(env, episode) for env in range(8) for episode in range(300)]
        opponent = [chooser(0)(*start) for start in starts]
        teammate = [chooser(2)(*start) for start in starts]
        assert [chooser(2)(*start) for start in starts] == teammate
        assert teammate != [chooser(2, seed=6)(*start) for start in starts]
        agree = np.mean([a == b for a, b in zip(opponent, teammate, strict=True)])
        assert agree == pytest.approx(1 / 3, abs=0.05)
        assert Counter(teammate)[None] / len(starts) == pytest.approx(1 / 3, abs=0.05)

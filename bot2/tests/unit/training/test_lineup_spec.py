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

from bot.controls import CONTROL_DIMS
from bot.gym import SteppedVecEnv, opponents
from bot.gym.model_opponent import ModelOpponent
from bot.models import RoomSettings, ScenarioSpec
from bot.training.lineups import seats
from bot.training.lineups.seats import PoolState, SeatChooser
from bot.training.lineups.spec import (
    EntropySchedule,
    LearningRateSchedule,
    LineupSpecError,
    check_spec,
    load_spec,
)
from bot.training.opponent_pool import FrozenPolicies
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
            check_spec(load_spec(path).spec, registry, FrozenPolicies(registry, "cpu"))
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
            (
                {"lineups": [[["latest"], ["ppo_gen_001", "rule_based"]]]},
                {},
                "lineups[0][1]",
                "activation ReLU, the learner Tanh",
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
            check_spec(spec, registry, FrozenPolicies(registry, "cpu"), **options)
        assert str(error.value).startswith(field)
        assert message in str(error.value)

    def test_valid_spec_passes(self, tmp_path: Path, registry: ModelRegistry) -> None:
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(spec_values()), encoding="utf-8")
        loaded = load_spec(path)
        start = check_spec(loaded.spec, registry, FrozenPolicies(registry, "cpu"))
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
        models against the current observation and the network's activation,
        from step 0."""
        spec = load_spec(self._write(tmp_path, fresh_spec_values())).spec
        assert spec.init_model_id is None
        assert spec.network is not None
        assert spec.network.hidden_sizes == [64, 64]
        assert spec.network.activation == "tanh"
        registry = ModelRegistry(tmp_path / "registry")
        policies = FrozenPolicies(registry, "cpu")
        assert check_spec(spec, registry, policies) is None
        # From step 0: --stop-after counts from there.
        assert check_spec(spec, registry, policies, stop_after=500) is None
        with pytest.raises(LineupSpecError, match="above the 0 steps of a new network"):
            check_spec(spec, registry, policies, stop_after=0)
        # --init-model-id cannot stand in for a spec's new network.
        add_sb3_model(registry)
        with pytest.raises(LineupSpecError, match="^network: refused together"):
            check_spec(spec, registry, policies, init_model_id="ppo_gen_000")

        # A model it names must fit the network: tanh, and the observation.
        add_sb3_model(registry, env=FixedSpacesEnv(observation_size=100))
        named = load_spec(
            self._write(
                tmp_path,
                fresh_spec_values(lineups=[[["ppo_gen_000"]], [["ppo_gen_001"]]]),
            )
        ).spec
        with pytest.raises(LineupSpecError, match=r"^lineups\[1\]\[0\]: .*observation"):
            check_spec(named, registry, policies)
        relu = load_spec(
            self._write(
                tmp_path,
                fresh_spec_values(
                    network={"hidden_sizes": [16], "activation": "relu"},
                    lineups=[[["ppo_gen_000"]]],
                ),
            )
        ).spec
        with pytest.raises(LineupSpecError, match="activation Tanh, the learner ReLU"):
            check_spec(relu, registry, policies)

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

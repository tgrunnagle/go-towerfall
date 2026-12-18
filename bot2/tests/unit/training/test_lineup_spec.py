"""Unit tests for lineup specs and seats (issue #388, scenario 1).

Tests cover:
- The two phase specs, against the script that made ppo_gen_002
- The specs that are refused, and the field each message names
- Who plays a seat, and that each draw depends only on what it should
"""

import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import yaml

from bot.training.lineups.seats import PoolState, SeatChooser
from bot.training.lineups.spec import LineupSpecError, check_spec, load_spec
from bot.training.opponent_pool import FrozenPolicies
from bot.training.registry import ModelRegistry
from tests.unit.fixed_spaces_env import FixedSpacesEnv
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.lineup_specs import spec_values

_BOT2 = Path(__file__).resolve().parents[3]
_SPECS = _BOT2 / "config" / "lineups"


def _import_script() -> Any:
    """scripts/train_free_for_all.py, imported as its own test does."""
    path = _BOT2 / "scripts" / "train_free_for_all.py"
    spec = importlib.util.spec_from_file_location("train_free_for_all", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # It limits the threads of the process's BLAS, which is not for the other tests.
    with mock.patch.dict(os.environ):
        spec.loader.exec_module(module)
    return module


class TestLineupSpec:
    @pytest.mark.parametrize("phase", [1, 2])
    def test_phase_specs_match_the_script(self, phase: int) -> None:
        """AC1.1: the phase specs equal PHASES and the script's constants."""
        script = _import_script()
        expected = script.PHASES[phase]
        spec = load_spec(_SPECS / f"ppo_gen_002_phase{phase}.yaml").spec

        def as_spec(lineup: tuple[tuple[str, ...], ...]) -> list[list[str]]:
            return [
                ["latest" if name == script.SELF else name for name in seat]
                for seat in lineup
            ]

        assert spec.lineups == [as_spec(lineup) for lineup in expected.lineups]
        assert spec.planned_steps == expected.planned_steps
        assert spec.stop_step == expected.stop_at
        assert spec.seed == expected.seed
        assert spec.init_model_id == script.GEN_1
        assert spec.rooms_per_worker == script.ROOMS_PER_WORKER
        assert spec.max_episode_steps == script.MAX_EPISODE_STEPS
        assert spec.snapshot_interval == script.SELF_EXPORT_INTERVAL
        assert spec.checkpoint_interval == script.CHECKPOINT_INTERVAL
        assert spec.learning_rate.start == script.LEARNING_RATE
        assert spec.learning_rate.floor == script.LEARNING_RATE_FLOOR
        assert spec.entropy.start == script.ENTROPY_START
        assert spec.entropy.end == script.ENTROPY_END
        assert spec.ppo.overrides() == {
            "n_steps": script.N_STEPS,
            "batch_size": script.BATCH_SIZE,
        }
        assert spec.free_for_all_reward.kill_reward == script.FREE_FOR_ALL_KILL_REWARD
        assert spec.free_for_all_reward.win_reward == script.FREE_FOR_ALL_WIN_REWARD
        assert (
            spec.one_v_one_reward.model_dump()
            == spec.one_v_one_reward.__class__().model_dump()
        )

        # The schedules compute what the script's do, from ppo_gen_001's steps.
        start = 28_767_360
        for steps in (start, 40_000_000, expected.planned_steps - 1):
            left = min(
                1.0, (expected.planned_steps - steps) / (expected.planned_steps - start)
            )
            assert spec.learning_rate.value(
                steps, start, spec.planned_steps
            ) == pytest.approx(
                script.LEARNING_RATE * max(left, script.LEARNING_RATE_FLOOR)
            )
            assert spec.entropy.value(
                steps, start, spec.planned_steps
            ) == pytest.approx(
                script.ENTROPY_END + (script.ENTROPY_START - script.ENTROPY_END) * left
            )

    def test_phase_specs_fit_the_pretrained_registry(self) -> None:
        """Both specs name models of bot2/pretrained/ that fit ppo_gen_001."""
        registry = ModelRegistry(_BOT2 / "pretrained")
        policies = FrozenPolicies(registry, "cpu")
        for phase in (1, 2):
            spec = load_spec(_SPECS / f"ppo_gen_002_phase{phase}.yaml").spec
            start = check_spec(spec, registry, policies)
            assert start.model_id == "ppo_gen_001"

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
        assert start.model_id == "ppo_gen_000"
        assert loaded.name == "spec"
        assert len(loaded.sha256) == 64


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

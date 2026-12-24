"""Unit tests for the hiding test (#503): what each side sees, the difference from
the baseline and its interval, the item counts and the seeds."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3.common.policies import BasePolicy

from bot.controls import CONTROL_DIMS
from bot.gym import SteppedVecEnv
from bot.gym import model_opponent as model_opponent_module
from bot.gym.model_opponent import ModelOpponent
from bot.models.scenarios import MAP_TYPES
from bot.observation.egocentric import EgocentricObservationBuilder
from bot.observation.input_groups import INPUT_GROUPS, feature_mask
from bot.training.hiding_test import (
    GroupResult,
    GroupRow,
    HidingTest,
    HidingTestConfig,
    HidingTestModel,
    load_hiding_test_model,
    select_groups,
)
from bot.training.registry import ModelRegistry
from tests.unit.bot_states import bot_state
from tests.unit.fake_training_server import (
    START_SIM_TIME_MS,
    FakeTrainingServer,
    item_state,
    tile_state,
)
from tests.unit.registry_models import add_sb3_model


class IdlePolicy:
    """Always lets everything go, and records every observation it receives."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        self.seen.append(np.array(observation))
        actions = np.zeros((len(observation), len(CONTROL_DIMS)), dtype=np.int64)
        return actions, None


def _full_room(server: FakeTrainingServer, room: int) -> None:
    """Something in a room for every input group to hide."""
    server.extra_objects[room] = {
        "item-1": item_state("item-1", "bomb", 300.0, 300.0),
        "arrow-1": {
            "id": "arrow-1",
            "objectType": "arrow",
            "x": 400.0,
            "y": 200.0,
            "dx": 100.0,
            "dy": 0.0,
            "dir": 0.5,
            "ag": False,
            "own": "nobody",
            "kind": "ghost",
        },
    }
    server.reset_objects[room] = {
        f"spikes-{i}": tile_state(f"spikes-{i}", "spikes", x, 320.0)
        for i, x in enumerate((200.0, 600.0))
    }
    server.result_fields[room] = {
        "lava": {
            "startMs": START_SIM_TIME_MS - 1_000,
            "endMs": START_SIM_TIME_MS + 20_000,
            "fromY": 640.0,
            "toY": -40.0,
        },
        "roomEffects": {"lowgravity": START_SIM_TIME_MS + 5_000},
    }


def _model(policy: IdlePolicy, copy: IdlePolicy | None = None) -> HidingTestModel:
    opponent = copy or IdlePolicy()
    return HidingTestModel(
        "ppo_gen_000",
        policy,
        1,
        lambda: ModelOpponent(lambda _: opponent, lambda _env, _episode: "copy"),
    )


def _test(
    server: FakeTrainingServer,
    model: HidingTestModel,
    config: HidingTestConfig,
    env: type[SteppedVecEnv] = SteppedVecEnv,
) -> HidingTest:
    return HidingTest(
        config,
        server.layouts,
        model,
        "http://fake",
        lambda **kwargs: env(transport=server.transport, **kwargs),
    )


def _result(group: str, wins: int, decisive: int) -> GroupResult:
    return GroupResult(
        group, wins, decisive - wins, 0, (0.0, 1.0), 1.0, 0.0, 0.0, 0.0, 0.0
    )


class TestHidingTest:
    @pytest.mark.parametrize("group", [g for g in INPUT_GROUPS if g != "nothing"])
    def test_only_the_tested_model_is_blind(
        self, group: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.3: in one match, the tested policy receives zeros in the hidden group
        and unchanged values elsewhere, while its copy receives every value."""
        server = FakeTrainingServer()
        server.layouts = {"default": server.layouts["default"]}
        _full_room(server, 0)
        env_gave: list[np.ndarray] = []
        copy_built: list[np.ndarray] = []

        class RecordingEnv(SteppedVecEnv):
            def reset(self) -> Any:
                observations = super().reset()
                env_gave.append(np.array(observations))
                return observations

            def step_wait(self) -> Any:
                result = super().step_wait()
                env_gave.append(np.array(result[0]))
                return result

        class RecordingBuilder(EgocentricObservationBuilder):
            def build(self, *args: Any, **kwargs: Any) -> Any:
                observation = super().build(*args, **kwargs)
                copy_built.append(np.array(observation))
                return observation

        monkeypatch.setattr(
            model_opponent_module, "EgocentricObservationBuilder", RecordingBuilder
        )
        tested, copy = IdlePolicy(), IdlePolicy()
        config = HidingTestConfig(episodes=1, max_episode_steps=5)

        _test(server, _model(tested, copy), config, RecordingEnv).play_group(group)

        hidden = feature_mask(INPUT_GROUPS[group])
        assert len(tested.seen) == 5
        # The last observation the env gave is that of the match after this one.
        for seen, full in zip(tested.seen, env_gave[:-1], strict=True):
            assert np.any(full[:, hidden])
            assert not np.any(seen[:, hidden])
            np.testing.assert_array_equal(seen[:, ~hidden], full[:, ~hidden])
        assert len(copy.seen) == 5
        for seen, full in zip(copy.seen, copy_built, strict=True):
            assert np.any(seen[:, hidden])
            np.testing.assert_array_equal(seen[0], full)

    @pytest.mark.parametrize(
        ("hidden", "nothing", "difference", "interval"),
        [
            # Newcombe (1998), table II, method 10: examples (a) and (b)
            ((56, 70), (48, 80), 0.2, (0.0524, 0.3339)),
            ((9, 10), (3, 10), 0.6, (0.1705, 0.8090)),
            # No decided match: a rate of 0 with the Wilson interval (0, 1), against
            # 0.5 with (0.2366, 0.7634), so 0.2634 to each side of it:
            # -0.5 - 0.2634 and -0.5 + sqrt(1 + 0.2634^2)
            ((0, 0), (5, 10), -0.5, (-0.7634, 0.5341)),
        ],
    )
    def test_difference_interval(
        self,
        hidden: tuple[int, int],
        nothing: tuple[int, int],
        difference: float,
        interval: tuple[float, float],
    ) -> None:
        """AC1.6: the difference and its interval match hand-computed values."""
        row = GroupRow.compare(_result("items", *hidden), _result("nothing", *nothing))
        assert row.difference == pytest.approx(difference)
        assert row.difference_interval == pytest.approx(interval, abs=1e-4)

    def test_the_baseline_has_no_difference(self) -> None:
        baseline = _result("nothing", 5, 10)
        row = GroupRow.compare(baseline, baseline)
        assert (row.difference, row.difference_interval) == (None, None)

    def test_only_counted_matches_count_for_the_item_shares(self) -> None:
        """A room that has played its share plays on until the others have; its
        decisions then, here without an item, are not counted."""
        server = FakeTrainingServer()
        server.layouts = {"default": server.layouts["default"]}
        # Room 0 holds an item, and its match ends on its first step. Room 1 has
        # none and plays four steps.
        server.extra_objects[0] = {"i": item_state("i", "bomb", 300.0, 300.0)}
        server.agent_state = {"itm": "bomb"}
        server.kill_opponent(0)
        config = HidingTestConfig(episodes=2, num_envs=2, max_episode_steps=4)

        result = _test(server, _model(IdlePolicy()), config).play_group("items")

        assert (result.wins, result.losses, result.draws) == (1, 0, 1)
        assert result.item_in_room_share == pytest.approx(1 / 5)
        assert result.item_held_share == 1.0
        # 1 and 4 steps of 80 ms, one of them the limit
        assert result.median_match_sec == pytest.approx(0.2)
        assert result.step_limit_share == 0.5

    def test_item_pickups_per_minute(self) -> None:
        server = FakeTrainingServer()
        server.layouts = {"default": server.layouts["default"]}
        for _ in range(3):
            server.count_agent_action(0, "itemPickups")
        config = HidingTestConfig(episodes=1, max_episode_steps=5)

        result = _test(server, _model(IdlePolicy()), config).play_group("nothing")

        # 3 in 5 steps of 80 ms
        assert result.item_pickups_per_min == pytest.approx(3 / (0.4 / 60))

    def test_a_group_plays_the_same_rooms_whatever_else_is_played(self) -> None:
        """A group's rooms and seeds do not depend on the other groups played, and
        differ from the other groups' and from another run seed's."""

        def seeds(groups: list[str], seed: int = 0) -> list[list[int]]:
            server = FakeTrainingServer()
            config = HidingTestConfig(
                episodes=4, num_envs=2, seed=seed, max_episode_steps=2
            )
            test = _test(server, _model(IdlePolicy()), config)
            by_group = []
            for group in groups:
                before = len(server.step_requests())
                test.play_group(group)
                by_group.append(
                    [
                        room["seed"]
                        for body in server.step_requests()[before:]
                        for room in body["rooms"]
                        if "seed" in room
                    ]
                )
            return by_group

        nothing, items, terrain = seeds(["nothing", "items", "terrain"])
        assert terrain and seeds(["nothing", "terrain"]) == [nothing, terrain]
        assert not set(nothing) & set(terrain)
        assert not set(items) & set(terrain)
        assert not set(nothing) & set(seeds(["nothing"], seed=1)[0])

    def test_loads_the_model_and_an_unblinded_copy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The loaded model decides every `decision_ticks`, and its copy plays with
        the same weights, at the same interval, from the full observation."""
        registry = ModelRegistry(tmp_path / "registry")
        add_sb3_model(registry, seed=1, decision_ticks=4)
        model_id = add_sb3_model(registry, seed=2, decision_ticks=12)
        weights = registry.get_sb3_model(model_id, device="cpu")[0].policy.state_dict()

        model = load_hiding_test_model(registry, model_id, HidingTestConfig())

        assert (model.model_id, model.decision_steps) == (model_id, 3)
        calls: list[tuple[BasePolicy, np.ndarray]] = []
        predict = BasePolicy.predict

        def recording(policy: BasePolicy, observation: Any, *args: Any, **kw: Any):
            calls.append((policy, np.array(observation)))
            return predict(policy, observation, *args, **kw)

        monkeypatch.setattr(BasePolicy, "predict", recording)
        state = bot_state(arrows=({"kind": "ghost"},))
        copy = model.copy()
        # Four server steps of 80 ms: it decides on the first and the fourth
        for step in range(4):
            copy([state], ["bot"], [START_SIM_TIME_MS + 80 * step])

        assert len(calls) == 2
        policy, seen = calls[0]
        for name, value in policy.state_dict().items():
            assert torch.equal(value, weights[name]), name
        full = EgocentricObservationBuilder().build(state, "bot", START_SIM_TIME_MS)
        np.testing.assert_array_equal(seen, full[np.newaxis])

        calls.clear()
        model.policy.predict(full[np.newaxis])
        for name, value in calls[0][0].state_dict().items():
            assert torch.equal(value, weights[name]), name

    def test_select_groups(self) -> None:
        assert select_groups([]) == list(INPUT_GROUPS)
        assert select_groups(["terrain", "items", "items"]) == [
            "nothing",
            "items",
            "terrain",
        ]
        with pytest.raises(ValueError, match="'walls'"):
            select_groups(["items", "walls"])

    def test_every_map_and_scenario_is_dealt(self) -> None:
        """The scenarios are every map's, with every switch either way."""
        test = _test(FakeTrainingServer(), _model(IdlePolicy()), HidingTestConfig())
        assert {m: len(s) for m, s in test.scenarios.items()} == {
            "default": 4,
            "foundry": 32,
        }
        assert HidingTestConfig().episodes == 224 * len(MAP_TYPES)

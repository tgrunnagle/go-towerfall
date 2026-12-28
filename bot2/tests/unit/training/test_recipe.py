"""Unit tests for the recipe and its fingerprint (issue #504)."""

import copy
from collections.abc import Callable
from typing import Any

import pytest

from bot.training.champion_pipeline import PipelineConfig
from bot.training.lineups.spec import LineupSpec
from bot.training.recipe import (
    NOT_RECIPE,
    changed_settings,
    recipe_fingerprint,
    recipe_settings,
)

Change = Callable[[dict[str, Any]], Any]


def config_values() -> dict[str, Any]:
    """A pipeline config of its own, so that the fingerprint pinned below does not
    follow another test's."""
    return {
        "recipe_version": 1,
        "difficulties": [{"name": "easy", "decision_steps": 6}],
        "scenarios": {"spikes": "off"},
        "challenger": {
            "network": {"hidden_sizes": [256, 256], "activation": "tanh"},
            "learning_rate": {"start": 3.0e-4, "floor": 0.1},
            "entropy": {"start": 0.01, "end": 0.003},
            "ppo": {"n_steps": 256, "batch_size": 4096},
            "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
        },
    }


FINGERPRINT = "bec9536d6501cc1ee9e2b3e1f1f22c5fe5d8b7108dbb1ce97acced7c1bab4fb7"
"""The fingerprint of `config_values`. It is kept in every model's metadata, so a
change to it would refuse every lineage begun before."""


def fingerprint(change: Change | None = None) -> str:
    values = copy.deepcopy(config_values())
    if change is not None:
        change(values)
    return PipelineConfig.model_validate(values).recipe("easy").fingerprint


def challenger(**fields: Any) -> Change:
    """Lay fields over the challenger template, nested mappings key by key."""

    def change(values: dict[str, Any]) -> None:
        for name, value in fields.items():
            template = values["challenger"]
            if isinstance(value, dict):
                template.setdefault(name, {}).update(value)
            else:
                template[name] = value

    return change


def top(**fields: Any) -> Change:
    return lambda values: values.update(fields)


def reordered(values: dict[str, Any]) -> None:
    """Turn the order of every mapping's keys around."""

    def turn(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: turn(v) for k, v in reversed(value.items())}
        return value

    turned = turn(values)
    values.clear()
    values.update(turned)


CHANGES: dict[str, list[Change]] = {
    "network": [
        challenger(network={"hidden_sizes": [256, 128]}),
        challenger(network={"activation": "relu"}),
        challenger(network={"ortho_init": False}),
    ],
    "decision_steps": [
        top(difficulties=[{"name": "easy", "decision_steps": 5}]),
    ],
    "learning_rate": [
        challenger(learning_rate={"start": 1.5e-4}),
        challenger(learning_rate={"floor": 0.2}),
    ],
    "entropy": [challenger(entropy={"start": 0.02}), challenger(entropy={"end": 0.0})],
    "ppo": [
        challenger(ppo={name: value})
        for name, value in {
            "n_steps": 128,
            "batch_size": 2048,
            "n_epochs": 5,
            "gamma": 0.98,
            "gae_lambda": 0.9,
            "clip_range": 0.1,
            "vf_coef": 0.4,
            "max_grad_norm": 0.6,
        }.items()
    ],
    "one_v_one_reward": [challenger(one_v_one_reward={"timestep_penalty": -0.01})],
    "free_for_all_reward": [
        challenger(free_for_all_reward={name: value})
        for name, value in {
            "kill_reward": 0.4,
            "death_penalty": -0.5,
            "timestep_penalty": 0.0,
            "stomp_kill_reward": 2.0,
            "win_reward": 2.0,
            "teammate_kill_reward": 0.1,
            "item_pickup_reward": 0.1,
            "arrows_held_reward": 0.1,
            "arrows_held_cap": 1,
            "self_landing_penalty": -0.1,
            "self_landing_radius_px": 40.0,
        }.items()
    ],
    "team_reward": [challenger(team_reward={"teammate_kill_reward": 0.5})],
    "imitation": [
        challenger(imitation={"steps": 1_000, "fade_steps": 500}),
    ],
    "max_episode_steps": [challenger(max_episode_steps=800)],
    "kill_target": [
        challenger(kill_target={}),
        challenger(kill_target={"kills": 3}),
        challenger(kill_target={"max_episode_steps": 1_000}),
        challenger(kill_target={"reward": {"win_reward": 0.5}}),
    ],
    "opponent_sampling": [
        challenger(opponent_sampling={"latest": 0.4, "earlier": 0.4}),
    ],
    "scenarios": [
        top(scenarios={"spikes": "on"}),
        top(scenarios={"spikes": "off", "item_drops": "on"}),
        top(scenarios={"spikes": "off", "maps": ["default"]}),
    ],
    "scenario_episodes": [challenger(scenario_episodes=10)],
    "item_kinds": [challenger(item_kinds=["bomb"])],
    "item_drop_interval_sec": [challenger(item_drop_interval_sec=5)],
    "lava_delay_sec": [challenger(lava_delay_sec=20)],
}
"""Changes to each recipe setting, by the lineup spec field that holds it."""

SAME: dict[str, Change] = {
    "version": top(recipe_version=2),
    "gate": top(gate={"thresholds": {"rule_based": 0.7}}),
    "gate override": top(
        difficulties=[
            {"name": "easy", "decision_steps": 6, "gate": {"num_envs": 8}},
        ]
    ),
    "seed": top(seed=5),
    "budget": top(budget_decisions=1_000_000),
    "champions per lineage": top(champions_per_lineage=2),
    "rooms per worker": challenger(rooms_per_worker=8),
    "snapshot interval": challenger(snapshot_interval=500),
    "checkpoint interval": challenger(checkpoint_interval=500),
    "evaluation": challenger(eval_episodes=10, notes="A note."),
    "another difficulty": top(
        difficulties=[
            {"name": "hard", "decision_steps": 1},
            {"name": "easy", "decision_steps": 6},
        ]
    ),
    "defaults written out": challenger(
        network={"kind": "mlp", "ortho_init": True},
        one_v_one_reward={"kill_reward": 1.0, "death_penalty": -1},
        team_reward={},
        opponent_sampling={"latest": 0.5},
        max_episode_steps=750,
        scenario_episodes=20,
        item_kinds=None,
    ),
    "a default left out": lambda v: v["challenger"]["learning_rate"].pop("floor"),
    "keys reordered": reordered,
}


class TestRecipe:
    @pytest.mark.parametrize(
        "change", [pytest.param(c, id=f) for f, cs in CHANGES.items() for c in cs]
    )
    def test_fingerprint(self, change: Change) -> None:
        """AC1.2: changing any one recipe setting changes the fingerprint."""
        assert fingerprint(change) != fingerprint()

    def test_network_kind_is_covered(self) -> None:
        """The kind alone changes the fingerprint. `slots` needs relu, so the change is
        from an `mlp` of relu."""
        relu = challenger(network={"activation": "relu"})
        slots = challenger(network={"activation": "relu", "kind": "slots"})
        assert fingerprint(slots) != fingerprint(relu)

    @pytest.mark.parametrize("change", SAME.values(), ids=SAME.keys())
    def test_fingerprint_is_kept(self, change: Change) -> None:
        """AC1.2: changing the gate, seed, budget, rooms per worker or an interval,
        writing a default out, or reordering keys does not change it."""
        assert fingerprint(change) == fingerprint()

    def test_fingerprint_is_stable(self) -> None:
        """The fingerprint of one config is the same in every version of the code."""
        assert fingerprint() == FINGERPRINT

    def test_every_setting_is_covered(self) -> None:
        """Each lineup spec field is in the recipe, with a change above, or listed as
        not part of it."""
        fields = set(LineupSpec.model_fields)
        assert set(NOT_RECIPE) <= fields
        assert fields - set(NOT_RECIPE) == set(CHANGES)

    def test_changed_settings(self) -> None:
        """The changes name each setting with both values, a default's too; a setting
        the record lacks only if it is set, and a record's missing network never."""
        config = PipelineConfig.model_validate(config_values())
        spec = config.recipe_spec("easy")
        settings = recipe_settings(spec)
        assert changed_settings(settings, spec) == []

        old = copy.deepcopy(settings)
        old["entropy"]["end"] = 0.0
        old["ppo"]["gamma"] = 0.9
        old["colour"] = "red"
        del old["max_episode_steps"]
        del old["learning_rate"]["start"]
        assert changed_settings(old, spec) == [
            'colour: "red" -> no such setting',
            "entropy.end: 0.0 -> 0.003",
            "learning_rate.start: not recorded -> 0.0003",
            "ppo.gamma: 0.9 -> null",
        ]
        del settings["network"]
        assert changed_settings(settings, spec) == []

    def test_a_removed_setting_is_a_change_only_if_it_was_set(self) -> None:
        """A recipe from before the arrow pickup reward was removed records its
        settings, which nobody could restore, among the defaults."""
        spec = PipelineConfig.model_validate(config_values()).recipe_spec("easy")
        old = recipe_settings(spec)
        for block in ("one_v_one_reward", "team_reward"):
            old[block] |= {
                "arrow_pickup_reward": 0.0,
                "arrow_pickup_reward_limit": 1,
                "arrow_pickup_reward_window_sec": 3.0,
            }
        assert changed_settings(old, spec) == []
        old["team_reward"]["arrow_pickup_reward"] = 0.05
        assert changed_settings(old, spec) == [
            "team_reward.arrow_pickup_reward: 0.05 -> no such setting"
        ]

    @pytest.mark.parametrize(
        ("recorded", "was"), [(True, "null"), (False, "not recorded")]
    )
    def test_an_added_block_is_a_change(self, recorded: bool, was: str) -> None:
        """A kill_target block is one change, also with only its defaults and from a
        record of before the setting existed; taking it out names its settings."""
        without = PipelineConfig.model_validate(config_values()).recipe_spec("easy")
        values = config_values()
        values["challenger"]["kill_target"] = {}
        spec = PipelineConfig.model_validate(values).recipe_spec("easy")
        old = recipe_settings(without)
        if not recorded:
            del old["kill_target"]

        [change] = changed_settings(old, spec)
        assert change.startswith(f'kill_target: {was} -> {{"kills": 5, ')
        removed = changed_settings(recipe_settings(spec), without)
        assert "kill_target.kills: 5 -> no such setting" in removed

    def test_a_run_from_a_model_has_no_network(self) -> None:
        config = PipelineConfig.model_validate(config_values())
        later = config.challenger_spec("easy", 1, ["ppo_gen_000"], 0)
        assert "network" not in recipe_settings(later)
        # Its recorded recipe is the config's all the same.
        assert later.recipe is not None
        assert later.recipe.fingerprint == recipe_fingerprint(
            config.recipe_spec("easy")
        )

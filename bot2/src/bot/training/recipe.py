"""The recipe: the settings that decide how a lineage's models are trained.

A champion pipeline's config numbers its recipe (`recipe_version`), and the
**fingerprint**, a hash of the recipe's settings, shows whether the settings are
still those of that number. The recipe is read from the lineup spec of a
difficulty's champion 0, which holds every setting, the network included. It is
every field of the spec apart from `NOT_RECIPE`, so a field added to the spec is in
the recipe unless it is listed there.

The fingerprint leaves out each setting equal to its default. So a setting added to
the code later leaves the fingerprint of an old config as it was, and a default
changed in the code is not seen by it (a model's `git_commit` records that).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from bot.training.lineups.spec import SCENARIO_REPLACES, LineupSpec

NOT_RECIPE: tuple[str, ...] = (
    # Set per run, or how long and on how many rooms it trains
    "recipe",
    "init_model_id",
    "lineups",
    "seed",
    "planned_steps",
    "stop_step",
    "workers_per_lineup",
    "rooms_per_worker",
    # What judges and saves a model, not what trains it. A pipeline's gate with
    # combinations also adds training lineups beside a kill_target block; like the
    # lineups themselves, that is not in the recipe.
    "gate",
    "snapshot_interval",
    "checkpoint_interval",
    "eval_episodes",
    "extra_evaluations",
    "notes",
    # Refused beside the scenarios every pipeline run has
    *SCENARIO_REPLACES,
)
"""The lineup spec's fields that are not part of the recipe."""


REMOVED_SETTINGS: dict[str, float] = {
    "arrow_pickup_reward": 0.0,
    "arrow_pickup_reward_limit": 1,
    "arrow_pickup_reward_window_sec": 3.0,
}
"""Reward settings the code no longer has, with the defaults older recipes record."""


def recipe_settings(spec: LineupSpec) -> dict[str, Any]:
    """Every recipe setting of a spec, defaults included, as JSON values.

    `network` is left out of a run that starts from a model, whose spec has none.
    """
    settings = spec.model_dump(mode="json", exclude=set(NOT_RECIPE))
    if spec.network is None:
        del settings["network"]
    return settings


def _changed_from_default(spec: LineupSpec) -> dict[str, Any]:
    """The recipe settings of a spec that differ from their default."""
    return spec.model_dump(mode="json", exclude=set(NOT_RECIPE), exclude_defaults=True)


def recipe_fingerprint(spec: LineupSpec) -> str:
    """The recipe's fingerprint: SHA-256, in hex, of its settings that differ from
    their default, as JSON with sorted keys."""
    text = json.dumps(
        _changed_from_default(spec), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def changed_settings(old: Mapping[str, Any], spec: LineupSpec) -> list[str]:
    """Each recipe setting of a spec that differs from a recorded recipe, as
    `learning_rate.start: 0.00015 -> 0.0003`.

    A setting the record does not have, as the code did not have it then, is listed
    only if the spec sets it to something other than its default. A record without a
    `network` (see `recipe_settings`) is not compared by it. A block the spec adds,
    such as `kill_target`, is one change. A setting the code has removed since
    (`REMOVED_SETTINGS`) is listed only if it was not at its default.

    Args:
        old: The recorded settings, as `recipe_settings` gives them
        spec: The spec of the recipe as it is now
    """
    settings = recipe_settings(spec)
    # Blocks that are None by default, which the record has as null or not at all
    added = {
        name: value
        for name, value in settings.items()
        if isinstance(value, Mapping)
        and LineupSpec.model_fields[name].default is None
        and name != "network"
        and old.get(name) is None
    }
    changes = [
        f"{name}: {'null' if name in old else 'not recorded'} -> {json.dumps(value)}"
        for name, value in added.items()
    ]
    before = _flatten({k: v for k, v in old.items() if k not in added})
    after = _flatten({k: v for k, v in settings.items() if k not in added})
    chosen = _flatten(_changed_from_default(spec))
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            unrecorded_network = "network" not in old and name.startswith("network.")
            if name in chosen and not unrecorded_network:
                changes.append(f"{name}: not recorded -> {json.dumps(after[name])}")
        elif name not in after:
            setting = name.rpartition(".")[2]
            if REMOVED_SETTINGS.get(setting) == before[name]:
                continue
            changes.append(f"{name}: {json.dumps(before[name])} -> no such setting")
        elif before[name] != after[name]:
            changes.append(
                f"{name}: {json.dumps(before[name])} -> {json.dumps(after[name])}"
            )
    return changes


def _flatten(settings: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested settings by their dotted names."""
    flat: dict[str, Any] = {}
    for key, value in settings.items():
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat

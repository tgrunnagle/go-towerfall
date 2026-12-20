"""The lineup spec and registry of the lineup trainer's tests.

The learner starts from an untrained model of 16 hidden units, generation 0 of a
temporary registry at 0 steps. Two workers step two rooms each, so a rollout of 100
steps per room is 400 steps, and snapshots are due every 1,000 steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from bot.training.registry import ModelRegistry
from tests.unit.registry_models import add_sb3_model

ROOMS = 2
WORKERS = 2
ROLLOUT = 400
INTERVAL = 1000
STOP = 3600
EVAL_EPISODES = 3


def spec_values(**overrides: Any) -> dict[str, Any]:
    """The test spec's values: `latest` alone, and the start model with the pool."""
    values: dict[str, Any] = {
        "init_model_id": "ppo_gen_000",
        "seed": 7,
        "rooms_per_worker": ROOMS,
        "planned_steps": 10_000,
        "stop_step": STOP,
        "max_episode_steps": 5,
        "learning_rate": {"start": 3.0e-4, "floor": 0.1},
        "entropy": {"start": 0.01, "end": 0.003},
        "ppo": {
            "n_steps": ROLLOUT // (ROOMS * WORKERS),
            "batch_size": 100,
            "n_epochs": 1,
        },
        "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
        "snapshot_interval": INTERVAL,
        "checkpoint_interval": 10**9,
        "eval_episodes": EVAL_EPISODES,
        "extra_evaluations": [{"opponent": "ppo_gen_000", "num_opponents": 2}],
        "lineups": [[["latest"]], [["ppo_gen_000"], ["pool"]]],
        "notes": "A test run.",
    }
    values.update(overrides)
    return values


def fresh_spec_values(**overrides: Any) -> dict[str, Any]:
    """The test spec's values for a new network of 64 x 64 tanh units: a stationary
    seat, and a free-for-all of the rule-based bot and the pool."""
    values = spec_values(
        network={"hidden_sizes": [64, 64], "activation": "tanh"},
        extra_evaluations=[],
        lineups=[[["stationary"]], [["rule_based"], ["pool"]]],
    )
    del values["init_model_id"]
    values.update(overrides)
    return values


def write_spec(path: Path, **overrides: Any) -> Path:
    path.write_text(yaml.safe_dump(spec_values(**overrides)), encoding="utf-8")
    return path


def write_fresh_spec(path: Path, **overrides: Any) -> Path:
    path.write_text(yaml.safe_dump(fresh_spec_values(**overrides)), encoding="utf-8")
    return path


def make_registry(path: Path) -> ModelRegistry:
    """A registry holding the starting model, ppo_gen_000, at 0 steps."""
    registry = ModelRegistry(path)
    add_sb3_model(registry, seed=3)
    return registry

"""Scripted champion gates for the lineup trainer's and the pipeline's tests.

A gate player plays no game: each episode of a cell's rooms is a win or a loss from
a script, so a gate passes or fails as a test chooses.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from bot.models.scenarios import Scenario
from bot.training.champion_gate import CellPlayer, GateConfig, GateKillTarget
from bot.training.policy_rollout import PolicyEvaluation
from tests.unit.fake_training_server import LAYOUTS

GATE_EPISODES = 64
"""The episodes of every opponent cell of `small_gate`: enough that a side of a
hazard switch, which counts only the Foundry's half of them, can pass at 0.50."""


def small_gate(**overrides: Any) -> dict[str, Any]:
    """A gate config of few episodes per cell, as a spec's `gate.config` values."""
    episodes = {
        name: GATE_EPISODES
        for name in (
            "rule_based",
            "rule_based_main",
            "previous",
            "older",
            "crowd",
            "mixed_crowd",
        )
    }
    return {"episodes": episodes, "num_envs": 2, **overrides}


def gate_layouts() -> dict[str, list[str]]:
    """The fake server's maps, for the gate."""
    return {m: list(rows) for m, rows in LAYOUTS.items()}


def scripted_evaluation(rooms: list[list[Scenario]], win: bool) -> PolicyEvaluation:
    """Every episode of the rooms won, or every one lost."""
    evaluation = PolicyEvaluation()
    outcome = "win" if win else "loss"
    for room in rooms:
        for scenario in room:
            evaluation.rewards.append(1.0 if win else -1.0)
            evaluation.lengths.append(10)
            evaluation.kills.append(int(win))
            evaluation.deaths.append(int(not win))
            evaluation.outcomes.append(outcome)
            evaluation.causes.append("arrow")
            evaluation.trades.append(False)
            evaluation.catches.append(0)
            evaluation.shots.append(1)
            evaluation.dashes.append(0)
            evaluation.arrow_pickups.append(0)
            evaluation.item_pickups.append(0)
            evaluation.scenarios.append(scenario.as_info())
    return evaluation


class ScriptedGates:
    """A gate player factory whose n-th gate passes if `passes[n]` is True, and
    loses every episode otherwise; gates past the list pass.

    Attributes:
        calls: For each gate, the opponents of each cell player call
        on_play: Called before each cell player call, with the gate's number
        decision_steps: The decision steps each gate's player was given
    """

    def __init__(
        self,
        passes: list[bool],
        on_play: Callable[[int], None] | None = None,
    ) -> None:
        self.passes = passes
        self.on_play = on_play
        self.calls: list[list[tuple[str, ...]]] = []
        self.decision_steps: list[int] = []

    def __call__(
        self, policy: Any, decision_steps: int, config: GateConfig, policies: Any
    ) -> CellPlayer:
        number = len(self.calls)
        self.calls.append([])
        self.decision_steps.append(decision_steps)
        win = self.passes[number] if number < len(self.passes) else True

        def play(
            opponents: tuple[str, ...],
            rooms: list[list[Scenario]],
            seed: int,
            team: bool = False,
            kill_target: GateKillTarget | None = None,
        ) -> PolicyEvaluation:
            if self.on_play is not None:
                self.on_play(number)
            self.calls[number].append(opponents)
            return scripted_evaluation(rooms, win)

        return play


def write_stop(directory: Path, at_call: int = 0) -> Callable[[int], None]:
    """An `on_play` that writes a STOP file in a directory during the first gate,
    at its cell player call `at_call` (counted from 0)."""
    calls = [0]

    def on_play(number: int) -> None:
        if number != 0:
            return
        if calls[0] == at_call:
            (directory / "STOP").write_text("", encoding="utf-8")
        calls[0] += 1

    return on_play

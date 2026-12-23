"""The balance evaluation: the easy, medium and hard champions play each other.

A **pairing** is two difficulties, the **harder** and the **easier**, whose
champions play each other 1v1. Its **target** is the decisive win rate the harder
bot should have, and its **band** the target plus or minus the tolerance. A
**balance evaluation** is one run over the configured pairings, in the order
medium-easy, hard-medium, hard-easy, with a verdict for each.

Each difficulty plays its newest champion in the registry (the highest number), or
the one an option names, chosen once at the start. Each pairing is played from
both sides: the harder bot is the agent in half the episodes and the easier bot in
the other half, on the same scenarios, dealt and seeded as the champion gate deals
a cell's (`play_over_maps`). Each bot plays at its own decision interval.

An episode is scored as a live round: it goes to the bot alive when the other
died, whatever killed it. Both dying in one server step, and the step limit, are
draws.

The **verdict** compares the 95% Wilson interval of the harder bot's decisive win
rate with the band: `on_target` when the whole interval is inside it, `too_high`
or `too_low` when it is wholly above or below, and `inconclusive` otherwise. A
pairing's **error** is the log-odds of its rate minus that of its target; a
difficulty's **signal** sums the errors of the pairings where it is the harder and
subtracts those where it is the easier, positive when it is too strong. The
**recommendation** names the difficulty to change: `downgrade` (play an earlier
champion of the same lineage) when too strong, `train` when too weak.

The evaluation records nothing in the registry and starts no training.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from bot.gym.opponents import Opponent
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP
from bot.models.scenarios import Scenario, ScenarioSpec, build_scenarios
from bot.training.champion_gate import (
    EnvFactory,
    RoomOptions,
    play_over_maps,
    play_rooms,
)
from bot.training.opponent_pool import (
    DecisionIntervalError,
    FrozenPolicies,
    fits_step,
    fixed_model_opponent,
)
from bot.training.policy_rollout import Policy, PolicyEvaluation, wilson_interval
from bot.training.registry import ModelNotFoundError, ModelRegistry
from bot.training.registry.model_metadata import Difficulty, ModelMetadata

DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")
"""The difficulties, easiest first."""

Verdict = Literal["on_target", "too_high", "too_low", "inconclusive"]
"""How a pairing's interval lies against its band."""

ActionKind = Literal["train", "downgrade"]
"""What to do with a difficulty: train it further, or play an earlier champion."""

ALTERNATIVE_SHARE = 0.8
"""A candidate whose signal is at least this share of the largest one's size is
named too, as an alternative."""

CONTRADICTION_SHARE = 0.5
"""Below this share of the largest error's size, the largest signal names no
difficulty: the pairings contradict each other."""

_BAND_SLACK = 1e-9
"""Float slack on the band's ends, so 0.95 + 0.05 is not refused."""


@dataclass(frozen=True)
class PairingSpec:
    """A pairing the evaluation knows: its config key, difficulties and default
    target."""

    key: str
    harder: Difficulty
    easier: Difficulty
    default_target: float


PAIRINGS: tuple[PairingSpec, ...] = (
    PairingSpec("medium_easy", "medium", "easy", 0.75),
    PairingSpec("hard_medium", "hard", "medium", 0.75),
    PairingSpec("hard_easy", "hard", "easy", 0.90),
)
"""Every pairing, in the order they run."""


class BalanceConfigError(ValueError):
    """A balance config that cannot be used; the message names the file and the
    field."""


class BalanceError(ValueError):
    """A balance evaluation that cannot start, such as a difficulty without a
    champion; the message names the cause."""


class BalanceTargets(BaseModel):
    """The target of each pairing to play; a pairing left out is not played.

    Each is strictly between 0 and 1, where its log-odds are finite.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    medium_easy: float | None = Field(None, gt=0, lt=1)
    hard_medium: float | None = Field(None, gt=0, lt=1)
    hard_easy: float | None = Field(None, gt=0, lt=1)


class BalanceConfig(BaseModel):
    """A balance evaluation's targets, episodes and rooms, as its YAML file gives
    them.

    Attributes:
        targets: The pairings to play and their targets; when left out, all three
            play at their default targets (0.75, 0.75 and 0.90)
        tolerance: Half the width of each band
        episodes: Episodes per pairing, half from each side; even, at least 2
        scenarios: The maps and switches the pairings play (`ScenarioSpec`)
        num_envs: Rooms each map's eval env plays at once
        max_episode_steps: Server steps before an episode is a draw
        ticks_per_step: 20 ms ticks per server step of the rooms; every model
            plays at its own decision interval, which this must divide
        seed: Seed of the decks, the rooms and the agents' sampled actions
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    targets: BalanceTargets | None = None
    tolerance: float = Field(0.05, ge=0, le=1)
    episodes: int = Field(3_584, ge=2)
    scenarios: ScenarioSpec = Field(default_factory=ScenarioSpec)
    num_envs: int = Field(16, ge=1)
    max_episode_steps: int = Field(750, ge=1)
    ticks_per_step: int = Field(DEFAULT_TICKS_PER_STEP, ge=1, le=MAX_TICKS_PER_STEP)
    seed: int = Field(0, ge=0)

    @field_validator("episodes")
    @classmethod
    def _even_episodes(cls, episodes: int) -> int:
        if episodes % 2:
            raise ValueError(
                f"must be even, so each side of a pairing plays half: got {episodes}"
            )
        return episodes

    @model_validator(mode="after")
    def _pairings_and_bands(self) -> BalanceConfig:
        targets = self.targets
        if "targets" in self.model_fields_set and (
            targets is None or not targets.model_dump(exclude_none=True)
        ):
            raise ValueError(
                "targets names no pairing: name at least one of "
                f"{', '.join(p.key for p in PAIRINGS)}, or leave targets out to "
                "play all three"
            )
        for pairing in self.pairings():
            low, high = pairing.band
            if low < -_BAND_SLACK or high > 1 + _BAND_SLACK:
                raise ValueError(
                    f"targets.{pairing.key}: the band {pairing.target:g} +/- "
                    f"{self.tolerance:g} leaves [0, 1]"
                )
        return self

    def pairings(self) -> list[Pairing]:
        """The pairings to play, in the order they run."""
        targets = self.targets
        pairings = []
        for spec in PAIRINGS:
            if targets is None:
                target = spec.default_target
            else:
                given = getattr(targets, spec.key)
                if given is None:
                    continue
                target = given
            pairings.append(Pairing(spec, target, self.tolerance))
        return pairings


def load_balance_config(path: str | Path) -> BalanceConfig:
    """Read and validate a balance config file, with `yaml.safe_load`.

    Raises:
        BalanceConfigError: If the file is not valid YAML or not a valid balance
            config; the message names the file and the field
        OSError: If the file cannot be read
    """
    path = Path(path)
    try:
        values = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as e:
        raise BalanceConfigError(f"{path}: not valid YAML: {e}") from e
    try:
        return BalanceConfig.model_validate(values or {})
    except ValidationError as e:
        raise BalanceConfigError(f"{path}: {e}") from e


@dataclass(frozen=True)
class Pairing:
    """A pairing to play: its difficulties, target and tolerance."""

    spec: PairingSpec
    target: float
    tolerance: float

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def name(self) -> str:
        """The pairing as the report names it, such as `medium-easy`."""
        return f"{self.harder}-{self.easier}"

    @property
    def harder(self) -> Difficulty:
        return self.spec.harder

    @property
    def easier(self) -> Difficulty:
        return self.spec.easier

    @property
    def band(self) -> tuple[float, float]:
        """The target plus or minus the tolerance."""
        return self.target - self.tolerance, self.target + self.tolerance

    @property
    def index(self) -> int:
        """The pairing's place among all three, which seeds its rooms whatever
        the config plays."""
        return PAIRINGS.index(self.spec)


@dataclass(frozen=True)
class BalanceModel:
    """The champion a difficulty plays.

    Attributes:
        difficulty: Its difficulty
        model_id: Its ID in the registry
        champion: Its number in its lineage
        decision_ticks: Its decision interval in 20 ms ticks
        earlier: The ID of its lineage's champion one number lower; None for
            champion 0, or when that champion is not in the registry
    """

    difficulty: Difficulty
    model_id: str
    champion: int
    decision_ticks: int
    earlier: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "champion": self.champion,
            "decision_ticks": self.decision_ticks,
            "earlier_champion": self.earlier,
        }


def played_difficulties(pairings: Sequence[Pairing]) -> list[Difficulty]:
    """The difficulties the pairings play, easiest first."""
    played = {d for p in pairings for d in (p.harder, p.easier)}
    return [d for d in DIFFICULTIES if d in played]


def select_models(
    registry: ModelRegistry,
    pairings: Sequence[Pairing],
    named: Mapping[Difficulty, str | None],
) -> dict[Difficulty, BalanceModel]:
    """The champion each played difficulty plays: the one named, else its newest.

    Reads only metadata; no weights are loaded.

    Args:
        registry: The champions registry
        pairings: The pairings to play
        named: A model ID per difficulty, from its option, or None

    Raises:
        BalanceError: If a played difficulty has no champion, or a named model is
            not in the registry, is not a champion of that difficulty, or names a
            difficulty no pairing plays
    """
    played = played_difficulties(pairings)
    for difficulty, model_id in named.items():
        if model_id is not None and difficulty not in played:
            raise BalanceError(
                f"--{difficulty} names {model_id}, but no configured pairing plays "
                f"{difficulty} (pairings: {', '.join(p.name for p in pairings)})"
            )
    lineages: dict[str, dict[int, ModelMetadata]] = {d: {} for d in DIFFICULTIES}
    for metadata in registry.list_models():
        if metadata.difficulty is not None and metadata.champion is not None:
            lineages[metadata.difficulty][metadata.champion] = metadata
    models: dict[Difficulty, BalanceModel] = {}
    for difficulty in played:
        lineage = lineages[difficulty]
        model_id = named.get(difficulty)
        if model_id is not None:
            metadata, champion = _named_champion(registry, difficulty, model_id)
        elif lineage:
            champion = max(lineage)
            metadata = lineage[champion]
        else:
            needing = [p.name for p in pairings if difficulty in (p.harder, p.easier)]
            raise BalanceError(
                f"No {difficulty} champion in the registry {registry.registry_path}, "
                f"which {', '.join(needing)} needs"
            )
        earlier = lineage.get(champion - 1)
        models[difficulty] = BalanceModel(
            difficulty=difficulty,
            model_id=metadata.model_id,
            champion=champion,
            decision_ticks=metadata.decision_ticks,
            earlier=None if earlier is None else earlier.model_id,
        )
    return models


def _named_champion(
    registry: ModelRegistry, difficulty: Difficulty, model_id: str
) -> tuple[ModelMetadata, int]:
    """A named model's metadata and champion number, if it is a champion of the
    difficulty."""
    try:
        metadata = registry.get_metadata(model_id)
    except ModelNotFoundError:
        raise BalanceError(
            f"--{difficulty}: model '{model_id}' is not in the registry "
            f"{registry.registry_path}"
        ) from None
    if metadata.difficulty != difficulty or metadata.champion is None:
        what = (
            "not a champion"
            if metadata.champion is None or metadata.difficulty is None
            else f"{metadata.difficulty} champion {metadata.champion}"
        )
        raise BalanceError(
            f"--{difficulty}: {model_id} is not a {difficulty} champion ({what})"
        )
    return metadata, metadata.champion


class SidePlayer(Protocol):
    """Plays one map's rooms of one side of a pairing: one model as the agent,
    the other as its opponent, each room its scenarios, one episode each."""

    def __call__(
        self,
        agent: str,
        opponent: str,
        rooms: list[list[Scenario]],
        seed: int,
    ) -> PolicyEvaluation: ...


@dataclass(frozen=True)
class SideCounts:
    """One side's episodes, from its agent's view, scored as live rounds."""

    wins: int
    losses: int
    draws: int

    @property
    def episodes(self) -> int:
        return self.wins + self.losses + self.draws

    def to_dict(self) -> dict[str, int]:
        return {"wins": self.wins, "losses": self.losses, "draws": self.draws}


def survivor_counts(evaluation: PolicyEvaluation) -> SideCounts:
    """A side's wins, losses and draws, the survivor winning.

    The episodes are one-life 1v1s judged last one standing, so the agent won
    when the opponent died and it did not, whatever killed the opponent, and lost
    when it died. A trade, both dying in one step, is a draw, and so is the step
    limit.
    """
    wins = losses = draws = 0
    for outcome, trade in zip(evaluation.outcomes, evaluation.trades, strict=True):
        if trade or outcome not in ("win", "loss"):
            draws += 1
        elif outcome == "win":
            wins += 1
        else:
            losses += 1
    return SideCounts(wins, losses, draws)


def pairing_verdict(
    wins: int, decisive: int, band: tuple[float, float]
) -> tuple[Verdict, tuple[float, float]]:
    """A pairing's verdict, and the 95% Wilson interval of its rate.

    Args:
        wins: The harder bot's wins
        decisive: Wins plus losses
        band: The pairing's band
    """
    low, high = wilson_interval(wins, decisive)
    if decisive == 0:
        return "inconclusive", (low, high)
    band_low, band_high = band
    if low >= band_low and high <= band_high:
        return "on_target", (low, high)
    if low > band_high:
        return "too_high", (low, high)
    if high < band_low:
        return "too_low", (low, high)
    return "inconclusive", (low, high)


def _log_odds(p: float) -> float:
    return math.log(p / (1 - p))


def pairing_error(wins: int, decisive: int, target: float) -> float:
    """The log-odds of the harder bot's rate minus those of its target.

    The rate is (wins + 0.5) / (decisive + 1), so a pairing won or lost every
    time stays finite; one with no decisive episode has error 0.
    """
    if decisive == 0:
        return 0.0
    return _log_odds((wins + 0.5) / (decisive + 1)) - _log_odds(target)


@dataclass(frozen=True)
class PairingResult:
    """A pairing's two sides, pooled from the harder bot's view.

    Attributes:
        pairing: The pairing
        harder_model: The harder difficulty's champion
        easier_model: The easier difficulty's champion
        as_harder: The episodes with the harder bot as the agent
        as_easier: The episodes with the easier bot as the agent
    """

    pairing: Pairing
    harder_model: str
    easier_model: str
    as_harder: SideCounts
    as_easier: SideCounts

    @property
    def wins(self) -> int:
        """The harder bot's wins: as the agent, and the easier agent's losses."""
        return self.as_harder.wins + self.as_easier.losses

    @property
    def losses(self) -> int:
        return self.as_harder.losses + self.as_easier.wins

    @property
    def draws(self) -> int:
        return self.as_harder.draws + self.as_easier.draws

    @property
    def episodes(self) -> int:
        return self.as_harder.episodes + self.as_easier.episodes

    @property
    def decisive(self) -> int:
        return self.wins + self.losses

    @property
    def rate(self) -> float:
        """The harder bot's decisive win rate (0 with no decisive episode)."""
        return self.wins / self.decisive if self.decisive else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        """The 95% Wilson interval of the rate."""
        return pairing_verdict(self.wins, self.decisive, self.pairing.band)[1]

    @property
    def verdict(self) -> Verdict:
        return pairing_verdict(self.wins, self.decisive, self.pairing.band)[0]

    @property
    def error(self) -> float:
        return pairing_error(self.wins, self.decisive, self.pairing.target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairing": self.pairing.name,
            "harder": self.pairing.harder,
            "easier": self.pairing.easier,
            "harder_model": self.harder_model,
            "easier_model": self.easier_model,
            "episodes": self.episodes,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "rate": self.rate,
            "interval": list(self.interval),
            "target": self.pairing.target,
            "band": list(self.pairing.band),
            "verdict": self.verdict,
            "error": self.error,
            "as_harder": self.as_harder.to_dict(),
            "as_easier": self.as_easier.to_dict(),
        }


def difficulty_signals(
    results: Sequence[PairingResult],
) -> dict[Difficulty, float]:
    """Each played difficulty's signal: the errors of its pairings as the harder,
    minus those as the easier. Positive is too strong, negative too weak."""
    signals: dict[Difficulty, float] = {
        d: 0.0 for d in played_difficulties([r.pairing for r in results])
    }
    for result in results:
        signals[result.pairing.harder] += result.error
        signals[result.pairing.easier] -= result.error
    return signals


@dataclass(frozen=True)
class Action:
    """One difficulty to change.

    Attributes:
        difficulty: The difficulty
        kind: `downgrade` when too strong, `train` when too weak
        model: The champion it played
        signal: Its signal
        alternative: Whether it is named as an alternative to the first action
    """

    difficulty: Difficulty
    kind: ActionKind
    model: BalanceModel
    signal: float
    alternative: bool

    def describe(self) -> str:
        """The action in a sentence, naming the champion a downgrade plays."""
        played = (
            f"{self.model.model_id} ({self.difficulty} champion {self.model.champion})"
        )
        if self.kind == "train":
            return f"train {self.difficulty}: {played} is too weak"
        if self.model.earlier is not None:
            return (
                f"downgrade {self.difficulty}: play {self.model.earlier} "
                f"({self.difficulty} champion {self.model.champion - 1}) in place of "
                f"{played}"
            )
        if self.model.champion == 0:
            return (
                f"downgrade {self.difficulty}: {played} is too strong, and there is "
                "no earlier champion"
            )
        return (
            f"downgrade {self.difficulty}: {played} is too strong, and "
            f"{self.difficulty} champion {self.model.champion - 1} is not in the "
            "registry"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty,
            "action": self.kind,
            "model_id": self.model.model_id,
            "earlier_champion": self.model.earlier
            if self.kind == "downgrade"
            else None,
            "signal": self.signal,
            "alternative": self.alternative,
            "text": self.describe(),
        }


@dataclass(frozen=True)
class Recommendation:
    """What to change, made only when a pairing is `too_high` or `too_low`.

    Attributes:
        actions: The difficulty to change, then any alternatives; empty when no
            recommendation is made or the pairings contradict each other
        contradictory: Whether the pairings contradict each other, so no
            difficulty is named
    """

    actions: tuple[Action, ...] = ()
    contradictory: bool = False

    @property
    def made(self) -> bool:
        return bool(self.actions) or self.contradictory

    def to_dict(self) -> dict[str, Any]:
        return {
            "contradictory": self.contradictory,
            "actions": [a.to_dict() for a in self.actions],
        }


def recommend(
    results: Sequence[PairingResult],
    signals: Mapping[Difficulty, float],
    models: Mapping[Difficulty, BalanceModel],
) -> Recommendation:
    """The difficulty to change, from the off-target pairings and the signals.

    The candidates are the difficulties of the pairings that are `too_high` or
    `too_low`; with none, no recommendation is made. The candidate whose signal
    is largest in size is named, `downgrade` if positive and `train` if negative,
    and any other within 20% of its size as an alternative. When that size is
    below half the largest error's, the pairings contradict each other and no
    difficulty is named.
    """
    off = [r for r in results if r.verdict in ("too_high", "too_low")]
    if not off:
        return Recommendation()
    candidates = [
        d
        for d in DIFFICULTIES
        if any(d in (r.pairing.harder, r.pairing.easier) for r in off)
    ]
    ranked = sorted(candidates, key=lambda d: (-abs(signals[d]), DIFFICULTIES.index(d)))
    top = abs(signals[ranked[0]])
    largest_error = max(abs(r.error) for r in results)
    if top == 0 or top < CONTRADICTION_SHARE * largest_error:
        return Recommendation(contradictory=True)
    named = [ranked[0]] + [
        d for d in ranked[1:] if abs(signals[d]) >= ALTERNATIVE_SHARE * top
    ]
    return Recommendation(
        actions=tuple(
            Action(
                difficulty=d,
                kind="downgrade" if signals[d] > 0 else "train",
                model=models[d],
                signal=signals[d],
                alternative=i > 0,
            )
            for i, d in enumerate(named)
        )
    )


@dataclass(frozen=True)
class BalanceResult:
    """A balance evaluation's run.

    Attributes:
        models: The champion each played difficulty played
        pairings: Each pairing's result, in the order they ran
        signals: Each played difficulty's signal
        recommendation: What to change
    """

    models: Mapping[Difficulty, BalanceModel]
    pairings: list[PairingResult]
    signals: dict[Difficulty, float]
    recommendation: Recommendation

    @property
    def balanced(self) -> bool:
        """Whether every pairing played is `on_target`."""
        return all(r.verdict == "on_target" for r in self.pairings)

    @property
    def inconclusive(self) -> bool:
        """Whether a pairing is `inconclusive`."""
        return any(r.verdict == "inconclusive" for r in self.pairings)

    def next_step(self) -> str:
        """What to do next, in a sentence."""
        if self.balanced:
            return "Balanced: every pairing is on target, so nothing needs to change."
        if self.recommendation.actions:
            return (
                "Change one difficulty as recommended, then run this evaluation again."
            )
        if self.inconclusive:
            return (
                "Raise episodes in the balance config and run again: an "
                "inconclusive pairing's interval is too wide to judge."
            )
        return (
            "No single change: the pairings contradict each other, so compare "
            "their rates and choose a change by hand."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": {d: m.to_dict() for d, m in self.models.items()},
            "pairings": [r.to_dict() for r in self.pairings],
            "signals": dict(self.signals),
            "recommendations": self.recommendation.to_dict(),
            "balanced": self.balanced,
        }


def judge_pairings(
    results: list[PairingResult], models: Mapping[Difficulty, BalanceModel]
) -> BalanceResult:
    """The signals and the recommendation of every pairing's result."""
    signals = difficulty_signals(results)
    return BalanceResult(models, results, signals, recommend(results, signals, models))


class BalanceEvaluation:
    """Plays the configured pairings, in order, over a `SidePlayer`."""

    def __init__(
        self,
        config: BalanceConfig,
        layouts: Mapping[str, Sequence[str]],
        models: Mapping[Difficulty, BalanceModel],
        play: SidePlayer,
    ) -> None:
        """Create the evaluation.

        Args:
            config: The targets, episodes, scenarios and rooms
            layouts: Each map's layout as `GET /api/maps` sends it, by map type
            models: The champion each played difficulty plays
            play: Plays one map's rooms of one side

        Raises:
            ValueError: If the config's scenarios name a map not in layouts, or a
                map has no layout
        """
        self.config = config
        self.scenarios = build_scenarios(config.scenarios, layouts)
        self.models = models
        self._play = play

    @property
    def maps(self) -> list[str]:
        """The deck's maps, in its order."""
        return list(self.scenarios)

    def run(
        self, on_pairing: Callable[[PairingResult], None] | None = None
    ) -> BalanceResult:
        """Play every configured pairing, then judge them together.

        Args:
            on_pairing: Called with each pairing's result as it ends

        Raises:
            Whatever the side player raises
        """
        results = []
        for pairing in self.config.pairings():
            result = self.play_pairing(pairing)
            results.append(result)
            if on_pairing is not None:
                on_pairing(result)
        return judge_pairings(results, self.models)

    def play_pairing(self, pairing: Pairing) -> PairingResult:
        """Play a pairing from both sides, half its episodes each, on the same
        scenarios."""
        harder = self.models[pairing.harder].model_id
        easier = self.models[pairing.easier].model_id
        sides = [
            play_over_maps(
                lambda rooms, seed, agent=agent, opponent=opponent: self._play(
                    agent, opponent, rooms, seed
                ),
                self.scenarios,
                self.config.episodes // 2,
                self.config.num_envs,
                self.config.seed,
                pairing.index,
            )
            for agent, opponent in ((harder, easier), (easier, harder))
        ]
        return PairingResult(
            pairing,
            harder,
            easier,
            survivor_counts(sides[0]),
            survivor_counts(sides[1]),
        )


@dataclass(frozen=True)
class SideAgent:
    """A champion as the agent: its policy and its server steps per decision."""

    policy: Policy
    decision_steps: int


class EnvSidePlayer:
    """Plays a side's rooms on the stepped environment (or an env like it)."""

    def __init__(
        self,
        agents: Mapping[str, SideAgent],
        opponent: Callable[[str], Opponent],
        config: BalanceConfig,
        server_url: str,
        env_factory: EnvFactory = SteppedVecEnv,
    ) -> None:
        self._agents = agents
        self._opponent = opponent
        self._config = config
        self._server_url = server_url
        self._env_factory = env_factory

    def __call__(
        self,
        agent: str,
        opponent: str,
        rooms: list[list[Scenario]],
        seed: int,
    ) -> PolicyEvaluation:
        player = self._agents[agent]
        max_steps = self._config.max_episode_steps
        return play_rooms(
            player.policy,
            player.decision_steps,
            [self._opponent(opponent)],
            rooms,
            seed,
            RoomOptions(
                server_url=self._server_url,
                ticks_per_step=self._config.ticks_per_step,
                max_episode_steps=max_steps,
                termination_config=TerminationConfig.last_one_standing(1, max_steps),
                room_name_prefix="Balance",
                player_name="BalanceBot",
                env_factory=self._env_factory,
            ),
        )


def load_balance_player(
    registry: ModelRegistry,
    models: Mapping[Difficulty, BalanceModel],
    config: BalanceConfig,
    server_url: str,
    env_factory: EnvFactory = SteppedVecEnv,
) -> EnvSidePlayer:
    """Load every played champion, as an agent and as an opponent, and check that
    each can play at its own decision interval, before any room is created.

    Raises:
        DecisionIntervalError: If a model's decision_ticks is not a multiple of
            the config's ticks_per_step
        Whatever `ModelRegistry.get_sb3_model` raises for a model that cannot load
    """
    ticks_per_step = config.ticks_per_step
    for model in models.values():
        if not fits_step(model.decision_ticks, ticks_per_step):
            raise DecisionIntervalError(
                model.model_id, model.decision_ticks, ticks_per_step
            )
    agents: dict[str, SideAgent] = {}
    policies = FrozenPolicies(registry, "cpu")
    for model in models.values():
        policy, metadata = registry.get_sb3_model(
            model.model_id, device="cpu", seed=config.seed
        )
        agents[model.model_id] = SideAgent(
            policy, metadata.decision_ticks // ticks_per_step
        )
        # Loads the model as an opponent now, so a bad one fails before any room.
        fixed_model_opponent(policies, model.model_id, ticks_per_step)

    def opponent(model_id: str) -> Opponent:
        return fixed_model_opponent(policies, model_id, ticks_per_step)

    return EnvSidePlayer(agents, opponent, config, server_url, env_factory)

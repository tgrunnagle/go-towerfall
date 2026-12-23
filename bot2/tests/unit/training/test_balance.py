"""Unit tests for the balance evaluation (#482): config, champion selection,
both sides of a pairing, live-round scoring, verdicts, signals and
recommendations."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from bot.gym import SteppedVecEnv
from bot.gym.model_opponent import ModelOpponent
from bot.gym.stepped_env import derive_seed
from bot.models.scenarios import Scenario
from bot.training.balance import (
    BalanceConfig,
    BalanceConfigError,
    BalanceError,
    BalanceEvaluation,
    BalanceModel,
    Pairing,
    PairingResult,
    SideCounts,
    load_balance_config,
    load_balance_player,
    select_models,
)
from bot.training.champion_gate import deal_rooms, split_episodes
from bot.training.opponent_pool import DecisionIntervalError
from bot.training.policy_rollout import PolicyEvaluation
from bot.training.registry import Difficulty, ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.test_champion_gate import (
    LAYOUTS,
    MAPS,
    FakeScenarioEnv,
)

PAIRING = {p.key: p for p in BalanceConfig().pairings()}
"""The three pairings at their default targets and tolerance."""


def _model(
    difficulty: Difficulty,
    champion: int = 0,
    decision_ticks: int = 4,
    earlier: str | None = None,
) -> BalanceModel:
    return BalanceModel(
        difficulty=difficulty,
        model_id=f"{difficulty}-{champion}",
        champion=champion,
        decision_ticks=decision_ticks,
        earlier=earlier,
    )


MODELS: dict[Difficulty, BalanceModel] = {
    "easy": _model("easy", 1, 24, "easy-0"),
    "medium": _model("medium", 2, 12, "medium-1"),
    "hard": _model("hard", 0, 4),
}


def _result(pairing: Pairing, wins: int, losses: int, draws: int = 0) -> PairingResult:
    """A pairing whose harder bot won and lost these episodes, all as the agent."""
    return PairingResult(
        pairing,
        MODELS[pairing.harder].model_id,
        MODELS[pairing.easier].model_id,
        SideCounts(wins, losses, draws),
        SideCounts(0, 0, 0),
    )


def _evaluation(outcomes: Sequence[tuple[str, bool]]) -> PolicyEvaluation:
    """Episodes with these outcomes and trades."""
    evaluation = PolicyEvaluation()
    for outcome, trade in outcomes:
        evaluation.rewards.append(0.0)
        evaluation.lengths.append(1)
        evaluation.kills.append(int(outcome == "win"))
        evaluation.deaths.append(int(outcome == "loss"))
        evaluation.outcomes.append(outcome)
        evaluation.causes.append(None)
        evaluation.trades.append(trade)
        evaluation.catches.append(0)
        evaluation.shots.append(0)
        evaluation.dashes.append(0)
        evaluation.arrow_pickups.append(0)
        evaluation.item_pickups.append(0)
        evaluation.scenarios.append(None)
    return evaluation


class RecordingPlayer:
    """A side player that records the rooms it is given and plays each episode
    from a script of outcomes per agent, in order."""

    def __init__(self, scripts: dict[str, list[str]] | None = None) -> None:
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.calls: list[tuple[str, str, list[list[Scenario]], int]] = []

    def __call__(
        self, agent: str, opponent: str, rooms: list[list[Scenario]], seed: int
    ) -> PolicyEvaluation:
        self.calls.append((agent, opponent, rooms, seed))
        script = self.scripts.get(agent, [])
        episodes = sum(len(r) for r in rooms)
        played = [script.pop(0) if script else "draw" for _ in range(episodes)]
        return _evaluation([(o, False) for o in played])


class TestBalanceConfig:
    def test_defaults(self) -> None:
        config = BalanceConfig()
        assert [(p.name, p.target) for p in config.pairings()] == [
            ("medium-easy", 0.75),
            ("hard-medium", 0.75),
            ("hard-easy", 0.90),
        ]
        assert config.tolerance == 0.05
        assert config.episodes == 3_584
        assert config.num_envs == 16
        assert config.max_episode_steps == 750
        assert config.ticks_per_step == 4
        assert config.seed == 0

    def test_targets_name_the_pairings_played(self) -> None:
        config = BalanceConfig.model_validate({"targets": {"hard_easy": 0.8}})
        assert [(p.name, p.target, p.index) for p in config.pairings()] == [
            ("hard-easy", 0.8, 2)
        ]

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"episodes": 3}, "must be even"),
            ({"episodes": 0}, "greater than or equal to 2"),
            ({"targets": {}}, "names no pairing"),
            ({"targets": None}, "names no pairing"),
            ({"targets": {"hard_easy": 0.98}}, "leaves [0, 1]"),
            ({"targets": {"medium_easy": 0.02}}, "leaves [0, 1]"),
            ({"tolerance": 0.3}, "leaves [0, 1]"),
            ({"bogus": 1}, "bogus"),
            ({"targets": {"easy_hard": 0.5}}, "easy_hard"),
        ],
    )
    def test_refused(
        self, tmp_path: Path, values: dict[str, Any], message: str
    ) -> None:
        import yaml

        path = tmp_path / "balance.yaml"
        path.write_text(yaml.safe_dump(values))
        with pytest.raises(BalanceConfigError) as refused:
            load_balance_config(path)
        assert message in str(refused.value)
        assert str(path) in str(refused.value)

    def test_band_reaching_one_is_accepted(self) -> None:
        config = BalanceConfig.model_validate({"targets": {"hard_easy": 0.95}})
        assert config.pairings()[0].band[1] == pytest.approx(1.0)


class TestBalanceModels:
    def test_newest_champions_or_named(self, tmp_path: Path) -> None:
        """AC1.1: on a registry of easy champions 0 and 1, medium 0 and hard 0 to
        2, the evaluation plays easy 1, medium 0 and hard 2; --hard names hard 1."""
        registry = ModelRegistry(tmp_path / "champions")
        add_sb3_model(registry)  # not a champion
        ids: dict[tuple[str, int], str] = {}
        champions: list[tuple[Difficulty, int]] = [
            ("hard", 0),
            ("easy", 0),
            ("hard", 1),
            ("medium", 0),
            ("easy", 1),
            ("hard", 2),
        ]
        for difficulty, champion in champions:
            ids[(difficulty, champion)] = add_sb3_model(
                registry, difficulty=difficulty, champion=champion
            )
        pairings = BalanceConfig().pairings()
        none: dict[Difficulty, str | None] = {
            "easy": None,
            "medium": None,
            "hard": None,
        }

        models = select_models(registry, pairings, none)
        assert {d: (m.model_id, m.champion) for d, m in models.items()} == {
            "easy": (ids[("easy", 1)], 1),
            "medium": (ids[("medium", 0)], 0),
            "hard": (ids[("hard", 2)], 2),
        }
        assert models["easy"].earlier == ids[("easy", 0)]
        assert models["medium"].earlier is None
        assert models["hard"].earlier == ids[("hard", 1)]

        models = select_models(registry, pairings, {**none, "hard": ids[("hard", 1)]})
        assert models["hard"].model_id == ids[("hard", 1)]
        assert models["hard"].champion == 1
        assert models["hard"].earlier == ids[("hard", 0)]
        assert models["easy"].model_id == ids[("easy", 1)]

    def test_refusals(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "champions")
        plain = add_sb3_model(registry)
        easy = add_sb3_model(registry, difficulty="easy", champion=0)
        medium = add_sb3_model(registry, difficulty="medium", champion=0)
        all_three = BalanceConfig().pairings()
        medium_easy = BalanceConfig.model_validate(
            {"targets": {"medium_easy": 0.75}}
        ).pairings()
        cases: list[tuple[list[Pairing], dict[Difficulty, str | None], str]] = [
            (all_three, {}, "No hard champion"),
            (medium_easy, {"hard": medium}, "no configured pairing plays hard"),
            (medium_easy, {"easy": "ppo_gen_099"}, "'ppo_gen_099' is not in the"),
            (medium_easy, {"easy": medium}, "not a easy champion (medium champion 0)"),
            (medium_easy, {"medium": plain}, "not a medium champion (not a champion)"),
        ]
        for pairings, named, message in cases:
            with pytest.raises(BalanceError) as refused:
                select_models(registry, pairings, named)
            assert message in str(refused.value), message
        assert (
            select_models(registry, medium_easy, {"easy": easy})["easy"].champion == 0
        )


class TestBalance:
    def test_plays_both_sides(self, tmp_path: Path) -> None:
        """AC1.2: a pairing of 3,584 episodes plays 1,792 with the harder bot as
        the agent and 1,792 with the easier one, on the same scenarios, spread over
        the maps as the gate spreads a cell's; each bot plays at its own
        decision_ticks on both sides."""
        config = BalanceConfig.model_validate({"targets": {"hard_medium": 0.75}})
        player = RecordingPlayer()
        evaluation = BalanceEvaluation(config, LAYOUTS, MODELS, player)
        evaluation.run()

        sides = {
            agent: [c for c in player.calls if c[0] == agent]
            for agent in ("hard-0", "medium-2")
        }
        assert {c[1] for c in sides["hard-0"]} == {"medium-2"}
        assert {c[1] for c in sides["medium-2"]} == {"hard-0"}
        for calls in sides.values():
            assert sum(len(room) for c in calls for room in c[2]) == 1_792
        # The same rooms and seeds on both sides, map by map.
        assert [c[2:] for c in sides["hard-0"]] == [c[2:] for c in sides["medium-2"]]
        # As the gate deals a cell: split over the maps, each dealt and seeded
        # from the seed, the pairing's place (hard-medium is 1) and the map's.
        shares = split_episodes(1_792, list(MAPS))
        expected = [
            (
                deal_rooms(
                    m,
                    evaluation.scenarios[m],
                    shares[m],
                    16,
                    derive_seed(0, 1, i),
                ),
                derive_seed(0, 1, i),
            )
            for i, m in enumerate(MAPS)
        ]
        assert [c[2:] for c in sides["hard-0"]] == expected
        per_scenario: dict[Scenario, int] = {}
        for c in sides["hard-0"]:
            for room in c[2]:
                for scenario in room:
                    per_scenario[scenario] = per_scenario.get(scenario, 0) + 1
        foundry = [n for s, n in per_scenario.items() if s.map_type == "foundry"]
        assert len(foundry) == 32 and set(foundry) == {8}

        # On the stepped env, each bot plays at its own interval on both sides.
        registry = ModelRegistry(tmp_path / "champions")
        hard = add_sb3_model(registry, difficulty="hard", champion=0, decision_ticks=4)
        medium = add_sb3_model(
            registry, difficulty="medium", champion=0, decision_ticks=12
        )
        models = select_models(
            registry, config.pairings(), {"easy": None, "medium": None, "hard": None}
        )
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        small = BalanceConfig.model_validate(
            {
                "targets": {"hard_medium": 0.75},
                "episodes": 4,
                "scenarios": {"maps": ["default"]},
                "num_envs": 2,
            }
        )
        real = load_balance_player(registry, models, small, "http://fake", env_factory)
        results = BalanceEvaluation(small, LAYOUTS, models, real).run()
        assert [(e.ticks_per_step, e.decision_steps) for e in envs] == [(4, 1), (4, 3)]
        assert [len(e.opponents) for e in envs] == [1, 1]
        # The opponent model of each side decides at its own interval.
        for env, opponent_id, ticks in [(envs[0], medium, 12), (envs[1], hard, 4)]:
            opponent = env.opponents[0]
            assert isinstance(opponent, ModelOpponent)
            assert opponent._decision_ticks is not None
            assert opponent._decision_ticks(opponent_id) == ticks
        assert all(e.closed for e in envs)
        assert [e.kwargs["room_name_prefix"] for e in envs] == ["Balance"] * 2
        assert results[0].episodes == 4

    def test_pools_both_sides(self) -> None:
        """AC1.3: the harder bot's wins are its wins as the agent plus the easier
        bot's losses as the agent."""
        config = BalanceConfig.model_validate({"targets": {"medium_easy": 0.75}})
        player = RecordingPlayer(
            {
                "medium-2": ["win"] * 1_300 + ["loss"] * 450 + ["draw"] * 42,
                "easy-1": ["win"] * 410 + ["loss"] * 1_330 + ["draw"] * 52,
            }
        )
        (pairing,) = BalanceEvaluation(config, LAYOUTS, MODELS, player).run()

        assert pairing.as_harder == SideCounts(1_300, 450, 42)
        assert pairing.as_easier == SideCounts(410, 1_330, 52)
        assert pairing.wins == 2_630
        assert pairing.losses == 860
        assert pairing.decisive == 3_490
        assert pairing.draws == 94
        assert pairing.episodes == 3_584
        assert pairing.rate == pytest.approx(2_630 / 3_490)
        assert round(pairing.rate, 3) == 0.754
        report = pairing.to_dict()
        assert (report["wins"], report["losses"], report["draws"]) == (2_630, 860, 94)

    def test_unknown_map_is_refused(self) -> None:
        # A map the game knows but these layouts, the server's, lack.
        config = BalanceConfig.model_validate({"scenarios": {"maps": ["cloud_castle"]}})
        with pytest.raises(ValueError, match="cloud_castle not among the server's"):
            BalanceEvaluation(config, LAYOUTS, MODELS, RecordingPlayer())

    def test_intervals_must_fit_the_step(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "champions")
        add_sb3_model(registry, difficulty="easy", champion=0, decision_ticks=6)
        add_sb3_model(registry, difficulty="medium", champion=0)
        config = BalanceConfig.model_validate({"targets": {"medium_easy": 0.75}})
        models = select_models(registry, config.pairings(), {})
        envs: list[FakeScenarioEnv] = []

        def env_factory(**kwargs: Any) -> FakeScenarioEnv:
            envs.append(FakeScenarioEnv(**kwargs))
            return envs[-1]

        with pytest.raises(DecisionIntervalError, match="decides every 6 ticks"):
            load_balance_player(registry, models, config, "http://fake", env_factory)
        assert envs == []


class DeathScriptEnv(SteppedVecEnv):
    """A stepped env on the fake server whose rooms each have a death scripted
    before every step."""

    def __init__(
        self,
        *args: Any,
        server: FakeTrainingServer,
        deaths: Callable[[FakeTrainingServer, int], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, transport=server.transport, **kwargs)
        self._server = server
        self._deaths = deaths

    def step_wait(self) -> Any:
        for room in self._rooms:
            self._deaths(self._server, self._server.room_index(room.room_id))
        return super().step_wait()


class TestBalanceScoring:
    @staticmethod
    def _play(
        tmp_path: Path, deaths: list[Callable[[FakeTrainingServer, int], None]]
    ) -> PairingResult:
        """Play medium-easy for one episode per side on the fake server, with the
        deaths of each side's rooms scripted: first medium as the agent, then easy."""
        registry = ModelRegistry(tmp_path / "champions")
        add_sb3_model(registry, difficulty="easy", champion=0, decision_ticks=8)
        add_sb3_model(registry, difficulty="medium", champion=0)
        config = BalanceConfig.model_validate(
            {
                "targets": {"medium_easy": 0.75},
                "episodes": 2,
                "scenarios": {"maps": ["foundry"], "spikes": "on"},
                "num_envs": 1,
                "max_episode_steps": 5,
            }
        )
        models = select_models(registry, config.pairings(), {})
        server = FakeTrainingServer()
        envs: list[DeathScriptEnv] = []

        def env_factory(**kwargs: Any) -> DeathScriptEnv:
            envs.append(
                DeathScriptEnv(server=server, deaths=deaths[len(envs)], **kwargs)
            )
            return envs[-1]

        player = load_balance_player(
            registry, models, config, "http://fake", env_factory
        )
        (result,) = BalanceEvaluation(config, server.layouts, models, player).run()
        assert len(envs) == 2
        assert all(env._created_rooms == [] for env in envs)
        return result

    def test_survivor_wins(self, tmp_path: Path) -> None:
        """AC1.4: the easier bot dying on spikes is a win for the harder one, on
        either side; both dying in one step is a draw, on either side."""
        spikes = self._play(
            tmp_path / "spikes",
            [
                # Medium is the agent: its opponent, easy, dies on spikes.
                lambda server, room: server.kill_opponent_by_hazard(room),
                # Easy is the agent and dies on spikes.
                lambda server, room: server.kill_agent_by_hazard(room),
            ],
        )
        assert spikes.as_harder == SideCounts(1, 0, 0)
        assert spikes.as_easier == SideCounts(0, 1, 0)
        assert (spikes.wins, spikes.losses, spikes.draws) == (2, 0, 0)

        def trade(server: FakeTrainingServer, room: int) -> None:
            server.kill_agent(room)
            server.kill_opponent(room)

        trades = self._play(tmp_path / "trades", [trade, trade])
        assert trades.as_harder == SideCounts(0, 0, 1)
        assert trades.as_easier == SideCounts(0, 0, 1)
        assert (trades.wins, trades.losses, trades.draws) == (0, 0, 2)

        # The harder bot dying on spikes is, as plainly, its loss on either side.
        harder_dies = self._play(
            tmp_path / "harder",
            [
                lambda server, room: server.kill_agent_by_hazard(room),
                lambda server, room: server.kill_opponent_by_hazard(room),
            ],
        )
        assert (harder_dies.wins, harder_dies.losses) == (0, 2)

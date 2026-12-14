"""Unit tests for the self-play opponent pool, on a temporary registry."""

import logging
from collections import Counter
from pathlib import Path

import pytest

from bot.training.opponent_pool import OpponentPool
from bot.training.orchestrator_config import OpponentSampling
from bot.training.registry import ModelRegistry, TrainingMetrics, model_registry
from tests.unit.fixed_spaces_env import OLD_SPACES, FixedSpacesEnv
from tests.unit.native_registry_entry import add_native_entry
from tests.unit.registry_models import add_sb3_model

ENVS = 10
EPISODES = 1000


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "registry")


def draw_all(pool: OpponentPool) -> Counter[str | None]:
    """Draws of 10,000 episode starts."""
    return Counter(pool.draw(i, n) for i in range(ENVS) for n in range(EPISODES))


def add_model_at(
    registry: ModelRegistry, commit: str | None, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Register a model as a trainer running from a commit does."""
    monkeypatch.setattr(model_registry, "checkout_commit", lambda: commit)
    return add_sb3_model(registry)


class TestOpponentPool:
    """Who plays each episode, and which registry models can."""

    def test_sampling_proportions(self, registry: ModelRegistry) -> None:
        """AC2.2: 50% latest, 30% earlier, 20% rule-based, within 2 points."""
        ids = [add_sb3_model(registry) for _ in range(4)]
        draws = draw_all(OpponentPool(registry, seed=0))
        assert draws[ids[-1]] / 10_000 == pytest.approx(0.5, abs=0.02)
        assert sum(draws[i] for i in ids[:-1]) / 10_000 == pytest.approx(0.3, abs=0.02)
        assert draws[None] / 10_000 == pytest.approx(0.2, abs=0.02)
        # The earlier models share their part evenly.
        assert all(draws[i] / 10_000 == pytest.approx(0.1, abs=0.02) for i in ids[:-1])

    def test_weights_are_config(self, registry: ModelRegistry) -> None:
        ids = [add_sb3_model(registry) for _ in range(2)]
        sampling = OpponentSampling(latest=0.0, earlier=1.0, rule_based=0.0)
        assert draw_all(OpponentPool(registry, sampling, seed=0)) == {ids[0]: 10_000}

    def test_small_pool_fallbacks(self, registry: ModelRegistry) -> None:
        """AC2.3: rule-based only when empty; one model takes both shares."""
        assert draw_all(OpponentPool(registry, seed=0)) == {None: 10_000}
        model_id = add_sb3_model(registry)
        draws = draw_all(OpponentPool(registry, seed=0))
        assert set(draws) == {None, model_id}
        assert draws[model_id] / 10_000 == pytest.approx(0.8, abs=0.02)

    def test_draws_repeat_with_the_seed(self, registry: ModelRegistry) -> None:
        for _ in range(3):
            add_sb3_model(registry)
        first, again, other = (OpponentPool(registry, seed=s) for s in (1, 1, 2))
        draws = [
            [pool.draw(i, n) for i in range(4) for n in range(50)]
            for pool in (first, again, other)
        ]
        assert draws[0] == draws[1] != draws[2]

    def test_mismatched_architecture_excluded(
        self, registry: ModelRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC2.4: other observation sizes, action dims and formats stay out,
        each named in the log once."""
        model_id = add_sb3_model(registry)
        excluded = [
            add_sb3_model(registry, env=FixedSpacesEnv(size, dims))
            for size, dims in OLD_SPACES
        ]
        metrics = registry.get_metadata(model_id).training_metrics
        assert isinstance(metrics, TrainingMetrics)
        excluded.append(
            add_native_entry(registry, registry.get_next_generation(), metrics)
        )
        with caplog.at_level(logging.WARNING):
            pool = OpponentPool(registry, seed=0)
            pool.refresh()
        assert pool.model_ids == [model_id]
        assert pool.latest == model_id
        assert set(draw_all(pool)) == {None, model_id}
        messages = [record.getMessage() for record in caplog.records]
        assert [sum(i in m for m in messages) for i in excluded] == [1] * len(excluded)
        assert not any(model_id in m for m in messages)

    def test_different_commits_warn_once(
        self,
        registry: ModelRegistry,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC3.2 of #280: one warning names the models of each commit."""
        commits = ["a" * 40, "b" * 40, "a" * 40, None]
        ids = [add_model_at(registry, commit, monkeypatch) for commit in commits]
        with caplog.at_level(logging.WARNING):
            pool = OpponentPool(registry, seed=0)
            pool.refresh()
        # None of the models is refused.
        assert pool.model_ids == ids
        [record] = caplog.records
        message = record.getMessage()
        assert f"{ids[0]}, {ids[2]} at {'a' * 12}" in message
        assert f"{ids[1]} at {'b' * 12}" in message

    @pytest.mark.parametrize(
        "commits", [[], ["a" * 40], ["a" * 40] * 2, ["a" * 40, None], [None, None]]
    )
    def test_one_commit_does_not_warn(
        self,
        registry: ModelRegistry,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
        commits: list[str | None],
    ) -> None:
        """AC3.2 of #280: a model of unknown commit is not a second one."""
        for commit in commits:
            add_model_at(registry, commit, monkeypatch)
        with caplog.at_level(logging.WARNING):
            OpponentPool(registry, seed=0)
        assert caplog.records == []

    def test_refresh_adds_new_models(self, registry: ModelRegistry) -> None:
        pool = OpponentPool(registry, seed=0)
        assert pool.latest is None
        ids = [add_sb3_model(registry) for _ in range(2)]
        assert pool.model_ids == []
        pool.refresh()
        assert pool.model_ids == ids
        assert pool.latest == ids[1]

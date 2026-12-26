"""The models and results kept from past training runs, in bot2/reference/.

Their model files are Git LFS objects that CI does not fetch, so these tests read
only the metadata and the results.
"""

import csv
from pathlib import Path

from bot.training.registry import ModelRegistry

NETWORK_COMPARISON = Path(__file__).parents[4] / "reference" / "network_comparison"
SEEDS = (0, 100, 200)
ARMS = ("mlp256", "mlp512", "slots", "gamma998", "lr15")


class TestNetworkComparison:
    def test_registry_lists_the_runs_the_readme_names(self) -> None:
        models = ModelRegistry(NETWORK_COMPARISON).list_models()
        kinds = {
            model.model_id: (model.notes, model.hyperparameters["network"]["kind"])
            for model in models
        }
        assert kinds == {
            "ppo_gen_000": ("mlp256-s0", "mlp"),
            "ppo_gen_001": ("mlp256-s100", "mlp"),
            "ppo_gen_002": ("mlp256-s200", "mlp"),
            "ppo_gen_006": ("slots-s0", "slots"),
            "ppo_gen_007": ("slots-s100", "slots"),
            "ppo_gen_008": ("slots-s200", "slots"),
        }

    def test_every_pairing_has_its_matches(self) -> None:
        with (NETWORK_COMPARISON / "pairings.csv").open(encoding="utf-8") as file:
            played = {
                (row["run"], row["opponent"], row["format"]): sum(
                    int(row[result]) for result in ("wins", "losses", "draws")
                )
                for row in csv.DictReader(file)
            }
        expected = {}
        for arm in ARMS:
            for run in (f"{arm}-s{seed}" for seed in SEEDS):
                expected[run, "rule_based", "one_life"] = 448
                expected[run, "rule_based", "kill_target"] = 448
                if arm == "mlp256":
                    continue
                for seed in SEEDS:
                    expected[run, f"mlp256-s{seed}", "one_life"] = 1792
                    expected[run, f"mlp256-s{seed}", "kill_target"] = 448
        assert played == expected

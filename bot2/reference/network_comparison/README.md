# The network comparison's models and results

What is worth keeping of the 15 training runs behind the default network (#507, #514): six models
to measure a new training run against, every match result, and the training curves. None of it is
in the Bot Service's image, and only a test of these files reads it.

## The runs

Each run trained a new network for 20,000,000 decisions with
[`config/network_base.yaml`](../../config/network_base.yaml), at 12 ticks (240 ms) per decision. A run
is named `<arm>-s<seed>`, with seeds 0, 100 and 200. An arm changes one thing of that spec:

| Arm | Change | Models here |
|---|---|---|
| `mlp256` | none: `mlp`, 256 × 2, tanh, the default | `ppo_gen_000`, `ppo_gen_001`, `ppo_gen_002` |
| `mlp512` | 512 × 2, tanh | none |
| `slots` | `kind: slots`, 256 × 2, relu | `ppo_gen_006`, `ppo_gen_007`, `ppo_gen_008` |
| `gamma998` | `gamma` 0.998 | none |
| `lr15` | learning rate starts at 1.5e-4 | none |

The models are in the order of the seeds, and each one's `notes` names its run. They are the final
models of the runs, with their optimizer state. `mlp256` is here because a new candidate is measured
against its three models, and `slots` because it did best against the rule-based bot. The other
arms' models were not kept: their results are here, and their specs can be run again.

## Results

Pooled over the 9 pairings of an arm's three models with the three `mlp256` ones, as shares of the
matches that were not draws:

| Arm | One life | Pairings ahead, of 9 | First to 5 kills |
|---|---|---|---|
| `mlp512` | 50.8% | 6 | 54.8% |
| `slots` | 50.3% | 5 | 55.1% |
| `gamma998` | 50.6% | 7 | 54.6% |
| `lr15` | 47.2% | 0 | 42.6% |

An arm had to be ahead in all 9 one-life pairings to replace the default, so none did. Win rates
against `rule_based`, per seed:

| Arm | One life | First to 5 kills |
|---|---|---|
| `mlp256` | 32.2%, 32.5%, 28.4% | 14.1%, 12.3%, 11.6% |
| `mlp512` | 35.0%, 45.1%, 41.2% | 17.8%, 23.1%, 19.3% |
| `slots` | 48.8%, 40.2%, 45.3% | 33.3%, 28.7%, 33.4% |
| `gamma998` | 33.2%, 37.2%, 38.3% | 12.0%, 12.0%, 11.5% |
| `lr15` | 25.5%, 27.0%, 25.2% | 7.3%, 4.9%, 6.2% |

All of these models are weaker than the shipped ones, which beat `rule_based`: they are yardsticks
for runs of the same length, not bots to ship.

## Files

- `pairings.csv`: each pairing's wins, losses and draws of `run` against `opponent`, 1,792 one-life
  matches (`one_life`) and 448 to 5 kills (`kill_target`), half from each side; 448 of each against
  `rule_based`. Rooms used every map and scenario.
- `training_curves.csv`: what the trainer logged every 1,536,000 decisions, per lineup, to see
  whether a new run is ahead of or behind these at the same point. `won_percent`, `kills`, `deaths`
  and `episode_steps` are the log's rolling figures against opponents of the lineup, not an evaluation.
- `hiding/`: reports of the [hiding test](../../../docs/architecture/bot/hiding-test.md) for `mlp256-s0`
  and `slots-s0`, in both formats.
- `index.yaml` and `models/`: a [model registry](../../../docs/architecture/bot/registry.md). In the
  metadata, the training metrics are 0 and there are no evaluations: read `pairings.csv`.

## Using the models

The model files are in Git LFS and are left out of a normal clone, pull and CI job. Fetch them, from
the repository root, with:

```bash
git lfs pull --include=bot2/reference --exclude=
```

To play a new run against them, start its registry as a copy of this one, from `bot2/`, so that its
snapshots are numbered after these models:

```bash
cp -r reference/network_comparison ./my_registry
uv run python scripts/train_lineups.py <spec>.yaml --registry ./my_registry \
    --url http://localhost:<backend port> --out checkpoints/my_run
uv run python -m bot.cli model evaluate <model id> --opponent ppo_gen_000 --registry ./my_registry \
    --server http://localhost:<backend port> --episodes 1792 --num-envs 64
```

`model evaluate` plays one-life matches on the default map unless `--config` names a training config
with others, so compare its figures with each other, not with `pairings.csv`.

In such a registry a `pool` seat draws these models too. A lineup can name them as opponents, and
`--init-model-id` can start a run from one.

A change to the observation or the controls makes the models unusable, as it does every model. Delete
them then, and keep the results.

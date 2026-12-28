# Balance evaluation

> **Covers**: The balance evaluation: the easy, medium and hard champions playing each other, the
> pairings, live-round scoring, verdicts, signals, recommendations, the balance config, `bot model
> balance` and its report.
>
> **Code**:
> [`bot2/src/bot/training/balance.py`](../../../bot2/src/bot/training/balance.py),
> [`bot2/src/bot/cli/commands/model.py`](../../../bot2/src/bot/cli/commands/model.py),
> [`bot2/config/balance.yaml`](../../../bot2/config/balance.yaml)
>
> **Related**: [Champion gate](champion-gate.md), [Evaluation and champion
> pipeline](evaluation-and-champions.md), [Model registry and metrics](registry.md)

## Balance Evaluation (`training/balance.py`)

| Reference | Description |
|-----------|-------------|
| [balance.py](../../../bot2/src/bot/training/balance.py) | `BalanceConfig`, `load_balance_config()`, `select_models()`, `BalanceEvaluation`, `EnvSidePlayer`, `load_balance_player()`, `survivor_counts()`, `pairing_verdict()`, `pairing_error()`, `difficulty_signals()`, `recommend()`, `BalanceResult` - The balance evaluation |
| [balance.yaml](../../../bot2/config/balance.yaml) | The balance config, with the defaults |
| [champion_gate.py](../../../bot2/src/bot/training/champion_gate.py) | `play_over_maps()`, `play_rooms()` - The dealing and the rooms it shares with the champion gate |

The champion gate judges each difficulty against its own lineage and the rule-based bot only, so
nothing there measures whether medium beats easy, or by how much. The balance evaluation does. It
starts no training, records nothing in the registry and replaces no champion: a person acts on its
report. Difficulty and champion are as [Champion gate](champion-gate.md) defines them, and lineage
as [Champion pipeline](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy)
does. Its own terms:

- **Pairing**: two difficulties, the **harder** and the **easier**, whose champions play each other
  1v1.
- **Target**: the decisive win rate the harder bot should have in a pairing. Its **band** is the
  target plus or minus the tolerance.
- **Balance evaluation**: one run over the configured pairings, with a verdict for each.
- **Downgrade**: play an earlier champion of the same lineage at a difficulty.

**Pairings.** Three, run in this order (`PAIRINGS`), with these default targets: medium-easy 0.75,
hard-medium 0.75, hard-easy 0.90, each ± 0.05.

**Champions.** Each difficulty a configured pairing plays plays its champion with the highest
number in the registry, or the one `--easy`, `--medium` or `--hard` names (`select_models`, which
reads metadata only). The choice is made once, at the start. Each pick also records the ID of its
lineage's champion one number lower, which a downgrade names.

**Both sides.** In 1v1 the agent always joins first, so each pairing is played from both sides: the
harder bot is the agent in half its episodes and the easier bot in the other half
(`BalanceEvaluation.play_pairing`). Each half is dealt as the champion gate deals a cell
(`play_over_maps`, shared with the gate): split evenly over the scenario deck's maps, each map's
share dealt into at most `num_envs` rooms from a seed derived from the config's seed, the pairing's
place among all three (so a config naming one pairing deals it as a full run would) and the map's.
Both halves get the same seeds, so they play the same scenarios. Each bot plays at its own
`decision_ticks` on both sides, as the agent (`EnvSidePlayer`, in steps of the config's
`ticks_per_step`) and as the opponent (`fixed_model_opponent`). Rooms are named `Balance_*` and
closed after each map.

**Scoring.** An episode is scored as a live round ([Matches](../backend/matches.md#matches)): it
goes to the bot alive when the other died, whatever killed it, spikes included. Both dying in one
server step, and the step limit, are draws. The rooms end episodes with
`TerminationConfig.last_one_standing(1, max_episode_steps)`, which judges all but the trade, and a
trade (`PolicyEvaluation.trades`) counts as a draw (`survivor_counts`). The champion gate's 1v1
cells judge differently (a trade is a loss for the agent and an opponent's death on spikes a draw),
which would make the rate depend on which bot is the agent. The harder bot's wins are its wins as
the agent plus the easier bot's losses as the agent; its rate is its decisive win rate over both
halves (`PairingResult`).

**Verdict.** Each pairing compares the 95% Wilson interval of its rate (`wilson_interval`) with its
band (`pairing_verdict`):

| Verdict | When |
|---|---|
| `on_target` | the whole interval is inside the band |
| `too_high` | the whole interval is above the band |
| `too_low` | the whole interval is below the band |
| `inconclusive` | anything else, including no decisive episode |

At 3,584 decisive episodes and a rate of 0.75 the interval is about ± 0.014, well inside a ± 0.05
band; at 224 it is about ± 0.057, wider than the band, so it can never read `on_target`.

**Signal.** A pairing's **error** is the log-odds of its rate minus the log-odds of its target,
positive when the harder bot wins too much (`pairing_error`). The rate for this is (harder wins +
0.5) / (decisive + 1), so a pairing won every time stays finite; a pairing with no decisive episode
has error 0. A difficulty's **signal** is the sum of the errors of the pairings where it is the
harder, minus those where it is the easier (`difficulty_signals`): positive is too strong, negative
too weak. Errors, not counts of verdicts: a ± 0.05 band is wider in log-odds at 0.90 than at 0.75,
so when only easy is too weak, hard-easy can still read `on_target`, and a count would tie easy
with medium.

**Recommendation** (`recommend`). Made only when a pairing is `too_high` or `too_low`. The
candidates are the difficulties of those pairings. The one whose signal is largest in size is
named, `downgrade` if positive and `train` if negative, and another candidate within 20% of its
size is named too, as an alternative (ties go to the easier difficulty first). If that size is less
than half the largest error's, the pairings contradict each other and no difficulty is named. A
`downgrade` names the ID of the champion one number lower. For champion 0 the report says there is
no earlier one, and when the champion one number lower is not in the registry it says so; either
way its `earlier_champion` is null.

| Rates: medium-easy, hard-medium, hard-easy | Errors | Signals: easy, medium, hard | Report |
|---|---|---|---|
| 0.832, 0.750, 0.937 | +0.5, 0, +0.5 | -1.0, +0.5, +0.5 | train easy |
| 0.832, 0.645, 0.900 | +0.5, -0.5, 0 | -0.5, +1.0, -0.5 | downgrade medium |
| 0.832, 0.750, 0.900 | +0.5, 0, 0 | -0.5, +0.5, 0 | train easy, or downgrade medium |
| 0.832, 0.832, 0.845 | +0.5, +0.5, -0.5 | 0, 0, 0 | no single change: the pairings contradict each other |

**The balance config** (`BalanceConfig`, a YAML file read with `yaml.safe_load` and validated by
Pydantic with `extra="forbid"`, `load_balance_config`) holds `targets` (`medium_easy`,
`hard_medium`, `hard_easy`, each strictly between 0 and 1; a config that gives `targets` plays only the pairings it
names, at least one, and without it all three play at their default targets), `tolerance` (default
0.05), `episodes` per pairing (default 3,584, even, at least 2), and `scenarios`, `num_envs`,
`max_episode_steps`, `ticks_per_step` and `seed` with the gate config's meanings and defaults (see
[Champion gate](champion-gate.md#champion-gate-trainingchampion_gatepy)). An unknown key, an
odd `episodes`, a target of 0 or 1 (whose log-odds are infinite), a `targets` naming no pairing (empty or null), or a band that leaves [0, 1] is
refused with `BalanceConfigError`, naming the file and the field. An empty file is the defaults.
[bot2/config/balance.yaml](../../../bot2/config/balance.yaml) is the maintainer's config, at the
defaults. One run at the defaults is 10,752 episodes, over twice a full gate, and cannot be resumed;
a config naming one pairing remeasures only its rate.

`bot model balance --config <balance.yaml> [--registry <r>] [--easy <id>] [--medium <id>] [--hard <id>] [--server <url>] [--report <file>]`
runs it, with `model gate`'s defaults for `--registry` (`./model_registry`) and `--server`. It loads
every played champion and reads the maps from the server (`server_layouts`) before any room is
created, prints the champions, pairings and scenarios, then a line per pairing as it ends, then a
table (pairing, models, episodes, wins, losses, draws, rate, interval, target, verdict), the
signals, the recommendation and what to do next: with a recommendation, to change one difficulty
and run this again; with none and an `inconclusive` pairing, to raise `episodes`; when balanced,
that nothing needs to change; otherwise, that the pairings contradict each other.

`--report` writes the same as JSON once every pairing has ended: `models` (per difficulty its
`model_id`, `champion`, `decision_ticks` and `earlier_champion`), `pairings` (each with `pairing`,
`harder`, `easier`, `harder_model`, `easier_model`, `episodes`, `wins`, `losses`, `draws`, `rate`,
`interval`, `target`, `band`, `verdict`, `error`, and the counts of each side, `as_harder` and
`as_easier`, from that side's agent's view), `signals`, `recommendations` (`contradictory` and
`actions`, each with `difficulty`, `action`, `model_id`, `earlier_champion`, `signal`,
`alternative` and `text`) and `balanced`. A run that fails writes no report, as recommendations need
every pairing.

It exits 0 when every pairing played is `on_target`, 1 otherwise, and 2 on an error, before any room
is created for: a played difficulty with no champion in the registry; an option naming an unknown
model, a model that is not a champion of that difficulty, or a difficulty no configured pairing
plays; an interval `ticks_per_step` does not divide (`DecisionIntervalError`); a config that cannot
be read or is refused; a map the server lacks. A server that fails during the run, or a report that
cannot be written, also exits 2, and the lines already printed stay.

[bot2/README.md](../../../bot2/README.md) says how to act on the report: downgrading is shipping an
earlier champion, and training a lineage further restarts its pipeline.

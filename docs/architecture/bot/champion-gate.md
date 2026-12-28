# Champion gate

> **Covers**: The champion gate: its cells, combinations, the kill-target cells, the gate config and
> `bot model gate`.
>
> **Code**: [`bot2/src/bot/training/champion_gate.py`](../../../bot2/src/bot/training/champion_gate.py),
> [`bot2/src/bot/cli/commands/model.py`](../../../bot2/src/bot/cli/commands/model.py)
>
> **Related**: [Evaluation and champion pipeline](evaluation-and-champions.md), [Lineup
> trainer](lineups.md), [Termination, match formats and outcomes](termination.md), [Hiding
> test](hiding-test.md), [Balance evaluation](balance.md)

## Champion gate (`training/champion_gate.py`)

| Reference | Description |
|-----------|-------------|
| [champion_gate.py](../../../bot2/src/bot/training/champion_gate.py) | `GateConfig`, `GateCombinations`, `GateKillTarget`, `load_gate_config()`, `ChampionGate`, `GateCell`, `CellResult`, `GateResult`, `EnvCellPlayer`, `load_gate_player()`, `server_layouts()` - The champion gate; `play_over_maps()` and `play_rooms()`, its dealing and rooms, which the [balance evaluation](balance.md) and the [hiding test](hiding-test.md) share |

Nothing decides on its own whether a lineup snapshot is better than the champions
before it; the champion gate does, and `bot model gate` runs it on any registry model. It records
nothing in the registry; a lineup spec's `gate` runs it at each snapshot (see [Lineup
Trainer](lineups.md#lineup-trainer-traininglineups)), and the [champion
pipeline](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy) promotes the snapshots that pass. The
terms:

- **Difficulty**: `easy`, `medium` or `hard`, a name for a decision interval
  (`ModelMetadata.difficulty`).
- **Champion**: a model the pipeline promoted. Champion *k* is the *k*-th of its difficulty, from 0
  (`ModelMetadata.champion`). Each difficulty is judged against its own champions; the [balance
  evaluation](balance.md) plays the difficulties' champions against each other.
- **Champion gate**: the cells a model must all pass to become the next champion.
- **Cell**: one measured rate, its episodes, its threshold and its result.

A gate for a model with previous champions *P* (newest first, up to 3; none for champion 0) has
these cells, run in this order (`ChampionGate.plan`). It stops at the first cell that fails, and
lists the rest as not run:

| Cell | Opponents | Episodes (default) | Rate | Threshold (default) |
|---|---|---|---|---|
| rule-based | 1v1, `rule_based` | 224; 3,584 for champion 0 (`rule_based_main`) | decisive | 0.80 |
| previous | 1v1, *P*[0] | 3,584 | decisive | 0.55 |
| older | 1v1, each of *P*[1] and *P*[2] that exist | 224 each | decisive | 0.55 |
| crowd | free-for-all, two of *P*[0]; two `rule_based` for champion 0 | 224 | win rate | 0.40 |
| mixed crowd | free-for-all, *P*[0] and *P*[1], when *P*[1] exists | 224 | win rate | 0.40 |
| per map | the main cell's episodes on each map | as dealt (448 per map on eight maps) | decisive | 0.50 |
| per switch | the main cell's episodes with each switch on, and with it off | as dealt | decisive | 0.50 |

The **main cell** is the previous cell, or the rule-based cell for champion 0. 1v1 cells use the
decisive win rate (0.5 is even), and free-for-all cells the win rate (1/3 is even). A hazard switch
counts only the main cell's episodes on maps whose layout has that hazard; items and sudden death
count all of them. With the eight maps of `MAP_TYPES`, of which the Foundry has jump pads, spikes
and crumbling platforms and Cloud Castle crumbling platforms only, the previous cell's 3,584
episodes are 448 per map: the jump pad and spikes switches count the Foundry's 448 episodes, 224 per
side, the crumbling platforms switch the 896 of the Foundry and Cloud Castle, 448 per side, and
items and sudden death all 3,584, 1,792 per side. A gate with three previous champions has 6
opponent cells, a per-map cell for each map of the deck and 10 per-switch cells, about 4,700
episodes; the cheap rule-based cell comes first. A map added to the game joins the deck, so each
map's share of a cell shrinks unless its episode counts are raised.

**Combinations.** With `combinations` in its config (`GateCombinations`), a gate for a model with
previous champions is the rule-based cell, then a cell for every combination, repeats included, of 1
to n opponents from the newest m of *P*, by number of opponents and newest first: 2 + 3 + 4 = 9 for
n = 3, m = 2. None of the table's other cells, per map and per switch included, is played. `targets` has
a row for each number of opponents (n rows, at most 3) and a column for each generation back (m =
`generations`, at most 3); a combination's threshold is the row of its size at the column of its
newest opponent. One opponent is a 1v1 cell (decisive), more a free-for-all (win rate, even at
1/(opponents + 1)). `episodes` (default 448) is each combination's. Champion 0 keeps the table's cells.
`team_targets`, one per generation back, adds a **team cell** (`GateCell.team`, `"team": true` in the
report) for every pair of the newest m: 2v2, the gated model and a copy of itself (`itself` as the
evaluation's `teammate`) against the pair. It counts the team's result
(`TerminationConfig.last_team_standing`): the episode plays on after the agent dies while its teammate
lives, and is won when both opponents are dead, lost when both of the team are, and drawn when both
teams go out in one step or at the step limit, so the decisive win rate is even at 0.5.

**The kill-target cells.** With `kill_target` in its config (`GateKillTarget`), a gate, with or
without combinations, ends with 1v1
[kill-target matches](termination.md#termination-gymterminationpy), in which players respawn and the
first to `kills` (default 5) wins, or the leader after `max_episode_steps` (default 1,500). With a
`rule_based` threshold in the block (default none), every model plays `rule-based kill target` against
`rule_based`, champion 0 too: one life can be won by the opening move alone, a match cannot. A model
with previous champions then plays `kill target` against *P*[0], and needs `threshold` (default 0.55).
Each cell plays `episodes` matches (default 448) and judges the decisive win rate, even at 0.5. Its
scenarios are the gate's with sudden death off, and items drop at the server's own interval.

Each cell compares the 95% Wilson lower bound of its rate with its threshold, as the curriculum
gate of [Opponents](training.md#opponents) does, and passes at or above it. A cell with no decisive episode
fails. A per-switch side with no episodes, because the switch is fixed (`spikes: on`) or no map has
the hazard, is reported as `skipped` and does not fail.

Each cell's episodes are split evenly between the scenario deck's maps (`build_scenarios`' order,
which is sorted), any remainder going to the first maps (`split_episodes`). Each map is played in
turn, in an eval env of that map's scenarios (`SteppedVecEnv` with `room_scenarios`): its cards are
dealt up front from a deck of that map alone and split round-robin across the env's rooms, at most
`num_envs` (`deal_rooms`), and each room plays its cards, one episode each, grouped by scenario so a
room is created again only when its scenario changes. A map's share is so spread evenly over its
scenarios: on the eight maps, the previous cell's 3,584 episodes are 448 per map, the Foundry's 14
per scenario (of 32), Cloud Castle's 56 (of 8) and each other map's 112 (of 4). Each map's env, and
its deck, is seeded from the config's seed, the cell and the map (`derive_seed`). The dealing is
`play_over_maps` and each map's env `play_rooms`.

The gated model plays at its own `decision_ticks`, and so does each previous champion, in rooms of
the config's `ticks_per_step` (default 4): a 12-tick model plays every 3 server steps. A model whose
interval the step does not divide is refused before any room is created, naming the model and both
values (`DecisionIntervalError` from `load_gate_player`), as `bot model evaluate` refuses one.
A 1v1 cell plays one-life episodes, a free-for-all cell plays last one standing, a team cell plays
2v2 until a team is out, and a kill-target cell plays 1v1 matches with respawns. Actions are
sampled from the policies.

A **gate config** (`GateConfig`, a YAML file read with `yaml.safe_load` and validated by Pydantic
with `extra="forbid"`, `load_gate_config`) holds `thresholds` (`rule_based`, `previous`, `older`,
`crowd`, `mixed_crowd`, `per_map`, `per_switch`, each in [0, 1]), `episodes` (`rule_based`,
`rule_based_main`, `previous`, `older`, `crowd`, `mixed_crowd`, each at least 1), `combinations`
and `kill_target` (default none), `scenarios` (a
[`ScenarioSpec`](gym.md#stepped-vector-environment-gymstepped_envpy), default every map with every
switch `either`), `num_envs` (default 16, at least 1), `max_episode_steps` (default 750, at least
1), `ticks_per_step` (default 4, 1 to 50) and `seed` (default 0, at least 0), with the defaults in
the table. An unknown key or a value outside its bounds (such as a threshold outside [0, 1] or an
episode count of 0) is refused with `GateConfigError`, naming the file and the field. An empty file
is the defaults.

`bot model gate <id> --config <gate.yaml> [--registry <r>] [--previous <id>,<id>,<id>] [--server <url>] [--report <file>]`
runs the gate. Only `--config` is required: `--registry` defaults to `./model_registry`, and
`--server` to `GAME_SERVER_HTTP_URL`, else `http://localhost:4000`, a game server started with
`TRAINING_STEP_API_ENABLED=true`. `--previous` lists the previous champions newest first; more than
3, an empty or repeated name, or the gated model itself is refused. It reads the maps' layouts from
the server (`server_layouts`), prints each cell as it is judged, then a table of every cell run
(opponents, episodes, wins, losses, draws, rate, lower bound, threshold and result) and of the cells
not run. `--report` writes the same as JSON: `model_id`, `previous`, `result` (`pass` or `fail`),
`cells` (each with `name`, `opponents`, `rate`, `threshold`, `episodes`, `wins`, `losses`, `draws`,
`value`, `lower_bound` and `result`, and a kill-target cell `kill_target`, its kills, and
`max_episode_steps`) and `not_run`. It exits 0 when the gate passes, 1 when it fails
and 2 on an error (a bad config or `--previous`, a model that is not in the registry or does not fit
the step, a server that cannot be read, or a run that fails).

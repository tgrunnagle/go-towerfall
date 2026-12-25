# Hiding test

> **Covers**: The hiding test: which inputs a model uses, the input groups, `bot model hiding-test`,
> its report, and how to read a result.
>
> **Code**:
> [`bot2/src/bot/training/hiding_test.py`](../../../bot2/src/bot/training/hiding_test.py),
> [`bot2/src/bot/observation/input_groups.py`](../../../bot2/src/bot/observation/input_groups.py),
> [`bot2/src/bot/cli/commands/model.py`](../../../bot2/src/bot/cli/commands/model.py)
>
> **Related**: [Champion gate](champion-gate.md), [Evaluation and champion
> pipeline](evaluation-and-champions.md), [Termination, match formats and outcomes](termination.md),
> [Actions, data models and observation](actions-and-observation.md), [CLI, configuration and
> dashboard](cli-and-config.md)

## Hiding Test (`training/hiding_test.py`)

| Reference | Description |
|-----------|-------------|
| [hiding_test.py](../../../bot2/src/bot/training/hiding_test.py) | `HidingTestConfig`, `HidingTest`, `BlindedPolicy`, `GroupResult`, `GroupRow`, `select_groups()`, `load_hiding_test_model()` - The hiding test |
| [input_groups.py](../../../bot2/src/bot/observation/input_groups.py) | `INPUT_GROUPS`, `ALWAYS_VISIBLE`, `feature_mask()` - The groups, by feature name |
| [policy_rollout.py](../../../bot2/src/bot/training/policy_rollout.py) | `newcombe_interval()`, and the `on_decision` hook of `run_policy_episodes()` |
| [champion_gate.py](../../../bot2/src/bot/training/champion_gate.py) | `play_over_maps()`, `play_rooms()` - The dealing and the rooms it shares with the champion gate |

A **hiding test** is matches between a model and an unmodified copy of itself in which one input
group of the model's observation is set to 0. The copy sees everything. A group the model relies on
costs it matches. The test is a diagnostic: it records nothing in a registry, and no gate reads it.

**Input groups.** An **input group** is a named set of observation features that the test hides
together, by the names `EgocentricObservationConfig.feature_names` gives them (`own.shield`,
`arrow.reach`), in every slot and cell that has them:

| Group | Hides |
|---|---|
| `nothing` | nothing: the baseline, always played |
| `items` | the item slots |
| `powers` | own held item, effects and shield; other players' `has_item`, `shield` and effects; the arrows' kinds, `armed` and `reach` |
| `hazards` | the hazard patch |
| `room_effects` | `low_gravity`, `lava_active` and `lava_rel_y` |
| `mechanics` | `items`, `powers`, `hazards`, `room_effects`, and other players' `cloaked` |
| `arrows` | the arrow slots |
| `terrain` | the occupancy patch |

Every other feature is in `ALWAYS_VISIBLE`. A unit test fails for a feature that is in neither, so a
new one has to be placed.

**How it plays.** Each group plays `--episodes` one-life 1v1 matches, split evenly over every map with
every [switch](gym.md#stepped-vector-environment-gymstepped_envpy) `either` and dealt as a [champion
gate](champion-gate.md#champion-gate-trainingchampion_gatepy) cell's are, in at most
`--num-envs` rooms at once, with 4 ticks per step and a limit of 750 steps. The model and its copy
decide at the `decision_ticks` its metadata records, which must be a multiple of 4, and sample their
actions. `BlindedPolicy` wraps the model's policy and hides the group on a copy of the observation.
Each group's rooms, scenarios and sampled actions are seeded from `--seed` and the group's place in
the table above, so the same seed, model and settings report the same numbers, and a group's row is
the same whichever others are played.

**Kill-target matches.** `--kill-target <kills>` plays [kill-target
matches](termination.md#termination-gymterminationpy) in place of one life: players respawn, the first
to that many kills wins, the limit is 1,500 steps, and the scenarios have no sudden death, so
`lava_active` and `lava_rel_y` are always 0. A one-life match often ends before the first item drops;
these last long enough to show a use of items.

`bot model hiding-test <id> [--group <g>]... [--episodes <n>] [--num-envs <n>] [--seed <s>] [--item-drop-interval-sec <s>] [--kill-target <kills>] [--registry <r>] [--server <url>] [--report <file>]`
runs it. `--group` repeats and defaults to every group; `--episodes` defaults to 1,792 per group,
`--num-envs` to 48, `--seed` to 0 and `--item-drop-interval-sec` (1 to 60) to the server's 10; without `--kill-target` (at least 1) matches are one-life;
`--registry` and `--server` are as for `bot model gate`. An unknown group, a model that is not in the
registry or does not fit the step, or a number out of range is refused before any room is created. It
prints each group's outcomes as they end, then the two tables. It exits 0 when it has played every group, 1
on an error, `--episodes` below 1 included, and 2 on another option out of range.

**The tables**, one of win rates and one of how much the mechanics came up, have a row per group,
`nothing` first, and fit in 80 columns. `--report` writes the same as JSON: `model_id`,
`seed`, `settings` (`episodes`, `num_envs`, `item_drop_interval_sec`, null for the server's,
`ticks_per_step`, `max_episode_steps` and `maps`, and with a kill target `kill_target` and
`match_format`, such as `first to 5`) and `groups`, each with its `group`, `wins`,
`losses` and `draws` and the fields below:

| Column | Field | Meaning |
|---|---|---|
| Matches | `matches` | Matches played |
| Win Rate, Interval | `decisive_win_rate`, `interval` | The model's decisive win rate and its 95% Wilson interval, in % in the table |
| Difference, Difference Interval | `difference`, `difference_interval` | The rate minus that of `nothing`, in points in the table, with Newcombe's 95% interval, made from the two Wilson intervals; empty (null) for `nothing` |
| Median Match | `median_match_sec` | Median match length, in seconds of sim time |
| At Step Limit | `step_limit_share` | Share of matches that reached the step limit |
| Pickups/min | `item_pickups_per_min` | Items the model took per minute of sim time, hot potatoes excepted |
| Item in Room, Item Held | `item_in_room_share`, `item_held_share` | Share of its decisions with an item lying in the room, and with an arrow item in its slot, read from the full observation |

A room that has played its share of the matches plays on until the others have; its decisions then are
not counted. With no decided match a rate counts as 0 with the interval 0 to 1, so the difference's
interval is wide.

**Reading a result:**

- Compare a group with the `nothing` row, never with 50%: [a trade is the agent's
  loss](termination.md#termination-gymterminationpy) and an opponent's uncredited death a draw, so a model
  does not win exactly half of its matches against itself.
- A difference interval wholly below 0 says that the model uses the group.
- No difference does not prove no use. At 1,792 matches a difference under about 3.3 points is
  invisible, and a mechanic that hardly came up, which the second table shows, cannot cost matches.
- With seven groups, about one table in three shows a difference by chance at 95%. Repeat a surprising
  row with another seed.
- Zero is not neutral for `terrain`: an occupancy of 0 means outside the room, which the model never
  sees everywhere at once. That row shows that the test works, not how much terrain is worth.

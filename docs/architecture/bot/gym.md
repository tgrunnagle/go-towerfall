# Gym environment, reward and termination

> **Covers**: The stepped vector environment, scenarios, the reward function, termination and
> outcomes.
>
> **Code**: [`bot2/src/bot/gym/stepped_env.py`](../../../bot2/src/bot/gym/stepped_env.py),
> [`bot2/src/bot/gym/opponents.py`](../../../bot2/src/bot/gym/opponents.py),
> [`bot2/src/bot/models/scenarios.py`](../../../bot2/src/bot/models/scenarios.py),
> [`bot2/src/bot/models/room_settings.py`](../../../bot2/src/bot/models/room_settings.py),
> [`bot2/src/bot/gym/reward.py`](../../../bot2/src/bot/gym/reward.py),
> [`bot2/src/bot/gym/termination.py`](../../../bot2/src/bot/gym/termination.py)
>
> **Related**: [Training orchestration, self-play and opponents](training.md), [Actions, data models
> and observation](actions-and-observation.md), [Training step API and training
> mode](../backend/training-step.md)

## Gymnasium Environments (`gym/`)

One environment, built on the server's stepped rooms. The server must run with
`TRAINING_STEP_API_ENABLED=true`.

### Stepped vector environment (`gym/stepped_env.py`)

| Reference | Description |
|-----------|-------------|
| [stepped_env.py](../../../bot2/src/bot/gym/stepped_env.py) | `SteppedVecEnv` - SB3 `VecEnv` over stepped rooms |
| [stepped_env.py](../../../bot2/src/bot/gym/stepped_env.py) | `reset()` - Create rooms on first use, then one reset step |
| [stepped_env.py](../../../bot2/src/bot/gym/stepped_env.py) | `step_wait()` - One step request per server step of a decision, then one reset request for ended envs |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `Opponent` Protocol, `StationaryOpponent`, `RuleBasedOpponent`, `VariedRuleBasedOpponent`, `make_opponent()`, `evaluation_stage()` |
| [stepped_env.py](../../../bot2/src/bot/gym/stepped_env.py) | `SteppedEnvError` and its subclasses `TrainingStepAPIDisabledError`, `RoomStepError`, `SimTimeMismatchError` |
| [stepped_env.py](../../../bot2/src/bot/gym/stepped_env.py) | `CoalescingTransport` - Sends each request in one write |
| [scenarios.py](../../../bot2/src/bot/models/scenarios.py) | `ScenarioSpec`, `ScenarioSettings`, `Scenario`, `build_scenarios()`, `ScenarioDeck` - The scenarios a run's rooms draw, and the deck that deals them |

**Spaces:** `action_space = MultiDiscrete(CONTROL_DIMS)` = `MultiDiscrete([3, 2, 2, 2, 3, 16])`;
`observation_space = Box([-1, 1], shape=(EgocentricObservationConfig().total_size,))`, 581 with the
defaults.

**Rooms.** Each env is one stepped room created through `POST /api/createGame` with `trainingMode`,
`stepped`, `disableRespawnTimer`, a `seed` and the run's room settings, with an opponent player
joined through `POST /api/joinGame`. Rooms are created on the first `reset()` and reused afterwards,
except that a room drawing scenarios (see Scenarios below) is created again for each new card. Every
room seed derives from the run seed, the env index and the episode number (`derive_seed`), so two
environments with the same run seed and the same actions see the same games. Creation and joining
retry only a request that never reached the server (`httpx.ConnectError`, `ConnectTimeout` or
`PoolTimeout`), as a lost answer may hide a create or join that succeeded: retrying it would leave
an orphan room or join a second opponent. Any other transport error stops the run. A step result
with a player the env did not join, in its object states or its player stats, stops the run too.
`close()` asks the server to remove the rooms, which count towards its limit of 256 stepped rooms;
if that fails it logs a warning, and the server removes them after 10 idle minutes.

**Room settings.** A run's **room settings** (`RoomSettings`,
[room_settings.py](../../../bot2/src/bot/models/room_settings.py)) are the maps, item drops, item
kinds, item interval, sudden death, lava delay and disabled features its rooms are created with:
`map_types` (a list) or `map_type` (one map, the same as `map_types: [map_type]`; setting both is
refused), `item_drops`, `item_kinds`, `item_drop_interval_sec` (1 to 60), `sudden_death`,
`lava_delay_sec` (0 to 60) and `disabled_features` (`jump_pads`, `spikes`, `crumbling_platforms`),
with the meaning each has on [`POST /api/createGame`](../backend/http-api.md#http-api). `item_kinds`
or `item_drop_interval_sec` without `item_drops`, `lava_delay_sec` without `sudden_death`, an
unknown or repeated item kind or feature, and an empty list are refused, naming the field. Room i of
an env plays `map_types[i % len(map_types)]` for the whole run, so 16 rooms on two maps have 8 on
each; a run of one room sees one map, so spread maps across rooms or lineups. Its lava rises
`lava_delay_sec` after each reset. A setting at its default adds nothing to the create request, so a
run that sets none creates the rooms it did before them, on the `default` map. A server that
predates a setting answers 400, and the env stops with a `SteppedEnvError` that quotes the server's
message and adds that, if the message names one of the settings the run sends, the server may
predate it. `SteppedVecEnv` takes `room_settings` (or `map_type` alone);
`OrchestratorConfig.game_config` and `LineupSpec` carry the fields flat, and every training and
evaluation room of a run, and `bot model evaluate --config`, uses them.

**Scenarios.** Instead of fixed room settings, a run's rooms can draw scenarios from a deck. A
**scenario** is a map plus room settings: item drops on or off, sudden death on or off, and jump
pads, spikes and crumbling platforms each on or off. Each of those five on/off settings is a
**switch**. `ScenarioSpec` ([scenarios.py](../../../bot2/src/bot/models/scenarios.py)) lists `maps`
(default: every map of `GET /api/maps`; a name not in `MAP_TYPES`, the shipped maps, or one listed
twice is refused) and, for each switch, `on`, `off` or `either` (default `either`; YAML's bare `on`
and `off`, which it reads as booleans, are taken as `on` and `off`). `ScenarioSettings` adds
`item_kinds`, `item_drop_interval_sec` and `lava_delay_sec`, with the meaning and limits they have in
Room settings above, for every scenario
that has items or sudden death; each is refused if its switch is `off`. `SteppedVecEnv` takes
`scenarios` (a `ScenarioSettings`, refused together with `map_type` or room settings other than the
default ones) and `scenario_episodes` (default 20). On its first `reset()` it reads `GET /api/maps`
and builds every scenario the spec allows (`build_scenarios`): a hazard switch varies only on a map
whose layout has that hazard (`J`, `S`, `C`), so no two scenarios are the same game, and on a map
without one the scenario has it on, as the room does. With every switch `either`, the six maps
without hazards have 4 scenarios each, Cloud Castle, whose only hazard is its crumbling platforms,
8, and the Foundry 32: 64 in all. A map the server does not list, or a server that sends no layouts,
stops the env with a `SteppedEnvError`.

The **scenario deck** (`ScenarioDeck`) deals them in a shuffled order that gives each map an equal
share: in rounds of one card per map, in a new shuffled order each round, each map from its own pile
of its scenarios, dealt without replacement and reshuffled when empty. So with every switch `either`
every 256 cards hold each of the Foundry's 32 scenarios once, each of Cloud Castle's 8 scenarios 4
times and each other map's 4 scenarios 8 times. The deck's order derives from the run seed. Each
room takes a card when it is created, in env order, and again after every `scenario_episodes` of its
episodes: a new card closes the room and creates a new one with that scenario, in the auto-reset
path of `step_wait()`, before the reset request, and joins the opponents, whose player IDs are then
the new room's. The close comes first, so the env never holds more than `num_envs` rooms. The new
room continues the env's episode count, which its create and reset seeds derive from, so its seeds
do not repeat earlier episodes'. A failed close logs one warning per room and the run goes on (the
server removes the room after 10 idle minutes); a failed create stops the run as the first one does.
Each room's observation reads `disabled_features` from its own scenario. A new card costs a close, a
create and the joins, in series inside one `step_wait()`: at 20 episodes per card, one per several
thousand steps per room. Only a lineup spec takes `scenarios`; the CLI orchestrator keeps fixed room
settings.

Instead of a deck, `room_scenarios` gives each room a list of scenarios up front, as the [champion
gate](evaluation-and-champions.md#evaluation-trainingpolicy_rolloutpy) deals them: room i plays
`room_scenarios[i]`, one episode per scenario in order, and keeps its last scenario after the list
ends. A room is closed and created again, as for a new card, only when its next episode's scenario
differs from its current one. `scenarios`, if given with it, supplies the item and lava settings; no
deck is built and `GET /api/maps` is not read. It is refused with `map_type` or room settings other
than the default ones, and unless it holds a non-empty list for each room. `map_layouts()` reads
`GET /api/maps` and returns each map's layout by map type, creating no room; it raises
`SteppedEnvError` when the maps cannot be read or the server sends no layouts.

**State.** A reset result carries the map's blocks, jump pads and spikes, which never change, and
later results do not, so they are kept from the reset. Every result carries the players, arrows,
items and every crumbling platform: the state's `items` are the result's, without a taken one, a
crumbling platform is in `crumbles`, and in `blocks` while it is not gone, so it leaves the blocks
on the step it is reported gone and comes back on the step it is reported not gone. `room_effects`
and `lava` are the result's top-level `roomEffects` and `lava`, and `disabled_features` are those
the room was created with (the run's room settings, or the room's scenario), since a stepped room's
results carry no settings, so the observation shows a hazard that is off as absent.

**Per-player views.** A result carries the true states of every player, and in `cloaked` the hidden
state of each cloaked one (see Cloak under [Item](../backend/items.md#item)). Each player sees what
the server would show it: its **view** is the room's state with the hidden state in place of every
other cloaked player. The learner's observation is built from the agent's view, and each opponent
gets its own view of each room, so a cloaked opponent is at its last shimmer with `cloaked` 1 in the
learner's observation while its own policy sees its true state. The control mapping and the
inspection method `game_state()` use the true state.

**Steps.** `ticks_per_step` (default 4, 80 ms of sim time) sets how far each server step advances
every room. Each server step is one `POST /api/training/step` covering every room of the env, and a vector step
is one decision of `decision_steps` server steps (see Decision steps below): on its first server
step the agent's controls go through the control mapping, and on every server step the opponent (see
[Opponents](training.md#opponents)) adds its events. The response's object states (see State below)
become each room's `GameState`, the observation is built with the room's `simTimeMs` as the current
time, and reward and termination come from `StandardRewardFunction` and `TerminationTracker`, fed
from the response's player stats. Each episode starts with every control released.

**Decision steps.** `decision_steps` (default 1) is how many server steps one env step spans: one
env step is one decision of the agent, and "server step" is one step request. With `decision_steps`
k, `step_wait()` sends k requests. The agent's controls go through the control mapping on the
decision's first server step only, and it sends nothing on the other k − 1, as a live bot sends
nothing between decisions. That is narrower than holding its controls: the mapping is not run again,
so a wall stop (the move key is pressed every mapped step, since a wall zeroes velocity) or a click
the server dropped is corrected only at the next decision. The opponents are called, and send
events, on every server step, so the agent trains against full-speed play. The env step's reward is
the sum of its server steps' rewards, so the timestep penalty per second of sim time does not
change, and each room's sim time rises by k × `ticks_per_step` × 20 ms per env step. A room whose
episode ends inside a decision still takes the decision's remaining server steps, with no agent
events, and what they return is ignored: its terminal observation, reward and info come from the
server step it ended on, and it is reset at the end of `step_wait()`, so every room takes the same
requests. Episode limits (`max_episode_steps`, the termination config's `max_timesteps`) and
`infos[i]["episode"]["l"]` count server steps, so an episode lasts at most 60 s of sim time at any
interval. `ticks_per_step × decision_steps` is the decision interval in ticks, at most 50 (1 s): it
is what a run's models record as `decision_ticks`.

**Free-for-all.** `extra_opponents` adds an opponent player per entry, each played by an opponent of
its own. Such a room is created with `disableRespawn`, so the dead stay dead as in a round of a
match (a server whose response does not confirm it raises a `SteppedEnvError`), and by default it
uses `TerminationConfig.last_one_standing()`; a `last_standing` config for another number of
opponents is refused. Which of the players the agent is, is drawn for each episode: players are
placed in the order they joined, and on a map with fewer spawn locations than players (the default
map has two) the last one starts on top of another and dies first more often, so an agent that
always joined first would have an easier game than its opponents. The draw depends only on the run
seed, the env and the episode. `bot model evaluate --num-opponents 2` plays one, and a
comma-separated `--opponent ppo_gen_001,ppo_gen_002` names a different opponent for each seat.
Training through the CLI has one opponent.

**Teams.** With `teammate`, an opponent that plays a player on the agent's team, and exactly two
opponents (`opponent` and one `extra_opponents` entry; any other count is refused), the rooms are 2v2
with teams: created with `teams` and `disableRespawn`, the creator on team 1 and the three joins on
teams 2, 1 and 2 (`JOIN_TEAMS`), so the join positions alternate teams as spawns are handed out. Each
episode draws the agent uniformly among the four join positions, seeded as above; its teammate is the
other player of its team and its opponents those of the other team, so neither team nor any seat has
an easier spawn. `opponent_ids` hold only the other team, and the teammate gets its own view and
events as an opponent does, so its frozen policy sees `teammate` 1 for the agent. By default a team
room uses `TerminationConfig.last_one_standing(2)` (see [Termination](#termination-gymterminationpy)). A server
that predates stepped teams answers the create with 400 `teams requires roundsToWin`; the env stops
with the `SteppedEnvError` of a refused room setting, quoting it and adding that the server may
predate stepped teams. A reset result that does not give every player the team the env joined it to
stops the run with a `SteppedEnvError` naming the room. Without a teammate nothing about teams is
sent.

**Auto-reset.** An env whose episode ended is reset within the same step, in SB3's convention: one
more request resets only the ended rooms; the returned observation is the new episode's first;
`infos[i]["terminal_observation"]` holds the ended episode's last; `infos[i]["TimeLimit.truncated"]`
is true when the time limit cut it off rather than a termination rule; and `infos[i]["episode"]`
holds its return (`r`, the sum of its rewards), length in server steps (`l`), the
wall seconds since the env was created (`t`, as SB3's `Monitor` reports), kills, deaths, outcome
(`win`, `loss` or `draw`) and its `cause` (`arrow`, `stomp`, `other`, or `None` for a draw or a
free-for-all won without a kill), whether it was a `trade` (see
[Termination](#termination-gymterminationpy)), the agent's `catches`, `shots`, `dashes`,
`arrow_pickups` and `item_pickups`, and its `scenario`: the map (`map`) and the five switches
(`item_drops`, `sudden_death`, `jump_pads`, `spikes`, `crumbling_platforms`, each true or false) it
was played with, those of the run's room settings when the rooms draw no scenarios.
`infos[i]["termination_reason"]` names the rule that ended it (see
[Termination](#termination-gymterminationpy)). The opponent is reset for the ended envs.

**Errors stop the run.** A step is not idempotent (replaying one advances the room twice), so it is
sent exactly once. A transport failure, a non-200 response, a room entry with an `errorCode`, or a
`simTimeMs` that did not rise by exactly 20 ms × `ticks_per_step` raises a `SteppedEnvError` naming
the room and the values; no observation is returned. So do player stats without `stompKills`,
`catches`, `arrowsShot`, `dashes`, `arrowPickups` or `itemPickups`: the server predates them, and
reading them as 0 would record its stomps as arrow kills and the agent's actions as none. A server
without the step API fails at reset with `TrainingStepAPIDisabledError`, whose message names
`TRAINING_STEP_API_ENABLED`.

**Throughput.** Against a local server, 8 envs with random actions run at well over the 1,000
env-steps per second floor (`tests/integration/test_stepped_env.py::TestThroughput`, slow). httpx
writes a request's headers and body separately; behind Docker Desktop's port proxy the second write
waited for a delayed ACK, about 40 ms per request, so `CoalescingTransport` buffers a request's
writes and sends them together.

### Reward Function (`gym/reward.py`)

| Reference | Description |
|-----------|-------------|
| [reward.py](../../../bot2/src/bot/gym/reward.py) | `RewardConfig` - Reward parameters |
| [reward.py](../../../bot2/src/bot/gym/reward.py) | `RewardFunction` Protocol |
| [reward.py](../../../bot2/src/bot/gym/reward.py) | `StandardRewardFunction` - Default implementation |

**Defaults:** kill_reward=1.0, death_penalty=-1.0, timestep_penalty=-0.001, stomp_kill_reward=None
(a stomp earns `kill_reward`). A training config's `stomp_kill_reward` sets the last one; a value
below 1.0 trains a bot that wins more by arrow and less by landing on the opponent. `win_reward`
(0.0), which the environment adds when the agent wins the episode, is for free-for-alls and team
rooms, where a kill is not yet a win. `teammate_kill_reward` (0.0), which the environment adds for
each kill of the agent's teammate in a team room, by arrow or stomp, is not the agent's kill: it
earns no `kill_reward` and is not in the episode's `kills`.

**Pickups:** `item_pickup_reward` (0.0) is earned by each
[item pickup](../backend/training-step.md#training-step-api) of the agent, and `arrow_pickup_reward`
(0.0) by an arrow pickup. At most `arrow_pickup_reward_limit` (1) arrow pickups earn it in any
`arrow_pickup_reward_window_sec` (3.0) of sim time, so shooting at its own feet and picking the
arrow up does not pay. The window slides over the rewarded pickups and starts empty with each
episode; a pickup past the limit is still counted in the episode's info. A limit below 1 or a window
not above 0 is refused. A training config, and each reward of a lineup spec, sets the four.

### Termination (`gym/termination.py`)

| Reference | Description |
|-----------|-------------|
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `TerminationConfig` - Episode end conditions; `one_life()` preset |
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `TerminationTracker` - Track and check conditions |
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `episode_outcome()` - Win, loss or draw from an episode's kills and deaths |

**Defaults:** max_timesteps=10000, max_deaths=5, use_game_over_signal=True; `max_opponent_deaths`,
`target_kills` and `target_score_diff` (|kills - deaths|) are off. A termination condition met on the
step that also reaches `max_timesteps` terminates the episode rather than truncating it. The
termination reason is `max_deaths`, `opponent_deaths`, `target_kills`, `score_diff`, `game_over` or
`max_timesteps`. Without a `termination_config`, a 1v1 `SteppedVecEnv` ends an episode at 5 agent
deaths or `max_episode_steps`; every training and evaluation caller passes `one_life` instead. The
stepped env never reports a game-over signal, so `use_game_over_signal` has no effect there.

**One-life episodes.** Training and evaluation use `TerminationConfig.one_life(max_timesteps)`: the
episode terminates at the first agent death or the first opponent death, and is truncated at the
step limit: `OrchestratorConfig.max_episode_steps` (750 steps with the defaults) in training, and
`min(max_episode_steps, max_eval_episode_steps)` in the orchestrator's evaluations
(`max_eval_episode_steps` defaults to 10,000, so it only matters when set lower).
`bot model evaluate` uses its `--max-steps` (default 750). The rooms respawn a killed player within
the tick (`disableRespawnTimer`), and the room is reset for the next episode. Because one step spans
several ticks, the step that ends an episode can report the opponent killed, respawned and killed
again; kills past `max_opponent_deaths` (or `target_kills`) and deaths past `max_deaths` happen
after the episode ended, so they earn no reward and are not counted. A one-life win therefore counts
one kill.

**Last one standing.** `TerminationConfig.last_one_standing(opponents, max_timesteps)` is for
free-for-alls: the episode terminates when the agent or every opponent is dead. It is a loss if the
agent died, also together with the last opponent, a win if every opponent died, whoever killed them,
and a draw at the step limit. A win without a kill has no cause. A team room is by default last one
standing over the other team: its opponents are the two players of the other team, so the teammate's
death ends nothing and is no opponent death, and the agent's death is a loss also while its teammate
lives. `last_team_standing(2, max_timesteps)`, which the champion gate's 2v2 cells use, sets
`whole_team`: the episode plays on until both of a team are dead, a loss if they are the agent's, a
win if the other's, a draw if both teams go out in one step. `whole_team` needs `last_standing`, and
`SteppedVecEnv` refuses it without a teammate. The teammate's kills count towards the win, and never
set a cause: only the other team's kills and stomps
decide what killed the agent, so its death on spikes in the step its teammate kills is `other`.

**Cause and trades.** The server counts stomp kills apart from kills, so `TerminationTracker` knows
what decided an episode: in a win the agent's last kill, in a loss its last death, each an `arrow`,
a `stomp` or, for a death, `other`. When one step reports several kills the step's order is unknown,
and it counts as a stomp if any of them was one. **Cause `other`** is the cause of a death that no
opponent is credited with, such as spikes, lava or the agent's own bomb: a step in which the agent's
deaths rise and no opponent's kills do (the environment passes the opponents' new kills as
`new_opponent_kills`; without them a death is an `arrow` as before). A blast credited to an opponent
stays an `arrow`. With several opponents, one opponent killing another in the step the agent dies in
the lava makes that death an `arrow`. The outcome rules do not change: the agent's death is a loss
whatever its cause, and an opponent death the agent did not cause, as on spikes, is a draw in 1v1. A
`trade` is an episode in which the agent and the opponent died in the same step. A one-life trade is
a loss, by whatever killed the agent.

- **Outcome**: how an episode ended for the agent. `win`: the agent killed the opponent, with an
  arrow or a stomp, or in a free-for-all outlived every opponent. `loss`: the agent died; a step in
  which both players die is a loss, so trading lives is not rewarded. `draw`: the step limit was
  reached (or, in 1v1, an opponent death the agent did not cause, such as its own arrow, spikes or
  lava). With several lives, the agent won when
  it killed more often than it died.
- **Win rate**: wins divided by completed episodes, draws counted as not won.
- **Decisive win rate**: wins divided by wins plus losses, draws left out. Used to compare two
  policies; `bot model evaluate` prints it with its 95% Wilson interval.

With the default reward (+1 per kill, -1 per death, -0.001 per server step, no `win_reward`), a win
after `n` server steps returns `1 - 0.001 n`, a loss `-1 - 0.001 n`, and a trade (a loss) and a draw
`-0.001 n`.

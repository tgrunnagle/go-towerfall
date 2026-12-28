# Termination, match formats and outcomes

> **Covers**: When an episode ends, the match formats (one life, last one standing, kill target),
> outcomes and causes, and a player's controls after a death no state shows.
>
> **Code**: [`bot2/src/bot/gym/termination.py`](../../../bot2/src/bot/gym/termination.py),
> [`bot2/src/bot/gym/stepped_env.py`](../../../bot2/src/bot/gym/stepped_env.py),
> [`bot2/src/bot/gym/model_opponent.py`](../../../bot2/src/bot/gym/model_opponent.py),
> [`bot2/src/bot/controls.py`](../../../bot2/src/bot/controls.py)
>
> **Related**: [Gym environment and reward](gym.md), [Actions, data models and
> observation](actions-and-observation.md), [Lineup trainer](lineups.md), [Champion
> gate](champion-gate.md), [Hiding test](hiding-test.md)

## Termination (`gym/termination.py`)

| Reference | Description |
|-----------|-------------|
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `TerminationConfig` - Episode end conditions; the presets `one_life()`, `last_one_standing()`, `last_team_standing()` and `kill_target()` |
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `TerminationTracker` - Track and check conditions |
| [termination.py](../../../bot2/src/bot/gym/termination.py) | `episode_outcome()` - Win, loss or draw from an episode's kills and deaths |

**Defaults:** max_timesteps=10000, max_deaths=5, use_game_over_signal=True; `max_opponent_deaths`,
`target_kills` and `target_score_diff` (|kills - deaths|) are off. A termination condition met on the
step that also reaches `max_timesteps` terminates the episode rather than truncating it. The
termination reason is `max_deaths`, `opponent_deaths`, `target_kills`, `opponent_target_kills` (an
opponent's, in a kill-target match), `score_diff`, `game_over` or `max_timesteps`. Without a `termination_config`, a 1v1 `SteppedVecEnv` ends an episode at 5 agent
deaths or `max_episode_steps`; every training and evaluation caller passes `one_life` instead. The
stepped env never reports a game-over signal, so `use_game_over_signal` has no effect there.

**Match formats.** A **match format** is how the rooms of a lineup, a gate's cell or an evaluation
play an episode:

| Format | Rooms | The dead | Ends | Lava |
|---|---|---|---|---|
| One life (`one_life`) | 1v1 | reset with the room | at the first death | as the scenario says |
| Last one standing (`last_one_standing`, `last_team_standing`) | free-for-all, 2v2 | stay dead | when the agent, or every opponent, is dead; in the gate's 2v2, when a team is | as the scenario says |
| Kill target (`kill_target`) | 1v1, free-for-all | respawn within the tick | when a player has the target kills | never: the callers turn sudden death off |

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

**Kill-target matches.** In a **kill-target match** players respawn and the first player to a set
number of kills wins: `TerminationConfig.kill_target(kills, max_timesteps)`, by default 5 kills
(`DEFAULT_KILL_TARGET`) within 1,500 server steps (`KILL_TARGET_MAX_EPISODE_STEPS`, 120 s). It sets
`any_player`, so `target_kills` ends the match for the agent or for any one opponent: the environment
passes each opponent's kills (`update_opponent_kills`). It is a win if the agent got there and no
opponent did, and a loss if an opponent did, also in the same server step, as a one-life trade is a
loss. At the step limit the match is truncated: a win if the agent has more kills than every
opponent, a loss if it has fewer than the best one, else a draw. A win at the limit is a win, so it
earns `win_reward`, and the match is still truncated, so the learner also adds its value estimate of
the last observation, as for any episode the limit cuts off. Both are intended, though the value
target of that last step then leans high; it touches only the matches the limit cuts off. A death nobody is credited with costs the agent the death penalty and gives no
opponent a kill. `SteppedVecEnv` creates the rooms, 1v1 and free-for-all, without `disableRespawn`,
and refuses a teammate. Its callers give them no sudden death: in a stepped room the lava rises to
the top and stays until the reset, so a respawning player would die on every tick. A match lost to an
opponent that killed others, without a death of the agent's, has no cause.

**Controls after an unseen death.** A player that dies and respawns within one server step is alive
in every state, but the server has let go of its keys. So a policy that still holds jump, dive or
dash would do nothing until it let go. The environment reads the deaths from the step's player stats
and counts the three as released (`controls_after_death`), for the agent in its own previous
controls, and for an opponent by telling it which of its players died (`DeathListener.on_deaths`,
which `ModelOpponent` has). Each is pressed again at the player's next decision that wants it, also
when the death fell on a server step between two decisions. This holds in every format; where the
dead stay dead or the room is reset it changes nothing. The rule-based bot needs no telling: it lets
go of each jump and dash on the next step and presses a move key again when it is not moving.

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
  lava). A kill-target match is won, lost or drawn as above. With several lives in any other
  episode, the agent won when it killed more often than it died.
- **Win rate**: wins divided by completed episodes, draws counted as not won.
- **Decisive win rate**: wins divided by wins plus losses, draws left out. Used to compare two
  policies; `bot model evaluate` prints it with its 95% Wilson interval.

With the default reward (+1 per kill, -1 per death, -0.001 per server step, no `win_reward`), a win
after `n` server steps returns `1 - 0.001 n`, a loss `-1 - 0.001 n`, and a trade (a loss) and a draw
`-0.001 n`.

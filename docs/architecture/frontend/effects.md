# Effects, replay, kill feed, match score and sounds

> **Covers**: Shot and catch cues, kill effects, the replay, the kill feed, the match score, lava
> and sounds.
>
> **Code**: in `frontend/public/`:
> [`PlayerGameObject.js`](../../../frontend/public/game_objects/PlayerGameObject.js),
> [`KillEffects.js`](../../../frontend/public/KillEffects.js),
> [`Replay.js`](../../../frontend/public/Replay.js),
> [`KillFeed.js`](../../../frontend/public/KillFeed.js),
> [`KillCalls.js`](../../../frontend/public/KillCalls.js),
> [`MatchScore.js`](../../../frontend/public/MatchScore.js),
> [`Crown.js`](../../../frontend/public/Crown.js),
> [`Countdown.js`](../../../frontend/public/Countdown.js),
> [`TeamSwitch.js`](../../../frontend/public/TeamSwitch.js),
> [`Hint.js`](../../../frontend/public/Hint.js), [`Lava.js`](../../../frontend/public/Lava.js),
> [`Sounds.js`](../../../frontend/public/Sounds.js)
>
> **Related**: [Game objects and items](objects.md), [Rendering: sprites, blocks and render
> order](rendering.md), [Matches: rounds, phases and lava](../backend/matches.md)

## Shot cues ([PlayerGameObject.js](../../../frontend/public/game_objects/PlayerGameObject.js))

Every player, the current one and every other, shows small pixel-art cues at the tip of its bow as
its shot changes: frames of `cues.png` (`SHOT_CUES` in Sprites.js), each shown for `CUE_FRAME_SEC`
(0.08 s), centred `SHOT_CUE_OFFSET_PX` (6 px) past the edge of its body along the snapped aim, and
for a [giant](objects.md#items) as many times bigger as it is. The server is authoritative: it
breaks a shot held `ArrowOverchargeBreakSec` past full charge and starts a shot cooldown (`sht`,
`shts` and `shcd` in the player's state; see [backend/game-objects.md](../backend/game-objects.md#player)). The cues only show it.
Only the player's own cues are heard (see Sounds below).

| When | Cue | Sound |
|------|-----|-------|
| The shot reaches full charge, `SHOT_FULL_CHARGE_SEC` after it started | A gold and white glint, 3 frames | `fullCharge` |
| The last `SHOT_SHAKE_SEC` before the break | No cue: the bow shakes (see [Player sprite](rendering.md#player-sprite-playerposejs)) | None |
| The shot breaks | A red X that bursts into a grey puff with splinters, 3 frames | `break` |
| The shot cooldown ends: `SHOT_COOLDOWN_SEC` (0.5 s) after a release that fires, `SHOT_BREAK_COOLDOWN_SEC` (1 s) after a break | A small pale pip, 2 frames, only while the player has an arrow, since the server ignores a press without one | `ready` |

**Timed from observed transitions.** `shts` and `shcd` are server milliseconds (on the sim clock
each update carries as `simTimeMs`, which the cues do not use), so the client times each cue from
when it sees the transition (`performance.now()`), off by network latency. `setServerState()` hands
each update to `updateShotIndicator()`: `sht` going true starts the charging state, and `sht` going
false starts the broken state when `isShotBreak()` recognises a break (its comment gives the rule,
including the room-reset guard); any other end of the shot removes it. A break, and a release that
fires (`ac` drops), also start `shotCooldown`, whose end shows the pip. A cancel starts none, and a
death, a cloak or a new charge clears it. A release that fires drops `ac`, so `isShotBreak()`
returns false for it. The `shcd - shts` threshold is a second guard, for an update in which `ac` did
not drop (a release and a pickup together): it holds while `ArrowShotCooldownSec` stays under 0.98
s, since a release then moves `shcd` to at most 1.82 s plus 0.5 s past `shts`, below a break's 2.8
s. The first state seen for a player only sets a baseline, so a player seen mid-charge or
mid-cooldown shows nothing until its next transition.

`shotCue()` gives the cue in progress as its frames, its start, its plain colour and what to do once
it is over, and `renderShotCue()` draws the frame that is due each frame, before the name and arrow
count, with `cueFrame()` and `drawCueSprite()`, which the catch cues share. Until the cue sheet
loads, a cue is a square of its plain colour that shrinks with each frame. The cues are not
`AnimationsManager` effects because a break and a cooldown's end have no server event to start one.

## Catch cues and flash ([PlayerGameObject.js](../../../frontend/public/game_objects/PlayerGameObject.js))

A right click while not drawing opens the server's catch window (see
[backend/game-objects.md](../backend/game-objects.md#player), Catching). The client shows what the
state says, `cth` (window open) and `ccd` (cooldown end), with pixel-art corners around the player,
frames of `cues.png` (`CATCH_CUES` in Sprites.js) centred on it, for every viewer. Only the player's
own are heard (see Sounds below).

| When | Cue | Sound |
|------|-----|-------|
| The window opens | Teal corners that close in, 2 frames, the last kept while `cth` is true | `catchOpen` |
| The window closes without a catch | Grey corners that spread out, 2 frames | `catchMiss` |
| The cooldown after the miss ends | Teal dots at the corners, 2 frames | `catchReady` |

- **Timing.** Like the shot cues they are timed from what the client sees, in
  `updateCatchIndicator()`: the miss starts when the window closes, and the cooldown ends
  `CATCH_COOLDOWN_SEC` (0.75 s) after the window opened, so a window that a shot cut short waits
  longer. The press sets `ccd` to the cooldown's end and a catch sets it back to the time of the
  catch, so a window that closes with the `ccd` it opened with was a miss, also with a full quiver.
  A catch, a room reset and a death end the cues. A window already open in the first state seen of a
  player shows nothing. `catchCue()` and `renderCatchCue()` draw them, and `takeCatchSounds()` gives
  their sounds. Until the cue sheet loads, a cue is an outline of the player's circle, grey after a
  miss.
- **Flash.** An `arrow_caught` event draws a ring that grows from the event's position and fades in
  `CATCH_FLASH_TIME_SEC` (0.25 s), `createCatchFlash()` in
  [AnimationsManager.js](../../../frontend/public/AnimationsManager.js). It needs no player, so it
  also shows for one the client does not hold.

A catch that gains an arrow plays the `pickup` sound, like any arrow gained.

## Kill effects ([KillEffects.js](../../../frontend/public/KillEffects.js))

A `player_died` event makes a kill felt, on top of the blink of the body:

- **Particles.** `createBurstAnimation()` throws 12 squares in the victim's colour from the event's
  position. They fall and are gone after `KILL_PARTICLE_TIME_SEC` (0.6 s).
- **Shake.** `Impact.shakeOffset()` moves the world by at most `SHAKE_MAX_PX` (6 px), fading to
  nothing in `SHAKE_TIME_SEC` (0.25 s). Another kill restarts it and does not add to it. Only what
  `drawWorld()` draws moves, the names above the players included. The overlays and the reticle
  stay, and the aim is computed without it. The theme's plain backdrop colour is first filled over
  the whole canvas, so the moved world leaves no earlier frame at the edges.
- **Hit-pause.** A few frames held still at a kill, for `HIT_PAUSE_MS` (60 ms), only if the current
  player is the killer or the victim. `renderWorld()` draws the world once to an offscreen canvas,
  on the first frame after the kill, and copies that picture until the pause ends. Messages, keys,
  the aim, the reticle and the overlays go on, and the next frame shows the newest state. A kill
  during a hit-pause does not make it longer.

**Reduced motion.** While the system asks for less motion (`prefers-reduced-motion`, read by
`isReducedMotion()`), a kill causes neither a shake nor a hit-pause, and there is no
[replay](#replay-replayjs), and a crumbling platform does not shake. The particles stay, and so
does the quiver of a landing arrow.

## Replay ([Replay.js](../../../frontend/public/Replay.js))

- **Winning kill**: the death that ends a round with a winner, a player or in a match with teams a
  team (`winnerTeam`), the last round of a match included.
- **Replay**: the last moments around a winning kill, shown again at half speed, with the word
  "Replay" at the bottom centre.

The server sends nothing for it: the client shows pictures of what it has drawn itself, so a replay
shows a cloaked player only as this client saw it then, and includes the shake and the hit-pause.

- **Pictures.** In a match room, `keep()` copies the canvas after `renderWorld()` and before the
  overlays, for the last 1.2 s, at most `REPLAY_PICTURES_PER_SEC` (60) a second. Each has half the
  size of the room in game pixels (400x300), which is the size of the art's own pixels. The at most
  72 canvases are used again and take about 35 MB. `reset()` frees them: when the game is left, also
  with the browser's Back button, and when the client joins or rejoins a room. In free play and with
  reduced motion none are kept.
- **Start.** `isWinningKill()` finds it in the update that ends the round, which carries the new
  phase and the deaths of its tick: the phase leaves `playing`, somebody has won, and somebody other
  than the winner has died, or with teams somebody who is not of the team that won, as
  `match.scores` tells. So there is no replay after a draw, or after a win because the others left.
  `start()` also refuses one with reduced motion, or with less than `REPLAY_MIN_MS` (0.5 s) of
  pictures, as after a join or on a page that was hidden.
- **Times.** It begins `REPLAY_DELAY_MS` (0.4 s) after that update, and shows what happened from
  `REPLAY_BEFORE_MS` (1 s) before the update to `REPLAY_AFTER_MS` (0.2 s) after it at `REPLAY_SPEED`
  (0.5), so it takes 2.4 s. With fewer pictures it begins with the oldest one and is shorter. It is
  over 2.8 s after the update, which fits in the 3 s of `round_over` (see
  [backend/matches.md](../backend/matches.md#matches)).
- **Meanwhile** it stands in for the world only. The overlays and the reticle are drawn over it, and
  messages, keys, the aim and the sounds of the game go on. No sound plays again, and no pictures
  are taken. It ends at once when the phase changes, as at the start of the next round's
  [countdown](#match-score-matchscorejs), when the room switches to free play, or when the game is
  left.
- **Soon after a countdown** the pictures from before the kill show the players as they waited for
  it to end. The numbers are an overlay, so they are not in them.

## Kill feed ([KillFeed.js](../../../frontend/public/KillFeed.js))

The last kills, at the top right, below the training box if there is one. A line shows the killer's
name, an arrow and the victim's name, each in the player's colour and cut to `OVERLAY_NAME_LENGTH`
(16) characters. It stays for `KILL_FEED_TIME_MS` (4 s), the newest is first, and there are at most
`KILL_FEED_MAX_LINES` (4).

`add()` stores the names and colours when the event arrives, so a player who leaves later stays
named. A player the client does not hold at that time, such as a killer who has left, is shown as
"?". For a death in the lava (`cause` `lava`) "Lava", in its own colour, stands in place of the
killer, and for one in spikes (`cause` `spikes`) "Spikes" (`SPIKES_COLOR`).

**Calls.** A line can end with a call in `KILL_FEED_CALL_COLOR`, a gold. `KillCalls.call()` in
[KillCalls.js](../../../frontend/public/KillCalls.js) works it out from the `player_died` events
this client has seen, so who joined late sees fewer calls, and the server sends nothing for it:

- **Revenge**: a kill of the player who killed the killer last in this match, also in an earlier
  round. The line says "Revenge!". A revenge settles the score: the same death does not count for a
  second one, so if B kills A again, with no death of B in between, that line says nothing.
- **Double kill**: a kill at most `DOUBLE_KILL_MS` (2 s) after the killer's last kill in this round.
  The line says "Double kill!", also when it is a revenge too, and also for the second of two deaths
  one blast makes. Times are on the server's sim clock, the `simTimeMs` of the message that carries
  the event, so network latency does not count. A third kill as soon after gets the same call: there
  are no calls for three or more.
- A death that gives nobody a kill, such as a suicide or a death in the lava or in spikes, calls out
  nothing and counts for neither.

`KillCalls` forgets the last kills when a round's countdown starts, and everything when a new match
starts (the countdown of round 1, see `isRoundStart()` below), when the client joins another room,
and on `reset()`, and everything when the room switches to free play. Free play has the same
calls, and then only forgets on a join or a reset.

## Match score ([MatchScore.js](../../../frontend/public/MatchScore.js))

In a match room every `GameState` message carries `match` (see
[backend/matches.md](../backend/matches.md#matches)). `drawMatchScore()` draws it at the top centre,
and returns where it ends, for players and spectators: a line per player with its name, cut to
`OVERLAY_NAME_LENGTH` (16) characters, and its wins, in the player's colour. Below them it says that
the game waits for a second player, who won the round or the match, or "Draw". In free play there is
no `match` and nothing is drawn: when the room switches to free play, the score, the crowns, the
lava and the countdown go at once.

**Teams.** In a match with [teams](../backend/matches.md#matches) each entry of `match.scores` has
`team` and the wins of the team. The score then has one line per team instead, team 1 first, with
the names of its players in the order they joined, separated by commas, and the wins of the team, in
the colour of the team, as "Ann, Cy 2". A team of more than `TEAM_NAMES_PER_LINE` (4) players goes
on in the lines below, without the wins. When a team has won, `match.winnerTeam` names it, and the
line below says "Orange wins the round" or "Blue wins the match" (`TEAM_NAMES`). An award is in the
colour of its player's team.

**Switching teams.** While the current player may switch teams, T, in either case and without a modifier
or a repeat, or the View button of an Xbox controller (standard mapping index 8, `Gamepad.js`),
sends `SwitchTeam`. `canSwitchTeam()` in [TeamSwitch.js](../../../frontend/public/TeamSwitch.js)
decides as the server does: in a match with teams, and not for the last player of its team in the
next round once a match is on. The server sends a full update with the new team, which recolours the
player. During a round the switch waits for the next one: the player's entry in `match.scores` gets
`nextTeam`, the last line of the score says "You join Blue next round" to that player only, and T
takes it back. A hint at the bottom centre ([Hint.js](../../../frontend/public/Hint.js)) says what T
does (`teamSwitchHint()`): "Press T or View to switch teams", with "next round" during a round, or
"Press T or View to stay on your team". During a round only a dead player sees it, below the item
vote, since it would cover the floor. There is no on-screen
button for the player's own switch; the game master's moves are buttons of the Teams section (see
[TeamsPanel](react-app.md#teamspanel-componentsteamspaneljs)). The controls on the game page list T
and View.

**Pause.** During `paused` the score keeps the winner and the awards, and says "The game master is
changing the settings" below the winner (`PAUSED_STATUS`). Once the game master has changed the
teams during the pause the match has no winner and no awards, as the scores start again, and the
score says only "The game master is changing the settings". The game master sees "Press O to change
the settings" at the bottom during `match_over`, above the hint to switch teams when both show (see
Pause under [GamePage](react-app.md#gamepage-pagesgamepagejs)).

**Awards.** At the end of a match `match` carries the [awards](../backend/matches.md#matches) of the
match, and for the 6 s of `match_over` a line per award follows the winner, in the order sent: its
title, the player's name cut to 16 characters, and the count, as "Trigger-happy Ann 12", in the
colour of that player, also one that has left. `AWARD_TITLES` names the kinds: "Best catcher"
(`catches`), "Head stomper" (`stomps`), "Trigger-happy" (`shots`), "Always dashing" (`dashes`) and
"Own worst enemy" (`self_kills`). A kind that is not there is not shown, so the server can add one
before the client knows it. With 16 players and all five awards the box still fits on the canvas.

**Crown.** The [leader](../backend/matches.md#matches) of a match wears a crown. `matchLeader()` in
[Crown.js](../../../frontend/public/Crown.js) works it out from `match.scores`: the one player with
the most wins, or with teams the one team, and nobody with a tie for the most, before anybody has
won, or in free play. No message names it. `crownedIds()` gives the players that wear it: the
leader, or every player of the leading team. The score draws the crown to the left of the leader's
line, or of the leading team's, and leaves as much room at the right, so that the names stay
centred. `GameStateManager.markLeader()` tells each player whether it leads after every update, and
`PlayerGameObject.drawLeaderCrown()` draws the crown centred above its head: over the arrow icons,
or for the current player over its marker. A player that a [cloak](objects.md#items) hides from this
client is drawn as a shimmer only, so it has no crown in the arena, and the score does not tell
where it is. The crown is the `crown` frame of `crown.png`, which `scripts/generate-art.js` draws,
or a plain gold shape with three points until the sheet loads.

**Round start.** The server forgets the held keys when it places the players, at the start of the
countdown of a round. So when `isRoundStart()` finds that a countdown has started,
`Game.resendMoveKeys()` sends a key-down for A and D if they are still held, the last pressed one
last. The server remembers them, and the player walks as soon as the countdown ends, without a new
press. Nothing is sent again when `playing` starts. W, S and Space are not sent again, since they
act when they are pressed, not while they are held.

**Countdown.** During the countdown `match` carries `countdownEndMs`, the sim time at which it ends.
`Countdown` in [Countdown.js](../../../frontend/public/Countdown.js) times that end from when each
message arrived, `simTimeMs` before it, so it is off by the network latency. Of the messages of one
countdown the one that puts the end earliest counts, so one that was held up on its way does not
turn the countdown back. `draw()` shows 3, 2 and 1 large in the middle of the canvas,
`COUNTDOWN_STEP_MS` (0.6 s) each, and then "Go!" for `COUNTDOWN_GO_MS` (0.5 s), also to spectators.
A client whose first message comes later starts at the step that is due. A match that ends during
the countdown, since a player left, ends it without "Go!". Each step has a sound (see Sounds below).

## Lava ([Lava.js](../../../frontend/public/Lava.js))

In a match with sudden death `match` carries `lava` during a round: when its surface starts and
ends, in sim time, and where (see
[backend/websocket.md](../backend/websocket.md#websocket-protocol)). `Lava` works out where the
surface is in each frame, also for a client that joined while it rose.

- **Clock.** The client does not keep the sim clock, so it counts on from when an update with
  `simTimeMs` arrived. Of the updates of one round the one that took the least time to arrive
  counts, so that a late one does not move the lava back.
- **Surface.** `draw()` fills the room below it, see-through, so that what lies there shows faintly.
  Its waves are at most `LAVA_WAVE_HEIGHT_PX` (1.5 px) off the height that kills. With reduced
  motion it is flat, and still rises. When the round ends it stays where it was for
  `REPLAY_AFTER_MS` (0.2 s), though it kills nobody any more, so that the hit-pause and the
  [replay](#replay-replayjs) of the last kill show it.
- **Notice.** `drawWarning()` shows "Sudden death" for the 3 s (`LAVA_WARNING_MS`) before it rises.

## Sounds ([Sounds.js](../../../frontend/public/Sounds.js))

The sounds come from the change between an object's old and new server state, like a shot's break
and a crumbling platform that goes, or from the times the client keeps of such a change, like a full
charge and the end of a cooldown, so the server sends nothing for them, except for a kill, the pop
of a shield and the throw of a jump pad, which have events, and for a countdown, whose end is in
`match`. `SOUNDS` describes each as layers of tones and filtered noise, which `SoundPlayer` makes
with the Web Audio API. There are no sound files.

| Sound | When | Found by |
|-------|------|----------|
| `shot` | `sht` ends and `ac` drops, or `ac` drops as a cloak ends, which hid `sht` | `PlayerGameObject.changeSounds()` |
| `fullCharge` | A player's shot reaches full charge | `PlayerGameObject.takeFullCharge()`, asked each frame |
| `break` | `sht` ends with a break (`isShotBreak()`) | `PlayerGameObject.changeSounds()` |
| `ready` | The shot cooldown after a release that fires or a break ends, while the player has an arrow | `PlayerGameObject.takeShotReady()`, asked each frame |
| `catchOpen`, `catchMiss`, `catchReady` | A catch window opens, closes without a catch, or the cooldown after the miss ends | `PlayerGameObject.takeCatchSounds()`, asked each frame |
| `dashReady` | The dash cooldown, `DASH_COOLDOWN_SEC` (0.5 s) from a dash (`dsh` true with a new `dcd`), ends, or later once a committed player can move again | `PlayerGameObject.takeDashReady()`, asked each frame |
| `landing` | An arrow's `ag` becomes true | `ArrowGameObject.changeSounds()` |
| `bounce` | A bouncy arrow's `bnc` grows. Several bounces in one update make one sound | `ArrowGameObject.changeSounds()` |
| `pickup` | `ac` grows on a player that lives and lived before, and `shcd` did not change (a room reset refills the arrows too, but it also moves `shcd`) | `PlayerGameObject.changeSounds()` |
| `fuseTick` | The fuse of a hot potato ticks, or a player has just got one | `PlayerGameObject.takeFuseTick()`, asked each frame |
| `countdown`, `go` | A countdown shows 3, 2 or 1, or "Go!" | `Countdown.takeStep()`, asked each frame |
| `kill` | `player_died` | `GameStateManager.handlePlayerDied()` |
| `shieldPop` | `shield_popped` | `GameStateManager.handleGameStateUpdate()` |
| `jumpPad` | `jump_pad_used` | `GameStateManager.handleJumpPadUsed()` |
| `crumble` | A crumbling platform's `gone` becomes true | `CrumbleGameObject.changeSounds()` |

- Every player's sounds play, except those of a player that a cloak hides from this client:
  `GameStateManager.playSoundOf()` drops them, a kill by such a player included. The cues of a
  player's bow, catch and dash, the sounds in `OWN_ONLY_SOUNDS` (Sounds.js), are heard only by that
  player: `GameStateManager.playSound()` drops them when another player causes them, though every
  player sees the cues. Only the fuse of a hot potato is heard from it too. Those that another
  player causes are quieter (`SOUND_OTHERS_VOLUME_RATIO`): an arrow's landing or bounce is caused by
  its owner, a kill by the killer, the pop of a shield and the ticks of a fuse by its holder, and a
  jump pad's throw by who it throws.
- The first state seen of an object makes no sound, so joining a game is silent.
- The same sound does not start twice within `SOUND_REPEAT_MS` (50 ms).
- A cue sound the client times itself (`ready`, `dashReady` and the catch's) plays only within
  `CUE_SOUND_LATE_MS` (250 ms) of when it is due (`PlayerGameObject.takeDue()`), so a page that was
  hidden does not play stale ones when it shows again.
- Browsers allow sound only after a click or a key, so `unlock()` runs on each one on the page, the
  lobby included, and on each button press of a controller that is read. A browser may still refuse
  a controller's. Until then, and in a browser without Web Audio, `play()` does nothing.

**Mute.** M and the button below the canvas call `Game.toggleMuted()` (GameModule.js), which tells
React through the `onMutedChange` callback. The choice is kept in `localStorage` under
`towerfall.muted`. If it cannot be stored, it holds until the page closes.

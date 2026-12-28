# React application

> **Covers**: Routing, the landing page, the game page, the bots and teams panels and the game
> wrapper.
>
> **Code**: [`frontend/src/`](../../../frontend/src/),
> [`frontend/src/pages/`](../../../frontend/src/pages/),
> [`frontend/src/components/`](../../../frontend/src/components/),
> [`frontend/public/ItemIcon.js`](../../../frontend/public/ItemIcon.js),
> [`frontend/public/Pause.js`](../../../frontend/public/Pause.js)
>
> **Related**: [API client and WebSocket communication](protocol.md), [Game engine and
> state](engine.md), [HTTP API](../backend/http-api.md), [Build configuration](build.md)

## React Application

### Routing ([App.js](../../../frontend/src/App.js))

Simple two-route setup using `BrowserRouter` and `Routes` in `App`:
- `/` -> LandingPage (lobby)
- `/game` -> GamePage (active game)

### LandingPage ([pages/LandingPage.js](../../../frontend/src/pages/LandingPage.js))

Game lobby with create/join forms.

**State**: activeOption, roomName, roomCode, playerName, roomPassword, isSpectator, error,
isLoading, maps, selectedMap, mapsStatus (loading, failed or ready), mapLoads, roundsToWin,
wantsTeams, advancedOptions (the choices of the window of advanced options in effect: mapRotation,
suddenDeath, itemChoice, itemDropIntervalSec, untickedKinds, disabledFeatures), advancedDraft (the
choices of the open window, null while it is closed), items, itemsFailed

**Key functions:**
- `loadMaps()` - Fetches available maps on mount, and again on each press of Retry
  (`retryMapLoad()`)
- `loadItems()` - Fetches the kinds of items on mount
- `handleCreateGame()` - Validates fields, calls API, navigates to /game with query params
- `handleJoinGame()` - Validates fields, calls API, includes training mode params if applicable

**Errors:** when a create or a join is refused, the form shows the `error` text of the server's
response, such as "invalid room password" or "Room is full". Without a response, or when it has no
such text, the form shows "Failed to connect to server". Either way it can be sent again.

**Maps:** a failed load of the maps (a timeout, a network error or a 5xx) is tried twice more, 1 s
and then 2 s later; a 4xx is not tried again. Until the maps arrive the map select says "Loading
maps..." and is disabled. Once the tries are spent, the create form shows "Failed to load maps"
below the map select, with a Retry button that loads them again, tries included. This error
(`mapsStatus` failed) is kept apart from the forms' `error`: a submit does not clear it, loaded maps
do not clear a form's error, and the join form never shows it. Leaving the page cancels a retry that
is waiting. Each failed try logs one "Error loading maps:" line to the console.

**Form fields:**

| Create Game | Join Game |
|-------------|-----------|
| Room Name | Room Code |
| Player Name | Room Password |
| Map Selection | Player Name |
| First to | Join as Spectator checkbox |
| Teams | |
| Advanced options button, and the line below it | |

**First to** is the number of round wins that wins a match: 3, 5 (preselected) or 10, or free play,
which is sent as `roundsToWin: 0`. The name fields, Room Name included, take at most 64 characters,
the server's limit.

**Teams** says who plays against whom in a match: "Everyone for themselves" (preselected) or "Two
teams", sent as `teams` (see Teams under [backend/match-settings.md](../backend/match-settings.md)).
Free play has no rounds, so there it shows "Everyone for themselves", is disabled, and is sent as
`false`; the choice comes back with the rounds. It stays on the form, outside the window of advanced
options, and the line under that window's button does not count it.

**Advanced options** opens
[AdvancedOptionsDialog](../../../frontend/src/components/AdvancedOptionsDialog.js), a `<dialog>`
with the settings of a game other than its map, rounds and teams: New map every round, Sudden death,
Items, Item Drop Rate, and a checkbox per [optional feature](../backend/matches.md#matches) (all
features ticked at first). The window works on a draft: it opens with the choices in effect, **OK** puts its
draft in effect and closes it, and **Cancel** or Escape closes it and drops the draft, so the line
below the button and the request stay as they were. It is one component with its draft passed in
(`options`, `onChange`) and its buttons' handlers (`onOk`, `onCancel`), so that the game page can
show it too; without `onOk` it is read only and has one **Close** button. Below the button a line
reads "Default settings", or "n settings changed" ("1 setting changed"), counting each setting that
differs from its default and applies: in free play none of the settings of a match counts, and
without items the item drop rate does not (`settingsSummary()`). The fields below are in the window.

**Optional features** are the checkboxes Comeback shields, Item vote, Awards, Jump pads, Spikes and
Crumbling platforms, under "Features". "Start Game" sends the unticked ones as `disabledFeatures`,
sorted, such as `["awards", "spikes"]`, and leaves it out when every one is ticked, so that the
request is the one sent before the window existed. Comeback shields, Item vote and Awards belong to
a match: in free play they are unticked, disabled and not sent, and come back with their choice when
rounds are chosen again, as map rotation does. `requestSettings()` builds this part of the request,
the same way for every setting in the window.

**New map every round** is a checkbox, ticked at first, sent as `mapRotation` (see
[backend/matches.md](../backend/matches.md#matches)). Free play has no rounds, so there it is off
and disabled, and sent as `false`; the choice comes back with the rounds. While it is ticked a hint
below the map says that this is the map of the first round. The browser tests untick it unless a
test asks for rotation (`fillCreateForm()` in `test/e2e/game.js`, which opens the window to set map
rotation, sudden death, items and the features), since they rely on their map.

**Sudden death** makes lava rise after 40 s of each round, as its hint says. It is sent as
`suddenDeath`, and is not ticked at first. In free play it is off, disabled and sent as `false`, and
it has its tick back when rounds are chosen again.

**Items** says which items drop:

| Option | Request |
|--------|---------|
| All items (preselected) | `itemDrops: true` without `itemKinds`, so that kinds added to the server later drop too |
| No items | `itemDrops: false` |
| Select items | `itemDrops: true` and `itemKinds`, the kinds that are on |

"Select items" opens [ItemsDialog](../../../frontend/src/components/ItemsDialog.js), a `<dialog>`
with a grid of a card per kind from `getItems()`: its picture, name and description. A click turns
the card on or off, which shades it. All are on at first. Ok or Escape closes the window, which
opens over the window of advanced options and leaves that one open. The field then reads "Selected
items (n of m)", so that picking "Select items" again is a change, which opens the window again. The
choices stay while the window is closed or another option is chosen. With every item off, "Start
Game" is disabled and a hint says why, in the window and, while it is closed, on the form. The
option is disabled until the list is there. If the list cannot be loaded a note says so, and the
other two options still work.

**Item Drop Rate** is how long after the start, or after the last item was taken, the next one
drops: 2, 5, 10 (preselected), 20 or 30 s, sent as `itemDropIntervalSec`. With "No items" it is
disabled and not sent.

A card's picture is drawn by `drawItemIcon()` of
[ItemIcon.js](../../../frontend/public/ItemIcon.js), which `GameModule.js` puts on `window`: the
item's sprite, or its plain shape until the sheet loads and for a kind without a frame.

**Map preview.** While the create form is open, a "Map Preview" card under the join card shows the
selected map ([MapPreview](../../../frontend/src/components/MapPreview.js)), drawn from its `theme`
and `layout` by `window.drawMapPreview`, which `GameModule.js` also puts on `window` (see
[Blocks and backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)). The column of options lines
up with it (`options-aligned`). `tower_1` is preselected (`PRESELECTED_MAP_TYPE`), or else the first
map.

### GamePage ([pages/GamePage.js](../../../frontend/src/pages/GamePage.js))

Container component that extracts URL parameters and renders GameWrapper.

**URL query parameters** (read with `useLocation()` in `GamePage`):
- `roomId`, `playerId`, `playerToken` - Session identifiers (required)
- `canvasSizeX`, `canvasSizeY` - Canvas dimensions (required)
- `roomCode`, `isSpectator` - Optional. `isSpectator` is the role shown until the first full update
- Training mode: `trainingMode`, `tickMultiplier`, `maxGameDurationSec`, `maxKills`

Redirects to `/` with `navigate('/')` if required parameters missing.

The heading names the room ("Game Room: <name>"): the `roomName` of the room's settings from the
newest full update, so that it follows a rename, and in a training room, which has no settings, the
name of the rejoin. Below it the page shows "Player Name", "Room Code" and "Password" when they are
set, from `onGameInfoChange`, so from the `RejoinGameResponse`.

Above the game the page shows "Game master: <name>" for the room's [game
master](../backend/match-settings.md#game-master), the player or spectator who may manage its bots,
and "Game master: you" to the game master itself. With none it shows nothing. `GameModule` takes it
from the newest full update (`gameMasterId` and `gameMasterName`: a spectator has no player state to
take the name from) and passes each change to the page through `onGameMasterChange`, as it passes
the room's name through `onGameInfoChange`. An update that is not full, or a full one older than the
last applied, leaves it as it is.

**Settings.** In a room with settings (not a training room) the page shows a "Settings" button,
which opens the "Advanced options" window of the create form
([AdvancedOptionsDialog](#landingpage-pageslandingpagejs)) through `RoomSettingsDialog`
([components/RoomSettingsDialog.js](../../../frontend/src/components/RoomSettingsDialog.js)), with
the room's settings and above them a "Room Name" field, a "Map" choice, "First to" ("Free play (no
rounds)", or 1 to 10 rounds), which switches the room between free play and matches, and "Teams"
("Everyone for themselves" or "Two teams", as on the create form), sent as `teams`. Which fields are
enabled follows the mode of the draft, not the room's, so choosing free play disables and leaves out
the settings of a match, and choosing rounds enables them; free play also ends the room's teams, and
there "Teams" shows "Everyone for themselves" and is disabled, while the choice comes back with the
rounds. A change of "Teams" starts a new match, with the players split at random into two teams or
without teams (see Changing teams under [backend/match-settings.md](../backend/match-settings.md)),
so one OK can take a room in free play to a match of two teams. "Map" lists the server's maps, which
the page loads when the window first opens, after "Keep current map", which it shows until a map is
picked or while none waits: a new map is a one-off choice, not a setting, so the window sends
`mapType` only when one is picked. `GameModule` passes the room's `settings`, its `pendingSettings`
and the phase of its match to the page through `onRoomStateChange`, as it passes the game master.
The window opens on the pending settings while some wait, and else on the settings in effect, and
follows them until the game master changes a choice, which starts a draft. **OK** sends the whole
settings with `changeSettings()`, `roomName` included, and closes the window once the server accepts
them; with nothing changed from what the window opened on it sends no request and closes, while
sending the settings in effect back while others wait cancels those. A refusal keeps the window open
with the server's error and the draft. **Cancel** and Escape close it and drop the draft. The game
master can change every setting at any time: during the rounds of a match (`countdown` to
`match_over`) the window says "A change applies next round; the room name changes at once", and
while settings wait it says "These settings wait for the next round". While settings wait, every
player's page says "Settings change next round" beside the Settings button, until the full update of
the next round. The name it can change at any time, a round included; it takes at most 64
characters, and with it empty or only spaces OK is disabled and a hint says "The room needs a name".
The keys typed into the field are not the game's (see `handleKeyDown()` in GameModule.js). Everyone else sees the
window read only, with "Only the game master can change the settings" and one **Close** button. The
page loads the kinds of items once, for the window of items.

**Pause.** During `match_over` the game master sees "Press O to change the settings" at the bottom
of the canvas (`PAUSE_HINT`). O, in either case and without a modifier or a repeat, calls
`onPauseKey` with `pause` (`pauseKeyAction()` in [Pause.js](../../../frontend/public/Pause.js)), and
the page calls `pauseMatch()` and opens the window once the server accepts (if it refuses, nothing
opens and only the console says why), which then has a "Resume" button beside OK and
Cancel, also when the game master opens it again with "Settings". During `paused` O again, or that
button, drops the window's draft, calls `resumeMatch()` and closes it once the server accepts.
O does nothing for anyone else, in other phases, or typed into a text field; a checkbox of the window does not take it. The
controls on the game page list O.

Beside "Settings" the page has the button of
[BotsTeamsDialog](#botsteamsdialog-componentsbotsteamsdialogjs), the window of the room's bots and
teams. `GameModule` passes the teams to the page through `onTeamsChange`, as it passes the game
master: from the `scores` of the newest full update, and null in a room without teams.

**Role.** The page takes whether this person plays or spectates from `onSpectatorChange`, and from
the URL until the first full update. The rest of the page below follows it at once when the person
[switches](../backend/rooms.md#role-switch).

Below the game a player sees how to connect an Xbox controller, since the browser reports none
before a button on it is pressed, and the controls of all devices in a `<details>` that starts
collapsed. A spectator sees neither, but "You are spectating", that Play makes it a player (not in a
training room), how to mute with M, and in a training
room "Training Mode - Nx Speed", "Max Duration" and "Max Kills" from the training URL parameters.

### BotsTeamsDialog ([components/BotsTeamsDialog.js](../../../frontend/src/components/BotsTeamsDialog.js))

A button above the game, beside "Settings", and the window it opens over the page, framed like the
window of settings, with the sections [BotsPanel](#botspanel-componentsbotspaneljs) and
[TeamsPanel](#teamspanel-componentsteamspaneljs). GamePage renders it with the room ID, the player
token from the URL, the teams from `onTeamsChange`, and whether the player is the game master.

- **Name:** the button and the window are called "Bots", "Teams" or "Bots and teams", by the
  sections the window has.
- **Sections:** the bots are left out while their list cannot be had, as in a deployment without the
  Bot Service, and for others than the game master while there is no bot. The teams are there only
  in a match room with teams. With neither there is no button, and an open window closes.
- **Focus:** the window takes the focus itself as it opens, not its first control, so that the keys
  of the game change nothing in it.
- **Closing:** Close and Escape. The button does not keep the focus that the browser gives back to
  it, so Space dashes and does not open the window again.

### BotsPanel ([components/BotsPanel.js](../../../frontend/src/components/BotsPanel.js))

The "Bots" section of the window: the room's bots of the Bot Service by name, one below the other.
Its state is that of the hook `useBots()`, which BotsTeamsDialog calls, so that the list is asked for
while the window is closed too. React draws it, not the game engine, as everything around the canvas
(see [Hybrid Design](overview.md#hybrid-design)).

- **Everybody in the game** sees the name of each bot, in the order they were added. Only the game
  master sees a "Remove" button at each, the "Difficulty" choice and "Add bot". They come and go
  with the role, as `onGameMasterChange` reports it.
- **Difficulty:** the game master chooses next to "Add bot" between Easy, Medium, the default, and
  Hard. The choice is there whenever the section is, with the same options whichever models the Bot
  Service has: the page does not ask for models, and the Bot Service picks the bot that plays a
  difficulty (see [Bot players](../backend/bot-api.md#bot-players)).
- **Add bot** sends the chosen `difficulty` and the name "Bot 1", or "Bot N" with the lowest N that
  no bot in the list has (`nextBotName()` in [botNames.js](../../../frontend/src/botNames.js)). The
  Bot Service appends the difficulty's mark, so the bot joins as "Bot 1 (H)", and the list, the
  canvas, the kill feed and the match score show that name. "Bot 3 (H)" takes the number 3 as "Bot
  3" does.
- **The list** is asked for with `listBots()` when the page opens, after each click, and every 10 s,
  so that the page shows what others did. Only the answer to the newest request is shown.
- **While a request runs** its button is disabled, until the list after it is there, so the next
  name counts the bot just added. A refusal shows the server's error, such as "This game has the
  most bots it can have", and clears with the next click.
- **Focus:** a clicked button gives up the focus, so that Space dashes and does not press it again.
  So does the choice of the difficulty once it changes.

### TeamsPanel ([components/TeamsPanel.js](../../../frontend/src/components/TeamsPanel.js))

The "Teams" section of the window, below the "Bots" section, only in a match room with teams: the
players of each team, one below the other.

- **Everybody in the game** sees the players of Orange and of Blue by name, in join order, as the
  newest full update has them, so a switch with T or a move shows on every page with the full update
  it sends. One that waits for the next round shows as "Blue next round" at the player, which is
  still listed on its team.
- **The game master** sees a "Switch team" button at each player, itself and bots included
  (accessible name "Switch team of <name>"), which sends the other team than that of the next round with
  `setPlayerTeam()`. As
  the buttons of the Bots section, it gives up the focus on a click, so Space dashes, is disabled
  while its request runs, and shows the server's error on a refusal, such as "A team cannot be
  left empty". It works while a round is played too, for the next round. The
  buttons come and go with the role.

### GameWrapper ([components/GameWrapper.js](../../../frontend/src/components/GameWrapper.js))

Bridge between React and game engine.

**Props**: roomId, playerId, playerToken, isSpectator, canSwitchRole, canvasSizeX, canvasSizeY,
setPlayerName, setRoomName, setRoomCode, setRoomPassword, setGameMaster, setIsSpectator, setTeams,
setRoomState, onPauseKey, onExitGame

**Buttons** below the canvas: Mute, "Spectate" for a player or "Play" for a spectator, and Exit
Game. The second calls `switchRole()` of the game and gives up the focus, so that Space dashes and
does not press it again. It is there only with `canSwitchRole`: once the room's settings are known,
so never in a training room, which has none.

**Initialization** (the `useEffect` that calls `initGame()`):
- Creates canvas ref
- Calls `window.gameInstance.initGame()` with callbacks for connection status, game info, mute
  changes, and errors
- Does nothing on unmount: the browser's Back button leaves the game open, and the Exit Game button
  calls `exitGame()`

**Callbacks:**
- `onConnectionChange` - Updates connected state. While it is false the page shows "Connecting to
  server..."
- `onGameInfoChange` - Propagates room/player info to parent
- `onGameMasterChange` - Propagates the game master, as `{id, name, isYou}` or null, to parent
- `onSpectatorChange` - Propagates whether this person spectates, or null before the first full
  update, to parent through `setIsSpectator`, once for each change
- `onTeamsChange` - Propagates the teams, as `[{playerId, name, team, nextTeam?}]` or null, to parent
  through `setTeams`, once for each change. `nextTeam` is there only for a player that changes team
  at the next round
- `onRoomStateChange` - Propagates the room's settings, the settings that wait for the next round
  and the phase of its match, as `{settings, pendingSettings, phase}`, to parent, once for each
  change
- `onPauseKey` - Tells the parent that the game master pressed O, with `pause` or `resume`
- `onMutedChange` - Updates the label of the mute button
- `onError` - Sets the error the page shows, such as a refused rejoin, the server's `ErrorMessage`
  ("Room not found") or "Connection error". Each successful rejoin clears it with null

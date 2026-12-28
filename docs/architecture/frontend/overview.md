# Frontend overview, directory tree and quick reference

> **Covers**: The tech stack, the source tree of `frontend/`, the hybrid React and canvas design,
> key code locations and extension points.
>
> **Code**: [`frontend/`](../../../frontend/)
>
> **Related**: [Game engine and state](engine.md), [React application](react-app.md), [API client
> and WebSocket communication](protocol.md), [Architecture index](../README.md)

Hybrid web client combining React for UI/routing with a vanilla JavaScript game engine for real-time
canvas rendering and WebSocket communication.

## Tech Stack

- **React 19** with functional components and hooks
- **React Router 7** for client-side routing
- **Axios** for HTTP API calls
- **Canvas 2D API** for game rendering
- **Create React App + Craco** for build tooling

## Directory Structure

```
frontend/
├── public/                         # Game engine (vanilla JS)
│   ├── index.html                  # Entry HTML, loads config + game module
│   ├── config.js                   # Generated from .env (backend URLs, DEV_MODE)
│   ├── DevMode.js                  # Reads DEV_MODE from config.js
│   ├── GameModule.js               # WebSocket, input handling, animation loop
│   ├── GameStateManager.js         # Object lifecycle, canvas rendering
│   ├── AnimationsManager.js        # Short-lived visual effects
│   ├── KillEffects.js              # A kill's particles, shake and hit-pause, reduced motion
│   ├── KillFeed.js                 # Who killed whom, at the top right
│   ├── KillCalls.js                # Which kills the kill feed calls out: revenge, double kill
│   ├── MatchScore.js               # Score of a match at the top centre, when a round starts
│   ├── Crown.js                    # Who leads a match, and the crown drawn for the leader
│   ├── Countdown.js                # 3, 2, 1, Go! at the start of a round
│   ├── Replay.js                   # Pictures of a match, the replay of the kill that wins a round
│   ├── Lava.js                     # The lava of a match with sudden death, and its notice
│   ├── RoomEffects.js              # Effects of room items: a banner at the top centre, a tint
│   ├── PlayerName.js               # Cuts a name for the kill feed and the score
│   ├── Sounds.js                   # Sounds made with the Web Audio API, mute
│   ├── Constants.js                # Game timing/rendering constants
│   ├── Aim.js                      # Angle wrapping, when to send the aim
│   ├── Gamepad.js                  # Turns an Xbox controller's state into held controls
│   ├── Sprites.js                  # Sprite sheets: frame names, loading, drawing, tinting
│   ├── ItemKinds.js                # How each kind of item is drawn
│   ├── ItemIcon.js                 # A picture of an item, for the lobby, the banner of a room item and the item vote
│   ├── ItemVote.js                 # The vote of the dead players on the next item, a row at the bottom
│   ├── TeamSwitch.js               # When the current player may switch teams, and the hint that says how
│   ├── Pause.js                    # What O does for the game master at the end of a match, and the hint that says so
│   ├── Hint.js                     # A hint of one line in a box at the bottom, for team switches and the pause
│   ├── PlayerPose.js               # What a player's sprite shows, from its state
│   ├── RoomThemes.js               # The room themes and a plain colour for each
│   ├── BlockLayer.js               # Cached backdrop and tiled blocks, in the room's theme
│   ├── MapPreview.js               # Draws a whole map from its layout, for the lobby (window.drawMapPreview)
│   ├── sprites/                    # Sprite sheets
│   │   ├── player.png              # Legs, head and torso, tinted hood and tunic
│   │   ├── items.png               # Bow, arrows, arrow icon, marker, reticle, and each kind's item and icon
│   │   ├── tiles.png               # Tiles and decorations, a row per room theme (generated)
│   │   ├── crown.png               # The crown of the leader of a match (generated)
│   │   ├── cues.png                # Shot and catch cues: glint, break puff, ready pip, catch corners (generated)
│   │   └── backdrop-<theme>.png    # Backdrop of each room theme (generated)
│   └── game_objects/
│       ├── GameObject.js           # Base class with state management
│       ├── PlayerGameObject.js     # Player rendering, cues, dash trail
│       ├── ArrowGameObject.js      # Collectable arrows
│       ├── ItemGameObject.js       # Items that lie in the arena
│       ├── TileGameObject.js       # Jump pads and spikes, cells of a map
│       ├── CrumbleGameObject.js    # Crumbling platforms, which shake, go and come back
│       └── BlockGameObject.js      # Static platforms
│
├── src/                            # React application
│   ├── index.js                    # React mount point
│   ├── index.css                   # The castle theme both pages share
│   ├── App.js                      # Router (/, /game routes)
│   ├── App.css
│   ├── Api.js                      # Axios HTTP client
│   ├── botNames.js                 # nextBotName(): the name of the next bot
│   ├── assets/                     # The pages' images: buttons, panels, banner, backdrops (drawn by scripts/generate-art.js)
│   ├── components/
│   │   ├── AdvancedOptionsDialog.js # The window of advanced options of a game
│   │   ├── AdvancedOptionsDialog.css
│   │   ├── ItemsDialog.js          # The window of items: a card per kind, turned on and off
│   │   ├── ItemsDialog.css
│   │   ├── MapPreview.js           # The lobby's picture of the chosen map, drawn by public/MapPreview.js
│   │   ├── BotsTeamsDialog.js      # The window of the room's bots and teams on the game page, and its button
│   │   ├── BotsTeamsDialog.css
│   │   ├── FramedDialog.css        # The frame of the windows of settings and of bots and teams
│   │   ├── BotsPanel.js            # The "Bots" section of that window, and useBots()
│   │   ├── RoomSettingsDialog.js   # The window of advanced options on the game page, with the room's settings
│   │   ├── TeamsPanel.js           # The "Teams" section of that window
│   │   └── GameWrapper.js          # Canvas element + game engine bridge
│   └── pages/
│       ├── LandingPage.js          # Create/join game lobby
│       ├── LandingPage.css
│       └── GamePage.js             # Game container, URL param extraction
│
├── tests/                          # Game engine unit tests (task fe:test:unit), not shipped
│   ├── fake-game.mjs               # The shared game with a player and a socket that records
│   ├── fake-browser.mjs            # Canvas, Web Audio and other browser stand-ins, clock
│   ├── aim.test.mjs
│   ├── black-hole.test.mjs
│   ├── blink.test.mjs
│   ├── bomb.test.mjs
│   ├── boots.test.mjs
│   ├── bot-names.test.mjs
│   ├── bouncy.test.mjs
│   ├── catch.test.mjs
│   ├── cloak.test.mjs
│   ├── connection.test.mjs
│   ├── crown.test.mjs
│   ├── crumble.test.mjs
│   ├── game-module.test.mjs
│   ├── game-object.test.mjs
│   ├── game-state-manager.test.mjs
│   ├── gamepad.test.mjs
│   ├── ghost.test.mjs
│   ├── giant.test.mjs
│   ├── hot-potato.test.mjs
│   ├── index-html.test.mjs
│   ├── input.test.mjs
│   ├── item-icon.test.mjs
│   ├── item-vote.test.mjs
│   ├── kill-effects.test.mjs
│   ├── kill-feed.test.mjs
│   ├── lava.test.mjs
│   ├── lowgravity.test.mjs
│   ├── magnet.test.mjs
│   ├── map-preview.test.mjs
│   ├── match-score.test.mjs
│   ├── mine.test.mjs
│   ├── pause.test.mjs
│   ├── player-game-object.test.mjs
│   ├── recall.test.mjs
│   ├── replay.test.mjs
│   ├── shield.test.mjs
│   ├── sounds.test.mjs
│   ├── split.test.mjs
│   ├── sprites.test.mjs
│   ├── swap.test.mjs
│   ├── team-switch.test.mjs
│   └── tiles.test.mjs
│
├── scripts/
│   ├── generate-config.js          # .env -> public/config.js generator
│   ├── generate-art.js             # Draws the pages' images in src/assets/, crown.png and cues.png, run by hand
│   ├── generate-room-art.js        # Draws tiles.png and the backdrops, run by hand
│   ├── room-tiles.js               # The tiles of each room theme, and of jump pads and spikes, as text
│   └── pixel-art.js                # What the two art scripts share
├── Dockerfile                      # Builds with Node, serves the build with nginx
├── nginx.conf                      # Serves the build: .js uncached, .png revalidated
├── craco.config.js                 # Path alias configuration (@/ -> src/)
├── jsconfig.json                   # The same alias for editors (@/* -> src/*)
└── package.json                    # Dependencies and scripts
```

The browser tests, which drive the lobby and games (bots, teams, items, matches, tiles, the gamepad)
against a `task compose` deployment, are in `test/e2e/` at the repository root (`task fe:test:e2e`).

## Core Architecture

### Hybrid Design

React handles static UI (lobby, forms, routing) while vanilla JS handles real-time game rendering.
They connect via a global singleton:

```
┌─────────────────────────────────────────────────────────────────┐
│  React App (src/)                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │ LandingPage  │───>│   GamePage   │───>│ GameWrapper  │      │
│  │ (lobby UI)   │    │ (container)  │    │ (canvas ref) │      │
│  └──────────────┘    └──────────────┘    └──────┬───────┘      │
│         │                                        │              │
│         v                                        v              │
│  ┌──────────────┐                    window.gameInstance        │
│  │   Api.js     │                    ┌──────────────────┐      │
│  │  (REST API)  │                    │ initGame(canvas) │      │
│  └──────────────┘                    └────────┬─────────┘      │
├────────────────────────────────────────────────┼────────────────┤
│  Game Engine (public/)                         │                │
│  ┌─────────────────────────────────────────────v───────────────┐│
│  │                     GameModule.js                           ││
│  │  - WebSocket connection to backend /ws                      ││
│  │  - Keyboard (WASD, Space, M, T, O, 1-3), mouse, Xbox pad    ││
│  │  - requestAnimationFrame render loop                        ││
│  └─────────────────────────────────────────────┬───────────────┘│
│  ┌─────────────────────────────────────────────v───────────────┐│
│  │                  GameStateManager.js                        ││
│  │  - Manages gameObjects (players, arrows, items, blocks,     ││
│  │    jump pads, spikes, crumbling platforms)                  ││
│  │  - Processes server state updates (full + partial)          ││
│  │  - Renders all objects to canvas each frame                 ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
         │                              │
         v                              v
    HTTP REST API                 WebSocket /ws
    (createGame, joinGame)        (e.g. GameState, Key, Click,
                                   ClientState; see protocol.md)
```

## Quick Reference

### Key Code Locations

| Area | File | Symbols |
|------|------|---------|
| Game singleton | [GameModule.js](../../../frontend/public/GameModule.js) | `Game` constructor, properties |
| WebSocket connect | [GameModule.js](../../../frontend/public/GameModule.js) | `connect()`: one connection per game, with reconnect |
| Message routing | [GameModule.js](../../../frontend/public/GameModule.js) | `handleMessage()` switch |
| State updates | [GameStateManager.js](../../../frontend/public/GameStateManager.js) | `handleGameStateUpdate()` |
| Canvas rendering | [GameStateManager.js](../../../frontend/public/GameStateManager.js) | `render()`, `renderWorldOrReplay()`, `renderWorld()`, `drawWorld()` |
| Kill effects | [KillEffects.js](../../../frontend/public/KillEffects.js) | `createBurstAnimation`, `Impact` |
| Kill feed | [KillFeed.js](../../../frontend/public/KillFeed.js) | `LAVA_KILLER`, `KillFeed` |
| Kill feed calls | [KillCalls.js](../../../frontend/public/KillCalls.js) | `REVENGE`, `DOUBLE_KILL`, `KillCalls` |
| Replay | [Replay.js](../../../frontend/public/Replay.js) | `isWinningKill`, `Replay` |
| Match score | [MatchScore.js](../../../frontend/public/MatchScore.js) | `isRoundStart`, `AWARD_TITLES`, `drawMatchScore` |
| Crown of the leader | [Crown.js](../../../frontend/public/Crown.js) | `matchLeader`, `crownedIds`, `drawCrown` |
| Countdown | [Countdown.js](../../../frontend/public/Countdown.js) | `GO_STEP`, `Countdown` |
| Lava | [Lava.js](../../../frontend/public/Lava.js) | `Lava`: surface, waves and notice |
| Room effects | [RoomEffects.js](../../../frontend/public/RoomEffects.js) | `RoomEffects`: banners and tint |
| Sounds and mute | [Sounds.js](../../../frontend/public/Sounds.js) | `SOUNDS`, `OWN_ONLY_SOUNDS`, `SoundPlayer` |
| Sprite frames and drawing | [Sprites.js](../../../frontend/public/Sprites.js) | `SHOT_CUES`, `CATCH_CUES`, `FRAMES`, `sprites` |
| Player pose rule | [PlayerPose.js](../../../frontend/public/PlayerPose.js) | `nextPose()` |
| Backdrop and blocks | [BlockLayer.js](../../../frontend/public/BlockLayer.js) | `BlockLayer` |
| Drawn position: snap to the server's, then extrapolate | [GameObject.js](../../../frontend/public/game_objects/GameObject.js) | `interpPosition()` |
| Drawn direction: the own aim for the current player, else the server's | [GameObject.js](../../../frontend/public/game_objects/GameObject.js) | `interpDirection()` |
| Aim send decision | [Aim.js](../../../frontend/public/Aim.js) | `shouldSendAim()` |
| React-game bridge | [GameWrapper.js](../../../frontend/src/components/GameWrapper.js) | `GameWrapper`, the `useEffect` that calls `initGame()` |
| Create game form | [LandingPage.js](../../../frontend/src/pages/LandingPage.js) | `handleCreateGame()` |
| Join game form | [LandingPage.js](../../../frontend/src/pages/LandingPage.js) | `handleJoinGame()` |
| URL param extraction | [GamePage.js](../../../frontend/src/pages/GamePage.js) | `GamePage`, query params parsing |

### Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Create class in `public/game_objects/`, add a case to the `switch` on `objectType` in `handleGameStateUpdate()` (GameStateManager.js) |
| New WebSocket message | Add a case to the `switch` in `handleMessage()` (GameModule.js), add handler method |
| New REST endpoint | Add function to src/Api.js |
| New page/route | Add component to src/pages/, add a `Route` in `App` (App.js) |
| Game constants | Update public/Constants.js |
| New kind of item | Add an entry to `ITEM_KINDS` in public/ItemKinds.js, with its frames in Sprites.js, and `drawEffect` or `wearerAlpha` for a player item, with `effectSec` and `effectColor` if it has a time limit, and `effectName` and `roomTint` for a room item |
| New animation type | Add method to AnimationsManager.js |
| New sound | Add its layers to `SOUNDS` (Sounds.js), and play it by that name: from `changeSounds()` for a change of an object's state, or with `playSoundOf()` if a player causes it, `playSound()` for one the client times itself, and `sounds.play()` if nobody causes it. Add it to `OWN_ONLY_SOUNDS` if only the player who causes it should hear it |
| Sprite art | Edit `player.png` or `items.png` in `public/sprites/` with a pixel-art tool. Keep one image pixel per art pixel, with no partly transparent pixels, and draw things facing right |
| Room art | Change a theme's tiles in scripts/room-tiles.js or its backdrop in scripts/generate-room-art.js, not the PNG files, and run `node scripts/generate-room-art.js` from `frontend/` |
| New room theme | Add it at the end of `ROOM_THEMES` (public/RoomThemes.js), its tiles to `TILE_ART` (scripts/room-tiles.js) and a function that draws its backdrop to `BACKDROPS` (scripts/generate-room-art.js), run that script, and name the theme in a map's JSON file (see [backend/maps.md](../backend/maps.md#maps)) |
| New sprite frame | Draw it in a free area of `player.png` or `items.png` (or enlarge the sheet), name its rectangle in `FRAMES` (Sprites.js), and draw it with `sprites.draw()`. `task fe:test:unit` checks that it fits the sheet |

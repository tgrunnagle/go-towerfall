# Multiplayer Game WebSocket Server

*Based on [go-ws-server](https://github.com/tgrunnagle/go-ws-server).*

A Go-based WebSocket server with a React frontend designed for multiplayer online games. This server maintains state about connected players and provides real-time game state updates.

## Screenshots

![The landing page in front of a castle at dusk: the Create Game form with room name, player name, map, rounds and items, next to a preview of the chosen map](docs/images/landing-create-game.png)

*The landing page: set up a game and preview its map, or join an existing one.*

![Hourglass, a desert map: a black hole's ring covers half the arena and pulls in two players while Robin takes aim](docs/images/hourglass-black-hole.png)

*Hourglass: a black hole pulls in everyone within its ring. Marian leaves a trail while dashing.*

| | |
|---|---|
| ![Sky Islands: a defeated player bursts into green particles while two others draw their bows](docs/images/sky-islands-kill.png) *Sky Islands: Marian takes out Scarlet* | ![The Keep, a castle hall: the score of the match at the top, and two players with their bows at full charge](docs/images/keep-match-score.png) *The Keep: Robin leads the match by two rounds* |
| ![Switchback, a crystal cavern: an armed mine with a red light hangs under a ledge near Marian](docs/images/switchback-mine.png) *Switchback: a sticky mine waits under the ledge* | ![Ready player one, a meadow: Tuck stands at the centre of a black hole while two players jump clear of it](docs/images/meadow-black-hole.png) *Ready player one: Tuck is caught in a black hole* |

## Features

- Online multiplayer: create a room and share its code and password, or join as a spectator
- Archery combat: charge your shots, catch arrows in flight, and stomp on other players
- Dashes, double jumps and wall jumps
- Six maps, each with its own pixel-art theme
- 13 items, from bomb arrows and black holes to low gravity; choose which ones drop
- Matches to 3, 5 or 10 rounds, or free play
- Keyboard and mouse, or Xbox controller
- Go game server that runs the simulation and sends real-time state over WebSockets
- React frontend with a canvas game client that interpolates movement
- Rule-based bots, and tools to train bots with reinforcement learning (`bot2/`)

## Project Structure

- `/backend` - Go WebSocket server
- `/frontend` - React frontend application
- `/bot2` - Python bots and reinforcement learning training
- `/test/e2e` - Browser tests of the frontend and server together
- `/k8s` - Kubernetes manifests for a local kind cluster
- `/docs` - Architecture documentation

## Running the Application

### Using Docker Compose (Recommended)

Requires Docker with Docker Compose 2.23.1 or later (`docker compose version`), whose
inline `configs` the compose file uses, and [go-task](https://taskfile.dev/installation/).

`task compose` starts the backend server and frontend application. By default each
checkout (e.g. each git worktree) gets its own deployment, named after its directory
plus a short hash of its path, and published on free host ports, so several can run
side by side. The task prints the URLs when it finishes. The ports stay fixed across
container restarts.

```bash
task compose                                   # parallel deployment on free ports
task compose DEPLOY_NAME=demo                  # choose the deployment name
task compose BACKEND_PORT=4100 FRONTEND_PORT=4101  # pin the host ports
task compose FIXED=true                        # the shared "fixed" slot on 24000/24001
task compose DEV_MODE=true                     # show debugging aids in the game client
task compose:ls                                # list towerfall deployments on this machine
task compose:down                              # tear down whatever this checkout deployed
task compose:down DEPLOY_NAME=demo             # or tear down a specific deployment
```

Each checkout records its deployment in `.compose-deployment.env` (gitignored).
Running `task compose` again replaces that deployment, and `task compose:down` removes it.
Neither touches a deployment started from another checkout: `task compose` refuses to
replace one, and a bare `task compose:down` skips it. `FIXED=true` always uses the project
name `towerfall-fixed`, so only one checkout can hold 24000/24001 at a time.

With `FIXED=true`, the backend server is available at `ws://localhost:24000/ws` and the
frontend at `http://localhost:24001`. A plain `docker compose up --build -d` uses
`ws://localhost:4000/ws` and `http://localhost:4001` instead.

`DEV_MODE` (default `false`) reaches both containers. With `true`, the game client shows
the points where blocks stop players; the backend does not read it yet. To set it when
running the frontend locally, put `DEV_MODE=true` in `frontend/.env`. `npm start` and
`npm run build` then write it to the tracked `frontend/public/config.js`; don't commit
that change.

**Upgrading:** the old `task compose` started a project named after the checkout
directory (e.g. `go-towerfall`) on 4000/4001 with `restart: always`. The new tasks never
remove it, and it keeps holding those ports, which blocks a plain `docker compose up`. Run
`docker compose down` once in each checkout that used the old task.

### Running Locally

#### Backend Server

```bash
cd backend
go run main.go
```

The server will be available at `ws://localhost:4000/ws`

#### Frontend Application

```bash
cd frontend
npm install
npm start
```

The frontend will be available at `http://localhost:4001`

### Browser tests

The browser tests (`test/e2e/`) play a two-player game in headless Chromium with
[Playwright](https://playwright.dev/): one player creates a game, another joins it, and
they move and play a round. They need Node and run against the deployment that `task compose` made from
this checkout:

```bash
task compose
task fe:test:e2e
```

The task installs the test package and the browser. A failed test leaves a trace in
`test/e2e/test-results/`; open it with `npx playwright show-trace <trace.zip>` from
`test/e2e/`.

### Bot2

See [bot2/README.md](bot2/README.md) to install it and train bots, and
[docs/architecture/bot.md](docs/architecture/bot.md) for how it works.

## Releases

Releases are cut by hand: run the Release workflow on `main` with the version to publish,
`X.Y.Z` or a pre-release such as `0.1.0-rc1`:

```bash
gh workflow run release.yml --ref main -f version=X.Y.Z
```

A release is a `vX.Y.Z` tag, a GitHub Release (marked a pre-release when the version has a
`-` suffix), and one `linux/amd64` image per component, all from the head of `main`. The run
first runs the backend, frontend, browser test, and integration workflows on that commit,
tests included, and publishes nothing if any of them fails. Pushes to `main` never
release, and releasing never deploys: deployments are managed in a private infrastructure
repository, which pins a release's digests. Releases up to v0.1.0 have `linux/arm64` images,
not `linux/amd64`.

The images are public:

```bash
docker pull ghcr.io/tgrunnagle/go-towerfall/backend:X.Y.Z
docker pull ghcr.io/tgrunnagle/go-towerfall/frontend:X.Y.Z
```

Each image digest is signed with cosign (keyless, from `release.yml` on `main`) and carries
GitHub attestations for its build provenance and its SPDX SBOM. The release lists the digests
in `digests.json`, next to `backend.spdx.json` and `frontend.spdx.json`. To check all of it
(needs `gh` logged in, cosign v3, and `jq`):

```bash
task release:verify VERSION=X.Y.Z
```

## Game Controls

- A and D to move, W to jump, S to fall fast
- Space to dash towards the held keys, or along your aim with none held
- W in the air beside a wall to kick off it, also after your last jump or dash. The same side does not work twice in a row
- Land on another player from above to kill it and bounce off
- Click, hold, and release left mouse button to shoot arrows
- Right click catches an arrow, or cancels a shot while drawing
- Take a bomb when one drops into the arena: your next arrow explodes where it lands or hits, so stay clear of it
- Take a shield when one drops: it saves you from one death, whatever the cause, and then pops
- Take a swap arrow when one drops: your next arrow trades your place with the player it hits, and kills nobody
- Take a bouncy arrow when one drops: your next arrow bounces off blocks three times before it lands, and from its first bounce on it can hit you too
- Take a sticky mine when one drops into the arena: your next arrow becomes a mine where it lands. Its light blinks once it is armed, and then it explodes as soon as anyone comes near, you too
- Take a split arrow when one drops: your next shot fires three arrows in a fan and costs one. The two outer ones vanish if nobody picks them up within 10 s of landing
- Take a ghost arrow when one drops: your next arrow flies through blocks for two seconds, and turns solid as soon as it is then clear of them
- Take a blink arrow when one drops: you teleport to where your next arrow lands, or to the player it hits
- Take a black hole when one drops: your next arrow opens a black hole where it lands, or at the player it hits. For 2 s it pulls in every player within the ring around it, you too, and the arrows on the ground. Walk against it at its edge, or dash to get out. It kills nobody, and leaves its arrow behind
- Take a recall arrow when one drops: half a second after your next arrow lands it flies back to you, through blocks, and kills on both trips. Nobody can pick it up until then
- Take feather boots when they drop: for 8 s you have three jumps or dashes in the air instead of two, and fall slowly. The bar under you shows the time left. If they end in the air after you used two, you cannot steer until you land
- Take a magnet when one drops: for 5 s every arrow on the ground flies to you, through blocks, while you have fewer than four. These arrows hurt nobody, and another player they touch can take them. When the time is up, those still on their way fall to the ground
- Take the low gravity item, a moon, when one drops: for 8 s every player and arrow in the room falls at 40% of the normal gravity. A banner shows the time left. Taking another one starts the 8 s again
- Press M, or use the button below the game, to mute or unmute the sound
- With an Xbox controller (press any button on it to connect it, on HTTPS or `localhost`):
  - Left stick or D-pad left and right to move, down to fall fast
  - Left stick or D-pad up, or A, to jump
  - LB or X to dash towards the held direction, or along your aim with none held
  - Right stick to aim
  - Hold RT to draw, and release to shoot
  - LT or B to catch an arrow, or cancel a shot while drawing
- Create a new game room or join an existing one from the landing page
- A game is played in rounds: a killed player stays out until the next round, and the last one standing wins the round. If nobody is left, or 60 seconds pass, it is a draw. The first to win the number of rounds chosen when the game was created wins the match, and a new match starts by itself
- With "Free play" chosen there are no rounds, and a killed player comes back after 5 seconds
- View room information and other players in the game view

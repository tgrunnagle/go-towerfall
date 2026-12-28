package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/types"
)

// wallClock is a wall clock that a test sets.
type wallClock struct {
	mu  sync.Mutex
	now time.Time
}

func newWallClock() *wallClock {
	return &wallClock{now: time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)}
}

func (c *wallClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *wallClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

// gameMasterRoom is a room for the tests of its game master, created by "creator", with the
// players it was given and their connections.
type gameMasterRoom struct {
	t         *testing.T
	room      *GameRoom
	clock     *wallClock
	connected map[string]bool
}

// The kinds of players that newGameMasterRoom adds.
const (
	kindPlayer    = "player"
	kindSpectator = "spectator"
	kindBot       = "bot"
)

// newGameMasterRoom creates a room whose creator has the ID "creator", and adds a player of the
// kind given for each ID. Nobody has a connection.
func newGameMasterRoom(t *testing.T, players map[string]string) *gameMasterRoom {
	t.Helper()
	return newGameMasterRoomWith(t, nil, players)
}

// newGameMasterRoomWith is newGameMasterRoom for a room with training options, and room options.
func newGameMasterRoomWith(t *testing.T, training *TrainingOptions, players map[string]string, opts ...RoomOption) *gameMasterRoom {
	t.Helper()
	clock := newWallClock()
	room, err := NewGameRoomWithTrainingConfig("room-id", "room", "PASSWORD", "CODE", "testdata/flat.json", nil, training, append(opts, withWallClock(clock.Now))...)
	if err != nil {
		t.Fatal(err)
	}
	// As NewGameWithPlayer makes its creator, with an ID the tests know
	if err := room.AddPlayer("creator", &ConnectedPlayer{ID: "creator", Name: "creator", Token: "creator-token"}); err != nil {
		t.Fatal(err)
	}
	room.setGameMaster("creator")
	g := &gameMasterRoom{t: t, room: room, clock: clock, connected: make(map[string]bool)}
	for id, kind := range players {
		g.join(id, kind)
	}
	return g
}

// join adds a player of a kind, without a connection.
func (g *gameMasterRoom) join(id, kind string) {
	g.t.Helper()
	player := &ConnectedPlayer{ID: id, Name: id, Token: id + "-token", IsSpectator: kind == kindSpectator, IsBot: kind == kindBot}
	if err := g.room.AddPlayer(id, player); err != nil {
		g.t.Fatal(err)
	}
}

// connect gives players a connection.
func (g *gameMasterRoom) connect(ids ...string) {
	for _, id := range ids {
		g.connected[id] = true
	}
	g.room.setConnectedPlayers(g.connected)
}

// disconnect takes the connections of players away.
func (g *gameMasterRoom) disconnect(ids ...string) {
	for _, id := range ids {
		delete(g.connected, id)
	}
	g.room.setConnectedPlayers(g.connected)
}

// exit removes players from the room.
func (g *gameMasterRoom) exit(ids ...string) {
	for _, id := range ids {
		delete(g.connected, id)
		g.room.RemovePlayer(id)
	}
}

// masterInRoom returns the game master, and whether it is in the room, read in one hold.
func (g *gameMasterRoom) masterInRoom() (string, bool) {
	g.room.LockObject.Lock()
	defer g.room.LockObject.Unlock()
	_, inRoom := g.room.Players[g.room.gameMasterID]
	return g.room.gameMasterID, inRoom
}

func (g *gameMasterRoom) assertGameMaster(want string) {
	g.t.Helper()
	if got := g.room.GameMasterID(); got != want {
		g.t.Errorf("game master = %q, want %q", got, want)
	}
}

func TestGameMaster_Exit_PassesToCandidate(t *testing.T) {
	t.Parallel()
	candidates := []string{"alice", "bob", "carol"}
	chosen := make(map[string]int)
	for range 300 {
		g := newGameMasterRoom(t, map[string]string{"alice": kindPlayer, "bob": kindPlayer, "carol": kindPlayer})
		g.connect(append(candidates, "creator")...)
		g.assertGameMaster("creator")

		g.exit("creator")
		master := g.room.GameMasterID()
		if !slices.Contains(candidates, master) {
			t.Fatalf("game master after the creator exits = %q, want one of %v", master, candidates)
		}
		chosen[master]++
	}
	for _, candidate := range candidates {
		if chosen[candidate] == 0 {
			t.Errorf("%s was never chosen in 300 games: %v", candidate, chosen)
		}
	}
}

func TestGameMaster_OnlyCandidates(t *testing.T) {
	t.Parallel()
	others := map[string]string{"spectator": kindSpectator, "bot": kindBot, "offline": kindPlayer}

	t.Run("with a candidate", func(t *testing.T) {
		t.Parallel()
		for range 100 {
			players := map[string]string{"candidate": kindPlayer}
			for id, kind := range others {
				players[id] = kind
			}
			g := newGameMasterRoom(t, players)
			g.connect("creator", "candidate", "spectator", "bot")
			g.exit("creator")
			g.assertGameMaster("candidate")
		}
	})

	t.Run("without a candidate", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, others)
		g.connect("creator", "bot")
		g.exit("creator")
		g.assertGameMaster("")
		g.clock.Advance(time.Hour)
		g.room.updateGameMaster()
		g.assertGameMaster("")
	})

	t.Run("game master without a connection", func(t *testing.T) {
		t.Parallel()
		for range 100 {
			players := map[string]string{"candidate": kindPlayer}
			for id, kind := range others {
				players[id] = kind
			}
			g := newGameMasterRoom(t, players)
			g.connect("creator", "candidate", "spectator", "bot")
			g.disconnect("creator")
			g.clock.Advance(GameMasterTimeout)
			g.room.updateGameMaster()
			g.assertGameMaster("candidate")
		}
	})

	t.Run("only spectators and bots", func(t *testing.T) {
		t.Parallel()
		spectators := []string{"ann", "ben"}
		chosen := make(map[string]int)
		for range 100 {
			g := newGameMasterRoom(t, map[string]string{"ann": kindSpectator, "ben": kindSpectator, "away": kindSpectator, "bot": kindBot, "offline": kindPlayer})
			g.connect("creator", "ann", "ben", "bot")
			g.exit("creator")
			master := g.room.GameMasterID()
			if !slices.Contains(spectators, master) {
				t.Fatalf("game master = %q, want one of the connected spectators %v", master, spectators)
			}
			chosen[master]++
		}
		if len(chosen) != len(spectators) {
			t.Errorf("chosen in 100 games: %v, want each of %v at least once", chosen, spectators)
		}
	})
}

func TestGameMaster_Disconnected(t *testing.T) {
	t.Parallel()

	t.Run("keeps the role for 30 s", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
		g.connect("creator", "bob")
		g.disconnect("creator")

		g.clock.Advance(29 * time.Second)
		if g.room.updateGameMaster() {
			t.Error("the game master changed after 29 s")
		}
		g.assertGameMaster("creator")

		g.clock.Advance(2 * time.Second)
		if !g.room.updateGameMaster() {
			t.Error("the game master did not change after 31 s")
		}
		g.assertGameMaster("bob")

		// Coming back makes it an ordinary player
		g.connect("creator")
		g.assertGameMaster("bob")
	})

	t.Run("rejoins in time", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
		g.connect("creator", "bob")
		g.disconnect("creator")
		g.clock.Advance(29 * time.Second)
		g.connect("creator")
		g.clock.Advance(2 * time.Second)
		g.room.updateGameMaster()
		g.assertGameMaster("creator")

		// The time starts again at the next loss
		g.disconnect("creator")
		g.clock.Advance(29 * time.Second)
		g.room.updateGameMaster()
		g.assertGameMaster("creator")
	})

	t.Run("creator that never connected", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
		g.clock.Advance(5 * time.Second)
		g.connect("bob")
		g.assertGameMaster("creator")
		g.clock.Advance(26 * time.Second)
		g.room.updateGameMaster()
		g.assertGameMaster("bob")
	})

	t.Run("only spectators and bots", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name     string
			training *TrainingOptions
			opts     []RoomOption
			want     string
		}{
			{name: "free play", want: "spectator"},
			{name: "training room", training: &TrainingOptions{Enabled: true}, want: "creator"},
			{name: "stepped room", opts: []RoomOption{AsStepped()}, want: "creator"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				g := newGameMasterRoomWith(t, tt.training, map[string]string{"spectator": kindSpectator, "bot": kindBot}, tt.opts...)
				g.connect("creator", "spectator", "bot")
				g.disconnect("creator")
				g.clock.Advance(29 * time.Second)
				g.room.updateGameMaster()
				g.assertGameMaster("creator")
				g.clock.Advance(2 * time.Second)
				g.room.updateGameMaster()
				g.assertGameMaster(tt.want)

				// The same holds once the creator exits
				g.exit("creator")
				if tt.want == "creator" {
					g.assertGameMaster("")
				} else {
					g.assertGameMaster(tt.want)
				}
			})
		}
	})

	t.Run("no candidate", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
		g.connect("creator")
		g.disconnect("creator")
		g.clock.Advance(time.Minute)
		g.room.updateGameMaster()
		g.assertGameMaster("creator")

		// The next candidate to connect gets it
		g.connect("bob")
		g.assertGameMaster("bob")
	})

	t.Run("no candidate, and the game master comes back", func(t *testing.T) {
		t.Parallel()
		g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
		g.connect("creator")
		g.disconnect("creator")
		g.clock.Advance(time.Minute)
		g.connect("creator")
		g.connect("bob")
		g.assertGameMaster("creator")
	})
}

// The next person to connect to a room without a game master gets the role.
func TestGameMaster_NoCandidate(t *testing.T) {
	t.Parallel()
	for _, kind := range []string{kindPlayer, kindSpectator} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			g := newGameMasterRoom(t, map[string]string{"spectator": kindSpectator, "bot": kindBot})
			g.connect("creator", "spectator", "bot")
			g.disconnect("spectator")
			g.exit("creator")
			g.assertGameMaster("")

			// Who joins is no candidate before it connects
			g.join("dave", kind)
			g.room.updateGameMaster()
			g.assertGameMaster("")

			g.connect("dave")
			g.assertGameMaster("dave")
		})
	}
}

// A spectator that has the role is no stand-in for a player: it keeps the role when one comes.
func TestGameMaster_SpectatorKeepsRole(t *testing.T) {
	t.Parallel()
	g := newGameMasterRoom(t, map[string]string{"spectator": kindSpectator, "bot": kindBot})
	g.connect("creator", "spectator", "bot")
	g.exit("creator")
	g.assertGameMaster("spectator")

	g.join("dave", kindPlayer)
	g.assertGameMaster("spectator")
	g.connect("dave")
	g.assertGameMaster("spectator")
	g.clock.Advance(time.Hour)
	g.room.updateGameMaster()
	g.assertGameMaster("spectator")

	// Its role passes as any other's: not before 30 s without a connection
	g.disconnect("spectator")
	g.clock.Advance(29 * time.Second)
	g.room.updateGameMaster()
	g.assertGameMaster("spectator")
	g.clock.Advance(2 * time.Second)
	g.room.updateGameMaster()
	g.assertGameMaster("dave")
}

func TestGameMaster_ConcurrentExits(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		staying int
	}{
		{"one stays", 1},
		{"some stay", 4},
		{"nobody stays", 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			for range 20 {
				players := make(map[string]string)
				ids := []string{"creator"}
				for i := range MaxRoomPlayers - 1 {
					id := fmt.Sprintf("player-%d", i)
					players[id] = kindPlayer
					ids = append(ids, id)
				}
				g := newGameMasterRoom(t, players)
				g.connect(ids...)

				// The creator exits too, so the role has to pass on. Exits wait for each other on
				// simLock, so connection changes and checks, which do not take it, run beside them,
				// and every one of them chooses and sets the role. The players that leave also lose
				// their connections, and their time without one is over
				leaving, staying := ids[:len(ids)-tt.staying], ids[len(ids)-tt.staying:]
				stayingConnected := make(map[string]bool)
				for _, id := range staying {
					stayingConnected[id] = true
				}
				var wg sync.WaitGroup
				for _, id := range leaving {
					wg.Go(func() { g.room.RemovePlayer(id) })
					wg.Go(func() {
						g.room.setConnectedPlayers(stayingConnected)
						g.clock.Advance(GameMasterTimeout)
					})
					wg.Go(func() { g.room.updateGameMaster() })
					wg.Go(func() {
						if master, inRoom := g.masterInRoom(); master != "" && !inRoom {
							t.Errorf("game master %q is not in the room", master)
						}
					})
				}
				wg.Wait()

				master := g.room.GameMasterID()
				if tt.staying == 0 {
					g.assertGameMaster("")
				} else if !slices.Contains(staying, master) {
					t.Fatalf("game master = %q, want one of the players that stayed, %v", master, staying)
				}
			}
		})
	}
}

func TestGameMaster_ResetAndNewMatch_KeepRole(t *testing.T) {
	t.Parallel()
	g := newGameMasterRoom(t, map[string]string{"bob": kindPlayer})
	g.connect("creator", "bob")
	g.disconnect("creator")
	g.clock.Advance(GameMasterTimeout)
	g.room.updateGameMaster()
	g.assertGameMaster("bob")

	g.room.Reset()
	g.assertGameMaster("bob")
}

// The server tells a room which of its players have a connection, and passes the role of a game
// master that lost its connection on.
func TestGameMaster_Connections_Server(t *testing.T) {
	t.Parallel()
	s := NewServer()
	clock := newWallClock()
	room, creator, err := NewGameWithPlayerAndTrainingConfig("room", "creator", "testdata/flat.json", nil, nil, withWallClock(clock.Now))
	if err != nil {
		t.Fatal(err)
	}
	bob, err := AddPlayerToGame(room, "bob", room.Password, false)
	if err != nil {
		t.Fatal(err)
	}
	s.roomManager.AddGameRoom(room)
	t.Cleanup(func() { s.roomManager.RemoveGameRoom(room.ID) })
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)

	creatorClient := connectPlayer(t, httpServer.URL, room, creator)
	connectPlayer(t, httpServer.URL, room, bob)
	clock.Advance(time.Hour)
	s.checkGameMasters()
	if got := room.GameMasterID(); got != creator.ID {
		t.Fatalf("game master with a connection = %q, want the creator %q", got, creator.ID)
	}

	_ = creatorClient.ws.Close()
	waitUntil(t, "the creator has lost its connection", func() bool {
		room.LockObject.Lock()
		defer room.LockObject.Unlock()
		return !room.Players[creator.ID].connected
	})
	clock.Advance(GameMasterTimeout)
	s.checkGameMasters()
	if got := room.GameMasterID(); got != bob.ID {
		t.Errorf("game master 30 s after the creator lost its connection = %q, want bob %q", got, bob.ID)
	}
}

// nextGameState reads a connection up to its next GameState message, for at most within, and
// fails the test if none comes. It returns the update and its raw JSON.
func (c *playerClient) nextGameState(within time.Duration) (types.GameUpdate, json.RawMessage) {
	c.t.Helper()
	if err := c.ws.SetReadDeadline(time.Now().Add(within)); err != nil {
		c.t.Fatal(err)
	}
	defer func() { _ = c.ws.SetReadDeadline(time.Time{}) }()
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for an update: %v", err)
		}
		if msg.Type != "GameState" {
			continue
		}
		var update types.GameUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			c.t.Fatal(err)
		}
		return update, msg.Payload
	}
}

// fullUpdateWhere reads a connection up to a full update that meets a condition, which has to
// come within the time given.
func (c *playerClient) fullUpdateWhere(within time.Duration, condition func(types.GameUpdate) bool) types.GameUpdate {
	c.t.Helper()
	deadline := time.Now().Add(within)
	for {
		update, _ := c.nextGameState(time.Until(deadline))
		if update.FullUpdate && condition(update) {
			return update
		}
	}
}

// updateNotFull reads a connection up to an update that is not full, and returns its raw JSON.
func (c *playerClient) updateNotFull() json.RawMessage {
	c.t.Helper()
	for {
		if update, raw := c.nextGameState(5 * time.Second); !update.FullUpdate {
			return raw
		}
	}
}

// Every full update names the game master, a change of the role sends one at once, and other
// updates leave it out.
func TestGameMaster_FullUpdate(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	bob := joinRoom(t, st.server, created, "bob", false)
	alice := st.connect(room, created.PlayerID, created.PlayerToken)
	bobClient := st.connect(room, bob.PlayerID, bob.PlayerToken)

	assertNamesGameMaster(t, bobClient.fullUpdateWhere(5*time.Second, func(update types.GameUpdate) bool {
		return update.GameMasterID == created.PlayerID
	}), "first")
	// Moving makes updates that are not full
	alice.key("D", true)
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(bobClient.updateNotFull(), &fields); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"gameMasterId", "gameMasterName"} {
		if raw, has := fields[field]; has {
			t.Errorf("an update that is not full has %s %s", field, raw)
		}
	}

	alice.exit()
	assertNamesGameMaster(t, bobClient.fullUpdateWhere(2*time.Second, func(update types.GameUpdate) bool {
		return update.GameMasterID == bob.PlayerID
	}), "bob")

	// A spectator is named too, though it has no state in the update
	spectator := joinRoom(t, st.server, created, "spectator", true)
	spectatorClient := st.connect(room, spectator.PlayerID, spectator.PlayerToken)
	bot := joinBot(t, st.server, created)
	botClient := st.connect(room, bot.PlayerID, bot.PlayerToken)
	bobClient.exit()
	// The number of the bot's update that names the spectator
	var namedSeq int64
	for _, client := range []*playerClient{spectatorClient, botClient} {
		update := client.fullUpdateWhere(2*time.Second, func(update types.GameUpdate) bool {
			return update.GameMasterID == spectator.PlayerID
		})
		assertNamesGameMaster(t, update, "spectator")
		if state := update.ObjectStates[spectator.PlayerID]; state != nil {
			t.Errorf("the update has the state %v for a spectator, want none", state)
		}
		namedSeq = update.Seq
	}

	// Without a game master the fields are left out. The bot, which cannot be one, still watches.
	// Updates can arrive in the wrong order, and one from before the spectator had the role names bob
	spectatorClient.exit()
	deadline := time.Now().Add(2 * time.Second)
	for {
		update, raw := botClient.nextGameState(time.Until(deadline))
		if !update.FullUpdate || update.Seq <= namedSeq || update.GameMasterID == spectator.PlayerID {
			continue
		}
		clear(fields)
		if err := json.Unmarshal(raw, &fields); err != nil {
			t.Fatal(err)
		}
		for _, field := range []string{"gameMasterId", "gameMasterName"} {
			if value, has := fields[field]; has {
				t.Errorf("a full update of a room without a game master has %s %s", field, value)
			}
		}
		break
	}
}

// assertNamesGameMaster checks the name of the game master in a full update.
func assertNamesGameMaster(t *testing.T, update types.GameUpdate, want string) {
	t.Helper()
	if update.GameMasterName != want {
		t.Errorf("name of the game master = %q, want %q", update.GameMasterName, want)
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestBots_OnlyGameMaster(t *testing.T) {
	var requests atomic.Int32
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests.Add(1)
		writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
	}))
	t.Cleanup(botService.Close)
	t.Setenv("BOT_SERVICE_URL", botService.URL)

	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	spectator := joinRoom(t, st.server, created, "spectator", true)
	addBot := func(token string) *httptest.ResponseRecorder {
		return doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+room.ID+"/bots",
			AddBotRequest{BotType: "rule_based"}, map[string]string{"X-Player-Token": token})
	}
	removeBot := func(token string) *httptest.ResponseRecorder {
		return doJSON(t, st.server.HandleRemoveBot, http.MethodDelete, "/api/rooms/"+room.ID+"/bots/bot",
			nil, map[string]string{"X-Player-Token": token})
	}

	for _, refused := range []struct {
		name  string
		token string
	}{
		{"second player", second.PlayerToken},
		{"spectator", spectator.PlayerToken},
	} {
		t.Run(refused.name, func(t *testing.T) {
			assertRefused(t, addBot(refused.token), http.StatusForbidden, notGameMasterMessage)
			assertRefused(t, removeBot(refused.token), http.StatusForbidden, notGameMasterMessage)
			if got := requests.Load(); got != 0 {
				t.Errorf("the Bot Service got %d requests, want none", got)
			}
		})
	}

	t.Run("game master", func(t *testing.T) {
		assertStatus(t, addBot(created.PlayerToken), http.StatusOK)
		assertStatus(t, removeBot(created.PlayerToken), http.StatusOK)
		if got := requests.Load(); got != 2 {
			t.Errorf("the Bot Service got %d requests, want 2", got)
		}
	})

	t.Run("second player after the creator exits", func(t *testing.T) {
		secondClient := st.connect(room, second.PlayerID, second.PlayerToken)
		st.connect(room, created.PlayerID, created.PlayerToken).exit()
		secondClient.fullUpdateWhere(2*time.Second, func(update types.GameUpdate) bool {
			return update.GameMasterID == second.PlayerID
		})
		assertStatus(t, addBot(second.PlayerToken), http.StatusOK)
	})
}

// A game master whose connection rejoins another room leaves its room, and the others get a full
// update that names the new game master.
func TestGameMaster_RejoinOtherRoom_PassesOn(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	bob := joinRoom(t, st.server, created, "bob", false)
	otherCreated, otherRoom := st.create(freePlayRequest)
	alice := st.connect(room, created.PlayerID, created.PlayerToken)
	bobClient := st.connect(room, bob.PlayerID, bob.PlayerToken)
	bobClient.fullUpdateWhere(5*time.Second, func(update types.GameUpdate) bool {
		return update.GameMasterID == created.PlayerID
	})

	if response := alice.rejoin(otherRoom, &ConnectedPlayer{ID: otherCreated.PlayerID, Token: otherCreated.PlayerToken}); !response.Success {
		t.Fatalf("rejoining the other room failed: %s", response.Error)
	}
	bobClient.fullUpdateWhere(2*time.Second, func(update types.GameUpdate) bool {
		return update.GameMasterID == bob.PlayerID
	})
	if isPlayerIn(room, created.PlayerID)() {
		t.Error("the old game master is still in its room")
	}
}

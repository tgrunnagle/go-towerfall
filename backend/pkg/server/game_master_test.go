package server

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"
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
	clock := newWallClock()
	room, creator, err := NewGameWithPlayerAndTrainingConfig("room", "creator", "meta/default.json", nil, nil, withWallClock(clock.Now))
	if err != nil {
		t.Fatal(err)
	}
	g := &gameMasterRoom{t: t, room: room, clock: clock, connected: make(map[string]bool)}
	// The tests name the creator by its role
	g.rename(creator.ID, "creator")
	for id, kind := range players {
		player := &ConnectedPlayer{ID: id, Name: id, Token: id + "-token", IsSpectator: kind == kindSpectator, IsBot: kind == kindBot}
		if err := room.AddPlayer(id, player); err != nil {
			t.Fatal(err)
		}
	}
	return g
}

// rename gives a player another ID, as the tests know it.
func (g *gameMasterRoom) rename(from, to string) {
	g.room.RemovePlayer(from)
	if err := g.room.AddPlayer(to, &ConnectedPlayer{ID: to, Name: to, Token: to + "-token"}); err != nil {
		g.t.Fatal(err)
	}
	g.room.setGameMaster(to)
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
		g.connect("creator", "spectator", "bot")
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

func TestGameMaster_NoCandidate(t *testing.T) {
	t.Parallel()
	g := newGameMasterRoom(t, map[string]string{"spectator": kindSpectator, "bot": kindBot})
	g.connect("creator", "spectator", "bot")
	g.exit("creator")
	g.assertGameMaster("")

	// A player that joins is no candidate before it connects
	if err := g.room.AddPlayer("dave", &ConnectedPlayer{ID: "dave", Name: "dave", Token: "dave-token"}); err != nil {
		t.Fatal(err)
	}
	g.room.updateGameMaster()
	g.assertGameMaster("")

	g.connect("dave")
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

				// The creator exits too, so the role has to pass on
				leaving, staying := ids[:len(ids)-tt.staying], ids[len(ids)-tt.staying:]
				var wg sync.WaitGroup
				for _, id := range leaving {
					wg.Go(func() { g.room.RemovePlayer(id) })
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
	room, creator, err := NewGameWithPlayerAndTrainingConfig("room", "creator", "meta/default.json", nil, nil, withWallClock(clock.Now))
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

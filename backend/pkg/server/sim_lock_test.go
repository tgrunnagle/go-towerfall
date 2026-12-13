package server

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

func leftClick(roomID, playerID string, isDown bool) *game_objects.GameEvent {
	return game_objects.NewGameEvent(roomID, game_objects.EventPlayerClickInput, map[string]interface{}{
		"playerId": playerID, "x": openX, "y": openY, "isDown": isDown, "button": 0,
	}, 1, nil)
}

// Every shot is charged before the reset and released around it. A release the room
// applies before the reset leaves an arrow the reset clears, and one it applies after
// finds no charge. So any arrow left over was added by an event the reset interrupted.
func TestGameRoom_ConcurrentEventsAndReset_NoLeftovers(t *testing.T) {
	t.Parallel()
	const rounds, shooters, workersPerKind = 100, 8, 8
	room := newEmptyRoom(t)
	shooterID := func(i int) string { return fmt.Sprintf("shooter-%d", i) }
	for i := range shooters {
		joinAt(t, room, shooterID(i), openX, openY)
	}
	subscriptions := room.EventManager.SubscriptionCount()

	done := make(chan struct{})
	go func() {
		defer close(done)
		for round := range rounds {
			for i := range shooters {
				applyEvent(room, leftClick(room.ID, shooterID(i), true))
			}
			runConcurrently(5*workersPerKind, func(i int) {
				switch i % 5 {
				case 0:
					applyEvent(room, leftClick(room.ID, shooterID(i/5), false))
				case 1:
					applyEvent(room, roomTick(room))
				case 2:
					id := fmt.Sprintf("joined-%d-%d", round, i)
					room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id})
					room.RemovePlayer(id)
				case 3:
					fullUpdate(room)
				case 4:
					if i/5 < 2 {
						room.reset(nil)
					}
				}
			})
			if flying, grounded := usableArrows(room); flying+grounded != 0 {
				t.Errorf("round %d: %d arrows in the room after the last reset, want none", round, flying+grounded)
			}
			if got := room.EventManager.SubscriptionCount(); got != subscriptions {
				t.Errorf("round %d: %d subscriptions after the last reset, want %d", round, got, subscriptions)
			}
			room.reset(nil)
		}
	}()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatal("deadlock: the rounds have not finished after 30 s")
	}
}

// stallableConn is the server's end of a connection. Once stalled, a write blocks until
// the connection is closed, as it does when the client has stopped reading and the
// buffers between them are full.
type stallableConn struct {
	net.Conn
	stalled atomic.Bool
	blocked chan struct{} // closed when a write first blocks
	closed  chan struct{}
	onBlock sync.Once
	onClose sync.Once
}

func (c *stallableConn) Write(b []byte) (int, error) {
	if c.stalled.Load() {
		c.onBlock.Do(func() { close(c.blocked) })
		<-c.closed
		return 0, net.ErrClosed
	}
	return c.Conn.Write(b)
}

func (c *stallableConn) Close() error {
	c.onClose.Do(func() { close(c.closed) })
	return c.Conn.Close()
}

// stallableListener hands out stallableConns and reports each on accepted.
type stallableListener struct {
	net.Listener
	accepted chan *stallableConn
}

func (l *stallableListener) Accept() (net.Conn, error) {
	conn, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	c := &stallableConn{Conn: conn, blocked: make(chan struct{}), closed: make(chan struct{})}
	l.accepted <- c
	return c, nil
}

// addRoomWithoutTicks adds a room with one player to the server. It starts no tick loop:
// the test sends every event.
func addRoomWithoutTicks(t *testing.T, s *Server) (*GameRoom, *ConnectedPlayer) {
	t.Helper()
	room, player, err := NewGameWithPlayer("room", "player", "meta/default.json")
	if err != nil {
		t.Fatal(err)
	}
	s.roomManager.AddGameRoom(room)
	return room, player
}

func TestSendGameUpdate_StalledConnection_RoomGoesOn(t *testing.T) {
	t.Parallel()
	s := NewServer()
	room, stalledPlayer := addRoomWithoutTicks(t, s)
	otherRoom, otherPlayer := addRoomWithoutTicks(t, s)
	neighbour, err := AddPlayerToGame(room, "neighbour", room.Password, false)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := AddPlayerToGame(room, "spectator", room.Password, true); err != nil {
		t.Fatal(err)
	}

	httpServer := httptest.NewUnstartedServer(http.HandlerFunc(s.HandleWebSocket))
	listener := &stallableListener{Listener: httpServer.Listener, accepted: make(chan *stallableConn, 3)}
	httpServer.Listener = listener
	httpServer.Start()
	t.Cleanup(httpServer.Close)

	connectPlayer(t, httpServer.URL, room, stalledPlayer)
	stalled := <-listener.accepted
	t.Cleanup(func() { _ = stalled.Close() })
	stalled.stalled.Store(true)
	s.processEvent(room, roomTick(room))
	select {
	case <-stalled.blocked:
	case <-time.After(10 * time.Second):
		t.Fatal("no write to the stalled connection within 10 s")
	}

	for _, tt := range []struct {
		name   string
		room   *GameRoom
		player *ConnectedPlayer
	}{
		{name: "same room", room: room, player: neighbour},
		{name: "other room", room: otherRoom, player: otherPlayer},
	} {
		client := connectPlayer(t, httpServer.URL, tt.room, tt.player)
		// The player turns to another direction in each event, so each of its updates
		// can be told apart. None may be held up by the stalled connection.
		const updates = 30
		for i := 1; i <= updates; i++ {
			s.processEvent(tt.room, game_objects.NewGameEvent(tt.room.ID, game_objects.EventPlayerDirection,
				map[string]interface{}{"playerId": tt.player.ID, "direction": float64(i)}, 1, nil))
		}
		if err := client.ws.SetReadDeadline(time.Now().Add(10 * time.Second)); err != nil {
			t.Fatal(err)
		}
		// The room with the spectator sends as many spectator lists. Several, since a
		// single one may reach the client before it comes to the stalled connection.
		wantLists := 0
		if tt.room.GetSpectatorCount() > 0 {
			wantLists = updates
		}
		for range wantLists {
			s.spectatorUpdateQueue <- SpectatorUpdateQueueItem{RoomID: tt.room.ID}
		}
		received, lists := map[float64]bool{}, 0
		for len(received) < updates || lists < wantLists {
			var msg types.Message
			if err := client.ws.ReadJSON(&msg); err != nil {
				t.Fatalf("%s: %d of %d updates and %d of %d spectator lists received: %v", tt.name, len(received), updates, lists, wantLists, err)
			}
			if msg.Type == "Spectators" {
				lists++
			}
			var update types.GameUpdate
			if msg.Type != "GameState" {
				continue
			}
			if err := json.Unmarshal(msg.Payload, &update); err != nil {
				t.Fatal(err)
			}
			if !update.FullUpdate {
				if dir, ok := update.ObjectStates[tt.player.ID][constants.StateDir].(float64); ok && dir == math.Trunc(dir) {
					received[dir] = true
				}
			}
		}
	}
}

// A client keeps its connection when it goes on to another room. An update of the room
// before that comes late carries the numbers of that room, which would make the client
// drop the updates of the new one.
func TestWriteToRoomConnection_ConnectionLeftRoom_DropsMessage(t *testing.T) {
	t.Parallel()
	s := NewServer()
	oldRoom, oldPlayer := addRoomWithoutTicks(t, s)
	room, player := addRoomWithoutTicks(t, s)
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)
	client := connectPlayer(t, httpServer.URL, oldRoom, oldPlayer)
	client.rejoin(room, player)

	s.serverLock.Lock()
	connections := slices.Collect(maps.Values(s.connectionsByRoom[room.ID]))
	s.serverLock.Unlock()
	if len(connections) != 1 {
		t.Fatalf("%d connections in the new room, want 1", len(connections))
	}
	payload := json.RawMessage("{}")
	if err := s.writeToRoomConnection(oldRoom.ID, connections[0], types.Message{Type: "late", Payload: payload}); err != nil {
		t.Fatal(err)
	}
	if err := s.writeToRoomConnection(room.ID, connections[0], types.Message{Type: "current", Payload: payload}); err != nil {
		t.Fatal(err)
	}

	if err := client.ws.SetReadDeadline(time.Now().Add(10 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := client.ws.ReadJSON(&msg); err != nil {
			t.Fatalf("waiting for the message about the new room: %v", err)
		}
		switch msg.Type {
		case "late":
			t.Fatal("received a message about the room the connection left")
		case "current":
			return
		}
	}
}

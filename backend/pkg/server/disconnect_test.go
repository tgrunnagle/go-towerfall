package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"

	"github.com/gorilla/websocket"
)

// playerClient is a player's WebSocket connection to a test server.
type playerClient struct {
	t  *testing.T
	ws *websocket.Conn
}

// connectPlayer opens a connection and rejoins player on it.
func connectPlayer(t *testing.T, url string, room *GameRoom, player *ConnectedPlayer) *playerClient {
	t.Helper()
	ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(url, "http"), nil)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	_ = resp.Body.Close()
	t.Cleanup(func() { _ = ws.Close() })
	c := &playerClient{t: t, ws: ws}
	c.rejoin(room, player)
	return c
}

// rejoin joins room as player on the connection, waits for the server to accept it, and
// returns its reply.
func (c *playerClient) rejoin(room *GameRoom, player *ConnectedPlayer) types.RejoinGameResponse {
	c.t.Helper()
	c.send("RejoinGame", types.RejoinGameRequest{RoomID: room.ID, PlayerID: player.ID, PlayerToken: player.Token})
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for RejoinGameResponse: %v", err)
		}
		if msg.Type == "RejoinGameResponse" {
			var response types.RejoinGameResponse
			if err := json.Unmarshal(msg.Payload, &response); err != nil {
				c.t.Fatalf("RejoinGameResponse: %v", err)
			}
			return response
		}
	}
}

func TestHandleRejoinGame_Response_HasThemeOfMap(t *testing.T) {
	t.Parallel()
	s := NewServer()
	room, player, err := NewGameWithPlayer("room", "player", "meta/hourglass.json")
	if err != nil {
		t.Fatal(err)
	}
	s.roomManager.AddGameRoom(room)
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)

	client := connectPlayer(t, httpServer.URL, room, player)
	if response := client.rejoin(room, player); !response.Success || response.MapTheme != "desert" {
		t.Errorf("rejoin reply has success %v and theme %q, want true and %q", response.Success, response.MapTheme, "desert")
	}
}

func (c *playerClient) send(msgType string, payload any) {
	c.t.Helper()
	body, err := json.Marshal(payload)
	if err != nil {
		c.t.Fatal(err)
	}
	if err := c.ws.WriteJSON(types.Message{Type: msgType, Payload: body}); err != nil {
		c.t.Fatalf("send %s: %v", msgType, err)
	}
}

func (c *playerClient) key(key string, isDown bool) {
	c.t.Helper()
	c.send("Key", types.KeyStatusRequest{Key: key, IsDown: isDown})
}

// waitForState waits until the stored state of player has want under key.
func waitForState(t *testing.T, player *game_objects.PlayerGameObject, key string, want any) {
	t.Helper()
	var got any
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		if got, _ = player.GetStateValue(key); got == want {
			return
		}
	}
	t.Fatalf("%s = %v, want %v", key, got, want)
}

func TestHandleDisconnect_ReleasesHeldKeys(t *testing.T) {
	t.Parallel()
	const walk = constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter

	tests := []struct {
		name string
		// reconnect closes the connection that holds D and returns the player's new one
		reconnect func(t *testing.T, old *playerClient, connect func() *playerClient, object *game_objects.PlayerGameObject) *playerClient
	}{
		{
			name: "closes, then rejoins",
			reconnect: func(t *testing.T, old *playerClient, connect func() *playerClient, object *game_objects.PlayerGameObject) *playerClient {
				_ = old.ws.Close()
				waitForState(t, object, constants.StateDx, 0.0)
				return connect()
			},
		},
		{
			name: "rejoins before the old connection closes",
			reconnect: func(t *testing.T, old *playerClient, connect func() *playerClient, object *game_objects.PlayerGameObject) *playerClient {
				c := connect()
				waitForState(t, object, constants.StateDx, 0.0)
				_ = old.ws.Close()
				return c
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := NewServer()
			room, player, err := NewGameWithPlayer("room", "player", "testdata/flat.json")
			if err != nil {
				t.Fatal(err)
			}
			s.roomManager.AddGameRoom(room) // no tick loop: only keys move the player
			httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
			t.Cleanup(httpServer.Close)
			object := roomPlayer(t, room, player.ID)
			connect := func() *playerClient { return connectPlayer(t, httpServer.URL, room, player) }

			first := connect()
			first.key("D", true)
			waitForState(t, object, constants.StateDx, walk)

			second := tt.reconnect(t, first, connect, object)
			// With D still held, releasing A would turn the player right again
			second.key("A", true)
			waitForState(t, object, constants.StateDx, -walk)
			second.key("A", false)
			waitForState(t, object, constants.StateDx, 0.0)
		})
	}
}

// The old connection of a player that has rejoined can close at any time later. It must
// not release the keys the player has pressed on the new one.
func TestHandleDisconnect_PlayerOnAnotherConnection_KeepsKeys(t *testing.T) {
	t.Parallel()
	s := NewServer()
	room, player, err := NewGameWithPlayer("room", "player", "testdata/flat.json")
	if err != nil {
		t.Fatal(err)
	}
	s.roomManager.AddGameRoom(room)
	oldConn := &Connection{ID: "old", RoomID: room.ID, PlayerID: player.ID}
	newConn := &Connection{ID: "new", RoomID: room.ID, PlayerID: player.ID}
	s.connectionsByRoom[room.ID] = map[string]*Connection{oldConn.ID: oldConn, newConn.ID: newConn}
	// They have no WebSocket, so the server's periodic full update must not find them
	// when other tests keep the process running
	t.Cleanup(func() {
		s.serverLock.Lock()
		defer s.serverLock.Unlock()
		delete(s.connectionsByRoom, room.ID)
	})
	object := roomPlayer(t, room, player.ID)
	press := game_objects.NewGameEvent(room.ID, game_objects.EventPlayerKeyInput,
		map[string]interface{}{"playerId": player.ID, "key": "D", "isDown": true}, 1, nil)
	applyEvent(room, press)

	s.handleDisconnect(oldConn)
	if dx, _ := object.GetStateValue(constants.StateDx); dx != constants.PlayerSpeedXMetersPerSec*constants.PxPerMeter {
		t.Errorf("dx = %v after the old connection closed, want the player still walking", dx)
	}
}

// A stepped room takes input only through the training step endpoint, so a connection
// that comes or goes must not change the episode.
func TestHandleDisconnect_SteppedRoom_KeepsKeys(t *testing.T) {
	t.Parallel()
	s := newSteppedServer(t)
	seed := int64(1)
	watched, control := newSteppedPair(t, s, &seed), newSteppedPair(t, s, &seed)
	press := func(p steppedPair) TrainingStepRoomRequest {
		return p.entry(map[string][]types.BotAction{p.firstID: {keyAction("D", true)}})
	}
	mustStep(t, s, 1, press(watched), press(control))

	s.handleDisconnect(&Connection{ID: "conn", RoomID: watched.room.ID, PlayerID: watched.firstID})
	if dx := storedDx(t, watched.room, watched.firstID); dx <= 0 {
		t.Errorf("dx = %v after the disconnect, want the player still walking right", dx)
	}
	results := mustStep(t, s, 4, watched.entry(nil), control.entry(nil))
	got := stateFloat(t, results[0].ObjectStates, watched.firstID, constants.StateX)
	want := stateFloat(t, results[1].ObjectStates, control.firstID, constants.StateX)
	if got != want {
		t.Errorf("x = %v after the next step, want %v as in a room with no disconnect", got, want)
	}
}

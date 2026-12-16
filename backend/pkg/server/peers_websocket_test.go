package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/types"

	"github.com/gorilla/websocket"
)

// wsURL returns where a client connects to the server for a room.
func (p *peerPod) wsURL(roomID string) string { return p.url + "/ws?roomId=" + roomID }

// waitUntil waits until condition holds.
func waitUntil(t *testing.T, what string, condition func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		if condition() {
			return
		}
	}
	t.Fatalf("timed out waiting until %s", what)
}

func TestPeers_WebSocket_PlayThroughOtherPod(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, player := pods[0].addRoom(t)
	object := roomPlayer(t, room, player.ID)

	client := connectPlayer(t, pods[1].wsURL(room.ID), room, player)
	if response := client.rejoin(room, player); !response.Success || response.RoomCode != room.RoomCode || response.PlayerID != player.ID {
		t.Errorf("rejoin reply = %+v, want the owner's room and player", response)
	}

	client.key("D", true)
	waitForState(t, object, constants.StateDx, constants.PlayerSpeedXMetersPerSec*constants.PxPerMeter)
	client.send("ClientState", types.ClientStateRequest{Direction: 1.25})
	waitForState(t, object, constants.StateDir, 1.25)
	client.send("Click", types.PlayerClickRequest{X: 1, Y: 1, IsDown: true})
	waitForState(t, object, constants.StateShooting, true)

	// An update of the owner shows what the messages did
	if err := client.ws.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := client.ws.ReadJSON(&msg); err != nil {
			t.Fatalf("waiting for a GameState with the shot: %v", err)
		}
		if msg.Type != "GameState" {
			continue
		}
		var update types.GameUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			t.Fatal(err)
		}
		if update.ObjectStates[player.ID][constants.StateShooting] == true {
			break
		}
	}
}

func TestPeers_WebSocket_ClientGone(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		leave func(ws *websocket.Conn) error
	}{
		{"without a close frame", func(ws *websocket.Conn) error { return ws.Close() }},
		{"with a close frame", func(ws *websocket.Conn) error {
			frame := websocket.FormatCloseMessage(websocket.CloseNormalClosure, "")
			return ws.WriteControl(websocket.CloseMessage, frame, time.Now().Add(time.Second))
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			pods := startPeers(t, 2)
			room, player := pods[0].addRoom(t)
			object := roomPlayer(t, room, player.ID)
			client := connectPlayer(t, pods[1].wsURL(room.ID), room, player)
			client.key("D", true)
			waitForState(t, object, constants.StateDx, constants.PlayerSpeedXMetersPerSec*constants.PxPerMeter)

			if err := tt.leave(client.ws); err != nil {
				t.Fatal(err)
			}
			waitForState(t, object, constants.StateDx, 0.0)
			_ = client.ws.Close() // as a browser does once the server has answered its close frame
			waitUntil(t, "the other pod is done with the connection", func() bool { return pods[1].openRequests.Load() == 0 })
		})
	}
}

// Not parallel: it reads the log output.
func TestPeers_WebSocket_LogsStartAndEnd(t *testing.T) {
	pods := startPeers(t, 2)
	room, player := pods[0].addRoom(t)
	object := roomPlayer(t, room, player.ID)

	var mu sync.Mutex
	var output bytes.Buffer
	previous := log.Writer()
	log.SetOutput(&lockedWriter{mu: &mu, w: &output})
	defer log.SetOutput(previous)

	client := connectPlayer(t, pods[1].wsURL(room.ID), room, player)
	for _, direction := range []float64{0.5, 1, 1.5} {
		client.send("ClientState", types.ClientStateRequest{Direction: direction})
		waitForState(t, object, constants.StateDir, direction)
	}
	_ = client.ws.Close()
	waitUntil(t, "the other pod is done with the connection", func() bool { return pods[1].openRequests.Load() == 0 })

	mu.Lock()
	defer mu.Unlock()
	// Only the lines about passing on name the owner's address
	owner := strings.TrimPrefix(pods[0].url, "http://")
	var lines []string
	for line := range strings.Lines(output.String()) {
		if strings.Contains(line, owner) {
			lines = append(lines, line)
		}
	}
	if len(lines) != 2 || !strings.Contains(lines[0], "Passing on a connection") || !strings.Contains(lines[1], "ended") {
		t.Errorf("the log has the lines %q, want one when the connection starts and one when it ends", lines)
	}
}

func TestPeers_WebSocket_OwnerGone(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	owner := pods[0]
	room, player := owner.addRoom(t)
	client := connectPlayer(t, pods[1].wsURL(room.ID), room, player)

	owner.serverLock.Lock()
	for _, conn := range owner.connectionsByRoom[room.ID] {
		_ = conn.connection.Close()
	}
	owner.serverLock.Unlock()

	if err := client.ws.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for {
		_, _, err := client.ws.ReadMessage()
		if err == nil {
			continue // an update from before
		}
		// gorilla reports a connection that ends without a close frame as code 1006
		if !websocket.IsCloseError(err, websocket.CloseAbnormalClosure) && !strings.Contains(err.Error(), "reset") {
			t.Errorf("the connection ended with %v, want it closed without a close frame", err)
		}
		return
	}
}

func TestPeers_WebSocket_UnknownRoom(t *testing.T) {
	t.Parallel()

	t.Run("no peer holds it", func(t *testing.T) {
		t.Parallel()
		pods := startPeers(t, 2)
		room, player, err := NewGameWithPlayer("room", "player", "meta/default.json")
		if err != nil {
			t.Fatal(err)
		}
		client := connectPlayer(t, pods[0].wsURL(room.ID), room, player)
		if response := client.rejoin(room, player); response.Success || response.Error != "Room not found" {
			t.Errorf("rejoin reply = %+v, want the error %q", response, "Room not found")
		}
		if n := pods[1].lookups.Load(); n != 1 {
			t.Errorf("the other pod was asked %d times, want 1", n)
		}
	})

	resetting, _ := fakePeer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == peerRoomsPath {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		panic(http.ErrAbortHandler)
	})
	hanging, _ := fakePeer(t, hang)
	tests := []struct {
		name    string
		resolve func(context.Context) ([]string, error)
	}{
		{"a peer refuses", resolvesTo(refusingAddress(t))},
		{"a peer hangs", resolvesTo(hanging)},
		{"the owner closes the connection", resolvesTo(resetting)},
		{"the peers do not resolve", func(context.Context) ([]string, error) { return nil, errors.New("no such host") }},
		{"the peers have no address", resolvesTo()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			pod := startPeers(t, 1)[0]
			pod.peers.resolve = tt.resolve
			ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(pod.wsURL("room"), "http"), nil)
			if err == nil {
				_ = ws.Close()
				t.Fatal("the connection was accepted")
			}
			if resp == nil {
				t.Fatalf("no answer to the upgrade: %v", err)
			}
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(body), "Game server unavailable") {
				t.Errorf("got %d %q, want 503", resp.StatusCode, body)
			}
		})
	}
}

func TestPeers_WebSocket_HeldRoom_StaysLocal(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, player := pods[0].addRoom(t)
	client := connectPlayer(t, pods[0].wsURL(room.ID), room, player)
	if response := client.rejoin(room, player); !response.Success {
		t.Errorf("rejoin reply = %+v, want success", response)
	}
	if n := pods[0].lookups.Load() + pods[1].lookups.Load(); n != 0 {
		t.Errorf("the peers were asked %d times, want 0", n)
	}
}

func TestPeers_WebSocket_NoUpgrade_StaysLocal(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, _ := pods[0].addRoom(t)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, pods[1].wsURL(room.ID), nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("status = %d, want 400", resp.StatusCode)
	}
	if n := pods[0].lookups.Load() + pods[1].lookups.Load(); n != 0 {
		t.Errorf("the peers were asked %d times, want 0", n)
	}
}

// A connection that a peer passed on is this server's, whether it holds the room or not.
func TestPeers_WebSocket_Forwarded_StaysLocal(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(pods[0].wsURL("room"), "http"), http.Header{forwardedHeader: {"1"}})
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	defer func() { _ = ws.Close() }()
	if n := pods[0].lookups.Load() + pods[1].lookups.Load(); n != 0 {
		t.Errorf("the peers were asked %d times, want 0", n)
	}
}

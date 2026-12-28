package server

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/simclock"
)

// checkLookups checks how often each pod was asked for a room since the last check.
func checkLookups(t *testing.T, pods []*peerPod, want ...int32) {
	t.Helper()
	for i, pod := range pods {
		if n := pod.lookups.Swap(0); n != want[i] {
			t.Errorf("pod %d was asked %d times, want %d", i, n, want[i])
		}
	}
}

// ownerRequest is a request for the state of a room, as its player.
func ownerRequest(room *GameRoom, player *ConnectedPlayer) peerRequest {
	request := stateRequest(room.ID)
	request.header["X-Player-Token"] = player.Token
	return request
}

func TestPeers_KnownOwner_AsksOnlyOwner(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	room, player := pods[0].addRoom(t)
	pods[2].roundWith(t, pods[0])

	requests := map[string]peerRequest{
		"code":               joinRequest(room.RoomCode, room.Password),
		"code in lower case": joinRequest(strings.ToLower(room.RoomCode), room.Password),
		"room request":       ownerRequest(room, player),
	}
	for name, request := range requests {
		t.Run(name, func(t *testing.T) {
			if got := request.do(t, pods[2].url); got.status != http.StatusOK || got.body["success"] != true {
				t.Errorf("got %d %v, want the owner's answer", got.status, got.body)
			}
			checkLookups(t, pods, 1, 0, 0)
		})
	}
	t.Run("WebSocket", func(t *testing.T) {
		client := connectPlayer(t, pods[2].wsURL(room.ID), room, player)
		if response := client.rejoin(room, player); !response.Success || response.PlayerID != player.ID {
			t.Errorf("rejoin reply = %+v, want the owner's player", response)
		}
		checkLookups(t, pods, 1, 0, 0)
	})
}

func TestPeers_ClosedRoom_NotFoundAndForgotten(t *testing.T) {
	t.Parallel()
	requests := map[string]func(*GameRoom) peerRequest{
		"join":  func(room *GameRoom) peerRequest { return joinRequest(room.RoomCode, room.Password) },
		"state": func(room *GameRoom) peerRequest { return stateRequest(room.ID) },
	}
	for name, request := range requests {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			pods := startPeers(t, 2)
			room, _ := pods[0].addRoom(t)
			open, _ := pods[0].addRoom(t)
			pods[1].roundWith(t, pods[0])
			pods[0].roomManager.RemoveGameRoom(room.ID)

			request(room).do(t, pods[1].url).checkError(t, http.StatusNotFound, "Room not found")
			checkLookups(t, pods, 2, 1) // the known owner, then all
			pods[1].peers.directory.checkOwners(t, map[roomEntry]string{entry(open): pods[0].address})
			request(room).do(t, pods[1].url).checkError(t, http.StatusNotFound, "Room not found")
			checkLookups(t, pods, 1, 1) // all
		})
	}
}

func TestPeers_CodeUsedAgain_ReachesNewRoom(t *testing.T) {
	t.Parallel()
	for name, knowsNewRoom := range map[string]bool{"the directory has the old room": false, "the directory has both": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			pods := startPeers(t, 3)
			old, _ := pods[0].addRoom(t)
			pods[2].roundWith(t, pods[0])
			pods[0].roomManager.RemoveGameRoom(old.ID)

			room, _, err := NewGameWithPlayer("room", "player", "testdata/flat.json")
			if err != nil {
				t.Fatal(err)
			}
			room.RoomCode = old.RoomCode
			pods[1].roomManager.AddGameRoom(room)
			if knowsNewRoom {
				pods[2].roundWith(t, pods[1])
			}

			got := joinRequest(old.RoomCode, room.Password).do(t, pods[2].url)
			playerID, _ := got.body["playerId"].(string)
			if _, inRoom := room.GetPlayer(playerID); got.status != http.StatusOK || !inRoom {
				t.Errorf("got %d %v, want a player in the new room", got.status, got.body)
			}
		})
	}
}

func TestPeers_KnownOwnerDown_Unavailable(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// lookup answers the lookups of the owner. A nil lookup means that it refuses the connection
		lookup http.HandlerFunc
	}{
		{"refuses", nil},
		{"hangs", hang},
		{"answers with an error", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusInternalServerError) }},
		{"closes the connection", func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) }},
	}
	requests := map[string]peerRequest{"join": joinRequest("ABCD", "password"), "state": stateRequest("room")}
	for _, tt := range tests {
		for name, request := range requests {
			t.Run(tt.name+", "+name, func(t *testing.T) {
				t.Parallel()
				address := refusingAddress
				if tt.lookup != nil {
					address, _ = fakePeer(t, func(w http.ResponseWriter, r *http.Request) {
						// Not any other path: a program that looks at each new port of the machine may ask too
						if len(r.Header.Values(forwardedHeader)) > 0 {
							t.Errorf("%s %s was passed on", r.Method, r.URL.Path)
						}
						tt.lookup(w, r)
					})
				}
				pods := startPeers(t, 2, address)
				pod := pods[1]
				answer := roomDirectoryAnswer{Own: roomList{Server: "owner", Version: 1, Rooms: []roomEntry{{ID: "room", Code: "ABCD"}}}}
				pod.peers.directory.merge(address, answer, time.Now(), []string{address})

				start := time.Now()
				got := request.do(t, pod.url)
				if elapsed := time.Since(start); elapsed > 4*time.Second {
					t.Errorf("answered after %v, want at most 4s", elapsed)
				}
				got.checkError(t, http.StatusServiceUnavailable, "Game server unavailable")
				checkLookups(t, pods, 1, 1)
			})
		}
	}
}

func TestPeers_KnownOwner_WithoutDNS(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, player := pods[0].addRoom(t)
	clock := simclock.NewManualClock()
	pod := pods[1]
	pod.peers.directory.now = clock.Now
	pod.roundWith(t, pods[0])
	pod.peers.resolve = func(context.Context) ([]string, error) { return nil, errors.New("no such host") }

	requests := []peerRequest{joinRequest(room.RoomCode, room.Password), ownerRequest(room, player)}
	for _, by := range []time.Duration{0, 15 * time.Second, 15 * time.Second} {
		clock.Advance(by)
		if err := pod.peers.directoryRound(t.Context()); err == nil {
			t.Error("a round without DNS succeeded")
		}
		for _, request := range requests {
			if got := request.do(t, pod.url); got.status != http.StatusOK {
				t.Errorf("after another %v, %s got %d %v, want 200", by, request.path, got.status, got.body)
			}
		}
	}
	clock.Advance(time.Millisecond)
	for _, request := range requests {
		request.do(t, pod.url).checkError(t, http.StatusServiceUnavailable, "Game server unavailable")
	}
}

// During a rollout, a pod with the directory and one without it find each other's rooms.
func TestRoomDirectory_OldPeer_FallsBack(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	current, old := pods[0], pods[1]
	current.peers.directoryAddress = func(string) string { return refusingAddress } // nobody listens on port 4002 of the old pod
	if err := current.peers.directoryRound(t.Context()); err == nil {
		t.Error("the round with the old pod succeeded")
	}
	for _, from := range []struct{ owner, other *peerPod }{{old, current}, {current, old}} {
		room, player := from.owner.addRoom(t)
		for _, request := range []peerRequest{joinRequest(room.RoomCode, room.Password), ownerRequest(room, player)} {
			if got := request.do(t, from.other.url); got.status != http.StatusOK {
				t.Errorf("%s got %d %v, want 200", request.path, got.status, got.body)
			}
		}
	}
}

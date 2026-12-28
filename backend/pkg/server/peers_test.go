package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/simclock"

	"github.com/gorilla/websocket"
)

// peerPod is a server that has peers, with its routes served on loopback.
type peerPod struct {
	*Server
	url string
	// address is the host:port of url, which the peers know the server by
	address string
	// lookups counts the requests it got that ask for a room
	lookups atomic.Int32
	// directoryRequests counts the requests it got for its room directory
	directoryRequests atomic.Int32
	// openRequests counts the requests it is handling, passed-on connections included
	openRequests atomic.Int32
}

// startPeers starts n servers that are each other's peers. Every one of them also counts the
// addresses in others as peers. None runs a round by itself.
func startPeers(t *testing.T, n int, others ...string) []*peerPod {
	t.Helper()
	addresses := others
	pods := make([]*peerPod, n)
	servers := make([]*httptest.Server, n)
	// Where the servers serve their room directories. The others do so at their only address
	directoryAddresses := make(map[string]string)
	for i := range pods {
		pod := &peerPod{Server: NewServer(WithPeers("peers.invalid", "4000"))}
		mux := http.NewServeMux()
		pod.RegisterRoutes(mux)
		servers[i] = httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == peerRoomsPath {
				pod.lookups.Add(1)
			}
			pod.openRequests.Add(1)
			defer pod.openRequests.Add(-1)
			mux.ServeHTTP(w, r)
		}))
		pods[i] = pod
		pod.address = servers[i].Listener.Addr().String()
		addresses = append(addresses, pod.address)

		internalMux := http.NewServeMux()
		pod.RegisterInternalRoutes(internalMux)
		internal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == roomDirectoryPath {
				pod.directoryRequests.Add(1)
			}
			internalMux.ServeHTTP(w, r)
		}))
		t.Cleanup(internal.Close)
		directoryAddresses[pod.address] = internal.Listener.Addr().String()
	}
	for i, pod := range pods {
		pod.peers.resolve = resolvesTo(addresses...)
		pod.peers.directoryAddress = func(address string) string {
			if directoryAddress, exists := directoryAddresses[address]; exists {
				return directoryAddress
			}
			return address
		}
		servers[i].Start()
		t.Cleanup(servers[i].Close)
		pod.url = servers[i].URL
	}
	return pods
}

// addRoom adds a room with one player to the server. It has no tick loop.
func (p *peerPod) addRoom(t *testing.T) (*GameRoom, *ConnectedPlayer) {
	t.Helper()
	room, player, err := NewGameWithPlayer("room", "player", "testdata/flat.json")
	if err != nil {
		t.Fatal(err)
	}
	p.roomManager.AddGameRoom(room)
	return room, player
}

// fakePeer is a peer that answers with handle. It returns its address and the number of
// requests it got.
func fakePeer(t *testing.T, handle http.HandlerFunc) (string, *atomic.Int32) {
	t.Helper()
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		handle(w, r)
	}))
	t.Cleanup(server.Close)
	return server.Listener.Addr().String(), &requests
}

// resolvesTo returns how peers with these addresses resolve.
func resolvesTo(addresses ...string) func(context.Context) ([]string, error) {
	return func(context.Context) ([]string, error) { return addresses, nil }
}

// hang answers nothing until the client gives up.
func hang(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() }

// refusingAddress is an address that nobody listens on. The port of a listener that was
// closed would not do: the server of a test that runs at the same time can get it.
const refusingAddress = "127.0.0.1:1"

// refusingOwner is a transport on which the peers answer lookups, but refuse what is passed on.
type refusingOwner struct{ http.RoundTripper }

func (o refusingOwner) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Path != peerRoomsPath {
		r = r.Clone(r.Context())
		r.URL.Host = refusingAddress
	}
	return o.RoundTripper.RoundTrip(r)
}

// peerRequest is a request of a test, and peerResponse the answer to it.
type peerRequest struct {
	method string
	path   string
	body   string
	header map[string]string
}

type peerResponse struct {
	status int
	header http.Header
	body   map[string]any
}

// testClient is the client of the peer tests. Its transport is its own, which no test
// closes: http.DefaultClient would not do, as httptest.Server.Close closes the idle
// connections of http.DefaultTransport, which can break a request of a test that runs at the
// same time. It is shared so that the tests reuse connections.
var testClient = &http.Client{Transport: &http.Transport{}}

// do sends a request to the server at url. The answer must be JSON.
func (r peerRequest) do(t *testing.T, url string) peerResponse {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), r.method, url+r.path, strings.NewReader(r.body))
	if err != nil {
		t.Fatal(err)
	}
	for name, value := range r.header {
		req.Header.Set(name, value)
	}
	resp, err := testClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", r.method, r.path, err)
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	result := peerResponse{status: resp.StatusCode, header: resp.Header}
	if err := json.Unmarshal(raw, &result.body); err != nil {
		t.Fatalf("%s %s answered %d with %q, want JSON: %v", r.method, r.path, resp.StatusCode, raw, err)
	}
	return result
}

// checkError checks that the answer is an error, and that a browser accepts it.
func (r peerResponse) checkError(t *testing.T, status int, message string) {
	t.Helper()
	if r.status != status || r.body["success"] != false || r.body["error"] != message {
		t.Errorf("got %d %v, want %d with success false and the error %q", r.status, r.body, status, message)
	}
	r.checkCORS(t)
}

func (r peerResponse) checkCORS(t *testing.T) {
	t.Helper()
	if got := r.header.Values("Access-Control-Allow-Origin"); len(got) != 1 || got[0] != "*" {
		t.Errorf("Access-Control-Allow-Origin has the values %q, want exactly one *", got)
	}
}

func joinRequest(code, password string) peerRequest {
	body, _ := json.Marshal(JoinGameHTTPRequest{PlayerName: "joiner", RoomCode: code, RoomPassword: password})
	return peerRequest{method: http.MethodPost, path: "/api/joinGame", body: string(body)}
}

func createRequest() peerRequest {
	body, _ := json.Marshal(freePlayRequest)
	return peerRequest{method: http.MethodPost, path: "/api/createGame", body: string(body)}
}

func stateRequest(roomID string) peerRequest {
	return peerRequest{method: http.MethodGet, path: "/api/rooms/" + roomID + "/state", header: map[string]string{"X-Player-Token": "token"}}
}

func TestPeers_JoinGame_ReachesOwner(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	owner, other := pods[0], pods[1]

	tests := []struct {
		name    string
		request func(room *GameRoom) peerRequest
		status  int
	}{
		{"code", func(room *GameRoom) peerRequest { return joinRequest(room.RoomCode, room.Password) }, http.StatusOK},
		{"code in lower case", func(room *GameRoom) peerRequest { return joinRequest(strings.ToLower(room.RoomCode), room.Password) }, http.StatusOK},
		{"whole body", func(room *GameRoom) peerRequest {
			// More than one read of the decoder, and bytes after the value it decodes. Those are
			// few enough (256 KiB) for net/http to read them, though the owner answers before
			r := joinRequest(room.RoomCode, room.Password)
			r.body = strings.Repeat(" ", 500_000) + r.body + strings.Repeat(" ", 100_000)
			return r
		}, http.StatusOK},
		{"wrong password", func(room *GameRoom) peerRequest { return joinRequest(room.RoomCode, "wrong") }, http.StatusForbidden},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, _ := owner.addRoom(t)
			direct, passedOn := tt.request(room).do(t, owner.url), tt.request(room).do(t, other.url)

			if passedOn.status != tt.status || direct.status != tt.status {
				t.Fatalf("status = %d, and %d from the owner, want %d", passedOn.status, direct.status, tt.status)
			}
			passedOn.checkCORS(t)
			playerID, _ := passedOn.body["playerId"].(string)
			if _, inRoom := room.GetPlayer(playerID); inRoom != (tt.status == http.StatusOK) {
				t.Errorf("player %q in the owner's room = %v", playerID, inRoom)
			}
			// Each join adds a player of its own
			for _, body := range []map[string]any{direct.body, passedOn.body} {
				if tt.status == http.StatusOK && (body["playerId"] == "" || body["playerToken"] == "") {
					t.Errorf("no player ID or token in %v", body)
				}
				for _, key := range []string{"playerId", "playerToken"} {
					if _, exists := body[key]; exists {
						body[key] = "(set)"
					}
				}
			}
			if !reflect.DeepEqual(passedOn.body, direct.body) {
				t.Errorf("body = %v, want %v as from the owner", passedOn.body, direct.body)
			}
		})
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestPeers_RoomRequests_ReachOwner(t *testing.T) {
	// The room is made after the Bot Service, which lists one bot of it
	var roomCode atomic.Value
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/bots" {
			_, _ = io.WriteString(w, `[{"bot_id": "bot", "player_name": "Bot 1", "room_code": "`+roomCode.Load().(string)+`"}]`)
			return
		}
		_, _ = io.WriteString(w, `{"success": true, "bot_id": "bot"}`)
	}))
	t.Cleanup(botService.Close)
	t.Setenv("BOT_SERVICE_URL", botService.URL)

	pods := startPeers(t, 2)
	owner, other := pods[0], pods[1]
	room, player := owner.addRoom(t)
	roomCode.Store(room.RoomCode)
	path := "/api/rooms/" + room.ID

	endpoints := []struct {
		name        string
		method      string
		path        string
		body        string
		wrongStatus int
	}{
		{"state", http.MethodGet, path + "/state", "", http.StatusForbidden},
		{"stats", http.MethodGet, path + "/stats", "", http.StatusForbidden},
		{"reset", http.MethodPost, path + "/reset", `{"roomPassword": "` + room.Password + `"}`, http.StatusForbidden},
		{"list bots", http.MethodGet, path + "/bots", "", http.StatusForbidden},
		{"add bot", http.MethodPost, path + "/bots", `{"botType": "rule_based"}`, http.StatusForbidden},
		{"remove bot", http.MethodDelete, path + "/bots/bot", "", http.StatusForbidden},
		{"action", http.MethodPost, path + "/players/" + player.ID + "/action", `{"actions": [{"type": "key", "key": "D", "isDown": true}]}`, http.StatusUnauthorized},
		{"malformed action", http.MethodPost, path + "/players/" + player.ID + "/action", `{`, http.StatusUnauthorized},
	}
	tokens := []struct {
		name  string
		query string
		token string
		right bool
	}{
		{"right token", "", player.Token, true},
		{"wrong token", "", "wrong", false},
	}
	for _, endpoint := range endpoints {
		for _, token := range tokens {
			t.Run(endpoint.name+", "+token.name, func(t *testing.T) {
				request := peerRequest{method: endpoint.method, path: endpoint.path, body: endpoint.body, header: map[string]string{"X-Player-Token": token.token}}
				direct, passedOn := request.do(t, owner.url), request.do(t, other.url)

				if passedOn.status != direct.status {
					t.Errorf("status = %d, want %d as from the owner", passedOn.status, direct.status)
				}
				if !token.right && passedOn.status != endpoint.wrongStatus {
					t.Errorf("status = %d, want %d", passedOn.status, endpoint.wrongStatus)
				}
				if token.right != (passedOn.body["success"] == true) && endpoint.name != "malformed action" {
					t.Errorf("success = %v", passedOn.body["success"])
				}
				passedOn.checkCORS(t)
				for _, body := range []map[string]any{direct.body, passedOn.body} {
					// The states move on with the time, so only their IDs are compared
					if states, isState := body["objectStates"].(map[string]any); isState {
						body["objectStates"] = slices.Sorted(maps.Keys(states))
					}
					maps.DeleteFunc(body, func(key string, _ any) bool { return key == "timestamp" || key == "simTimeMs" })
				}
				if !reflect.DeepEqual(passedOn.body, direct.body) {
					t.Errorf("body = %v, want %v as from the owner", passedOn.body, direct.body)
				}
			})
		}
	}

	// Another player of the room may read the room, but not manage its bots
	second, err := AddPlayerToGame(room, "second", room.Password, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, endpoint := range endpoints {
		if endpoint.name != "add bot" && endpoint.name != "remove bot" {
			continue
		}
		t.Run(endpoint.name+", not the game master", func(t *testing.T) {
			request := peerRequest{method: endpoint.method, path: endpoint.path, body: endpoint.body, header: map[string]string{"X-Player-Token": second.Token}}
			direct, passedOn := request.do(t, owner.url), request.do(t, other.url)
			if passedOn.status != http.StatusForbidden || direct.status != http.StatusForbidden {
				t.Errorf("status = %d, and %d from the owner, want %d", passedOn.status, direct.status, http.StatusForbidden)
			}
			passedOn.checkCORS(t)
			if !reflect.DeepEqual(passedOn.body, direct.body) || passedOn.body["error"] != notGameMasterMessage {
				t.Errorf("body = %v, want %v as from the owner, with the error %q", passedOn.body, direct.body, notGameMasterMessage)
			}
		})
	}

	t.Run("list bots, not the game master", func(t *testing.T) {
		request := peerRequest{method: http.MethodGet, path: path + "/bots", header: map[string]string{"X-Player-Token": second.Token}}
		got := request.do(t, other.url)
		bots, _ := got.body["bots"].([]any)
		if got.status != http.StatusOK || len(bots) != 1 {
			t.Errorf("got %d %v, want the room's one bot", got.status, got.body)
		}
	})

	t.Run("state, token in the query", func(t *testing.T) {
		request := peerRequest{method: http.MethodGet, path: path + "/state?playerToken=" + player.Token}
		if got := request.do(t, other.url); got.status != http.StatusOK || got.body["roomId"] != room.ID {
			t.Errorf("got %d %v, want the state of the room", got.status, got.body)
		}
	})
}

func TestPeers_InvalidRequest_StaysLocal(t *testing.T) {
	t.Parallel()
	address, requests := fakePeer(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	pod := startPeers(t, 1, address)[0]
	token := map[string]string{"X-Player-Token": "token"}
	const longName = `{"roomCode": "ABCD", "roomPassword": "EFGH", "playerName": "` +
		"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" + `"}`

	tests := []struct {
		name    string
		request peerRequest
		status  int
	}{
		{"join, wrong method", peerRequest{method: http.MethodGet, path: "/api/joinGame"}, http.StatusMethodNotAllowed},
		{"join, malformed body", peerRequest{method: http.MethodPost, path: "/api/joinGame", body: "{"}, http.StatusBadRequest},
		{"join, no body", peerRequest{method: http.MethodPost, path: "/api/joinGame"}, http.StatusBadRequest},
		{"join, no password", joinRequest("ABCD", ""), http.StatusBadRequest},
		{"join, name too long", peerRequest{method: http.MethodPost, path: "/api/joinGame", body: longName}, http.StatusBadRequest},
		{"state, wrong method", peerRequest{method: http.MethodPost, path: "/api/rooms/r/state", header: token}, http.StatusMethodNotAllowed},
		{"state, no token", peerRequest{method: http.MethodGet, path: "/api/rooms/r/state"}, http.StatusUnauthorized},
		{"state, malformed path", peerRequest{method: http.MethodGet, path: "/api/rooms/r", header: token}, http.StatusBadRequest},
		{"stats, wrong method", peerRequest{method: http.MethodPost, path: "/api/rooms/r/stats", header: token}, http.StatusMethodNotAllowed},
		{"stats, no token", peerRequest{method: http.MethodGet, path: "/api/rooms/r/stats"}, http.StatusUnauthorized},
		{"reset, wrong method", peerRequest{method: http.MethodGet, path: "/api/rooms/r/reset", header: token}, http.StatusMethodNotAllowed},
		{"reset, no token", peerRequest{method: http.MethodPost, path: "/api/rooms/r/reset"}, http.StatusUnauthorized},
		{"add bot, wrong method", peerRequest{method: http.MethodPut, path: "/api/rooms/r/bots", header: token}, http.StatusMethodNotAllowed},
		{"list bots, no token", peerRequest{method: http.MethodGet, path: "/api/rooms/r/bots"}, http.StatusUnauthorized},
		{"add bot, no token", peerRequest{method: http.MethodPost, path: "/api/rooms/r/bots"}, http.StatusUnauthorized},
		{"remove bot, wrong method", peerRequest{method: http.MethodGet, path: "/api/rooms/r/bots/b", header: token}, http.StatusMethodNotAllowed},
		{"remove bot, no token", peerRequest{method: http.MethodDelete, path: "/api/rooms/r/bots/b"}, http.StatusUnauthorized},
		{"action, wrong method", peerRequest{method: http.MethodGet, path: "/api/rooms/r/players/p/action", header: token}, http.StatusMethodNotAllowed},
		{"action, no token", peerRequest{method: http.MethodPost, path: "/api/rooms/r/players/p/action"}, http.StatusUnauthorized},
	}
	for _, tt := range tests {
		got := tt.request.do(t, pod.url)
		if got.status != tt.status || got.body["success"] != false {
			t.Errorf("%s: got %d %v, want %d", tt.name, got.status, got.body, tt.status)
		}
		if n := requests.Swap(0); n != 0 {
			t.Errorf("%s: the peer got %d requests, want none", tt.name, n)
		}
	}
}

func TestPeers_UnknownRoom_NotFound(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	for _, request := range []peerRequest{joinRequest("NONE", "password"), stateRequest("none")} {
		request.do(t, pods[0].url).checkError(t, http.StatusNotFound, "Room not found")
	}
	if n := pods[1].lookups.Load(); n != 2 {
		t.Errorf("the other pod was asked %d times, want 2", n)
	}
}

func TestPeers_PeerDown_Unavailable(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// resolve returns how the server's peers resolve, and the requests passed on to one
		resolve      func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32)
		wantPassedOn int32
		ownerRefuses bool
	}{
		{name: "refuses", resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			return resolvesTo(refusingAddress), nil
		}},
		{name: "refuses, another does not hold the room", resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			without, _ := fakePeer(t, http.NotFound)
			return resolvesTo(refusingAddress, without), nil
		}},
		{name: "hangs", resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			address, _ := fakePeer(t, hang)
			return resolvesTo(address), nil
		}},
		{name: "answers with an error", resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			address, _ := fakePeer(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusInternalServerError) })
			return resolvesTo(address), nil
		}},
		{name: "holds the room, then resets", wantPassedOn: 1, resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			var passedOn atomic.Int32
			address, _ := fakePeer(t, func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == peerRoomsPath {
					w.WriteHeader(http.StatusNoContent)
					return
				}
				passedOn.Add(1)
				conn, _, err := http.NewResponseController(w).Hijack()
				if err != nil {
					t.Errorf("hijack: %v", err)
					return
				}
				_ = conn.(*net.TCPConn).SetLinger(0)
				_ = conn.Close()
			})
			return resolvesTo(address), &passedOn
		}},
		{name: "holds the room, then refuses", ownerRefuses: true, resolve: func(t *testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			address, _ := fakePeer(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
			return resolvesTo(address), nil
		}},
		{name: "does not resolve", resolve: func(*testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			return func(context.Context) ([]string, error) { return nil, errors.New("no such host") }, nil
		}},
		{name: "resolves to no address", resolve: func(*testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			return resolvesTo(), nil
		}},
		{name: "resolving hangs", resolve: func(*testing.T) (func(context.Context) ([]string, error), *atomic.Int32) {
			return func(ctx context.Context) ([]string, error) { <-ctx.Done(); return nil, ctx.Err() }, nil
		}},
	}
	requests := map[string]peerRequest{"join": joinRequest("ABCD", "password"), "state": stateRequest("room")}
	for _, tt := range tests {
		for name, request := range requests {
			t.Run(tt.name+", "+name, func(t *testing.T) {
				t.Parallel()
				pod := startPeers(t, 1)[0]
				var passedOn *atomic.Int32
				pod.peers.resolve, passedOn = tt.resolve(t)
				if tt.ownerRefuses {
					pod.peers.transport = refusingOwner{pod.peers.transport}
				}

				start := time.Now()
				got := request.do(t, pod.url)
				if elapsed := time.Since(start); elapsed > 4*time.Second {
					t.Errorf("answered after %v, want at most 4s", elapsed)
				}
				got.checkError(t, http.StatusServiceUnavailable, "Game server unavailable")
				if passedOn != nil && passedOn.Load() != tt.wantPassedOn {
					t.Errorf("passed on %d times, want %d: a join is never sent again", passedOn.Load(), tt.wantPassedOn)
				}
			})
		}
	}
}

func TestPeers_SlowPeer_DoesNotDelayJoin(t *testing.T) {
	t.Parallel()
	slow, _ := fakePeer(t, hang)
	pods := startPeers(t, 2, slow)
	room, _ := pods[0].addRoom(t)

	start := time.Now()
	got := joinRequest(room.RoomCode, room.Password).do(t, pods[1].url)
	if got.status != http.StatusOK {
		t.Errorf("got %d %v, want 200", got.status, got.body)
	}
	if elapsed := time.Since(start); elapsed >= findOwnerTimeout {
		t.Errorf("joined after %v, want it not to wait %v for the slow peer", elapsed, findOwnerTimeout)
	}
}

func TestPeers_ForwardedRequest_StaysLocal(t *testing.T) {
	t.Parallel()
	for name, knowsOwner := range map[string]bool{"unknown room": false, "room in the directory": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			pods := startPeers(t, 2)
			room, _ := pods[0].addRoom(t)
			if knowsOwner {
				pods[1].roundWith(t, pods[0])
			}
			for _, request := range []peerRequest{joinRequest(room.RoomCode, room.Password), stateRequest(room.ID)} {
				request.header = map[string]string{"X-Towerfall-Forwarded": "1", "X-Player-Token": "token"}
				request.do(t, pods[1].url).checkError(t, http.StatusNotFound, "Room not found")
			}
			if n := pods[0].lookups.Load() + pods[1].lookups.Load(); n != 0 {
				t.Errorf("the peers were asked %d times, want 0", n)
			}
		})
	}
}

func TestPeers_BodyTooLarge_BadRequest(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, _ := pods[0].addRoom(t)
	request := joinRequest(room.RoomCode, room.Password)
	request.body += strings.Repeat(" ", maxPassedOnBodyBytes)
	request.do(t, pods[1].url).checkError(t, http.StatusBadRequest, "Invalid request format")
	if n := room.GetNumberOfConnectedPlayers(); n != 1 {
		t.Errorf("the room has %d players, want 1", n)
	}
}

// The peers are the addresses that the host resolves to, on the given port.
func TestWithPeers_ResolvesHost(t *testing.T) {
	t.Parallel()
	pod := startPeers(t, 1)[0]
	room, _ := pod.addRoom(t)
	host, port, err := net.SplitHostPort(strings.TrimPrefix(pod.url, "http://"))
	if err != nil {
		t.Fatal(err)
	}

	s := NewServer(WithPeers(host, port))
	mux := http.NewServeMux()
	s.RegisterRoutes(mux)
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	if got := joinRequest(room.RoomCode, room.Password).do(t, server.URL); got.status != http.StatusOK {
		t.Errorf("got %d %v, want 200", got.status, got.body)
	}
}

// A peer serves its room directory at the address it resolved to, on a port of its own.
func TestWithPeers_DirectoryAddress(t *testing.T) {
	t.Parallel()
	peers := NewServer(WithPeers("peers.invalid", "4000")).peers
	for address, want := range map[string]string{"192.0.2.1:4000": "192.0.2.1:4002", "[2001:db8::1]:4000": "[2001:db8::1]:4002"} {
		if got := peers.directoryAddress(address); got != want {
			t.Errorf("the directory of %s is at %q, want %q", address, got, want)
		}
	}
}

func TestPeers_InternalRooms(t *testing.T) {
	t.Parallel()
	pod := startPeers(t, 1)[0]
	room, _ := pod.addRoom(t)
	tests := []struct {
		name   string
		method string
		query  string
		status int
	}{
		{"code", http.MethodGet, "?code=" + room.RoomCode, http.StatusNoContent},
		{"code in lower case", http.MethodGet, "?code=" + strings.ToLower(room.RoomCode), http.StatusNoContent},
		{"ID", http.MethodGet, "?id=" + room.ID, http.StatusNoContent},
		{"unknown code", http.MethodGet, "?code=NONE", http.StatusNotFound},
		{"unknown ID", http.MethodGet, "?id=none", http.StatusNotFound},
		{"no query", http.MethodGet, "", http.StatusNotFound},
		{"wrong method", http.MethodPost, "?id=" + room.ID, http.StatusMethodNotAllowed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			req, err := http.NewRequestWithContext(t.Context(), tt.method, pod.url+"/internal/rooms"+tt.query, nil)
			if err != nil {
				t.Fatal(err)
			}
			resp, err := testClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != tt.status {
				t.Errorf("status = %d, want %d", resp.StatusCode, tt.status)
			}
		})
	}
}

// Not parallel: it reads the log output.
func TestPeers_FailureLog_HasNoToken(t *testing.T) {
	const token = "secret-token"
	resetting, _ := fakePeer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == peerRoomsPath {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		panic(http.ErrAbortHandler)
	})
	for name, address := range map[string]string{"cannot be asked": refusingAddress, "closes the connection": resetting} {
		t.Run(name, func(t *testing.T) {
			pod := startPeers(t, 1)[0]
			pod.peers.resolve = resolvesTo(address)

			var mu sync.Mutex
			var output bytes.Buffer
			previous := log.Writer()
			log.SetOutput(&lockedWriter{mu: &mu, w: &output})
			defer log.SetOutput(previous)

			request := peerRequest{method: http.MethodGet, path: "/api/rooms/room/state?playerToken=" + token}
			request.do(t, pod.url).checkError(t, http.StatusServiceUnavailable, "Game server unavailable")

			mu.Lock()
			defer mu.Unlock()
			if got := output.String(); strings.Count(got, "Could not pass on") != 1 || strings.Contains(got, token) || strings.Contains(got, "playerToken") {
				t.Errorf("the log is %q, want one line about the failure, without the query", got)
			}
		})
	}
}

func TestHandleCreateGame_CodeHeldByPeer_DrawsNewCode(t *testing.T) {
	t.Parallel()
	address, asked := fakePeer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == peerRoomsPath && r.URL.Query().Get("code") == "AAAA" {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	})
	pod := startPeers(t, 1, address)[0]
	removeRooms(t, pod.Server)
	drawCodes(pod.Server, "AAAA", "BBBB")

	created := createRequest().do(t, pod.url)
	if created.status != http.StatusOK || created.body["roomCode"] != "BBBB" {
		t.Fatalf("got %d %v, want 200 and the room code BBBB", created.status, created.body)
	}
	if room, exists := pod.roomManager.GetGameRoomByCode("BBBB"); !exists || room.ID != created.body["roomId"] {
		t.Error("the created room is not found by its code")
	}
	if got := len(pod.roomManager.GetGameRoomIDs()); got != 1 {
		t.Errorf("%d rooms, want 1", got)
	}
	if got := asked.Load(); got != 2 {
		t.Errorf("the peer was asked %d times, want once for each code", got)
	}
}

// Not parallel: it reads the log output.
func TestHandleCreateGame_PeerUnreachable_CreatesRoom(t *testing.T) {
	failing, _ := fakePeer(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusInternalServerError) })
	tests := []struct {
		name    string
		resolve func(context.Context) ([]string, error)
	}{
		{"refuses", resolvesTo(refusingAddress)},
		{"answers with an error", resolvesTo(failing)},
		{"does not resolve", func(context.Context) ([]string, error) { return nil, errors.New("no such host") }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pod := startPeers(t, 1)[0]
			removeRooms(t, pod.Server)
			held, _ := pod.addRoom(t)
			held.RoomCode = "AAAA"
			drawCodes(pod.Server, "AAAA", "AAAA", "BBBB")
			var lookups atomic.Int32
			pod.peers.resolve = func(ctx context.Context) ([]string, error) {
				lookups.Add(1)
				return tt.resolve(ctx)
			}

			var mu sync.Mutex
			var output bytes.Buffer
			previous := log.Writer()
			log.SetOutput(&lockedWriter{mu: &mu, w: &output})
			defer log.SetOutput(previous)

			created := createRequest().do(t, pod.url)
			if created.status != http.StatusOK || created.body["roomCode"] != "BBBB" {
				t.Errorf("got %d %v, want 200 and the room code BBBB, which this pod does not hold", created.status, created.body)
			}
			if got := lookups.Load(); got != 1 {
				t.Errorf("the peers were asked %d times, want once for the whole create", got)
			}
			mu.Lock()
			defer mu.Unlock()
			if got := output.String(); strings.Count(got, "Could not ask the peers") != 1 {
				t.Errorf("the log is %q, want one line about the peers", got)
			}
		})
	}
}

func TestPeers_Disabled(t *testing.T) {
	t.Parallel()
	for name, s := range map[string]*Server{"no option": NewServer(), "empty host": NewServer(WithPeers("", "4000"))} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			if s.peers != nil || s.HasPeers() {
				t.Error("the server has peers to look up")
			}
			s.StartDirectoryRounds(t.Context())
			mux := http.NewServeMux()
			s.RegisterRoutes(mux)
			room, _ := (&peerPod{Server: s}).addRoom(t)
			for _, request := range []*http.Request{
				httptest.NewRequest(http.MethodGet, "/internal/rooms?id="+room.ID, nil),
				httptest.NewRequest(http.MethodPost, "/api/joinGame", strings.NewReader(joinRequest("NONE", "password").body)),
			} {
				recorder := httptest.NewRecorder()
				mux.ServeHTTP(recorder, request)
				if recorder.Code != http.StatusNotFound {
					t.Errorf("%s %s got %d, want 404", request.Method, request.URL, recorder.Code)
				}
			}
		})
	}
}

func TestClientLimits_SetClient_PeerFindsSameClient(t *testing.T) {
	t.Parallel()
	for _, proxyHops := range []int{1, 2, maxProxyHops} {
		for name, forwarded := range map[string]string{
			"IPv4":             "203.0.113.1, 203.0.113.2, 203.0.113.3, 203.0.113.4, 203.0.113.5, 203.0.113.6",
			"IPv6":             "2001:db8:1::1, 2001:db8:2::1, 2001:db8:3::1, 2001:db8:4::1, 2001:db8:5::1, 2001:db8:6::1",
			"no proxy entries": "",
			"invalid entries":  "a, b, c, d, e",
		} {
			limits := newClientLimits(proxyHops)
			request := httptest.NewRequest(http.MethodGet, "/", nil)
			request.RemoteAddr = "198.51.100.1:1234"
			request.Header.Set("X-Forwarded-For", forwarded)
			client := limits.clientOf(request)

			passedOn := httptest.NewRequest(http.MethodGet, "/", nil)
			passedOn.RemoteAddr = "192.0.2.1:1234" // the pod that passes the request on
			limits.setClient(passedOn.Header, client)
			if got := limits.clientOf(passedOn); got != client {
				t.Errorf("%s, %d hops: the client is %v for the peer, want %v", name, proxyHops, got, client)
			}
		}
	}
}

// The owner counts a passed-on request for the client that sent it, not for the pod that
// passed it on.
func TestPeers_ClientLimits_ReachOwner(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	// The clock stands still: a join token refilled between the burst and the last join
	// would let that one through
	clock := simclock.NewManualClock()
	for _, pod := range pods {
		pod.limits = newClientLimits(1)
		pod.limits.now = clock.Now
	}
	room, player := pods[0].addRoom(t)
	const first, second = "203.0.113.1", "203.0.113.2"
	// join is a join with a wrong password, which counts and adds no player
	join := func(client string, pod *peerPod) peerResponse {
		request := joinRequest(room.RoomCode, "wrong")
		request.header = map[string]string{"X-Forwarded-For": "192.0.2.9, " + client}
		return request.do(t, pod.url)
	}

	for i := range clientRates[limitJoin].burst {
		if got := join(first, pods[1]); got.status != http.StatusForbidden {
			t.Fatalf("join %d of the first client got %d %v, want 403 for the wrong password", i+1, got.status, got.body)
		}
	}
	if got := join(second, pods[1]); got.status != http.StatusForbidden {
		t.Errorf("a join of the second client got %d %v, want 403 for the wrong password", got.status, got.body)
	}
	// This pod has not seen the first client, but the owner has
	got := join(first, pods[2])
	got.checkError(t, http.StatusTooManyRequests, tooManyRequestsMessage)
	if got.header.Get("Retry-After") == "" {
		t.Error("the owner's Retry-After is missing")
	}

	ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(pods[1].wsURL(room.ID), "http"), http.Header{"X-Forwarded-For": {first}})
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	t.Cleanup(func() { _ = ws.Close() })
	client := &playerClient{t: t, ws: ws}
	client.rejoin(room, player)
	pods[0].serverLock.Lock()
	defer pods[0].serverLock.Unlock()
	for _, conn := range pods[0].connectionsByRoom[room.ID] {
		if want := clientNetwork(netip.MustParseAddr(first)); conn.client != want {
			t.Errorf("the client of the connection is %v for the owner, want %v", conn.client, want)
		}
	}
}

// An owner that answers before it has read the body must not cut the connection, which
// could lose its answer.
func TestPeers_OwnerLeavesBodyUnread_AnswerArrives(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, player := pods[0].addRoom(t)
	request := peerRequest{
		method: http.MethodPost,
		path:   "/api/rooms/" + room.ID + "/players/" + player.ID + "/action",
		body:   strings.Repeat(" ", 200_000),
		header: map[string]string{"X-Player-Token": "wrong"},
	}
	for range 5 {
		request.do(t, pods[1].url).checkError(t, http.StatusUnauthorized, "Invalid player token")
	}
}

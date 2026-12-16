package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/netip"
	"net/url"
	"os"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/simclock"

	"github.com/gorilla/websocket"
)

const tooManyRequestsError = "Too many requests, try again later"

// The clients of the limit tests, by the address in X-Forwarded-For
const (
	firstClient  = "198.51.100.1"
	secondClient = "198.51.100.2"
)

// limitsTest is a siemTest behind one proxy, whose client limits run on a fake clock.
type limitsTest struct {
	*siemTest
	clock *simclock.ManualClock
}

func newLimitsTest(t *testing.T, opts ...ServerOption) *limitsTest {
	t.Helper()
	st := newSIEMTest(t, append([]ServerOption{WithClientLimits(1)}, opts...)...)
	removeRooms(t, st.server)
	clock := simclock.NewManualClock()
	st.server.limits.now = clock.Now
	return &limitsTest{siemTest: st, clock: clock}
}

// post sends a request as a client, through the routes.
func (lt *limitsTest) post(client, path string, body any) *httptest.ResponseRecorder {
	lt.t.Helper()
	return doJSON(lt.t, lt.http.Config.Handler.ServeHTTP, http.MethodPost, path, body, map[string]string{"X-Forwarded-For": client})
}

func (lt *limitsTest) create(client string) *httptest.ResponseRecorder {
	lt.t.Helper()
	return lt.post(client, "/api/createGame", freePlayRequest)
}

func (lt *limitsTest) mustCreate(client string) CreateGameHTTPResponse {
	lt.t.Helper()
	rr := lt.create(client)
	assertStatus(lt.t, rr, http.StatusOK)
	var created CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil {
		lt.t.Fatal(err)
	}
	return created
}

func (lt *limitsTest) join(client string, created CreateGameHTTPResponse, password string) *httptest.ResponseRecorder {
	lt.t.Helper()
	return lt.post(client, "/api/joinGame", JoinGameHTTPRequest{PlayerName: "p", RoomCode: created.RoomCode, RoomPassword: password})
}

// closeRooms removes every room.
func (lt *limitsTest) closeRooms() {
	for _, id := range lt.server.roomManager.GetGameRoomIDs() {
		lt.server.roomManager.RemoveGameRoom(id)
	}
}

func assertStatus(t *testing.T, rr *httptest.ResponseRecorder, status int) {
	t.Helper()
	if rr.Code != status {
		t.Fatalf("status %d, body %s, want %d", rr.Code, rr.Body.String(), status)
	}
}

// assertLimited checks a response that a rate limit refused, and that the seconds of its
// Retry-After are these.
func assertLimited(t *testing.T, rr *httptest.ResponseRecorder, retryAfter int) {
	t.Helper()
	assertRefused(t, rr, http.StatusTooManyRequests, tooManyRequestsError)
	want := map[string]string{
		"Retry-After":                  strconv.Itoa(retryAfter),
		"Content-Type":                 "application/json",
		"Access-Control-Allow-Origin":  "*",
		"Access-Control-Allow-Methods": "POST, OPTIONS",
		"Access-Control-Allow-Headers": "Content-Type",
	}
	for name, value := range want {
		if got := rr.Header().Get(name); got != value {
			t.Errorf("header %s is %q, want %q", name, got, value)
		}
	}
}

func TestRateLimit_CreateAndJoin(t *testing.T) {
	t.Parallel()

	t.Run("create", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		for range 10 {
			lt.mustCreate(firstClient)
		}
		// The client also has 10 open rooms now, but only the rate can say when to try again
		assertLimited(t, lt.create(firstClient), 60)
		if got := len(lt.server.roomManager.GetGameRoomIDs()); got != 10 {
			t.Errorf("%d rooms after the refused create, want 10", got)
		}
		lt.mustCreate(secondClient)
		lt.closeRooms()

		lt.clock.Advance(59*time.Second + 500*time.Millisecond)
		assertLimited(t, lt.create(firstClient), 1) // Half a second, rounded up
		lt.clock.Advance(500 * time.Millisecond)
		lt.mustCreate(firstClient)
		assertLimited(t, lt.create(firstClient), 60)

		lt.clock.Advance(time.Minute)
		lt.mustCreate(firstClient)
		assertLimited(t, lt.create(firstClient), 60)

		lt.closeRooms()
		lt.clock.Advance(time.Hour)
		for range 10 {
			lt.mustCreate(firstClient)
		}
		assertLimited(t, lt.create(firstClient), 60)
	})

	t.Run("join", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		created := lt.mustCreate(secondClient)
		room := mustRoom(t, lt.server, created.RoomID)
		unknown := CreateGameHTTPResponse{RoomCode: "no-such-code"}

		for i := range 20 {
			switch i % 3 {
			case 0:
				assertStatus(t, lt.join(firstClient, created, created.RoomPassword), http.StatusOK)
			case 1:
				assertRefused(t, lt.join(firstClient, created, "wrong"), http.StatusInternalServerError, "invalid room password")
			case 2:
				assertRefused(t, lt.join(firstClient, unknown, "x"), http.StatusNotFound, "Room not found")
			}
		}
		players := room.GetNumberOfConnectedPlayers()
		assertLimited(t, lt.join(firstClient, created, created.RoomPassword), 3)
		assertLimited(t, lt.join(firstClient, created, "wrong"), 3)
		assertLimited(t, lt.join(firstClient, unknown, "x"), 3)
		if got := room.GetNumberOfConnectedPlayers(); got != players {
			t.Errorf("the room holds %d after the refused joins, want %d", got, players)
		}
		assertStatus(t, lt.join(secondClient, created, created.RoomPassword), http.StatusOK)

		lt.clock.Advance(3 * time.Second)
		assertStatus(t, lt.join(firstClient, created, created.RoomPassword), http.StatusOK)
		assertLimited(t, lt.join(firstClient, created, created.RoomPassword), 3)

		lt.clock.Advance(time.Minute)
		for range 20 {
			assertStatus(t, lt.join(firstClient, unknown, "x"), http.StatusNotFound)
		}
		assertLimited(t, lt.join(firstClient, unknown, "x"), 3)
	})

	t.Run("what does not count", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		for range 30 {
			assertStatus(t, lt.post(firstClient, "/api/createGame", CreateGameHTTPRequest{PlayerName: "p", RoomName: "r", MapType: "nowhere"}), http.StatusBadRequest)
			assertStatus(t, lt.post(firstClient, "/api/joinGame", JoinGameHTTPRequest{PlayerName: "p"}), http.StatusBadRequest)
			for _, path := range []string{"/api/createGame", "/api/joinGame"} {
				assertStatus(t, doJSON(t, lt.http.Config.Handler.ServeHTTP, http.MethodOptions, path, nil, map[string]string{"X-Forwarded-For": firstClient}), http.StatusOK)
			}
		}
		var created CreateGameHTTPResponse
		for range 10 {
			created = lt.mustCreate(firstClient)
		}
		for range 20 {
			assertRefused(t, lt.join(firstClient, created, "wrong"), http.StatusInternalServerError, "invalid room password")
		}
	})
}

func TestRateLimit_Clients(t *testing.T) {
	t.Parallel()

	// newLimits returns limits on a fake clock
	newLimits := func() (*clientLimits, *simclock.ManualClock) {
		clock := simclock.NewManualClock()
		limits := newClientLimits(0)
		limits.now = clock.Now
		return limits, clock
	}
	client := func(i int) netip.Prefix {
		return clientNetwork(netip.MustParseAddr(fmt.Sprintf("10.%d.%d.%d", i/65536, i/256%256, i%256)))
	}
	// joins returns how many of n joins in a row are allowed
	joins := func(limits *clientLimits, client netip.Prefix, n int) int {
		allowed := 0
		for range n {
			if _, wait := limits.count(client, limitJoin); wait == 0 {
				allowed++
			}
		}
		return allowed
	}

	t.Run("at most 10,000 are remembered", func(t *testing.T) {
		t.Parallel()
		limits, _ := newLimits()
		const clients = 50_000
		joins(limits, client(0), 20)
		runConcurrently(50, func(worker int) {
			for i := worker; i < clients; i += 50 {
				if i != 0 {
					limits.count(client(i), limitJoin)
				}
				// Seen all the time, so it is never the one unseen for longest
				if _, wait := limits.count(client(0), limitJoin); wait == 0 {
					t.Error("a client that was seen all the time was forgotten")
				}
			}
		})
		if len(limits.clients) != 10_000 || limits.bySeen.Len() != 10_000 {
			t.Errorf("%d clients in the map and %d in the list, want 10,000 in both", len(limits.clients), limits.bySeen.Len())
		}
	})

	t.Run("the one unseen for longest is forgotten first", func(t *testing.T) {
		t.Parallel()
		limits, _ := newLimits()
		joins(limits, client(0), 20)
		joins(limits, client(1), 20)
		for i := 2; i < 10_000; i++ {
			joins(limits, client(i), 1)
		}
		joins(limits, client(0), 1)
		joins(limits, client(10_000), 1)
		if _, isKnown := limits.clients[client(1)]; isKnown {
			t.Error("the client unseen for longest is remembered")
		}
		if got := joins(limits, client(0), 1); got != 0 {
			t.Error("the client that was just seen is forgotten")
		}
	})

	t.Run("a client whose limits are full is forgotten", func(t *testing.T) {
		t.Parallel()
		limits, clock := newLimits()
		joins(limits, client(0), 20)
		limits.count(client(1), limitCreate)
		joins(limits, client(2), 1)
		clock.Advance(59 * time.Second)
		joins(limits, client(3), 1)
		clock.Advance(time.Second)
		joins(limits, client(3), 1)
		if got := slices.Collect(func(yield func(string) bool) {
			for known := range limits.clients {
				if !yield(known.String()) {
					return
				}
			}
		}); !slices.Equal(got, []string{client(3).String()}) {
			t.Errorf("%v are remembered, want only %v", got, client(3))
		}
	})

	t.Run("a client that was just reported is not forgotten", func(t *testing.T) {
		t.Parallel()
		limits, clock := newLimits()
		var reports []clientLimit
		limits.onOver = func(limit clientLimit) { reports = append(reports, limit) }
		joins(limits, client(0), 20)
		clock.Advance(2 * time.Second)
		joins(limits, client(0), 1)
		// The limit is full again 58 s after the report
		clock.Advance(58 * time.Second)
		joins(limits, client(1), 1)
		if got := joins(limits, client(0), 21); got != 20 {
			t.Errorf("%d joins allowed, want 20", got)
		}
		if want := []clientLimit{limitJoin}; !slices.Equal(reports, want) {
			t.Errorf("reports %v within a minute, want %v", reports, want)
		}
	})

	t.Run("no more than the burst at once", func(t *testing.T) {
		t.Parallel()
		limits, _ := newLimits()
		var creates, allowedJoins atomic.Int32
		runConcurrently(100, func(int) {
			if _, wait := limits.count(client(0), limitCreate); wait == 0 {
				creates.Add(1)
			}
			if _, wait := limits.count(client(0), limitJoin); wait == 0 {
				allowedJoins.Add(1)
			}
		})
		if creates.Load() != 10 || allowedJoins.Load() != 20 {
			t.Errorf("%d creates and %d joins, want 10 and 20", creates.Load(), allowedJoins.Load())
		}
	})
}

func TestRateLimit_OpenRooms(t *testing.T) {
	t.Parallel()
	const tooManyOpenRoomsError = "You have too many open games"

	t.Run("made slowly", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		var created CreateGameHTTPResponse
		for range 10 {
			created = lt.mustCreate(firstClient)
			lt.clock.Advance(10 * time.Minute)
		}

		// More than the rate allows, as a refused create does not count
		for range 15 {
			rr := lt.create(firstClient)
			assertRefused(t, rr, http.StatusTooManyRequests, tooManyOpenRoomsError)
			if got, isSet := rr.Header()["Retry-After"]; isSet {
				t.Errorf("Retry-After is %q, want none", got)
			}
		}
		if got := len(lt.server.roomManager.GetGameRoomIDs()); got != 10 {
			t.Errorf("%d rooms exist, want 10", got)
		}
		assertStatus(t, lt.join(firstClient, created, created.RoomPassword), http.StatusOK)
		lt.mustCreate(secondClient)

		lt.server.roomManager.RemoveGameRoom(created.RoomID)
		lt.mustCreate(firstClient)
		assertRefused(t, lt.create(firstClient), http.StatusTooManyRequests, tooManyOpenRoomsError)
	})

	t.Run("made at once", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		for range 5 {
			lt.mustCreate(firstClient)
		}
		lt.clock.Advance(time.Hour)

		var succeeded, refused atomic.Int32
		runConcurrently(10, func(int) {
			switch lt.create(firstClient).Code {
			case http.StatusOK:
				succeeded.Add(1)
			case http.StatusTooManyRequests:
				refused.Add(1)
			}
		})
		if succeeded.Load() != 5 || refused.Load() != 5 {
			t.Errorf("%d creates succeeded and %d were refused, want 5 and 5", succeeded.Load(), refused.Load())
		}
		if got := len(lt.server.roomManager.GetGameRoomIDs()); got != 10 {
			t.Errorf("%d rooms exist, want 10", got)
		}
	})

	t.Run("made between the two checks", func(t *testing.T) {
		t.Parallel()
		lt := newLimitsTest(t)
		for range 9 {
			lt.mustCreate(firstClient)
		}
		lt.clock.Advance(time.Hour)
		lt.take()

		lt.server.beforeAddRoom = func() {
			room, _, err := NewGameWithPlayerAndTrainingConfig("room", "player", "meta/default.json", nil, nil, withCreator(netip.MustParsePrefix(firstClient+"/32")))
			if err != nil {
				t.Error(err)
				return
			}
			lt.server.roomManager.AddGameRoom(room)
		}
		rr := lt.create(firstClient)
		lt.server.beforeAddRoom = nil
		assertRefused(t, rr, http.StatusTooManyRequests, tooManyOpenRoomsError)
		if got, isSet := rr.Header()["Retry-After"]; isSet {
			t.Errorf("Retry-After is %q, want none", got)
		}
		lt.assertEvents(t, limitedEvent("open_rooms"))
		if got := len(lt.server.roomManager.GetGameRoomIDs()); got != 10 {
			t.Errorf("%d rooms exist, want 10", got)
		}

		// The refused create did not count, so the whole burst is left
		lt.closeRooms()
		for range 10 {
			lt.mustCreate(firstClient)
		}
		assertLimited(t, lt.create(firstClient), 60)
	})
}

// startProxy starts a reverse proxy that adds the address it was called from to
// X-Forwarded-For, and returns its URL.
func startProxy(t *testing.T, target string) string {
	t.Helper()
	targetURL, err := url.Parse(target)
	if err != nil {
		t.Fatal(err)
	}
	proxy := httptest.NewServer(&httputil.ReverseProxy{Rewrite: func(r *httputil.ProxyRequest) {
		r.SetURL(targetURL)
		// Rewrite starts without the header
		r.Out.Header["X-Forwarded-For"] = r.In.Header["X-Forwarded-For"]
		r.SetXForwarded()
	}})
	t.Cleanup(proxy.Close)
	return proxy.URL
}

func TestRateLimit_BehindProxies(t *testing.T) {
	t.Parallel()
	if runtime.GOOS == "darwin" {
		t.Skip("macOS has no loopback address but 127.0.0.1, and this needs one for each client")
	}

	s := NewServer(WithClientLimits(2))
	removeRooms(t, s)
	mux := http.NewServeMux()
	s.RegisterRoutes(mux)
	backend := httptest.NewServer(mux)
	t.Cleanup(backend.Close)
	// The client calls the outer proxy, which calls the inner one, which calls the server
	outer := startProxy(t, startProxy(t, backend.URL))

	// clientFrom returns a client that connects from a loopback address of its own
	clientFrom := func(address string) *http.Client {
		dialer := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(address)}}
		transport := &http.Transport{DialContext: dialer.DialContext}
		t.Cleanup(transport.CloseIdleConnections)
		return &http.Client{Transport: transport, Timeout: 10 * time.Second}
	}
	// create returns the status of a create whose X-Forwarded-For the client made up
	create := func(client *http.Client, madeUp string) int {
		t.Helper()
		body, err := json.Marshal(freePlayRequest)
		if err != nil {
			t.Fatal(err)
		}
		req, err := http.NewRequest(http.MethodPost, outer+"/api/createGame", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("X-Forwarded-For", madeUp)
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		return resp.StatusCode
	}

	first, second := clientFrom("127.0.0.2"), clientFrom("127.0.0.3")
	for i := range 10 {
		if got := create(first, fmt.Sprintf("198.51.100.%d", i)); got != http.StatusOK {
			t.Fatalf("create %d of the first client: status %d, want 200", i+1, got)
		}
	}
	if got := create(first, "198.51.100.10"); got != http.StatusTooManyRequests {
		t.Errorf("create 11 of the first client: status %d, want 429", got)
	}
	if got := create(second, "198.51.100.10"); got != http.StatusOK {
		t.Errorf("create of the second client: status %d, want 200", got)
	}
}

func limitedEvent(limit string) siemEvent {
	return siemEvent{"towerfall.client.limited", map[string]any{"limit": limit}}
}

// connectAs opens a WebSocket connection as a client.
func (lt *limitsTest) connectAs(client string) *playerClient {
	lt.t.Helper()
	ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(lt.http.URL, "http")+"/ws", http.Header{"X-Forwarded-For": {client}})
	if err != nil {
		lt.t.Fatalf("dial: %v", err)
	}
	_ = resp.Body.Close()
	lt.t.Cleanup(func() { _ = ws.Close() })
	return &playerClient{t: lt.t, ws: ws}
}

func TestRateLimit_AccessDenied(t *testing.T) {
	t.Parallel()
	lt := newLimitsTest(t)
	created := lt.mustCreate(secondClient)
	room := mustRoom(t, lt.server, created.RoomID)
	lt.take()

	ws := lt.connectAs(firstClient)
	rejoin := func(playerID, wantError string) func() {
		return func() {
			if response := ws.rejoin(room, &ConnectedPlayer{ID: playerID, Token: "wrong"}); response.Success || response.Error != wantError {
				t.Errorf("rejoin: response %+v, want error %q", response, wantError)
			}
		}
	}
	request := func(client, method, path, token string, status int, wantError string) func() {
		return func() {
			code, message := lt.do(siemRequest{method, "/api/rooms/" + room.ID + path, map[string]string{"X-Forwarded-For": client, "X-Player-Token": token}, nil})
			if code != status || message != wantError {
				t.Errorf("%s %s: status %d with error %q, want %d with %q", method, path, code, message, status, wantError)
			}
		}
	}
	const (
		missing       = "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)"
		notAuthorized = "Player token is not authorized for this room"
	)
	kinds := []func(){
		rejoin("nobody", "Player not found in room"),
		request(firstClient, "POST", "/reset", "", 401, missing),
		rejoin(created.PlayerID, "Invalid player token"),
		request(firstClient, "GET", "/state", "wrong", 403, notAuthorized),
		request(firstClient, "GET", "/stats", "wrong", 403, notAuthorized),
		request(firstClient, "DELETE", "/bots/bot", "", 401, missing),
		request(firstClient, "POST", "/players/nobody/action", "wrong", 404, "Player not found"),
	}
	for i := range 100 {
		kinds[i%len(kinds)]()
	}
	events := lt.takeEvents(t)
	if len(events) != 21 {
		t.Fatalf("%d events, want 21: %v", len(events), events)
	}
	for _, event := range events[:20] {
		if event.name != "towerfall.access.denied" {
			t.Errorf("event %v, want only denied access before the limit", event)
		}
	}
	if want := limitedEvent("access"); !reflect.DeepEqual(events[20], want) {
		t.Errorf("last event %v, want %v", events[20], want)
	}

	request(secondClient, "GET", "/state", "wrong", 403, notAuthorized)()
	lt.assertEvents(t, siemEvent{"towerfall.access.denied", map[string]any{"operation": "state", "reason": "invalid_token", "room.id": room.ID}})

	// One more after 3 s, over the same connection
	lt.clock.Advance(3 * time.Second)
	kinds[0]()
	kinds[0]()
	lt.assertEvents(t, siemEvent{"towerfall.access.denied", map[string]any{"operation": "rejoin", "reason": "player_not_found", "room.id": room.ID}})

	// The limits of joins and of denied access are apart
	assertRefused(t, lt.join(firstClient, created, "wrong"), http.StatusInternalServerError, "invalid room password")
	lt.assertEvents(t)
}

func TestRateLimit_ClientLimitedEvent(t *testing.T) {
	t.Parallel()

	tests := []struct {
		limit string
		// prepare takes the client to its limit
		prepare func(lt *limitsTest)
		// exceed goes over the limit
		exceed func(lt *limitsTest)
	}{
		{"create", func(lt *limitsTest) {
			for range 10 {
				lt.mustCreate(firstClient)
			}
			lt.closeRooms()
		}, func(lt *limitsTest) {
			lt.create(firstClient)
			lt.create(firstClient)
			lt.closeRooms()
		}},
		{"join", func(lt *limitsTest) {
			for range 20 {
				lt.join(firstClient, CreateGameHTTPResponse{RoomCode: "no-such-code"}, "x")
			}
		}, func(lt *limitsTest) {
			lt.join(firstClient, CreateGameHTTPResponse{RoomCode: "no-such-code"}, "x")
			lt.join(firstClient, CreateGameHTTPResponse{RoomCode: "no-such-code"}, "x")
		}},
		{"access", func(lt *limitsTest) {
			for range 20 {
				lt.post(firstClient, "/api/rooms/no-such-room/reset", nil)
			}
		}, func(lt *limitsTest) {
			lt.post(firstClient, "/api/rooms/no-such-room/reset", nil)
			lt.post(firstClient, "/api/rooms/no-such-room/reset", nil)
		}},
		{"open_rooms", func(lt *limitsTest) {
			for range 10 {
				lt.mustCreate(firstClient)
				lt.clock.Advance(time.Minute)
			}
		}, func(lt *limitsTest) {
			lt.create(firstClient)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.limit, func(t *testing.T) {
			t.Parallel()
			lt := newLimitsTest(t)
			tt.prepare(lt)
			// limited returns the events since the last call that say the client is limited
			limited := func() []siemEvent {
				var events []siemEvent
				for _, event := range lt.takeEvents(t) {
					if event.name == "towerfall.client.limited" {
						events = append(events, event)
					}
				}
				return events
			}
			if events := limited(); len(events) != 0 {
				t.Errorf("events %v at the limit, want none", events)
			}

			tt.exceed(lt)
			if events := limited(); !slices.EqualFunc(events, []siemEvent{limitedEvent(tt.limit)}, func(a, b siemEvent) bool { return reflect.DeepEqual(a, b) }) {
				t.Errorf("events %v when the client first goes over the limit, want one for %s", events, tt.limit)
			}
			for range 299 {
				lt.clock.Advance(time.Second)
				tt.exceed(lt)
			}
			// With the first one, 5 in 5 minutes
			events := limited()
			if len(events) != 4 {
				t.Errorf("%d events in the rest of the 5 minutes, want 4", len(events))
			}
			for _, event := range events {
				if !reflect.DeepEqual(event, limitedEvent(tt.limit)) {
					t.Errorf("event %v, want one for %s", event, tt.limit)
				}
			}
		})
	}
}

// Not parallel: it captures the log.
func TestRateLimit_NoAddresses(t *testing.T) {
	var logged bytes.Buffer
	log.SetOutput(&logged)
	defer log.SetOutput(os.Stderr)

	options, err := ClientLimitOptions("1")
	if err != nil {
		t.Fatal(err)
	}
	lt := newLimitsTest(t, options...)
	const ipv6Client = "2001:db8:a:b:c:d:e:f"
	for _, client := range []string{firstClient, ipv6Client, "203.0.113.1, " + secondClient} {
		var created CreateGameHTTPResponse
		for range 10 {
			created = lt.mustCreate(client)
		}
		assertLimited(t, lt.create(client), 60)
		lt.clock.Advance(time.Minute)
		assertStatus(t, lt.create(client), http.StatusTooManyRequests)
		for range 30 {
			lt.join(client, created, "wrong")
			lt.post(client, "/api/rooms/"+created.RoomID+"/reset", nil)
		}
		ws := lt.connectAs(client)
		ws.rejoin(&GameRoom{ID: created.RoomID}, &ConnectedPlayer{ID: "nobody"})
		ws.rejoin(&GameRoom{ID: created.RoomID}, &ConnectedPlayer{ID: created.PlayerID, Token: created.PlayerToken})
		ws.exit()
		lt.closeRooms()
	}
	records := lt.take()
	log.SetOutput(os.Stderr)

	// The last one is the address of the connection of every request that a recorder answers
	addresses := []string{firstClient, secondClient, "203.0.113.1", "2001:db8", "192.0.2.1"}
	limits := map[any]int{}
	for _, record := range records {
		attributes := recordAttributes(&record)
		if record.EventName() == "towerfall.client.limited" {
			limits[attributes["limit"]]++
		}
		dump := fmt.Sprint(record.EventName(), record.Body(), record.SeverityText(), attributes, record.InstrumentationScope(), record.Resource())
		for _, address := range addresses {
			if strings.Contains(dump, address) {
				t.Errorf("a record holds %s: %s", address, dump)
			}
		}
	}
	if want := map[any]int{"create": 3, "join": 3, "access": 3, "open_rooms": 3}; !reflect.DeepEqual(limits, want) {
		t.Errorf("client.limited events by limit %v, want %v", limits, want)
	}
	if !strings.Contains(logged.String(), "Client limits are on (RATE_LIMIT_PROXY_HOPS=1)") {
		t.Error("the log does not say that the limits are on")
	}
	for _, address := range addresses {
		if strings.Contains(logged.String(), address) {
			t.Errorf("the log holds %s:\n%s", address, logged.String())
		}
	}
}

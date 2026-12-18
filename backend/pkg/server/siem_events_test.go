package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"

	"go.opentelemetry.io/otel/attribute"
	otellog "go.opentelemetry.io/otel/log"
	sdklog "go.opentelemetry.io/otel/sdk/log"
)

// siemRecorder is an exporter that keeps the records in memory.
type siemRecorder struct {
	// onExport is called for each record, on the goroutine that emits it, unless it is nil
	onExport func(record sdklog.Record)

	mu      sync.Mutex
	records []sdklog.Record
}

func (r *siemRecorder) Export(_ context.Context, records []sdklog.Record) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, record := range records {
		if r.onExport != nil {
			r.onExport(record)
		}
		r.records = append(r.records, record.Clone())
	}
	return nil
}

func (r *siemRecorder) Shutdown(context.Context) error   { return nil }
func (r *siemRecorder) ForceFlush(context.Context) error { return nil }

// provider returns a provider that hands each record to the recorder as it is emitted.
func (r *siemRecorder) provider() *sdklog.LoggerProvider {
	return sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(r)))
}

// take returns the records since the last call.
func (r *siemRecorder) take() []sdklog.Record {
	r.mu.Lock()
	defer r.mu.Unlock()
	records := r.records
	r.records = nil
	return records
}

// siemEvent is the name and the attributes of a SIEM event.
type siemEvent struct {
	name       string
	attributes map[string]any
}

func recordAttributes(record *sdklog.Record) map[string]any {
	attributes := map[string]any{}
	record.WalkAttributes(func(kv attribute.KeyValue) bool {
		attributes[string(kv.Key)] = kv.Value.AsInterface()
		return true
	})
	return attributes
}

// takeEvents returns the events since the last call, after checking what every record has in
// common.
func (r *siemRecorder) takeEvents(t *testing.T) []siemEvent {
	t.Helper()
	var events []siemEvent
	for _, record := range r.take() {
		name := record.EventName()
		if body := record.Body().AsString(); body != name {
			t.Errorf("%s has body %q, want its name", name, body)
		}
		if age := time.Since(record.Timestamp()); age < 0 || age > time.Minute {
			t.Errorf("%s has time %v, want the wall-clock time", name, record.Timestamp())
		}
		severity := otellog.SeverityInfo
		if name == "towerfall.access.denied" || name == "towerfall.client.limited" {
			severity = otellog.SeverityWarn
		}
		if record.Severity() != severity || record.SeverityText() != severity.String() {
			t.Errorf("%s has severity %v (%q), want %v", name, record.Severity(), record.SeverityText(), severity)
		}
		events = append(events, siemEvent{name: name, attributes: recordAttributes(&record)})
	}
	return events
}

// assertEvents checks the events since the last call.
func (r *siemRecorder) assertEvents(t *testing.T, want ...siemEvent) {
	t.Helper()
	if got := r.takeEvents(t); !reflect.DeepEqual(got, want) {
		t.Errorf("events:\n got %v\nwant %v", got, want)
	}
}

// siemTest is a server that records its SIEM events, behind an HTTP server.
type siemTest struct {
	*siemRecorder
	t      *testing.T
	server *Server
	http   *httptest.Server
}

// newSIEMTest enables the training step API, unless opts disable it.
func newSIEMTest(t *testing.T, opts ...ServerOption) *siemTest {
	t.Helper()
	recorder := &siemRecorder{}
	s := NewServer(append([]ServerOption{WithTrainingStepAPI(true), WithLoggerProvider(recorder.provider())}, opts...)...)
	mux := http.NewServeMux()
	s.RegisterRoutes(mux)
	httpServer := httptest.NewServer(mux)
	t.Cleanup(httpServer.Close)
	recorder.assertEvents(t, siemEvent{"towerfall.server.started", map[string]any{}})
	return &siemTest{siemRecorder: recorder, t: t, server: s, http: httpServer}
}

// createKeepingEvents creates a room through the API.
func (st *siemTest) createKeepingEvents(req CreateGameHTTPRequest) (CreateGameHTTPResponse, *GameRoom) {
	st.t.Helper()
	rr := doJSON(st.t, st.server.HandleCreateGame, http.MethodPost, "/api/createGame", req, nil)
	var created CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil || !created.Success {
		st.t.Fatalf("create: status %d, body %s", rr.Code, rr.Body.String())
	}
	room := mustRoom(st.t, st.server, created.RoomID)
	st.t.Cleanup(func() { st.server.roomManager.RemoveGameRoom(room.ID) })
	return created, room
}

// create is createKeepingEvents, but drops the events.
func (st *siemTest) create(req CreateGameHTTPRequest) (CreateGameHTTPResponse, *GameRoom) {
	st.t.Helper()
	created, room := st.createKeepingEvents(req)
	st.take()
	return created, room
}

func (st *siemTest) connect(room *GameRoom, playerID, token string) *playerClient {
	st.t.Helper()
	return connectPlayer(st.t, st.http.URL+"/ws", room, &ConnectedPlayer{ID: playerID, Token: token})
}

// exit leaves the room and waits for the reply.
func (c *playerClient) exit() {
	c.t.Helper()
	c.send("ExitGame", types.ExitGameRequest{})
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for ExitGameResponse: %v", err)
		}
		if msg.Type == "ExitGameResponse" {
			return
		}
	}
}

var freePlayRequest = CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default"}

func TestSIEMEvents_RoomAndPlayers(t *testing.T) {
	t.Parallel()

	creates := []struct {
		name, mode string
		req        CreateGameHTTPRequest
	}{
		{"free play", "free_play", CreateGameHTTPRequest{MapType: "default"}},
		{"match", "match", CreateGameHTTPRequest{MapType: "keep", RoundsToWin: 2}},
		{"training", "training", CreateGameHTTPRequest{MapType: "default", TrainingMode: true, TickMultiplier: 20}},
		{"stepped training", "training", CreateGameHTTPRequest{MapType: "default", TrainingMode: true, Stepped: true}},
	}
	for _, tt := range creates {
		t.Run("create "+tt.name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			tt.req.PlayerName, tt.req.RoomName = "first", "room"
			// Nobody can act on a room that cannot be found, so no other event of it comes first
			st.onExport = func(record sdklog.Record) {
				roomID, _ := recordAttributes(&record)["room.id"].(string)
				// Without roomLock, which the create holds here
				if _, exists := st.server.roomManager.gameRooms[roomID]; exists {
					t.Errorf("%s came after the room could be found", record.EventName())
				}
			}
			created, _ := st.createKeepingEvents(tt.req)
			st.assertEvents(t,
				siemEvent{"towerfall.room.created", map[string]any{"room.id": created.RoomID, "room.mode": tt.mode, "room.map": tt.req.MapType}},
				siemEvent{"towerfall.player.joined", map[string]any{"room.id": created.RoomID, "room.mode": tt.mode, "player.id": created.PlayerID, "role": "player"}},
			)
		})
	}

	t.Run("failed creates", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		st.server.roomManager.steppedRooms = MaxSteppedRooms
		for name, tt := range map[string]struct {
			req    CreateGameHTTPRequest
			status int
		}{
			"no names":               {CreateGameHTTPRequest{MapType: "default"}, http.StatusBadRequest},
			"unknown map":            {CreateGameHTTPRequest{PlayerName: "p", RoomName: "r", MapType: "nowhere"}, http.StatusBadRequest},
			"too many stepped rooms": {CreateGameHTTPRequest{PlayerName: "p", RoomName: "r", MapType: "default", TrainingMode: true, Stepped: true}, http.StatusTooManyRequests},
		} {
			rr := doJSON(t, st.server.HandleCreateGame, http.MethodPost, "/api/createGame", tt.req, nil)
			if rr.Code != tt.status {
				t.Errorf("%s: status %d, want %d", name, rr.Code, tt.status)
			}
			st.assertEvents(t)
		}
	})

	for role, spectator := range map[string]bool{"player": false, "spectator": true} {
		t.Run("join, rejoin and exit as "+role, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(freePlayRequest)

			joined := joinRoom(t, st.server, created, "second", spectator)
			st.assertEvents(t, siemEvent{"towerfall.player.joined", map[string]any{
				"room.id": room.ID, "room.mode": "free_play", "player.id": joined.PlayerID, "role": role,
			}})

			client := st.connect(room, joined.PlayerID, joined.PlayerToken)
			client.rejoin(room, &ConnectedPlayer{ID: joined.PlayerID, Token: joined.PlayerToken})
			st.assertEvents(t)

			client.exit()
			st.assertEvents(t, siemEvent{"towerfall.player.left", map[string]any{
				"room.id": room.ID, "room.mode": "free_play", "player.id": joined.PlayerID,
			}})

			// Another connection of the player can remove it again
			room.RemovePlayer(joined.PlayerID)
			st.assertEvents(t)
		})
	}

	t.Run("connection moves to another player", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		created, room := st.create(freePlayRequest)
		other, otherRoom := st.create(freePlayRequest)

		client := st.connect(room, created.PlayerID, created.PlayerToken)
		client.rejoin(otherRoom, &ConnectedPlayer{ID: other.PlayerID, Token: other.PlayerToken})
		st.assertEvents(t, siemEvent{"towerfall.player.left", map[string]any{
			"room.id": room.ID, "room.mode": "free_play", "player.id": created.PlayerID,
		}})
	})

	t.Run("cleanup", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		_, inactive := st.create(freePlayRequest)
		_, empty := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 1})
		st.create(freePlayRequest) // Stays
		for _, playerID := range empty.ObjectManager.GetPlayerIDs() {
			empty.RemovePlayer(playerID)
		}
		st.take()
		removed := func(room *GameRoom, mode, reason string) siemEvent {
			return siemEvent{"towerfall.room.removed", map[string]any{"room.id": room.ID, "room.mode": mode, "reason": reason}}
		}

		st.server.cleanupInactiveRooms()
		st.assertEvents(t, removed(empty, "match", "empty"))

		st.server.serverLock.Lock()
		st.server.lastActivity[inactive.ID] = time.Now().Add(-ROOM_INACTIVE_TIMEOUT - time.Minute)
		st.server.serverLock.Unlock()
		st.server.cleanupInactiveRooms()
		st.assertEvents(t, removed(inactive, "free_play", "inactive"))

		st.server.cleanupInactiveRooms()
		st.assertEvents(t)
	})

	t.Run("close of a stepped room", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		created, room := st.create(CreateGameHTTPRequest{MapType: "default", PlayerName: "first", RoomName: "room", TrainingMode: true, Stepped: true})
		mustStep(t, st.server, 1, TrainingStepRoomRequest{RoomID: room.ID, PlayerToken: created.PlayerToken, Close: true})
		st.assertEvents(t, siemEvent{"towerfall.room.removed", map[string]any{"room.id": room.ID, "room.mode": "training", "reason": "closed"}})
	})
}

func TestSIEMEvents_Deaths(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		training *TrainingOptions
		options  []RoomOption
		// mode is the room mode the events have, and empty if there are none
		mode string
	}{
		{name: "free play", mode: "free_play"},
		{name: "match", options: []RoomOption{WithRounds(3)}, mode: "match"},
		{name: "training", training: &TrainingOptions{Enabled: true}},
	}
	for _, tt := range tests {
		newRoom := func(t *testing.T) (*siemRecorder, *matchTest) {
			t.Helper()
			recorder := &siemRecorder{}
			room, clock := newManualClockRoom(t, tt.training, append(tt.options, withSIEMEvents(newSIEMEvents(recorder.provider())))...)
			m := &matchTest{t: t, room: room, clock: clock}
			m.tick(0)
			recorder.assertEvents(t)
			return recorder, m
		}
		// assertDeath checks that the only event is a death of playerID, or that there is none
		assertDeath := func(t *testing.T, recorder *siemRecorder, playerID string, attributes map[string]any) {
			t.Helper()
			if tt.mode == "" {
				recorder.assertEvents(t)
				return
			}
			attributes["room.id"], attributes["room.mode"], attributes["player.id"] = "room-id", tt.mode, playerID
			recorder.assertEvents(t, siemEvent{"towerfall.player.died", attributes})
		}

		t.Run(tt.name+", killed by an opponent", func(t *testing.T) {
			t.Parallel()
			recorder, m := newRoom(t)
			m.shoot("killer", "victim")
			m.tick(0)
			assertStats(t, m.room, "victim", PlayerStats{Deaths: 1})
			assertDeath(t, recorder, "victim", map[string]any{"cause": "opponent", "killer.id": "killer"})
		})

		t.Run(tt.name+", in the blast of its own bomb arrow", func(t *testing.T) {
			t.Parallel()
			recorder, m := newRoom(t)
			placePlayer(m.room, roomPlayer(t, m.room, "killer"), openX-50, 520)
			placePlayer(m.room, roomPlayer(t, m.room, "victim"), openX-300, 520)
			dropBombArrow(t, m.room)
			tickUpdate(t, m.room, m.clock)
			assertStats(t, m.room, "killer", PlayerStats{Deaths: 1, SelfKills: 1})
			assertDeath(t, recorder, "killer", map[string]any{"cause": "other"})
		})
	}

	t.Run("more than a room may send", func(t *testing.T) {
		t.Parallel()
		recorder := &siemRecorder{}
		room, clock := newManualClockRoom(t, nil, withSIEMEvents(newSIEMEvents(recorder.provider())))
		m := &matchTest{t: t, room: room, clock: clock}
		// deaths kills the victim n times, 250 ms apart, and returns how many events that sends
		deaths := func(n int) int {
			t.Helper()
			for range n {
				clock.Advance(250 * time.Millisecond)
				m.kill("killer", "victim")
				// Brings the victim back, and keeps the stats
				room.restartPlayers()
			}
			events := recorder.takeEvents(t)
			for _, event := range events {
				if event.name != "towerfall.player.died" {
					t.Errorf("event %v, want only deaths", event)
				}
			}
			return len(events)
		}

		// The last one is 49.75 s after the first
		if got := deaths(200); got != 120 {
			t.Errorf("200 deaths sent %d events, want 120", got)
		}
		assertStats(t, room, "victim", PlayerStats{Deaths: 200})
		assertStats(t, room, "killer", PlayerStats{Kills: 200})

		// A reset does not start the minute over
		room.Reset()
		if got := deaths(40); got != 0 {
			t.Errorf("40 deaths within the same minute sent %d events, want 0", got)
		}
		// The minute after the first has passed, so each death may follow one of the first
		if got := deaths(200); got != 120 {
			t.Errorf("200 deaths after the first minute sent %d events, want 120", got)
		}
	})
}

func TestSIEMEvents_MatchWon(t *testing.T) {
	t.Parallel()

	newMatch := func(t *testing.T) (*siemRecorder, *matchTest) {
		t.Helper()
		recorder := &siemRecorder{}
		room, clock := newManualClockRoom(t, nil, WithRounds(2), withSIEMEvents(newSIEMEvents(recorder.provider())))
		m := &matchTest{t: t, room: room, clock: clock}
		m.tick(0)
		m.playRound(1)
		return recorder, m
	}
	// assertWon checks that the events since the last call have one won match, or none
	assertWon := func(t *testing.T, recorder *siemRecorder, want ...siemEvent) {
		t.Helper()
		var won []siemEvent
		for _, event := range recorder.takeEvents(t) {
			if event.name == "towerfall.match.won" {
				won = append(won, event)
			}
		}
		if !reflect.DeepEqual(won, want) {
			t.Errorf("won matches:\n got %v\nwant %v", won, want)
		}
	}
	wonBy := func(playerID string, rounds int64) siemEvent {
		return siemEvent{"towerfall.match.won", map[string]any{"room.id": "room-id", "player.id": playerID, "rounds": rounds}}
	}

	t.Run("last round won", func(t *testing.T) {
		t.Parallel()
		recorder, m := newMatch(t)
		m.kill("killer", "victim")
		assertWon(t, recorder)
		m.tick(roundOverTime)
		m.playRound(2)
		m.kill("killer", "victim")
		assertWon(t, recorder, wonBy("killer", 2))
		// Neither a later tick nor a leave wins it again
		m.tick(testTickInterval)
		m.room.RemovePlayer("victim")
		m.tick(testTickInterval)
		assertWon(t, recorder)
	})

	t.Run("other player leaves", func(t *testing.T) {
		t.Parallel()
		recorder, m := newMatch(t)
		m.room.RemovePlayer("killer")
		assertWon(t, recorder, wonBy("victim", 1))
		m.tick(testTickInterval)
		assertWon(t, recorder)
	})

	// With teams the killer and the third play the victim and the fourth
	newTeamMatch := func(t *testing.T) (*siemRecorder, *matchTest) {
		t.Helper()
		recorder := &siemRecorder{}
		room, clock := newManualClockRoom(t, nil, WithRounds(2), WithTeams(), withSIEMEvents(newSIEMEvents(recorder.provider())))
		m := &matchTest{t: t, room: room, clock: clock}
		m.join("third")
		m.join("fourth")
		m.tick(0)
		m.playRound(1)
		return recorder, m
	}
	wonByTeam := func(playerID string, team, rounds int64) siemEvent {
		return siemEvent{"towerfall.match.won", map[string]any{"room.id": "room-id", "player.id": playerID, "rounds": rounds, "team": team}}
	}

	t.Run("last round won by a team", func(t *testing.T) {
		t.Parallel()
		recorder, m := newTeamMatch(t)
		for round := 1; round <= 2; round++ {
			if round > 1 {
				m.tick(roundOverTime)
				m.playRound(round)
			}
			// The third, who joined after the killer, takes both kills
			m.kill("third", "victim")
			m.kill("third", "fourth")
		}
		assertWon(t, recorder, wonByTeam("killer", game_objects.Team1, 2))
		m.tick(testTickInterval)
		m.room.RemovePlayer("victim")
		assertWon(t, recorder)
	})

	t.Run("won by the team that joined second", func(t *testing.T) {
		t.Parallel()
		recorder, m := newTeamMatch(t)
		m.room.RemovePlayer("killer")
		assertWon(t, recorder)
		m.room.RemovePlayer("third")
		assertWon(t, recorder, wonByTeam("victim", game_objects.Team2, 1))
		m.tick(testTickInterval)
		assertWon(t, recorder)
	})
}

// siemRequest is a request for the room of a siemTest, by someone who may not make it.
type siemRequest struct {
	method, path string
	header       map[string]string
	body         any
}

func (st *siemTest) do(req siemRequest) (int, string) {
	st.t.Helper()
	rr := doJSON(st.t, st.http.Config.Handler.ServeHTTP, req.method, req.path, req.body, req.header)
	var response struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		st.t.Fatalf("%s %s: status %d, body %s", req.method, req.path, rr.Code, rr.Body.String())
	}
	return rr.Code, response.Error
}

func TestSIEMEvents_AccessDenied(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	st.take()

	const (
		missingWithQuery = "Player token is required (provide via playerToken query param, X-Player-Token header, or Authorization: Bearer header)"
		missing          = "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)"
		notAuthorized    = "Player token is not authorized for this room"
	)
	denied := func(operation, reason string, roomID ...string) siemEvent {
		attributes := map[string]any{"operation": operation, "reason": reason}
		if len(roomID) > 0 {
			attributes["room.id"] = roomID[0]
		}
		return siemEvent{"towerfall.access.denied", attributes}
	}
	wrongToken := map[string]string{"X-Player-Token": "wrong"}
	token := map[string]string{"X-Player-Token": created.PlayerToken}
	notGameMaster := map[string]string{"X-Player-Token": second.PlayerToken}
	inRoom, noRoom := "/api/rooms/"+room.ID, "/api/rooms/no-such-room"
	action := "/players/" + created.PlayerID + "/action"
	join := func(code, password string) JoinGameHTTPRequest {
		return JoinGameHTTPRequest{PlayerName: "p", RoomCode: code, RoomPassword: password}
	}

	tests := []struct {
		name   string
		req    siemRequest
		status int
		err    string
		want   []siemEvent
	}{
		{"join unknown room", siemRequest{"POST", "/api/joinGame", nil, join("no-such-code", "x")}, 404, "Room not found", []siemEvent{denied("join", "room_not_found")}},
		{"join with wrong password", siemRequest{"POST", "/api/joinGame", nil, join(room.RoomCode, "wrong")}, 500, "invalid room password", []siemEvent{denied("join", "wrong_password", room.ID)}},
		{"state without token", siemRequest{"GET", inRoom + "/state", nil, nil}, 401, missingWithQuery, []siemEvent{denied("state", "missing_token", room.ID)}},
		{"state with empty token", siemRequest{"GET", inRoom + "/state?playerToken=", map[string]string{"Authorization": "Bearer "}, nil}, 401, missingWithQuery, []siemEvent{denied("state", "missing_token", room.ID)}},
		{"state with wrong token", siemRequest{"GET", inRoom + "/state", wrongToken, nil}, 403, notAuthorized, []siemEvent{denied("state", "invalid_token", room.ID)}},
		{"stats without token", siemRequest{"GET", inRoom + "/stats", nil, nil}, 401, missingWithQuery, []siemEvent{denied("stats", "missing_token", room.ID)}},
		{"stats with wrong token", siemRequest{"GET", inRoom + "/stats?playerToken=wrong", nil, nil}, 403, notAuthorized, []siemEvent{denied("stats", "invalid_token", room.ID)}},
		{"reset without token", siemRequest{"POST", inRoom + "/reset", nil, nil}, 401, missing, []siemEvent{denied("reset", "missing_token", room.ID)}},
		{"reset with wrong token", siemRequest{"POST", inRoom + "/reset", wrongToken, nil}, 403, notAuthorized, []siemEvent{denied("reset", "invalid_token", room.ID)}},
		{"reset with wrong password", siemRequest{"POST", inRoom + "/reset", token, ResetGameHTTPRequest{RoomPassword: "wrong"}}, 401, "Invalid room password", []siemEvent{denied("reset", "wrong_password", room.ID)}},
		{"action without token", siemRequest{"POST", inRoom + action, nil, nil}, 401, missing, []siemEvent{denied("action", "missing_token", room.ID)}},
		{"action of unknown player", siemRequest{"POST", inRoom + "/players/nobody/action", token, nil}, 404, "Player not found", []siemEvent{denied("action", "player_not_found", room.ID)}},
		{"action with wrong token", siemRequest{"POST", inRoom + action, wrongToken, nil}, 401, "Invalid player token", []siemEvent{denied("action", "invalid_token", room.ID)}},
		{"add bot without token", siemRequest{"POST", inRoom + "/bots", nil, nil}, 401, missing, []siemEvent{denied("add_bot", "missing_token", room.ID)}},
		{"add bot with wrong token", siemRequest{"POST", inRoom + "/bots", wrongToken, nil}, 403, notAuthorized, []siemEvent{denied("add_bot", "invalid_token", room.ID)}},
		{"remove bot without token", siemRequest{"DELETE", inRoom + "/bots/bot", nil, nil}, 401, missing, []siemEvent{denied("remove_bot", "missing_token", room.ID)}},
		{"remove bot with wrong token", siemRequest{"DELETE", inRoom + "/bots/bot", wrongToken, nil}, 403, notAuthorized, []siemEvent{denied("remove_bot", "invalid_token", room.ID)}},
		{"list bots without token", siemRequest{"GET", inRoom + "/bots", nil, nil}, 401, missing, []siemEvent{denied("list_bots", "missing_token", room.ID)}},
		{"list bots with wrong token", siemRequest{"GET", inRoom + "/bots", wrongToken, nil}, 403, notAuthorized, []siemEvent{denied("list_bots", "invalid_token", room.ID)}},
		{"add bot not as game master", siemRequest{"POST", inRoom + "/bots", notGameMaster, nil}, 403, notGameMasterMessage, []siemEvent{denied("add_bot", "not_game_master", room.ID)}},
		{"remove bot not as game master", siemRequest{"DELETE", inRoom + "/bots/bot", notGameMaster, nil}, 403, notGameMasterMessage, []siemEvent{denied("remove_bot", "not_game_master", room.ID)}},

		{"state of missing room without token", siemRequest{"GET", noRoom + "/state", nil, nil}, 401, missingWithQuery, []siemEvent{denied("state", "missing_token")}},

		// Clients make these after their room has expired
		{"state of missing room", siemRequest{"GET", noRoom + "/state", token, nil}, 404, "Room not found", nil},
		{"stats of missing room", siemRequest{"GET", noRoom + "/stats", token, nil}, 404, "Room not found", nil},
		{"reset of missing room", siemRequest{"POST", noRoom + "/reset", token, nil}, 404, "Room not found", nil},
		{"action in missing room", siemRequest{"POST", noRoom + action, token, nil}, 404, "Room not found", nil},
		{"add bot to missing room", siemRequest{"POST", noRoom + "/bots", token, nil}, 404, "Room not found", nil},
		{"remove bot from missing room", siemRequest{"DELETE", noRoom + "/bots/bot", token, nil}, 404, "Room not found", nil},
		{"list bots of missing room", siemRequest{"GET", noRoom + "/bots", token, nil}, 404, "Room not found", nil},

		{"invalid join", siemRequest{"POST", "/api/joinGame", nil, join(room.RoomCode, "")}, 400, "PlayerName, RoomCode, and RoomPassword are required", nil},
		{"allowed state", siemRequest{"GET", inRoom + "/state", token, nil}, 200, "", nil},
		{"training step with wrong token", siemRequest{"POST", "/api/training/step", nil, TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{{RoomID: room.ID, PlayerToken: "wrong"}}}}, 200, "", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			status, message := st.do(tt.req)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			st.assertEvents(t, tt.want...)
		})
	}

	rejoins := []struct {
		name, roomID, playerID, token string
		err                           string
		want                          []siemEvent
	}{
		{"rejoin of unknown player", room.ID, "nobody", created.PlayerToken, "Player not found in room", []siemEvent{denied("rejoin", "player_not_found", room.ID)}},
		{"rejoin without token", room.ID, created.PlayerID, "", "Invalid player token", []siemEvent{denied("rejoin", "missing_token", room.ID)}},
		{"rejoin with wrong token", room.ID, created.PlayerID, "wrong", "Invalid player token", []siemEvent{denied("rejoin", "invalid_token", room.ID)}},
		{"rejoin to missing room", "no-such-room", created.PlayerID, created.PlayerToken, "Room not found", nil},
	}
	for _, tt := range rejoins {
		t.Run(tt.name, func(t *testing.T) {
			// Opens the connection with a rejoin that reports nothing
			client := st.connect(&GameRoom{ID: "no-such-room"}, "", "")
			response := client.rejoin(&GameRoom{ID: tt.roomID}, &ConnectedPlayer{ID: tt.playerID, Token: tt.token})
			if response.Success || response.Error != tt.err {
				t.Errorf("response %+v, want error %q", response, tt.err)
			}
			st.assertEvents(t, tt.want...)
		})
	}
}

func TestSIEMEvents_NoSecretsOrNames(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)

	req := CreateGameHTTPRequest{PlayerName: "SECRET-creator", RoomName: "SECRET-room", MapType: "default"}
	created, room := st.createKeepingEvents(req)
	joined := joinRoom(t, st.server, created, "SECRET-joiner", false)
	client := st.connect(room, joined.PlayerID, joined.PlayerToken)

	header := map[string]string{"X-Player-Token": "SECRET-token"}
	valid := map[string]string{"X-Player-Token": created.PlayerToken}
	for _, roomID := range []string{room.ID, "SECRET-room-id"} {
		for _, headers := range []map[string]string{nil, header, valid} {
			for _, r := range []siemRequest{
				{"GET", "/state", headers, nil},
				{"GET", "/stats", headers, nil},
				{"POST", "/reset", headers, ResetGameHTTPRequest{RoomPassword: "SECRET-password"}},
				{"POST", "/players/SECRET-player/action", headers, nil},
				{"POST", "/players/" + created.PlayerID + "/action", headers, types.BotActionRequest{}},
				// No valid token, so that nothing calls the Bot Service
				{"POST", "/bots", header, AddBotRequest{PlayerName: "SECRET-bot"}},
				{"DELETE", "/bots/SECRET-bot", header, nil},
			} {
				r.path = "/api/rooms/" + roomID + r.path
				st.do(r)
			}
		}
	}
	st.do(siemRequest{"POST", "/api/joinGame", nil, JoinGameHTTPRequest{PlayerName: "SECRET-p", RoomCode: "SECRET-code", RoomPassword: "SECRET-password"}})
	st.do(siemRequest{"POST", "/api/joinGame", nil, JoinGameHTTPRequest{PlayerName: "SECRET-p", RoomCode: room.RoomCode, RoomPassword: "SECRET-password"}})
	st.connect(room, "SECRET-player", "SECRET-token")
	st.connect(room, created.PlayerID, "SECRET-token")
	client.exit()

	records := st.take()
	seen := map[string]int{}
	for _, record := range records {
		seen[record.EventName()]++
		scope := record.InstrumentationScope()
		dump := fmt.Sprint(record.EventName(), record.Body(), record.SeverityText(), recordAttributes(&record), scope, record.Resource())
		for _, secret := range []string{"SECRET", created.PlayerToken, joined.PlayerToken} {
			if strings.Contains(strings.ToUpper(dump), strings.ToUpper(secret)) {
				t.Errorf("a record holds %q: %s", secret, dump)
			}
		}
		// Too short to search for in text with random IDs
		for key, value := range recordAttributes(&record) {
			if value == room.RoomCode || value == room.Password {
				t.Errorf("%s of %s is the room code or password", key, record.EventName())
			}
		}
	}
	for name, want := range map[string]int{"towerfall.room.created": 1, "towerfall.player.joined": 2, "towerfall.player.left": 1} {
		if seen[name] != want {
			t.Errorf("%d %s events, want %d", seen[name], name, want)
		}
	}
	if seen["towerfall.access.denied"] < 20 {
		t.Errorf("only %d denied requests, so the test covers too little", seen["towerfall.access.denied"])
	}
}

func TestSIEMEvents_NoProvider_SendsNothing(t *testing.T) {
	t.Parallel()
	for name, options := range map[string][]ServerOption{"no option": nil, "nil provider": {WithLoggerProvider(nil)}} {
		s := NewServer(options...)
		if s.siem.logger != nil {
			t.Errorf("%s: the server has a logger", name)
		}
		// Every kind of event goes through emit
		s.siem.accessDenied(deniedJoin, deniedRoomNotFound, nil)
	}
}

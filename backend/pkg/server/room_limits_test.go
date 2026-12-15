package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
)

// fillRoom joins players and spectators through the API until the room is full, and returns
// them.
func fillRoom(t *testing.T, s *Server, created CreateGameHTTPResponse) []JoinGameHTTPResponse {
	t.Helper()
	room := mustRoom(t, s, created.RoomID)
	var joined []JoinGameHTTPResponse
	for i := room.GetNumberOfConnectedPlayers(); i < MaxRoomPlayers; i++ {
		joined = append(joined, joinRoom(t, s, created, fmt.Sprintf("player-%d", i), i%4 == 0))
	}
	return joined
}

// assertRefused checks the status and the error of a response that refuses a request.
func assertRefused(t *testing.T, rr *httptest.ResponseRecorder, status int, message string) {
	t.Helper()
	var response struct {
		Success *bool  `json:"success"`
		Error   string `json:"error"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		t.Fatalf("decoding the response: %v", err)
	}
	if rr.Code != status || response.Success == nil || *response.Success || response.Error != message {
		t.Errorf("status %d, body %s, want status %d, success false and error %q", rr.Code, rr.Body.String(), status, message)
	}
}

func TestHandleJoinGame_RoomFull(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	joined := fillRoom(t, st.server, created)
	st.take()

	join := func(password string, spectator bool) *httptest.ResponseRecorder {
		return doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
			PlayerName: "late", RoomCode: created.RoomCode, RoomPassword: password, IsSpectator: spectator,
		}, nil)
	}
	// Who and what is in the room, by ID
	contents := func() map[string][]string {
		ids := map[string][]string{}
		for _, object := range room.ObjectManager.GetAllObjects() {
			ids["objects"] = append(ids["objects"], object.GetID())
		}
		room.LockObject.Lock()
		defer room.LockObject.Unlock()
		for id := range room.Players {
			ids["players"] = append(ids["players"], id)
		}
		for id := range room.PlayerStats {
			ids["stats"] = append(ids["stats"], id)
		}
		for _, list := range ids {
			slices.Sort(list)
		}
		return ids
	}
	before := contents()

	for _, spectator := range []bool{false, true} {
		assertRefused(t, join(created.RoomPassword, spectator), http.StatusConflict, "Room is full")
	}
	st.assertEvents(t)
	if after := contents(); !reflect.DeepEqual(after, before) {
		t.Errorf("the refused joins changed the room from %v to %v", before, after)
	}

	assertRefused(t, join("wrong", false), http.StatusInternalServerError, "invalid room password")
	st.assertEvents(t, siemEvent{"towerfall.access.denied", map[string]any{
		"operation": "join", "reason": "wrong_password", "room.id": room.ID,
	}})

	member := &ConnectedPlayer{ID: joined[0].PlayerID, Token: joined[0].PlayerToken}
	client := st.connect(room, member.ID, member.Token)
	if response := client.rejoin(room, member); !response.Success {
		t.Errorf("rejoin to the full room: %+v, want success", response)
	}

	client.exit()
	joinRoom(t, st.server, created, "next", false)
	assertRefused(t, join(created.RoomPassword, false), http.StatusConflict, "Room is full")
}

func TestHandleJoinGame_RoomFull_Concurrent(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)

	var succeeded, refused atomic.Int32
	runConcurrently(40, func(i int) {
		rr := doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
			PlayerName: "player", RoomCode: created.RoomCode, RoomPassword: created.RoomPassword, IsSpectator: i%4 == 0,
		}, nil)
		switch rr.Code {
		case http.StatusOK:
			succeeded.Add(1)
		case http.StatusConflict:
			refused.Add(1)
		}
	})
	if succeeded.Load() != 15 || refused.Load() != 25 {
		t.Errorf("%d joins succeeded and %d were refused, want 15 and 25", succeeded.Load(), refused.Load())
	}
	if got := room.GetNumberOfConnectedPlayers(); got != 16 {
		t.Errorf("the room holds %d, want 16", got)
	}
}

func TestHandleAddBot_RoomFull(t *testing.T) {
	var spawns atomic.Int32
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		spawns.Add(1)
		writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
	}))
	defer botService.Close()
	t.Setenv("BOT_SERVICE_URL", botService.URL)

	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	joined := fillRoom(t, st.server, created)
	addBot := func() *httptest.ResponseRecorder {
		return doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+room.ID+"/bots",
			AddBotRequest{BotType: "rule_based"}, map[string]string{"X-Player-Token": created.PlayerToken})
	}

	assertRefused(t, addBot(), http.StatusConflict, "Room is full")
	if got := spawns.Load(); got != 0 {
		t.Errorf("the bot service got %d requests for a full room, want none", got)
	}

	room.RemovePlayer(joined[0].PlayerID)
	if rr := addBot(); rr.Code != http.StatusOK || spawns.Load() != 1 {
		t.Errorf("after one left: status %d and %d requests to the bot service, want 200 and 1", rr.Code, spawns.Load())
	}
}

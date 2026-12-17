package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

// addBotAs asks for a bot as a client behind one proxy, with the token of the room's creator.
func (lt *limitsTest) addBotAs(client string, created CreateGameHTTPResponse) *httptest.ResponseRecorder {
	lt.t.Helper()
	return doJSON(lt.t, lt.http.Config.Handler.ServeHTTP, http.MethodPost, "/api/rooms/"+created.RoomID+"/bots",
		AddBotRequest{BotType: "rule_based"}, map[string]string{"X-Forwarded-For": client, "X-Player-Token": created.PlayerToken})
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleAddBot_Refused_PassesReason(t *testing.T) {
	tests := []struct {
		name       string
		status     int
		body       string
		retryAfter string
		wantStatus int
		wantError  string
	}{
		{"wrong room code", 404, `{"success": false, "bot_id": null, "error": "Room not found"}`, "", 404, "Room not found"},
		{"limit of the service", 409, `{"success": false, "error": "This game has the most bots it can have"}`, "", 409, "This game has the most bots it can have"},
		{"join over the client's limit", 429, `{"success": false, "error": "Too many requests, try again later"}`, "3", 429, "Too many requests, try again later"},
		{"too slow", 504, `{"success": false, "error": "The game server did not answer"}`, "", 504, "The game server did not answer"},
		{"invalid for FastAPI", 422, `{"detail": [{"msg": "secret detail"}]}`, "", 422, "Bot Service error (status 422)"},
		{"empty error", 500, `{"success": false, "error": ""}`, "", 500, "Bot Service error (status 500)"},
		{"error is no text", 500, `{"success": false, "error": {"a": 1}}`, "", 500, "Bot Service error (status 500)"},
		{"no object", 500, `["secret detail"]`, "", 500, "Bot Service error (status 500)"},
		{"no JSON", 500, `Internal Server Error`, "", 502, "Failed to parse Bot Service response"},
		{"empty", 503, ``, "", 502, "Failed to parse Bot Service response"},
		{"success without JSON", 200, `<html>`, "", 502, "Failed to parse Bot Service response"},
		{"200 without success", 200, `{"success": false, "error": "no"}`, "", 502, "no"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if tt.retryAfter != "" {
					w.Header().Set("Retry-After", tt.retryAfter)
				}
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, tt.body)
			}))
			defer botService.Close()
			t.Setenv("BOT_SERVICE_URL", botService.URL)
			st := newSIEMTest(t)
			created, room := st.create(freePlayRequest)
			before := makeInactive(st.server, room)

			rr := doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+created.RoomID+"/bots",
				AddBotRequest{BotType: "rule_based"}, map[string]string{"X-Player-Token": created.PlayerToken})
			assertRefused(t, rr, tt.wantStatus, tt.wantError)
			if got := rr.Header().Get("Retry-After"); got != tt.retryAfter {
				t.Errorf("Retry-After is %q, want %q", got, tt.retryAfter)
			}
			if got := lastActivityOf(st.server, room); !got.Equal(before) {
				t.Error("a bot that was not added counts as activity of the room")
			}
		})
	}
}

// Adding and removing a bot is activity of the room, though what the bot does is not. Not
// parallel: it sets BOT_SERVICE_URL.
func TestHandleAddBot_AddAndRemove_AreActivity(t *testing.T) {
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
	}))
	defer botService.Close()
	t.Setenv("BOT_SERVICE_URL", botService.URL)
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	token := map[string]string{"X-Player-Token": created.PlayerToken}

	before := makeInactive(st.server, room)
	assertStatus(t, doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+room.ID+"/bots", AddBotRequest{BotType: "rule_based"}, token), http.StatusOK)
	if !lastActivityOf(st.server, room).After(before) {
		t.Error("adding a bot is no activity of the room")
	}
	before = makeInactive(st.server, room)
	assertStatus(t, doJSON(t, st.server.HandleRemoveBot, http.MethodDelete, "/api/rooms/"+room.ID+"/bots/bot", nil, token), http.StatusOK)
	if !lastActivityOf(st.server, room).After(before) {
		t.Error("removing a bot is no activity of the room")
	}
}

// The fake Bot Service does what the real one does: it joins the room with the
// X-Forwarded-For it got. So each client has its own joins for its bots. Not parallel: it sets
// BOT_SERVICE_URL.
func TestHandleAddBot_SendsClient(t *testing.T) {
	var lt *limitsTest
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var spawn botServiceSpawnRequest
		if err := json.NewDecoder(r.Body).Decode(&spawn); err != nil {
			t.Errorf("decoding the spawn: %v", err)
		}
		rr := lt.post(r.Header.Get("X-Forwarded-For"), "/api/joinGame", JoinGameHTTPRequest{
			PlayerName: spawn.BotConfig.PlayerName, RoomCode: spawn.RoomCode, RoomPassword: spawn.RoomPassword, IsBot: true,
		})
		if rr.Code != http.StatusOK {
			w.Header().Set("Retry-After", rr.Header().Get("Retry-After"))
			w.WriteHeader(rr.Code)
			_, _ = w.Write(rr.Body.Bytes())
			return
		}
		writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
	}))
	defer botService.Close()
	t.Setenv("BOT_SERVICE_URL", botService.URL)
	lt = newLimitsTest(t)
	first, other := lt.mustCreate(firstClient), lt.mustCreate(firstClient)

	// The first client uses up its 20 joins, over two rooms that hold 16 each
	for i := range 20 {
		created := first
		if i >= 10 {
			created = other
		}
		assertStatus(t, lt.addBotAs("203.0.113.9, "+firstClient, created), http.StatusOK)
	}
	rr := lt.addBotAs(firstClient, first)
	assertRefused(t, rr, http.StatusTooManyRequests, tooManyRequestsError)
	if got := rr.Header().Get("Retry-After"); got != "3" {
		t.Errorf("Retry-After is %q, want %q", got, "3")
	}
	assertStatus(t, lt.addBotAs(secondClient, first), http.StatusOK)
}

// With no proxies, or without client limits, nobody reads the header, so none is sent. Not
// parallel: it sets BOT_SERVICE_URL.
func TestHandleAddBot_NoProxies_SendsNoClient(t *testing.T) {
	for name, opts := range map[string][]ServerOption{"limits off": nil, "0 hops": {WithClientLimits(0)}} {
		t.Run(name, func(t *testing.T) {
			botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if got := r.Header.Values("X-Forwarded-For"); len(got) != 0 {
					t.Errorf("the Bot Service got X-Forwarded-For %q, want none", got)
				}
				writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
			}))
			defer botService.Close()
			t.Setenv("BOT_SERVICE_URL", botService.URL)
			st := newSIEMTest(t, opts...)
			created, _ := st.create(freePlayRequest)
			rr := doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+created.RoomID+"/bots",
				AddBotRequest{BotType: "rule_based"}, map[string]string{"X-Player-Token": created.PlayerToken, "X-Forwarded-For": firstClient})
			assertStatus(t, rr, http.StatusOK)
		})
	}
}

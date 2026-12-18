package server

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeBotService is a Bot Service that answers each request with the body and status that
// answer returns for it, and records the requests.
type fakeBotService struct {
	mu       sync.Mutex
	requests []*http.Request
}

// startFakeBotService starts a fake Bot Service and points BOT_SERVICE_URL at it, so the test
// must not be parallel.
func startFakeBotService(t *testing.T, answer func(r *http.Request) (int, string)) *fakeBotService {
	t.Helper()
	fake := &fakeBotService{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fake.mu.Lock()
		fake.requests = append(fake.requests, r)
		fake.mu.Unlock()
		status, body := answer(r)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(server.Close)
	t.Setenv("BOT_SERVICE_URL", server.URL)
	return fake
}

// take returns the requests the fake got since the last call.
func (f *fakeBotService) take() []*http.Request {
	f.mu.Lock()
	defer f.mu.Unlock()
	requests := f.requests
	f.requests = nil
	return requests
}

// unreachableBotService points BOT_SERVICE_URL at an address where nothing answers.
func unreachableBotService(t *testing.T) {
	t.Helper()
	closed := httptest.NewServer(http.NotFoundHandler())
	closed.Close()
	t.Setenv("BOT_SERVICE_URL", closed.URL)
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleListBots(t *testing.T) {
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	spectator := joinRoom(t, st.server, created, "spectator", true)
	st.take()

	// The Bot Service answers with every field of BotInfo. A bot of another room is in the
	// answer, as from a Bot Service that leaves out no room
	listBody := `[
		{"bot_id": "bot_b", "bot_type": "rule_based", "model_id": null, "player_name": "Bot 2", "room_code": "` + room.RoomCode + `", "is_connected": true},
		{"bot_id": "bot_other", "bot_type": "rule_based", "model_id": null, "player_name": "Theirs", "room_code": "OTHER", "is_connected": true},
		{"bot_id": "bot_a", "bot_type": "neural_network", "model_id": "ppo_gen_001", "player_name": "Bot 1", "room_code": "` + strings.ToLower(room.RoomCode) + `", "is_connected": false}
	]`
	var answerMu sync.Mutex
	status, body := http.StatusOK, listBody
	setAnswer := func(s int, b string) {
		answerMu.Lock()
		defer answerMu.Unlock()
		status, body = s, b
	}
	fake := startFakeBotService(t, func(*http.Request) (int, string) {
		answerMu.Lock()
		defer answerMu.Unlock()
		return status, body
	})

	list := func(headers map[string]string, roomID string) *httptest.ResponseRecorder {
		t.Helper()
		req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/bots", nil)
		for name, value := range headers {
			req.Header.Set(name, value)
		}
		rr := httptest.NewRecorder()
		st.http.Config.Handler.ServeHTTP(rr, req)
		return rr
	}

	t.Run("the bots of the room, for every player and spectator", func(t *testing.T) {
		for _, token := range []string{created.PlayerToken, second.PlayerToken, spectator.PlayerToken} {
			rr := list(map[string]string{"X-Player-Token": token}, room.ID)
			want := `{"success":true,"bots":[{"botId":"bot_b","playerName":"Bot 2"},{"botId":"bot_a","playerName":"Bot 1"}]}` + "\n"
			if rr.Code != http.StatusOK || rr.Body.String() != want {
				t.Errorf("got %d %s, want 200 %s", rr.Code, rr.Body.String(), want)
			}
			if strings.Contains(rr.Body.String(), room.RoomCode) || strings.Contains(rr.Body.String(), room.Password) {
				t.Errorf("the list %s holds the room's code or password", rr.Body.String())
			}
			requests := fake.take()
			if len(requests) != 1 || requests[0].Method != http.MethodGet || requests[0].URL.Path != "/bots" ||
				requests[0].URL.Query().Get("room_code") != room.RoomCode {
				t.Errorf("the Bot Service got %v, want one GET /bots?room_code=%s", requests, room.RoomCode)
			}
		}
		st.assertEvents(t)
	})

	t.Run("bearer token", func(t *testing.T) {
		rr := list(map[string]string{"Authorization": "Bearer " + spectator.PlayerToken}, room.ID)
		if rr.Code != http.StatusOK {
			t.Errorf("got %d %s, want 200", rr.Code, rr.Body.String())
		}
		fake.take()
	})

	t.Run("no bots", func(t *testing.T) {
		setAnswer(http.StatusOK, `[]`)
		defer setAnswer(http.StatusOK, listBody)
		rr := list(map[string]string{"X-Player-Token": created.PlayerToken}, room.ID)
		if want := `{"success":true,"bots":[]}` + "\n"; rr.Code != http.StatusOK || rr.Body.String() != want {
			t.Errorf("got %d %s, want 200 %s", rr.Code, rr.Body.String(), want)
		}
		fake.take()
	})

	refusals := []struct {
		name    string
		headers map[string]string
		roomID  string
		status  int
		err     string
		events  []siemEvent
	}{
		{"missing token", nil, room.ID, http.StatusUnauthorized, "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)",
			[]siemEvent{{"towerfall.access.denied", map[string]any{"operation": "list_bots", "reason": "missing_token", "room.id": room.ID}}}},
		{"wrong token", map[string]string{"X-Player-Token": "wrong"}, room.ID, http.StatusForbidden, "Player token is not authorized for this room",
			[]siemEvent{{"towerfall.access.denied", map[string]any{"operation": "list_bots", "reason": "invalid_token", "room.id": room.ID}}}},
		{"unknown room", map[string]string{"X-Player-Token": created.PlayerToken}, "no-such-room", http.StatusNotFound, "Room not found", nil},
	}
	for _, tt := range refusals {
		t.Run(tt.name, func(t *testing.T) {
			assertRefused(t, list(tt.headers, tt.roomID), tt.status, tt.err)
			st.assertEvents(t, tt.events...)
			if n := len(fake.take()); n != 0 {
				t.Errorf("the Bot Service got %d requests, want none", n)
			}
		})
	}

	failures := []struct {
		name   string
		status int
		body   string
		want   int
		err    string
	}{
		{"error status", http.StatusInternalServerError, `{"detail": "secret"}`, http.StatusBadGateway, "Bot Service error (status 500)"},
		{"no JSON", http.StatusOK, `<html>`, http.StatusBadGateway, "Failed to parse Bot Service response"},
		{"no list", http.StatusOK, `{"bots": []}`, http.StatusBadGateway, "Failed to parse Bot Service response"},
	}
	for _, tt := range failures {
		t.Run(tt.name, func(t *testing.T) {
			setAnswer(tt.status, tt.body)
			defer setAnswer(http.StatusOK, listBody)
			assertRefused(t, list(map[string]string{"X-Player-Token": created.PlayerToken}, room.ID), tt.want, tt.err)
			fake.take()
		})
	}

	t.Run("no Bot Service", func(t *testing.T) {
		unreachableBotService(t)
		assertRefused(t, list(map[string]string{"X-Player-Token": created.PlayerToken}, room.ID), http.StatusServiceUnavailable, "Bot Service unavailable")
	})
}

func TestHandleListBots_CORSPreflight(t *testing.T) {
	t.Parallel()
	server := NewServer()
	mux := http.NewServeMux()
	server.RegisterRoutes(mux)

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/room/bots", nil)
	rr := httptest.NewRecorder()
	mux.ServeHTTP(rr, req)

	// One path, two methods: the page lists with GET and adds with POST
	if got := rr.Header().Get("Access-Control-Allow-Methods"); rr.Code != http.StatusOK || got != "GET, POST, OPTIONS" {
		t.Errorf("got %d with Access-Control-Allow-Methods %q, want 200 with GET and POST", rr.Code, got)
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleRemoveBot_OnlyABotOfTheRoom(t *testing.T) {
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)

	// A Bot Service that holds one bot in this room and one in another, and removes only a bot
	// of the room the request names
	roomOf := map[string]string{"ours": room.RoomCode, "theirs": "OTHER"}
	removed := map[string]bool{}
	var mu sync.Mutex
	startFakeBotService(t, func(r *http.Request) (int, string) {
		mu.Lock()
		defer mu.Unlock()
		botID := strings.TrimPrefix(r.URL.Path, "/bots/")
		code, exists := roomOf[botID]
		if r.Method != http.MethodDelete || !exists || removed[botID] || !strings.EqualFold(code, r.URL.Query().Get("room_code")) {
			return http.StatusNotFound, `{"detail": "Bot not found"}`
		}
		removed[botID] = true
		return http.StatusOK, `{"success": true}`
	})

	remove := func(botID string) *httptest.ResponseRecorder {
		return doJSON(t, st.http.Config.Handler.ServeHTTP, http.MethodDelete, "/api/rooms/"+room.ID+"/bots/"+botID, nil,
			map[string]string{"X-Player-Token": created.PlayerToken})
	}

	wasRemoved := func(botID string) bool {
		mu.Lock()
		defer mu.Unlock()
		return removed[botID]
	}

	assertRefused(t, remove("theirs"), http.StatusNotFound, "Bot not found")
	if wasRemoved("theirs") {
		t.Error("the bot of another room was removed")
	}
	if rr := remove("ours"); rr.Code != http.StatusOK || !wasRemoved("ours") {
		t.Errorf("removing the room's own bot: got %d %s", rr.Code, rr.Body.String())
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleGetBotModels(t *testing.T) {
	server := NewServer()
	mux := http.NewServeMux()
	server.RegisterRoutes(mux)
	get := func(method string) *httptest.ResponseRecorder {
		t.Helper()
		// No token: the models are no secret of a room
		req := httptest.NewRequest(method, "/api/botModels", nil)
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, req)
		return rr
	}

	// Metadata as the Bot Service's GET /bots/models answers with it, abridged
	const twoModels = `[
		{"model_id": "ppo_gen_001", "generation": 1, "created_at": "2026-01-01T00:00:00", "training_duration_seconds": 3600.0,
		 "training_metrics": {"win_rate": 0.5}, "hyperparameters": {"learning_rate": 0.0003}, "checkpoint_path": "models/ppo_gen_001/model.zip", "notes": "secret"},
		{"model_id": "ppo_gen_012", "generation": 12, "created_at": "2026-02-01T00:00:00", "training_duration_seconds": 7200.0,
		 "training_metrics": {"win_rate": 0.7}, "hyperparameters": {}, "checkpoint_path": "models/ppo_gen_012/model.zip", "notes": null}
	]`

	tests := []struct {
		name   string
		status int
		body   string
		want   int
		// wantBody is the whole body of the response
		wantBody string
	}{
		{"models", http.StatusOK, twoModels, http.StatusOK, `{"models":[{"modelId":"ppo_gen_001","generation":1},{"modelId":"ppo_gen_012","generation":12}]}`},
		{"no models", http.StatusOK, `[]`, http.StatusOK, `{"models":[]}`},
		{"error status", http.StatusInternalServerError, `Internal Server Error`, http.StatusBadGateway, `{"error":"Bot Service error (status 500)"}`},
		{"no JSON", http.StatusOK, `<html>`, http.StatusBadGateway, `{"error":"Failed to parse Bot Service response"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Each case asks the Bot Service afresh
			server.botModels = botModelsCache{}
			fake := startFakeBotService(t, func(*http.Request) (int, string) { return tt.status, tt.body })
			rr := get(http.MethodGet)
			if rr.Code != tt.want || rr.Body.String() != tt.wantBody+"\n" {
				t.Errorf("got %d %s, want %d %s", rr.Code, rr.Body.String(), tt.want, tt.wantBody)
			}
			if got := rr.Header().Get("Access-Control-Allow-Origin"); got != "*" {
				t.Errorf("Access-Control-Allow-Origin is %q, want *", got)
			}
			if requests := fake.take(); len(requests) != 1 || requests[0].Method != http.MethodGet || requests[0].URL.Path != "/bots/models" {
				t.Errorf("the Bot Service got %v, want one GET /bots/models", requests)
			}
		})
	}

	t.Run("no Bot Service", func(t *testing.T) {
		server.botModels = botModelsCache{}
		unreachableBotService(t)
		if rr := get(http.MethodGet); rr.Code != http.StatusServiceUnavailable || rr.Body.String() != `{"error":"Bot Service unavailable"}`+"\n" {
			t.Errorf("got %d %s, want 503 Bot Service unavailable", rr.Code, rr.Body.String())
		}
	})

	t.Run("wrong method", func(t *testing.T) {
		if rr := get(http.MethodPost); rr.Code != http.StatusMethodNotAllowed {
			t.Errorf("got %d, want 405", rr.Code)
		}
	})
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleGetBotModels_Cached(t *testing.T) {
	server := NewServer()
	clock := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	server.botModels.now = func() time.Time { return clock }
	mux := http.NewServeMux()
	server.RegisterRoutes(mux)
	get := func() *httptest.ResponseRecorder {
		t.Helper()
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/botModels", nil))
		return rr
	}

	var answerMu sync.Mutex
	status, body := http.StatusInternalServerError, `Internal Server Error`
	setAnswer := func(s int, b string) {
		answerMu.Lock()
		defer answerMu.Unlock()
		status, body = s, b
	}
	fake := startFakeBotService(t, func(*http.Request) (int, string) {
		answerMu.Lock()
		defer answerMu.Unlock()
		return status, body
	})
	const first = `{"models":[{"modelId":"ppo_gen_001","generation":1}]}` + "\n"

	// A failure is not cached: the next request asks again
	if rr := get(); rr.Code != http.StatusBadGateway {
		t.Fatalf("got %d %s, want 502", rr.Code, rr.Body.String())
	}
	setAnswer(http.StatusOK, `[{"model_id": "ppo_gen_001", "generation": 1}]`)
	if rr := get(); rr.Code != http.StatusOK || rr.Body.String() != first {
		t.Fatalf("got %d %s, want 200 %s", rr.Code, rr.Body.String(), first)
	}
	if n := len(fake.take()); n != 2 {
		t.Errorf("the Bot Service got %d requests, want 2", n)
	}

	// Within 30 s the server answers from the cache, also requests that come together
	setAnswer(http.StatusOK, `[{"model_id": "ppo_gen_002", "generation": 2}]`)
	clock = clock.Add(botModelsCacheTTL - time.Second)
	var wg sync.WaitGroup
	for range 5 {
		wg.Go(func() {
			if rr := get(); rr.Code != http.StatusOK || rr.Body.String() != first {
				t.Errorf("got %d %s, want the cached %s", rr.Code, rr.Body.String(), first)
			}
		})
	}
	wg.Wait()
	if n := len(fake.take()); n != 0 {
		t.Errorf("the Bot Service got %d requests within the cache's time, want none", n)
	}

	// Then it asks again
	clock = clock.Add(time.Second)
	want := `{"models":[{"modelId":"ppo_gen_002","generation":2}]}` + "\n"
	if rr := get(); rr.Code != http.StatusOK || rr.Body.String() != want {
		t.Errorf("got %d %s, want %s", rr.Code, rr.Body.String(), want)
	}
	if n := len(fake.take()); n != 1 {
		t.Errorf("the Bot Service got %d requests after the cache's time, want 1", n)
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleGetBotModels_SlowBotService_OneRequestShared(t *testing.T) {
	server := NewServer()
	mux := http.NewServeMux()
	server.RegisterRoutes(mux)

	// A Bot Service that answers only once released, first with an error
	release := make(chan struct{})
	var answerMu sync.Mutex
	status, body := http.StatusInternalServerError, `Internal Server Error`
	fake := startFakeBotService(t, func(*http.Request) (int, string) {
		<-release
		answerMu.Lock()
		defer answerMu.Unlock()
		return status, body
	})
	// Also when the test fails early, so that the fake's cleanup, which runs after this one, does
	// not wait for a handler that never returns
	var releaseOnce sync.Once
	releaseAll := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseAll)
	get := func(ctx context.Context) *httptest.ResponseRecorder {
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequestWithContext(ctx, http.MethodGet, "/api/botModels", nil))
		return rr
	}
	// waitForRequests waits until the Bot Service has got n requests in all
	var got int
	waitForRequests := func(n int) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for got += len(fake.take()); got < n; got += len(fake.take()) {
			if time.Now().After(deadline) {
				t.Fatalf("the Bot Service got %d requests, want %d", got, n)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}

	// waitForWaiters waits until n callers have waited for the request that runs
	waitForWaiters := func(n int) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for {
			server.botModels.mu.Lock()
			waiters := 0
			if call := server.botModels.inflight; call != nil {
				waiters = call.waiters
			}
			server.botModels.mu.Unlock()
			if waiters >= n {
				return
			}
			if time.Now().After(deadline) {
				t.Fatalf("%d callers wait for the request, want %d", waiters, n)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}

	// Callers that come while the request runs wait for it, and share its failure
	codes := make(chan int, 5)
	for range 5 {
		go func() { codes <- get(t.Context()).Code }()
	}
	waitForWaiters(5)
	waitForRequests(1)

	// A caller that gives up stops waiting, while the request goes on
	ctx, cancel := context.WithCancel(t.Context())
	cancelled := make(chan int, 1)
	go func() { cancelled <- get(ctx).Code }()
	waitForWaiters(6)
	cancel()
	select {
	case code := <-cancelled:
		if code != http.StatusServiceUnavailable {
			t.Errorf("a caller that gave up got %d, want 503", code)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("a caller that gave up still waits for the Bot Service")
	}

	releaseAll()
	for range 5 {
		if code := <-codes; code != http.StatusBadGateway {
			t.Errorf("got %d, want the shared 502", code)
		}
	}
	if n := len(fake.take()); got+n != 1 {
		t.Errorf("the Bot Service got %d requests, want 1", got+n)
	}

	// The failure was not cached: the next caller asks again, and that answer is cached
	answerMu.Lock()
	status, body = http.StatusOK, `[{"model_id": "ppo_gen_001", "generation": 1}]`
	answerMu.Unlock()
	for range 2 {
		if rr := get(t.Context()); rr.Code != http.StatusOK {
			t.Errorf("got %d %s, want 200", rr.Code, rr.Body.String())
		}
	}
	if n := len(fake.take()); n != 1 {
		t.Errorf("the Bot Service got %d requests after the failure, want 1", n)
	}
}

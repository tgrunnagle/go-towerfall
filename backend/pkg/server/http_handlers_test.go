package server

import (
	"bytes"
	"encoding/json"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/types"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestHandleCreateGame_TrainingModeValidation(t *testing.T) {
	server := NewServer(WithTrainingStepAPI(true))

	tests := []struct {
		name           string
		request        CreateGameHTTPRequest
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name: "Valid training mode request",
			request: CreateGameHTTPRequest{
				PlayerName:          "TestPlayer",
				RoomName:            "TestRoom",
				MapType:             "default",
				TrainingMode:        true,
				TickMultiplier:      10.0,
				MaxGameDurationSec:  60,
				DisableRespawnTimer: true,
				MaxKills:            20,
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantError:      "",
		},
		{
			name: "Training mode with minimum tick multiplier",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   true,
				TickMultiplier: 1.0,
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantError:      "",
		},
		{
			name: "Training mode with maximum tick multiplier",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   true,
				TickMultiplier: 20.0, // Max is 20x due to MinTickInterval of 1ms
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantError:      "",
		},
		{
			name: "Tick multiplier below minimum",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   true,
				TickMultiplier: 0.5,
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "tickMultiplier must be between 1.0 and 20.0",
		},
		{
			name: "Tick multiplier above maximum",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   true,
				TickMultiplier: 21.0,
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "tickMultiplier must be between 1.0 and 20.0",
		},
		{
			name: "Negative max game duration",
			request: CreateGameHTTPRequest{
				PlayerName:         "TestPlayer",
				RoomName:           "TestRoom",
				MapType:            "default",
				TrainingMode:       true,
				MaxGameDurationSec: -1,
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "maxGameDurationSec must be between 0 and 3600",
		},
		{
			name: "Max game duration above limit",
			request: CreateGameHTTPRequest{
				PlayerName:         "TestPlayer",
				RoomName:           "TestRoom",
				MapType:            "default",
				TrainingMode:       true,
				MaxGameDurationSec: 3601,
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "maxGameDurationSec must be between 0 and 3600",
		},
		{
			name: "Negative max kills",
			request: CreateGameHTTPRequest{
				PlayerName:   "TestPlayer",
				RoomName:     "TestRoom",
				MapType:      "default",
				TrainingMode: true,
				MaxKills:     -1,
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "maxKills must be non-negative",
		},
		{
			name: "Training options ignored when training mode is false",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   false,
				TickMultiplier: 200.0, // Invalid but should be ignored
				MaxKills:       -5,    // Invalid but should be ignored
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantError:      "",
		},
		{
			name: "Valid training mode with zero tick multiplier (uses default)",
			request: CreateGameHTTPRequest{
				PlayerName:     "TestPlayer",
				RoomName:       "TestRoom",
				MapType:        "default",
				TrainingMode:   true,
				TickMultiplier: 0, // Should be allowed, uses default
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantError:      "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create request body
			body, err := json.Marshal(tt.request)
			if err != nil {
				t.Fatalf("Failed to marshal request: %v", err)
			}

			// Create HTTP request
			req := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")

			// Create response recorder
			rr := httptest.NewRecorder()

			// Call handler
			server.HandleCreateGame(rr, req)

			// Check status code
			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleCreateGame() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			// Parse response
			var response CreateGameHTTPResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			// Check success field
			if response.Success != tt.wantSuccess {
				t.Errorf("HandleCreateGame() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			// Check error message
			if tt.wantError != "" && response.Error != tt.wantError {
				t.Errorf("HandleCreateGame() error = %q, want %q", response.Error, tt.wantError)
			}

			// For successful training mode requests, verify response includes training settings
			if tt.wantSuccess && tt.request.TrainingMode {
				if !response.TrainingMode {
					t.Error("Response should have TrainingMode=true")
				}
				if tt.request.TickMultiplier > 0 && response.TickMultiplier != tt.request.TickMultiplier {
					t.Errorf("Response TickMultiplier = %v, want %v", response.TickMultiplier, tt.request.TickMultiplier)
				}
				if response.MaxGameDurationSec != tt.request.MaxGameDurationSec {
					t.Errorf("Response MaxGameDurationSec = %v, want %v", response.MaxGameDurationSec, tt.request.MaxGameDurationSec)
				}
				if response.DisableRespawnTimer != tt.request.DisableRespawnTimer {
					t.Errorf("Response DisableRespawnTimer = %v, want %v", response.DisableRespawnTimer, tt.request.DisableRespawnTimer)
				}
				if response.MaxKills != tt.request.MaxKills {
					t.Errorf("Response MaxKills = %v, want %v", response.MaxKills, tt.request.MaxKills)
				}
			}

			// For successful non-training mode requests, verify response does not include training settings
			if tt.wantSuccess && !tt.request.TrainingMode {
				if response.TrainingMode {
					t.Error("Response should have TrainingMode=false for non-training requests")
				}
			}
		})
	}
}

func TestHandleCreateGame_SuddenDeath(t *testing.T) {
	t.Parallel()
	server := NewServer()

	const needsRounds = "suddenDeath requires roundsToWin"
	tests := []struct {
		name      string
		settings  map[string]any
		want      bool
		wantError string
	}{
		{name: "absent", settings: map[string]any{"roundsToWin": 3}},
		{name: "off", settings: map[string]any{"roundsToWin": 3, "suddenDeath": false}},
		{name: "off in free play", settings: map[string]any{"suddenDeath": false}},
		{name: "on", settings: map[string]any{"roundsToWin": 3, "suddenDeath": true}, want: true},
		{name: "on in free play", settings: map[string]any{"suddenDeath": true}, wantError: needsRounds},
		{name: "on with no rounds", settings: map[string]any{"roundsToWin": 0, "suddenDeath": true}, wantError: needsRounds},
		{name: "on in training mode", settings: map[string]any{"trainingMode": true, "suddenDeath": true}, wantError: needsRounds},
		{
			name:      "on in training mode with rounds",
			settings:  map[string]any{"trainingMode": true, "roundsToWin": 3, "suddenDeath": true},
			wantError: "roundsToWin cannot be combined with trainingMode",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			body := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(body, tt.settings)
			rr := doJSON(t, server.HandleCreateGame, http.MethodPost, "/api/createGame", body, nil)
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if tt.wantError != "" {
				if rr.Code != http.StatusBadRequest || resp.Error != tt.wantError {
					t.Errorf("status %d, error %q, want 400 and %q", rr.Code, resp.Error, tt.wantError)
				}
				return
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("status %d, want 200; body %s", rr.Code, rr.Body.String())
			}
			room := mustRoom(t, server, resp.RoomID)
			if got := room.match != nil && room.match.suddenDeath; got != tt.want {
				t.Errorf("sudden death = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHandleCreateGame_Teams(t *testing.T) {
	t.Parallel()
	server := NewServer()

	const needsRounds = "teams requires roundsToWin or stepped"
	tests := []struct {
		name      string
		settings  map[string]any
		want      bool
		wantError string
	}{
		{name: "absent", settings: map[string]any{"roundsToWin": 3}},
		{name: "off", settings: map[string]any{"roundsToWin": 3, "teams": false}},
		{name: "off in free play", settings: map[string]any{"teams": false}},
		{name: "on", settings: map[string]any{"roundsToWin": 3, "teams": true}, want: true},
		{name: "on in free play", settings: map[string]any{"teams": true}, wantError: needsRounds},
		{name: "on with no rounds", settings: map[string]any{"roundsToWin": 0, "teams": true}, wantError: needsRounds},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			body := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(body, tt.settings)
			rr := doJSON(t, server.HandleCreateGame, http.MethodPost, "/api/createGame", body, nil)
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if tt.wantError != "" {
				if rr.Code != http.StatusBadRequest || resp.Error != tt.wantError {
					t.Errorf("status %d, error %q, want 400 and %q", rr.Code, resp.Error, tt.wantError)
				}
				return
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("status %d, want 200; body %s", rr.Code, rr.Body.String())
			}
			room := mustRoom(t, server, resp.RoomID)
			if got := room.match != nil && room.match.teams; got != tt.want {
				t.Errorf("teams = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHandleCreateGame_RoundsToWin(t *testing.T) {
	t.Parallel()
	server := NewServer()

	longestName := strings.Repeat("é", MaxPlayerNameLength)
	tests := []struct {
		name        string
		playerName  string
		roundsToWin int
		training    bool
		wantError   string
	}{
		{name: "absent", playerName: "player"},
		{name: "fewest", playerName: "player", roundsToWin: 1},
		{name: "most", playerName: "player", roundsToWin: 10},
		{name: "negative", playerName: "player", roundsToWin: -1, wantError: "roundsToWin must be between 0 and 10"},
		{name: "too many", playerName: "player", roundsToWin: 11, wantError: "roundsToWin must be between 0 and 10"},
		{name: "in training mode", playerName: "player", roundsToWin: 3, training: true, wantError: "roundsToWin cannot be combined with trainingMode"},
		{name: "longest player name", playerName: longestName},
		{name: "player name too long", playerName: longestName + "x", wantError: "PlayerName must have at most 64 characters"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rr := doJSON(t, server.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
				PlayerName: tt.playerName, RoomName: "room", MapType: "default", TrainingMode: tt.training, RoundsToWin: tt.roundsToWin,
			}, nil)
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if tt.wantError != "" {
				if rr.Code != http.StatusBadRequest || resp.Error != tt.wantError {
					t.Errorf("status %d, error %q, want 400 and %q", rr.Code, resp.Error, tt.wantError)
				}
				return
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("status %d, want 200; body %s", rr.Code, rr.Body.String())
			}
			room := mustRoom(t, server, resp.RoomID)
			if got := room.IsMatchRoom(); got != (tt.roundsToWin > 0) {
				t.Errorf("match room = %v with roundsToWin %d", got, tt.roundsToWin)
			}
			if room.IsMatchRoom() && room.match.roundsToWin != tt.roundsToWin {
				t.Errorf("match to %d rounds, want %d", room.match.roundsToWin, tt.roundsToWin)
			}
		})
	}

	t.Run("a join with a player name too long", func(t *testing.T) {
		t.Parallel()
		room, _ := addRoomWithoutTicks(t, server)
		for name, wantStatus := range map[string]int{longestName: http.StatusOK, longestName + "x": http.StatusBadRequest} {
			rr := doJSON(t, server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
				PlayerName: name, RoomCode: room.RoomCode, RoomPassword: room.Password,
			}, nil)
			if rr.Code != wantStatus {
				t.Errorf("a name of %d characters: status %d, want %d", len([]rune(name)), rr.Code, wantStatus)
			}
		}
	})

	t.Run("free play", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		m := &matchTest{t: t, room: room, clock: clock}
		m.kill("killer", "victim")
		m.tick(constants.PlayerRespawnTimeSec*time.Second - time.Millisecond)
		m.assertDead("victim", true)
		m.tick(time.Millisecond)
		m.assertDead("victim", false)
		for _, update := range []*types.GameUpdate{eventUpdate(room, roomTick(room)), fullUpdate(room)} {
			if message, err := json.Marshal(update); err != nil || strings.Contains(string(message), `"match"`) {
				t.Errorf("update %s (%v), want one without a match", message, err)
			}
		}
	})
}

func TestHandleResetGame_MatchRoom_Conflict(t *testing.T) {
	t.Parallel()
	server := NewServer()
	room, clock := newManualClockRoom(t, nil, WithRounds(2))
	server.roomManager.AddGameRoom(room) // no tick loop: the test sends every event
	m := &matchTest{t: t, room: room, clock: clock}
	m.tick(0)
	m.playRound(1)
	m.shoot("killer", "victim")
	applyEvent(room, roomTick(room))
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	before := room.GetAllGameObjectStates()

	rr := doJSON(t, server.HandleResetGame, http.MethodPost, "/api/rooms/"+room.ID+"/reset", ResetGameHTTPRequest{},
		map[string]string{"X-Player-Token": "victim-token"})

	if rr.Code != http.StatusConflict {
		t.Errorf("status %d, want 409; body %s", rr.Code, rr.Body.String())
	}
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWins(map[string]int{"killer": 1})
	assertStats(t, room, "killer", PlayerStats{Kills: 1})
	if after := room.GetAllGameObjectStates(); !reflect.DeepEqual(after, before) {
		t.Errorf("the reset request changed the states from %v to %v", before, after)
	}
}

func TestHandleCreateGame_TrainingModeResponse(t *testing.T) {
	server := NewServer(WithTrainingStepAPI(true))

	// Create a training mode game and verify all fields are returned correctly
	request := CreateGameHTTPRequest{
		PlayerName:          "TestPlayer",
		RoomName:            "TestRoom",
		MapType:             "default",
		TrainingMode:        true,
		TickMultiplier:      5.0,
		MaxGameDurationSec:  120,
		DisableRespawnTimer: true,
		MaxKills:            50,
	}

	body, _ := json.Marshal(request)
	req := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()

	server.HandleCreateGame(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("Expected status 200, got %d", rr.Code)
	}

	var response CreateGameHTTPResponse
	if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	// Verify all standard fields are present
	if response.RoomID == "" {
		t.Error("RoomID should not be empty")
	}
	if response.RoomCode == "" {
		t.Error("RoomCode should not be empty")
	}
	if response.PlayerID == "" {
		t.Error("PlayerID should not be empty")
	}
	if response.PlayerToken == "" {
		t.Error("PlayerToken should not be empty")
	}

	// Verify training settings are returned
	if !response.TrainingMode {
		t.Error("TrainingMode should be true")
	}
	if response.TickMultiplier != 5.0 {
		t.Errorf("TickMultiplier = %v, want 5.0", response.TickMultiplier)
	}
	if response.MaxGameDurationSec != 120 {
		t.Errorf("MaxGameDurationSec = %v, want 120", response.MaxGameDurationSec)
	}
	if !response.DisableRespawnTimer {
		t.Error("DisableRespawnTimer should be true")
	}
	if response.MaxKills != 50 {
		t.Errorf("MaxKills = %v, want 50", response.MaxKills)
	}
}

// The dismissed go/path-injection alerts on game_maps/map_maker.go rely on this
// handler rejecting any map type that does not name a file in the map directory.
func TestHandleCreateGame_MapTypeOutsideMapDirectory_Rejected(t *testing.T) {
	tests := []struct {
		name    string
		mapType string
	}{
		{name: "parent directory", mapType: "../default"},
		{name: "two parents up", mapType: "../../go"},
		// These two resolve to the real default map, so only the name check stops them
		{name: "out and back to a real map", mapType: "../meta/default"},
		{name: "current directory prefix on a real map", mapType: "./default"},
		{name: "backslash separators", mapType: `..\meta\default`},
		{name: "absolute path", mapType: "/etc/passwd"},
		// This one resolves to the map of the tests, which loads but is not a player's to choose
		{name: "map of the tests", mapType: "../testdata/flat"},
		{name: "file name with extension", mapType: "default.json"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := NewServer()

			body, err := json.Marshal(CreateGameHTTPRequest{
				PlayerName: "TestPlayer",
				RoomName:   "TestRoom",
				MapType:    tt.mapType,
			})
			if err != nil {
				t.Fatalf("Failed to marshal request: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			rr := httptest.NewRecorder()

			server.HandleCreateGame(rr, req)

			if rr.Code != http.StatusBadRequest {
				t.Errorf("HandleCreateGame() status = %v, want %v", rr.Code, http.StatusBadRequest)
			}

			var response CreateGameHTTPResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}
			if response.Success {
				t.Error("HandleCreateGame() success = true, want false")
			}
			if !strings.Contains(response.Error, "invalid mapType") {
				t.Errorf("HandleCreateGame() error = %q, want it to contain %q", response.Error, "invalid mapType")
			}
			if ids := server.roomManager.GetGameRoomIDs(); len(ids) != 0 {
				t.Errorf("rooms after a rejected request = %v, want none", ids)
			}
		})
	}
}

func TestHandleGetRoomState(t *testing.T) {
	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		tokenLocation  string // "query", "header", "bearer"
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name:           "Valid request with query param token",
			url:            "/api/rooms/" + roomID + "/state?playerToken=" + playerToken,
			tokenLocation:  "query",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid request with X-Player-Token header",
			url:            "/api/rooms/" + roomID + "/state",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid request with Bearer token",
			url:            "/api/rooms/" + roomID + "/state",
			token:          playerToken,
			tokenLocation:  "bearer",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Missing player token",
			url:            "/api/rooms/" + roomID + "/state",
			tokenLocation:  "",
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:           "Invalid player token",
			url:            "/api/rooms/" + roomID + "/state",
			token:          "invalid-token",
			tokenLocation:  "header",
			wantStatusCode: http.StatusForbidden,
			wantSuccess:    false,
			wantError:      "Player token is not authorized for this room",
		},
		{
			name:           "Room not found",
			url:            "/api/rooms/nonexistent-room-id/state",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:           "Invalid URL format - missing /state suffix",
			url:            "/api/rooms/" + roomID,
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
		{
			name:           "Empty room ID",
			url:            "/api/rooms//state",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Room ID is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, tt.url, nil)

			// Set token based on location
			switch tt.tokenLocation {
			case "header":
				req.Header.Set("X-Player-Token", tt.token)
			case "bearer":
				req.Header.Set("Authorization", "Bearer "+tt.token)
				// "query" case is already in URL
			}

			rr := httptest.NewRecorder()
			server.HandleGetRoomState(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleGetRoomState() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response GetRoomStateResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleGetRoomState() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && response.Error == "" {
				t.Errorf("HandleGetRoomState() expected error containing %q, got empty", tt.wantError)
			} else if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleGetRoomState() error = %q, want to contain %q", response.Error, tt.wantError)
			}

			// For successful requests, verify response structure
			if tt.wantSuccess {
				if response.RoomID != roomID {
					t.Errorf("HandleGetRoomState() roomId = %v, want %v", response.RoomID, roomID)
				}
				if response.Timestamp == "" {
					t.Error("HandleGetRoomState() timestamp should not be empty")
				}
				if response.ObjectStates == nil {
					t.Error("HandleGetRoomState() objectStates should not be nil")
				}
			}
		})
	}
}

func TestHandleGetRoomState_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	// Test that non-GET methods are rejected (except OPTIONS for CORS)
	methods := []string{http.MethodPost, http.MethodPut, http.MethodDelete, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/state", nil)
			rr := httptest.NewRecorder()

			server.HandleGetRoomState(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleGetRoomState() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleGetRoomState_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/state", nil)
	rr := httptest.NewRecorder()

	server.HandleGetRoomState(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleGetRoomState() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	// Verify CORS headers
	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "GET, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleGetRoomState_ResponseContainsPlayerState(t *testing.T) {
	server := NewServer()

	// Create a game
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	// Get room state
	req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+createResp.RoomID+"/state", nil)
	req.Header.Set("X-Player-Token", createResp.PlayerToken)
	rr := httptest.NewRecorder()

	server.HandleGetRoomState(rr, req)

	var response GetRoomStateResponse
	if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	// Verify player object exists in the state
	playerState, exists := response.ObjectStates[createResp.PlayerID]
	if !exists {
		t.Fatalf("Player state not found in objectStates")
	}

	// Verify player state has expected fields (using short names from constants)
	// id, name, x, y are the key fields we expect for any player object
	expectedFields := []string{"id", "name", "x", "y"}
	for _, field := range expectedFields {
		if _, ok := playerState[field]; !ok {
			t.Errorf("Player state missing expected field: %s", field)
		}
	}

	// Verify player name matches what we created
	if playerName, ok := playerState["name"].(string); !ok || playerName != "TestPlayer" {
		t.Errorf("Player name = %v, want 'TestPlayer'", playerState["name"])
	}
}

func TestExtractBotActionPathParams(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		wantRoomID   string
		wantPlayerID string
		wantOk       bool
	}{
		{
			name:         "Valid path",
			path:         "/api/rooms/room123/players/player456/action",
			wantRoomID:   "room123",
			wantPlayerID: "player456",
			wantOk:       true,
		},
		{
			name:         "Valid path with UUIDs",
			path:         "/api/rooms/550e8400-e29b-41d4-a716-446655440000/players/6ba7b810-9dad-11d1-80b4-00c04fd430c8/action",
			wantRoomID:   "550e8400-e29b-41d4-a716-446655440000",
			wantPlayerID: "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
			wantOk:       true,
		},
		{
			name:   "Invalid path - missing action",
			path:   "/api/rooms/room123/players/player456",
			wantOk: false,
		},
		{
			name:   "Invalid path - wrong endpoint",
			path:   "/api/rooms/room123/players/player456/state",
			wantOk: false,
		},
		{
			name:   "Invalid path - missing players segment",
			path:   "/api/rooms/room123/action",
			wantOk: false,
		},
		{
			name:   "Invalid path - wrong prefix",
			path:   "/rooms/room123/players/player456/action",
			wantOk: false,
		},
		{
			name:   "Invalid path - extra segments",
			path:   "/api/rooms/room123/players/player456/action/extra",
			wantOk: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			roomID, playerID, ok := extractBotActionPathParams(tt.path)
			if ok != tt.wantOk {
				t.Errorf("extractBotActionPathParams() ok = %v, want %v", ok, tt.wantOk)
			}
			if ok && roomID != tt.wantRoomID {
				t.Errorf("extractBotActionPathParams() roomID = %v, want %v", roomID, tt.wantRoomID)
			}
			if ok && playerID != tt.wantPlayerID {
				t.Errorf("extractBotActionPathParams() playerID = %v, want %v", playerID, tt.wantPlayerID)
			}
		})
	}
}

func TestHandleBotAction(t *testing.T) {
	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestBot",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerID := createResp.PlayerID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		request        types.BotActionRequest
		wantStatusCode int
		wantSuccess    bool
		wantError      string
		wantProcessed  int
	}{
		{
			name:  "Valid key action",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "key", Key: "d", IsDown: true},
				},
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantProcessed:  1,
		},
		{
			name:  "Valid click action",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "click", X: 150.5, Y: 200.0, Button: 0, IsDown: true},
				},
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantProcessed:  1,
		},
		{
			name:  "Valid direction action",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "direction", Direction: 1.57},
				},
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantProcessed:  1,
		},
		{
			name:  "Multiple actions",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "key", Key: "w", IsDown: true},
					{Type: "click", X: 100.0, Y: 100.0, Button: 0, IsDown: true},
					{Type: "direction", Direction: 3.14},
				},
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantProcessed:  3,
		},
		{
			name:  "Empty actions array",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{},
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
			wantProcessed:  0,
		},
		{
			name:           "Missing authorization header",
			url:            "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token:          "",
			request:        types.BotActionRequest{Actions: []types.BotAction{}},
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:           "Invalid player token",
			url:            "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token:          "invalid-token",
			request:        types.BotActionRequest{Actions: []types.BotAction{}},
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Invalid player token",
		},
		{
			name:           "Room not found",
			url:            "/api/rooms/nonexistent-room/players/" + playerID + "/action",
			token:          playerToken,
			request:        types.BotActionRequest{Actions: []types.BotAction{}},
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:           "Player not found",
			url:            "/api/rooms/" + roomID + "/players/nonexistent-player/action",
			token:          playerToken,
			request:        types.BotActionRequest{Actions: []types.BotAction{}},
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Player not found",
		},
		{
			name:  "Invalid action type",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "invalid"},
				},
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid action type: invalid",
		},
		{
			name:  "Invalid key value",
			url:   "/api/rooms/" + roomID + "/players/" + playerID + "/action",
			token: playerToken,
			request: types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "key", Key: "x", IsDown: true},
				},
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid key value. Must be W, A, S, D, or SPACE",
		},
		{
			name:           "Invalid URL format",
			url:            "/api/rooms/" + roomID + "/players/" + playerID,
			token:          playerToken,
			request:        types.BotActionRequest{Actions: []types.BotAction{}},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, _ := json.Marshal(tt.request)
			req := httptest.NewRequest(http.MethodPost, tt.url, bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			if tt.token != "" {
				req.Header.Set("Authorization", "Bearer "+tt.token)
			}

			rr := httptest.NewRecorder()
			server.HandleBotAction(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleBotAction() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response types.BotActionResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleBotAction() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleBotAction() error = %q, want to contain %q", response.Error, tt.wantError)
			}

			if tt.wantSuccess && response.ActionsProcessed != tt.wantProcessed {
				t.Errorf("HandleBotAction() actionsProcessed = %v, want %v", response.ActionsProcessed, tt.wantProcessed)
			}

			if tt.wantSuccess && response.Timestamp == 0 {
				t.Error("HandleBotAction() timestamp should not be zero for successful requests")
			}
		})
	}
}

func TestHandleBotAction_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	// Test that non-POST methods are rejected (except OPTIONS for CORS)
	methods := []string{http.MethodGet, http.MethodPut, http.MethodDelete, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/players/test-player/action", nil)
			rr := httptest.NewRecorder()

			server.HandleBotAction(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleBotAction() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleBotAction_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/players/test-player/action", nil)
	rr := httptest.NewRecorder()

	server.HandleBotAction(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleBotAction() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	// Verify CORS headers
	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "POST, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleBotAction_KeyCaseInsensitive(t *testing.T) {
	server := NewServer()

	// Create a game
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestBot",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	roomID := createResp.RoomID
	playerID := createResp.PlayerID
	playerToken := createResp.PlayerToken

	// Test lowercase keys work
	lowercaseKeys := []string{"w", "a", "s", "d", "space"}
	for _, key := range lowercaseKeys {
		t.Run("lowercase_"+key, func(t *testing.T) {
			request := types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "key", Key: key, IsDown: true},
				},
			}
			body, _ := json.Marshal(request)
			req := httptest.NewRequest(http.MethodPost, "/api/rooms/"+roomID+"/players/"+playerID+"/action", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Authorization", "Bearer "+playerToken)

			rr := httptest.NewRecorder()
			server.HandleBotAction(rr, req)

			if rr.Code != http.StatusOK {
				t.Errorf("HandleBotAction() with key %q status = %v, want %v", key, rr.Code, http.StatusOK)
			}
		})
	}

	// Test uppercase keys also work
	uppercaseKeys := []string{"W", "A", "S", "D", "SPACE"}
	for _, key := range uppercaseKeys {
		t.Run("uppercase_"+key, func(t *testing.T) {
			request := types.BotActionRequest{
				Actions: []types.BotAction{
					{Type: "key", Key: key, IsDown: true},
				},
			}
			body, _ := json.Marshal(request)
			req := httptest.NewRequest(http.MethodPost, "/api/rooms/"+roomID+"/players/"+playerID+"/action", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Authorization", "Bearer "+playerToken)

			rr := httptest.NewRecorder()
			server.HandleBotAction(rr, req)

			if rr.Code != http.StatusOK {
				t.Errorf("HandleBotAction() with key %q status = %v, want %v", key, rr.Code, http.StatusOK)
			}
		})
	}
}

func TestBotActionKeys_Dash_AcceptedOnBothEndpoints(t *testing.T) {
	t.Parallel()
	tests := []struct {
		key  string
		want bool
	}{
		{key: "space", want: true},
		{key: "SPACE", want: true},
		{key: "x", want: false},
		{key: " ", want: false},
	}
	for _, tt := range tests {
		t.Run("bot action "+tt.key, func(t *testing.T) {
			t.Parallel()
			s := NewServer()
			room, player, err := NewGameWithPlayer("room", "player", "testdata/flat.json")
			if err != nil {
				t.Fatal(err)
			}
			s.roomManager.AddGameRoom(room)
			rr := doJSON(t, s.HandleBotAction, http.MethodPost, "/api/rooms/"+room.ID+"/players/"+player.ID+"/action",
				types.BotActionRequest{Actions: []types.BotAction{keyAction(tt.key, true)}},
				map[string]string{"X-Player-Token": player.Token})
			if accepted := rr.Code == http.StatusOK; accepted != tt.want {
				t.Errorf("status = %d, want accepted = %v (%s)", rr.Code, tt.want, rr.Body.String())
			}
			until, _ := roomPlayer(t, room, player.ID).GetStateValue(constants.StateDashCooldownUntil)
			if dashed := until.(float64) > float64(room.SimTimeMs()); dashed != tt.want {
				t.Errorf("dash cooldown active = %v, want %v", dashed, tt.want)
			}
		})
		t.Run("training step "+tt.key, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			pair := newSteppedPair(t, s, nil)
			_, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{
				pair.entry(map[string][]types.BotAction{pair.firstID: {keyAction(tt.key, true)}}),
			}})
			result := resp.Rooms[0]
			if accepted := result.ErrorCode == ""; accepted != tt.want {
				t.Errorf("error %q (%s), want accepted = %v", result.ErrorCode, result.Error, tt.want)
			}
			if tt.want && !stateBool(t, result.ObjectStates, pair.firstID, constants.StateDashing) {
				t.Error("not dashing one tick after the press")
			}
		})
	}
}

func TestHandleResetGame(t *testing.T) {
	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName:   "TestPlayer",
		RoomName:     "TestRoom",
		MapType:      "default",
		TrainingMode: true,
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		tokenLocation  string // "header", "bearer"
		body           *ResetGameHTTPRequest
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name:           "Valid reset with X-Player-Token header",
			url:            "/api/rooms/" + roomID + "/reset",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid reset with Bearer token",
			url:            "/api/rooms/" + roomID + "/reset",
			token:          playerToken,
			tokenLocation:  "bearer",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Missing player token",
			url:            "/api/rooms/" + roomID + "/reset",
			tokenLocation:  "",
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:           "Invalid player token",
			url:            "/api/rooms/" + roomID + "/reset",
			token:          "invalid-token",
			tokenLocation:  "header",
			wantStatusCode: http.StatusForbidden,
			wantSuccess:    false,
			wantError:      "Player token is not authorized for this room",
		},
		{
			name:           "Room not found",
			url:            "/api/rooms/nonexistent-room-id/reset",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:           "Invalid URL format - missing /reset suffix",
			url:            "/api/rooms/" + roomID,
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
		{
			name:           "Empty room ID",
			url:            "/api/rooms//reset",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Room ID is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var bodyReader *bytes.Reader
			if tt.body != nil {
				bodyBytes, _ := json.Marshal(tt.body)
				bodyReader = bytes.NewReader(bodyBytes)
			} else {
				bodyReader = bytes.NewReader(nil)
			}

			req := httptest.NewRequest(http.MethodPost, tt.url, bodyReader)
			req.Header.Set("Content-Type", "application/json")

			// Set token based on location
			switch tt.tokenLocation {
			case "header":
				req.Header.Set("X-Player-Token", tt.token)
			case "bearer":
				req.Header.Set("Authorization", "Bearer "+tt.token)
			}

			rr := httptest.NewRecorder()
			server.HandleResetGame(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleResetGame() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response ResetGameHTTPResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleResetGame() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && response.Error == "" {
				t.Errorf("HandleResetGame() expected error containing %q, got empty", tt.wantError)
			} else if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleResetGame() error = %q, want to contain %q", response.Error, tt.wantError)
			}
		})
	}
}

func TestHandleResetGame_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	// Test that non-POST methods are rejected (except OPTIONS for CORS)
	methods := []string{http.MethodGet, http.MethodPut, http.MethodDelete, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/reset", nil)
			rr := httptest.NewRecorder()

			server.HandleResetGame(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleResetGame() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleResetGame_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/reset", nil)
	rr := httptest.NewRecorder()

	server.HandleResetGame(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleResetGame() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	// Verify CORS headers
	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "POST, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleResetGame_ResetsPlayerState(t *testing.T) {
	server := NewServer()

	// Create a game
	createReq := CreateGameHTTPRequest{
		PlayerName:   "TestPlayer",
		RoomName:     "TestRoom",
		MapType:      "default",
		TrainingMode: true,
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	roomID := createResp.RoomID
	playerID := createResp.PlayerID
	playerToken := createResp.PlayerToken

	// Get initial state
	getStateReq := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/state", nil)
	getStateReq.Header.Set("X-Player-Token", playerToken)
	getStateRR := httptest.NewRecorder()
	server.HandleGetRoomState(getStateRR, getStateReq)

	var initialState GetRoomStateResponse
	if err := json.NewDecoder(getStateRR.Body).Decode(&initialState); err != nil {
		t.Fatalf("Failed to decode initial state response: %v", err)
	}
	initialPlayerState := initialState.ObjectStates[playerID]
	initialX := initialPlayerState["x"].(float64)
	initialY := initialPlayerState["y"].(float64)

	// Modify player state by sending key input
	actionReq := types.BotActionRequest{
		Actions: []types.BotAction{
			{Type: "key", Key: "d", IsDown: true}, // Move right
		},
	}
	actionBody, _ := json.Marshal(actionReq)
	botActionReq := httptest.NewRequest(http.MethodPost, "/api/rooms/"+roomID+"/players/"+playerID+"/action", bytes.NewReader(actionBody))
	botActionReq.Header.Set("Content-Type", "application/json")
	botActionReq.Header.Set("Authorization", "Bearer "+playerToken)
	server.HandleBotAction(httptest.NewRecorder(), botActionReq)

	// Get the room and player object for direct state verification
	room, exists := server.GetRoom(roomID)
	if !exists {
		t.Fatal("Room should exist")
	}

	// Stop the tick loop to prevent background ticks from modifying state
	room.StopTickLoop()

	// Reset the game via HTTP API
	resetReq := httptest.NewRequest(http.MethodPost, "/api/rooms/"+roomID+"/reset", nil)
	resetReq.Header.Set("X-Player-Token", playerToken)
	resetRR := httptest.NewRecorder()
	server.HandleResetGame(resetRR, resetReq)

	if resetRR.Code != http.StatusOK {
		t.Fatalf("HandleResetGame() failed with status %v", resetRR.Code)
	}

	// Verify player state is reset by checking raw state values directly
	// Note: We use GetStateValue() instead of the HTTP API's GetState() because
	// PlayerGameObject.GetState() applies extrapolation (including gravity) based on
	// time elapsed since lastLocUpdateTime, which causes flaky tests.
	playerObj, exists := room.ObjectManager.GetObject(playerID)
	if !exists {
		t.Fatal("Player should still exist after reset")
	}

	// Verify dx and dy are reset to 0
	if dx, exists := playerObj.GetStateValue("dx"); !exists || dx.(float64) != 0.0 {
		t.Errorf("Player dx after reset = %v, want 0", dx)
	}
	if dy, exists := playerObj.GetStateValue("dy"); !exists || dy.(float64) != 0.0 {
		t.Errorf("Player dy after reset = %v, want 0", dy)
	}

	// Verify player is not dead
	if dead, exists := playerObj.GetStateValue("dead"); !exists || dead.(bool) {
		t.Errorf("Player dead after reset = %v, want false", dead)
	}

	// Verify arrows are reset to starting count (4)
	if arrowCount, exists := playerObj.GetStateValue("ac"); !exists || arrowCount.(int) != 4 {
		t.Errorf("Player arrows after reset = %v, want 4", arrowCount)
	}

	// Verify position is set (may have changed to a new respawn location)
	resetX, xExists := playerObj.GetStateValue("x")
	resetY, yExists := playerObj.GetStateValue("y")
	if !xExists {
		t.Error("Player x position should be set after reset")
	}
	if !yExists {
		t.Error("Player y position should be set after reset")
	}

	// Log initial and reset positions for informational purposes
	t.Logf("Initial position: (%v, %v), Reset position: (%v, %v)", initialX, initialY, resetX, resetY)
}

func TestHandleGetRoomStats(t *testing.T) {
	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		tokenLocation  string // "query", "header", "bearer"
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name:           "Valid request with query param token",
			url:            "/api/rooms/" + roomID + "/stats?playerToken=" + playerToken,
			tokenLocation:  "query",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid request with X-Player-Token header",
			url:            "/api/rooms/" + roomID + "/stats",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid request with Bearer token",
			url:            "/api/rooms/" + roomID + "/stats",
			token:          playerToken,
			tokenLocation:  "bearer",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Missing player token",
			url:            "/api/rooms/" + roomID + "/stats",
			tokenLocation:  "",
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:           "Invalid player token",
			url:            "/api/rooms/" + roomID + "/stats",
			token:          "invalid-token",
			tokenLocation:  "header",
			wantStatusCode: http.StatusForbidden,
			wantSuccess:    false,
			wantError:      "Player token is not authorized for this room",
		},
		{
			name:           "Room not found",
			url:            "/api/rooms/nonexistent-room-id/stats",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:           "Invalid URL format - missing /stats suffix",
			url:            "/api/rooms/" + roomID,
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
		{
			name:           "Empty room ID",
			url:            "/api/rooms//stats",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Room ID is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, tt.url, nil)

			// Set token based on location
			switch tt.tokenLocation {
			case "header":
				req.Header.Set("X-Player-Token", tt.token)
			case "bearer":
				req.Header.Set("Authorization", "Bearer "+tt.token)
				// "query" case is already in URL
			}

			rr := httptest.NewRecorder()
			server.HandleGetRoomStats(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleGetRoomStats() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response GetRoomStatsHTTPResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleGetRoomStats() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && response.Error == "" {
				t.Errorf("HandleGetRoomStats() expected error containing %q, got empty", tt.wantError)
			} else if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleGetRoomStats() error = %q, want to contain %q", response.Error, tt.wantError)
			}

			// For successful requests, verify response structure
			if tt.wantSuccess {
				if response.RoomID != roomID {
					t.Errorf("HandleGetRoomStats() roomId = %v, want %v", response.RoomID, roomID)
				}
				if response.PlayerStats == nil {
					t.Error("HandleGetRoomStats() playerStats should not be nil")
				}
			}
		})
	}
}

func TestHandleGetRoomStats_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	// Test that non-GET methods are rejected (except OPTIONS for CORS)
	methods := []string{http.MethodPost, http.MethodPut, http.MethodDelete, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/stats", nil)
			rr := httptest.NewRecorder()

			server.HandleGetRoomStats(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleGetRoomStats() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleGetRoomStats_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/stats", nil)
	rr := httptest.NewRecorder()

	server.HandleGetRoomStats(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleGetRoomStats() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	// Verify CORS headers
	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "GET, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleGetRoomStats_ReturnsPlayerStats(t *testing.T) {
	server := NewServer()

	// Create a game with a player
	createReq := CreateGameHTTPRequest{
		PlayerName: "Player1",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	roomID := createResp.RoomID
	playerID := createResp.PlayerID
	playerToken := createResp.PlayerToken

	// Get stats
	req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/stats", nil)
	req.Header.Set("X-Player-Token", playerToken)
	rr := httptest.NewRecorder()
	server.HandleGetRoomStats(rr, req)

	var response GetRoomStatsHTTPResponse
	if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	if !response.Success {
		t.Fatalf("HandleGetRoomStats() failed: %s", response.Error)
	}

	// Verify player stats exist
	playerStats, exists := response.PlayerStats[playerID]
	if !exists {
		t.Fatalf("Player stats should exist for player %s", playerID)
	}

	// Verify initial stats
	if playerStats.PlayerID != playerID {
		t.Errorf("PlayerID = %v, want %v", playerStats.PlayerID, playerID)
	}
	if playerStats.PlayerName != "Player1" {
		t.Errorf("PlayerName = %v, want 'Player1'", playerStats.PlayerName)
	}
	if playerStats.Kills != 0 {
		t.Errorf("Initial kills should be 0, got %d", playerStats.Kills)
	}
	if playerStats.Deaths != 0 {
		t.Errorf("Initial deaths should be 0, got %d", playerStats.Deaths)
	}
}

func TestHandleGetRoomStats_WithMultiplePlayers(t *testing.T) {
	server := NewServer()

	// Create a game with a player
	createReq := CreateGameHTTPRequest{
		PlayerName: "Player1",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	roomID := createResp.RoomID
	player1Token := createResp.PlayerToken

	// Get the room and add a second player directly via the room manager
	room, _ := server.roomManager.GetGameRoom(roomID)
	player2, _ := AddPlayerToGame(room, "Player2", room.Password, false)

	// Record some stats
	room.RecordKill(createResp.PlayerID)
	room.RecordKill(createResp.PlayerID)
	room.RecordDeath(player2.ID)
	room.RecordDeath(player2.ID)

	// Get stats
	req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/stats", nil)
	req.Header.Set("X-Player-Token", player1Token)
	rr := httptest.NewRecorder()
	server.HandleGetRoomStats(rr, req)

	var response GetRoomStatsHTTPResponse
	if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	if !response.Success {
		t.Fatalf("HandleGetRoomStats() failed: %s", response.Error)
	}

	// Verify we have stats for both players
	if len(response.PlayerStats) != 2 {
		t.Errorf("Expected 2 player stats, got %d", len(response.PlayerStats))
	}

	// Check Player1 stats
	player1Stats, exists := response.PlayerStats[createResp.PlayerID]
	if !exists {
		t.Fatal("Player1 stats should exist")
	}
	if player1Stats.Kills != 2 {
		t.Errorf("Player1 kills should be 2, got %d", player1Stats.Kills)
	}
	if player1Stats.Deaths != 0 {
		t.Errorf("Player1 deaths should be 0, got %d", player1Stats.Deaths)
	}

	// Check Player2 stats
	player2Stats, exists := response.PlayerStats[player2.ID]
	if !exists {
		t.Fatal("Player2 stats should exist")
	}
	if player2Stats.Kills != 0 {
		t.Errorf("Player2 kills should be 0, got %d", player2Stats.Kills)
	}
	if player2Stats.Deaths != 2 {
		t.Errorf("Player2 deaths should be 2, got %d", player2Stats.Deaths)
	}
}

func TestHandleGetRoomStats_StatsResetAfterGameReset(t *testing.T) {
	server := NewServer()

	// Create a training mode game
	createReq := CreateGameHTTPRequest{
		PlayerName:   "Player1",
		RoomName:     "TestRoom",
		MapType:      "default",
		TrainingMode: true,
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	roomID := createResp.RoomID
	playerID := createResp.PlayerID
	playerToken := createResp.PlayerToken

	// Record some stats directly on the room
	room, _ := server.roomManager.GetGameRoom(roomID)
	room.RecordKill(playerID)
	room.RecordKill(playerID)
	room.RecordDeath(playerID)

	// Verify stats before reset
	req1 := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/stats", nil)
	req1.Header.Set("X-Player-Token", playerToken)
	rr1 := httptest.NewRecorder()
	server.HandleGetRoomStats(rr1, req1)

	var response1 GetRoomStatsHTTPResponse
	if err := json.NewDecoder(rr1.Body).Decode(&response1); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	if response1.PlayerStats[playerID].Kills != 2 || response1.PlayerStats[playerID].Deaths != 1 {
		t.Errorf("Stats before reset: kills=%d deaths=%d, want kills=2 deaths=1",
			response1.PlayerStats[playerID].Kills, response1.PlayerStats[playerID].Deaths)
	}

	// Reset the game
	resetReq := httptest.NewRequest(http.MethodPost, "/api/rooms/"+roomID+"/reset", nil)
	resetReq.Header.Set("X-Player-Token", playerToken)
	server.HandleResetGame(httptest.NewRecorder(), resetReq)

	// Verify stats after reset
	req2 := httptest.NewRequest(http.MethodGet, "/api/rooms/"+roomID+"/stats", nil)
	req2.Header.Set("X-Player-Token", playerToken)
	rr2 := httptest.NewRecorder()
	server.HandleGetRoomStats(rr2, req2)

	var response2 GetRoomStatsHTTPResponse
	if err := json.NewDecoder(rr2.Body).Decode(&response2); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}

	if response2.PlayerStats[playerID].Kills != 0 || response2.PlayerStats[playerID].Deaths != 0 {
		t.Errorf("Stats after reset: kills=%d deaths=%d, want kills=0 deaths=0",
			response2.PlayerStats[playerID].Kills, response2.PlayerStats[playerID].Deaths)
	}
}

func TestExtractAddBotPathParams(t *testing.T) {
	tests := []struct {
		name       string
		path       string
		wantRoomID string
		wantOk     bool
	}{
		{
			name:       "Valid path",
			path:       "/api/rooms/room123/bots",
			wantRoomID: "room123",
			wantOk:     true,
		},
		{
			name:       "Valid path with UUID",
			path:       "/api/rooms/550e8400-e29b-41d4-a716-446655440000/bots",
			wantRoomID: "550e8400-e29b-41d4-a716-446655440000",
			wantOk:     true,
		},
		{
			name:   "Invalid path - missing /bots suffix",
			path:   "/api/rooms/room123",
			wantOk: false,
		},
		{
			name:   "Invalid path - extra segments",
			path:   "/api/rooms/room123/bots/extra",
			wantOk: false,
		},
		{
			name:   "Invalid path - wrong prefix",
			path:   "/rooms/room123/bots",
			wantOk: false,
		},
		{
			name:   "Empty room ID",
			path:   "/api/rooms//bots",
			wantOk: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			roomID, ok := extractAddBotPathParams(tt.path)
			if ok != tt.wantOk {
				t.Errorf("extractAddBotPathParams() ok = %v, want %v", ok, tt.wantOk)
			}
			if ok && roomID != tt.wantRoomID {
				t.Errorf("extractAddBotPathParams() roomID = %v, want %v", roomID, tt.wantRoomID)
			}
		})
	}
}

func TestExtractRemoveBotPathParams(t *testing.T) {
	tests := []struct {
		name       string
		path       string
		wantRoomID string
		wantBotID  string
		wantOk     bool
	}{
		{
			name:       "Valid path",
			path:       "/api/rooms/room123/bots/bot456",
			wantRoomID: "room123",
			wantBotID:  "bot456",
			wantOk:     true,
		},
		{
			name:       "Valid path with UUIDs",
			path:       "/api/rooms/550e8400-e29b-41d4-a716-446655440000/bots/6ba7b810-9dad-11d1-80b4-00c04fd430c8",
			wantRoomID: "550e8400-e29b-41d4-a716-446655440000",
			wantBotID:  "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
			wantOk:     true,
		},
		{
			name:   "Invalid path - missing bot ID",
			path:   "/api/rooms/room123/bots",
			wantOk: false,
		},
		{
			name:   "Invalid path - extra segments",
			path:   "/api/rooms/room123/bots/bot456/extra",
			wantOk: false,
		},
		{
			name:   "Invalid path - wrong prefix",
			path:   "/rooms/room123/bots/bot456",
			wantOk: false,
		},
		{
			name:   "Empty room ID",
			path:   "/api/rooms//bots/bot456",
			wantOk: false,
		},
		{
			name:   "Empty bot ID",
			path:   "/api/rooms/room123/bots/",
			wantOk: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			roomID, botID, ok := extractRemoveBotPathParams(tt.path)
			if ok != tt.wantOk {
				t.Errorf("extractRemoveBotPathParams() ok = %v, want %v", ok, tt.wantOk)
			}
			if ok && roomID != tt.wantRoomID {
				t.Errorf("extractRemoveBotPathParams() roomID = %v, want %v", roomID, tt.wantRoomID)
			}
			if ok && botID != tt.wantBotID {
				t.Errorf("extractRemoveBotPathParams() botID = %v, want %v", botID, tt.wantBotID)
			}
		})
	}
}

func TestHandleAddBot(t *testing.T) {
	// Create a mock Bot Service
	mockBotService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/bots/spawn" && r.Method == http.MethodPost {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"success": true,
				"bot_id":  "bot_test_123",
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockBotService.Close()

	// Set BOT_SERVICE_URL to mock server
	t.Setenv("BOT_SERVICE_URL", mockBotService.URL)

	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		tokenLocation  string // "header", "bearer"
		request        AddBotRequest
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name:          "Valid rule-based bot request with X-Player-Token",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType:    "rule_based",
				PlayerName: "TestBot",
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:          "Valid neural_network bot request with Bearer token",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "bearer",
			request: AddBotRequest{
				BotType:    "neural_network",
				ModelID:    "model_v1",
				PlayerName: "NeuralBot",
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:          "Missing player token",
			url:           "/api/rooms/" + roomID + "/bots",
			tokenLocation: "",
			request: AddBotRequest{
				BotType: "rule_based",
			},
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:          "Invalid player token",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         "invalid-token",
			tokenLocation: "header",
			request: AddBotRequest{
				BotType: "rule_based",
			},
			wantStatusCode: http.StatusForbidden,
			wantSuccess:    false,
			wantError:      "Player token is not authorized for this room",
		},
		{
			name:          "Room not found",
			url:           "/api/rooms/nonexistent-room-id/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType: "rule_based",
			},
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:          "Invalid bot type",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType: "invalid_type",
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid botType",
		},
		{
			name:          "Longest player name",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType:    "rule_based",
				PlayerName: strings.Repeat("é", MaxPlayerNameLength),
			},
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:          "Player name too long",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType:    "rule_based",
				PlayerName: strings.Repeat("é", MaxPlayerNameLength+1),
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "PlayerName must have at most 64 characters",
		},
		{
			name:          "Player name that ends in a difficulty mark",
			url:           "/api/rooms/" + roomID + "/bots",
			token:         playerToken,
			tokenLocation: "header",
			request: AddBotRequest{
				BotType:    "rule_based",
				PlayerName: "X (H)",
			},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      `PlayerName cannot end in " (H)"`,
		},
		{
			name:           "Invalid URL format",
			url:            "/api/rooms/" + roomID,
			token:          playerToken,
			tokenLocation:  "header",
			request:        AddBotRequest{BotType: "rule_based"},
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, _ := json.Marshal(tt.request)
			req := httptest.NewRequest(http.MethodPost, tt.url, bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")

			switch tt.tokenLocation {
			case "header":
				req.Header.Set("X-Player-Token", tt.token)
			case "bearer":
				req.Header.Set("Authorization", "Bearer "+tt.token)
			}

			rr := httptest.NewRecorder()
			server.HandleAddBot(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleAddBot() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response AddBotResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleAddBot() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleAddBot() error = %q, want to contain %q", response.Error, tt.wantError)
			}

			if tt.wantSuccess && response.BotID == "" {
				t.Error("HandleAddBot() botId should not be empty for successful requests")
			}
		})
	}
}

// Not parallel: it sets BOT_SERVICE_URL.
func TestHandleAddBot_Difficulty(t *testing.T) {
	var sent []map[string]any // The bot_config of every request to the Bot Service
	botService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			BotConfig map[string]any `json:"bot_config"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("request to the Bot Service: %v", err)
		}
		sent = append(sent, body.BotConfig)
		writeJSON(w, botServiceSpawnResponse{Success: true, BotID: "bot"})
	}))
	t.Cleanup(botService.Close)
	t.Setenv("BOT_SERVICE_URL", botService.URL)

	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	addBot := func(token string, request map[string]any) *httptest.ResponseRecorder {
		sent = nil
		return doJSON(t, st.server.HandleAddBot, http.MethodPost, "/api/rooms/"+room.ID+"/bots",
			request, map[string]string{"X-Player-Token": token})
	}

	longest := strings.Repeat("é", 60)
	for _, tt := range []struct {
		name    string
		request map[string]any
		want    map[string]any
	}{
		{
			"AC2.1: the service gets the difficulty, and no bot_type",
			map[string]any{"difficulty": "hard", "playerName": "Bot 1"},
			map[string]any{"difficulty": "hard", "player_name": "Bot 1"},
		},
		{
			"without a name",
			map[string]any{"difficulty": "easy"},
			map[string]any{"difficulty": "easy", "player_name": "Bot"},
		},
		{
			"longest name",
			map[string]any{"difficulty": "medium", "playerName": longest},
			map[string]any{"difficulty": "medium", "player_name": longest},
		},
		{
			"a name is sent as it is",
			map[string]any{"botType": "rule_based", "playerName": "X (H) 2 "},
			map[string]any{"bot_type": "rule_based", "player_name": "X (H) 2 "},
		},
		{
			"a botType request has no difficulty",
			map[string]any{"botType": "rule_based", "playerName": "Bot (X)"},
			map[string]any{"bot_type": "rule_based", "player_name": "Bot (X)"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			assertStatus(t, addBot(created.PlayerToken, tt.request), http.StatusOK)
			if want := []map[string]any{tt.want}; !reflect.DeepEqual(sent, want) {
				t.Errorf("bot_config sent = %v, want %v", sent, want)
			}
		})
	}

	const (
		wantDifficulty = "difficulty must be 'easy', 'medium' or 'hard'"
		wantNoModel    = "difficulty cannot be combined with modelId or generation"
	)
	for _, tt := range []struct {
		name    string
		request map[string]any
		want    string
	}{
		{"unknown difficulty", map[string]any{"difficulty": "brutal"}, wantDifficulty},
		{"difficulty in another case", map[string]any{"difficulty": "Hard"}, wantDifficulty},
		{"difficulty and botType", map[string]any{"difficulty": "hard", "botType": "rule_based"},
			"difficulty cannot be combined with botType"},
		{"difficulty and modelId", map[string]any{"difficulty": "hard", "modelId": "model"}, wantNoModel},
		{"difficulty and generation", map[string]any{"difficulty": "hard", "generation": 0}, wantNoModel},
		{"neither difficulty nor botType", map[string]any{"playerName": "Bot 1"},
			"difficulty or botType is required"},
		{"name too long with its mark", map[string]any{"difficulty": "hard", "playerName": longest + "é"},
			"PlayerName must have at most 60 characters"},
		{"mark in the name, difficulty", map[string]any{"difficulty": "hard", "playerName": "X (H)"},
			`PlayerName cannot end in " (H)"`},
		{"mark in the name, botType", map[string]any{"botType": "rule_based", "playerName": "X (H)"},
			`PlayerName cannot end in " (H)"`},
		{"mark of another difficulty", map[string]any{"difficulty": "hard", "playerName": "X (E)"},
			`PlayerName cannot end in " (E)"`},
		{"medium mark", map[string]any{"botType": "rule_based", "playerName": "X (M)"},
			`PlayerName cannot end in " (M)"`},
		{"mark and a space", map[string]any{"botType": "rule_based", "playerName": "X (H) "},
			`PlayerName cannot end in " (H)"`},
		{"mark and a zero-width space", map[string]any{"botType": "rule_based", "playerName": "X (H)\u200b"},
			`PlayerName cannot end in " (H)"`},
		{"mark after a no-break space", map[string]any{"botType": "rule_based", "playerName": "X\u00a0(H)"},
			`PlayerName cannot end in " (H)"`},
	} {
		t.Run("AC2.2: "+tt.name, func(t *testing.T) {
			assertRefused(t, addBot(created.PlayerToken, tt.request), http.StatusBadRequest, tt.want)
			if len(sent) != 0 {
				t.Errorf("the Bot Service got %v, want no request", sent)
			}
		})
	}

	t.Run("AC2.3: not the game master", func(t *testing.T) {
		rr := addBot(second.PlayerToken, map[string]any{"difficulty": "hard"})
		assertRefused(t, rr, http.StatusForbidden, "Only the game master can do that")
		if len(sent) != 0 {
			t.Errorf("the Bot Service got %v, want no request", sent)
		}
	})
}

func TestHandleAddBot_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	// GET of the path lists the bots, see TestHandleListBots
	methods := []string{http.MethodPut, http.MethodDelete, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/bots", nil)
			rr := httptest.NewRecorder()

			server.HandleAddBot(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleAddBot() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleAddBot_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/bots", nil)
	rr := httptest.NewRecorder()

	server.HandleAddBot(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleAddBot() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "GET, POST, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleAddBot_DefaultPlayerName(t *testing.T) {
	// Track what player_name was received by the mock Bot Service
	var receivedPlayerName string

	mockBotService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/bots/spawn" && r.Method == http.MethodPost {
			// Parse the incoming request to check player_name
			var reqBody struct {
				BotConfig struct {
					PlayerName string `json:"player_name"`
				} `json:"bot_config"`
			}
			if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
				t.Errorf("Failed to decode request body: %v", err)
			}
			receivedPlayerName = reqBody.BotConfig.PlayerName

			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"success": true,
				"bot_id":  "bot_test_default",
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockBotService.Close()

	t.Setenv("BOT_SERVICE_URL", mockBotService.URL)

	server := NewServer()

	// Create a game first
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}

	// Send AddBot request WITHOUT a PlayerName (should default to "Bot")
	addBotReq := AddBotRequest{
		BotType: "rule_based",
		// PlayerName intentionally omitted
	}
	body, _ := json.Marshal(addBotReq)
	req := httptest.NewRequest(http.MethodPost, "/api/rooms/"+createResp.RoomID+"/bots", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Player-Token", createResp.PlayerToken)

	rr := httptest.NewRecorder()
	server.HandleAddBot(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleAddBot() status = %v, want %v", rr.Code, http.StatusOK)
	}

	// Verify the Bot Service received "Bot" as the player_name
	if receivedPlayerName != "Bot" {
		t.Errorf("Bot Service received player_name = %q, want %q", receivedPlayerName, "Bot")
	}
}

func TestHandleAddBot_BotServiceUnavailable(t *testing.T) {
	// Set BOT_SERVICE_URL to an unreachable address
	t.Setenv("BOT_SERVICE_URL", "http://localhost:59999")

	server := NewServer()

	// Create a game first
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	_ = json.NewDecoder(createRR.Body).Decode(&createResp)

	// Try to add a bot
	addBotReq := AddBotRequest{
		BotType:    "rule_based",
		PlayerName: "TestBot",
	}
	body, _ := json.Marshal(addBotReq)
	req := httptest.NewRequest(http.MethodPost, "/api/rooms/"+createResp.RoomID+"/bots", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Player-Token", createResp.PlayerToken)

	rr := httptest.NewRecorder()
	server.HandleAddBot(rr, req)

	if rr.Code != http.StatusServiceUnavailable {
		t.Errorf("HandleAddBot() status = %v, want %v", rr.Code, http.StatusServiceUnavailable)
	}

	var response AddBotResponse
	_ = json.NewDecoder(rr.Body).Decode(&response)

	if response.Success {
		t.Error("HandleAddBot() success should be false when Bot Service is unavailable")
	}
	if !strings.Contains(response.Error, "Bot Service unavailable") {
		t.Errorf("HandleAddBot() error = %q, want to contain 'Bot Service unavailable'", response.Error)
	}
}

func TestHandleRemoveBot(t *testing.T) {
	// Create a mock Bot Service
	mockBotService := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/bots/") && r.Method == http.MethodDelete {
			botID := strings.TrimPrefix(r.URL.Path, "/bots/")
			if botID == "nonexistent-bot" {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"success": true,
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer mockBotService.Close()

	// Set BOT_SERVICE_URL to mock server
	t.Setenv("BOT_SERVICE_URL", mockBotService.URL)

	server := NewServer()

	// First create a game to get a valid room and player token
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	if err := json.NewDecoder(createRR.Body).Decode(&createResp); err != nil {
		t.Fatalf("Failed to decode create game response: %v", err)
	}
	if !createResp.Success {
		t.Fatalf("Failed to create test game: %s", createResp.Error)
	}

	roomID := createResp.RoomID
	playerToken := createResp.PlayerToken

	tests := []struct {
		name           string
		url            string
		token          string
		tokenLocation  string
		wantStatusCode int
		wantSuccess    bool
		wantError      string
	}{
		{
			name:           "Valid remove bot request with X-Player-Token",
			url:            "/api/rooms/" + roomID + "/bots/bot123",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Valid remove bot request with Bearer token",
			url:            "/api/rooms/" + roomID + "/bots/bot456",
			token:          playerToken,
			tokenLocation:  "bearer",
			wantStatusCode: http.StatusOK,
			wantSuccess:    true,
		},
		{
			name:           "Missing player token",
			url:            "/api/rooms/" + roomID + "/bots/bot123",
			tokenLocation:  "",
			wantStatusCode: http.StatusUnauthorized,
			wantSuccess:    false,
			wantError:      "Player token is required",
		},
		{
			name:           "Invalid player token",
			url:            "/api/rooms/" + roomID + "/bots/bot123",
			token:          "invalid-token",
			tokenLocation:  "header",
			wantStatusCode: http.StatusForbidden,
			wantSuccess:    false,
			wantError:      "Player token is not authorized for this room",
		},
		{
			name:           "Room not found",
			url:            "/api/rooms/nonexistent-room-id/bots/bot123",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Room not found",
		},
		{
			name:           "Bot not found in Bot Service",
			url:            "/api/rooms/" + roomID + "/bots/nonexistent-bot",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusNotFound,
			wantSuccess:    false,
			wantError:      "Bot not found",
		},
		{
			name:           "Invalid URL format - missing bot ID",
			url:            "/api/rooms/" + roomID + "/bots",
			token:          playerToken,
			tokenLocation:  "header",
			wantStatusCode: http.StatusBadRequest,
			wantSuccess:    false,
			wantError:      "Invalid URL format",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodDelete, tt.url, nil)

			switch tt.tokenLocation {
			case "header":
				req.Header.Set("X-Player-Token", tt.token)
			case "bearer":
				req.Header.Set("Authorization", "Bearer "+tt.token)
			}

			rr := httptest.NewRecorder()
			server.HandleRemoveBot(rr, req)

			if rr.Code != tt.wantStatusCode {
				t.Errorf("HandleRemoveBot() status = %v, want %v", rr.Code, tt.wantStatusCode)
			}

			var response RemoveBotResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}

			if response.Success != tt.wantSuccess {
				t.Errorf("HandleRemoveBot() success = %v, want %v", response.Success, tt.wantSuccess)
			}

			if tt.wantError != "" && !strings.Contains(response.Error, tt.wantError) {
				t.Errorf("HandleRemoveBot() error = %q, want to contain %q", response.Error, tt.wantError)
			}
		})
	}
}

func TestHandleRemoveBot_MethodNotAllowed(t *testing.T) {
	server := NewServer()

	methods := []string{http.MethodGet, http.MethodPost, http.MethodPut, http.MethodPatch}

	for _, method := range methods {
		t.Run(method, func(t *testing.T) {
			req := httptest.NewRequest(method, "/api/rooms/test-room/bots/bot123", nil)
			rr := httptest.NewRecorder()

			server.HandleRemoveBot(rr, req)

			if rr.Code != http.StatusMethodNotAllowed {
				t.Errorf("HandleRemoveBot() with %s status = %v, want %v", method, rr.Code, http.StatusMethodNotAllowed)
			}
		})
	}
}

func TestHandleRemoveBot_CORSPreflight(t *testing.T) {
	server := NewServer()

	req := httptest.NewRequest(http.MethodOptions, "/api/rooms/test-room/bots/bot123", nil)
	rr := httptest.NewRecorder()

	server.HandleRemoveBot(rr, req)

	if rr.Code != http.StatusOK {
		t.Errorf("HandleRemoveBot() OPTIONS status = %v, want %v", rr.Code, http.StatusOK)
	}

	if rr.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Error("Missing or incorrect Access-Control-Allow-Origin header")
	}
	if rr.Header().Get("Access-Control-Allow-Methods") != "DELETE, OPTIONS" {
		t.Error("Missing or incorrect Access-Control-Allow-Methods header")
	}
}

func TestHandleRemoveBot_BotServiceUnavailable(t *testing.T) {
	// Set BOT_SERVICE_URL to an unreachable address
	t.Setenv("BOT_SERVICE_URL", "http://localhost:59999")

	server := NewServer()

	// Create a game first
	createReq := CreateGameHTTPRequest{
		PlayerName: "TestPlayer",
		RoomName:   "TestRoom",
		MapType:    "default",
	}
	createBody, _ := json.Marshal(createReq)
	createHttpReq := httptest.NewRequest(http.MethodPost, "/api/createGame", bytes.NewReader(createBody))
	createHttpReq.Header.Set("Content-Type", "application/json")
	createRR := httptest.NewRecorder()
	server.HandleCreateGame(createRR, createHttpReq)

	var createResp CreateGameHTTPResponse
	_ = json.NewDecoder(createRR.Body).Decode(&createResp)

	// Try to remove a bot
	req := httptest.NewRequest(http.MethodDelete, "/api/rooms/"+createResp.RoomID+"/bots/bot123", nil)
	req.Header.Set("X-Player-Token", createResp.PlayerToken)

	rr := httptest.NewRecorder()
	server.HandleRemoveBot(rr, req)

	if rr.Code != http.StatusServiceUnavailable {
		t.Errorf("HandleRemoveBot() status = %v, want %v", rr.Code, http.StatusServiceUnavailable)
	}

	var response RemoveBotResponse
	_ = json.NewDecoder(rr.Body).Decode(&response)

	if response.Success {
		t.Error("HandleRemoveBot() success should be false when Bot Service is unavailable")
	}
	if !strings.Contains(response.Error, "Bot Service unavailable") {
		t.Errorf("HandleRemoveBot() error = %q, want to contain 'Bot Service unavailable'", response.Error)
	}
}

func TestHandleGetMaps_ShippedMaps_LayoutFillsCanvas(t *testing.T) {
	t.Parallel()
	server := NewServer()
	rr := httptest.NewRecorder()
	server.HandleGetMaps(rr, httptest.NewRequest(http.MethodGet, "/api/maps", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d: %s", rr.Code, http.StatusOK, rr.Body.String())
	}

	var response GetMapsResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if len(response.Maps) == 0 {
		t.Fatal("no maps")
	}
	cell := int(constants.BlockSizeUnitPixels)
	for _, m := range response.Maps {
		if m.Theme == "" {
			t.Errorf("map %q has no theme", m.Type)
		}
		if len(m.Layout)*cell != m.CanvasSizeY {
			t.Errorf("map %q has %d rows for a canvas %d high", m.Type, len(m.Layout), m.CanvasSizeY)
		}
		for y, row := range m.Layout {
			if len(row)*cell != m.CanvasSizeX || strings.Trim(row, "B.JSC") != "" {
				t.Errorf("map %q row %d is %q, for a canvas %d wide", m.Type, y, row, m.CanvasSizeX)
			}
		}
		if !strings.Contains(strings.Join(m.Layout, ""), "B") {
			t.Errorf("map %q has no blocks", m.Type)
		}
	}
}

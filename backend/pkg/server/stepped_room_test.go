package server

import (
	"bytes"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// newSteppedServer returns a server with the training step API enabled.
func newSteppedServer(t *testing.T) *Server {
	t.Helper()
	return NewServer(WithTrainingStepAPI(true))
}

// doJSON sends body as JSON to handler and returns the recorded response.
func doJSON(t *testing.T, handler http.HandlerFunc, method, path string, body any, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("Failed to marshal request: %v", err)
	}
	req := httptest.NewRequest(method, path, bytes.NewReader(encoded))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rr := httptest.NewRecorder()
	handler(rr, req)
	return rr
}

// createSteppedRoom creates a stepped training room on the default map through the handler.
func createSteppedRoom(t *testing.T, s *Server, seed *int64) CreateGameHTTPResponse {
	t.Helper()
	rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
		PlayerName:   "first",
		RoomName:     "stepped",
		MapType:      "default",
		TrainingMode: true,
		Stepped:      true,
		Seed:         seed,
	}, nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("create stepped room: status %d, body %s", rr.Code, rr.Body.String())
	}
	var resp CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("Failed to decode create response: %v", err)
	}
	return resp
}

// joinRoom joins a player (or spectator) to the room through the handler.
func joinRoom(t *testing.T, s *Server, created CreateGameHTTPResponse, name string, spectator bool) JoinGameHTTPResponse {
	t.Helper()
	rr := doJSON(t, s.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
		PlayerName:   name,
		RoomCode:     created.RoomCode,
		RoomPassword: created.RoomPassword,
		IsSpectator:  spectator,
	}, nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("join room: status %d, body %s", rr.Code, rr.Body.String())
	}
	var resp JoinGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("Failed to decode join response: %v", err)
	}
	return resp
}

func mustRoom(t *testing.T, s *Server, roomID string) *GameRoom {
	t.Helper()
	room, exists := s.GetRoom(roomID)
	if !exists {
		t.Fatalf("room %s not found", roomID)
	}
	return room
}

func TestSteppedRoom_NoStep_StateDoesNotChange(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	created := createSteppedRoom(t, s, nil)
	joinRoom(t, s, created, "second", false)
	room := mustRoom(t, s, created.RoomID)

	if !room.IsStepped() {
		t.Fatal("room created with stepped: true is not a stepped room")
	}
	if room.tickStopChan != nil {
		t.Fatal("stepped room has a tick goroutine")
	}

	// Set the first player moving, so any background advancement would show.
	player := roomPlayer(t, room, created.PlayerID)
	player.SetState(constants.StateDx, 300.0)

	before := room.GetAllGameObjectStates()
	time.Sleep(time.Second)
	after := room.GetAllGameObjectStates()
	if !reflect.DeepEqual(before, after) {
		t.Errorf("stepped room state changed with no step over one real second:\nbefore %v\nafter  %v", before, after)
	}
}

func TestHandleCreateGame_Stepped_Validation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		flagOn        bool
		trainingMode  bool
		stepped       bool
		teams         bool
		wantStatus    int
		wantErrorText string
	}{
		{name: "stepped without trainingMode", stepped: true, flagOn: true, trainingMode: false, wantStatus: http.StatusBadRequest, wantErrorText: "trainingMode"},
		{name: "stepped with the flag off", stepped: true, flagOn: false, trainingMode: true, wantStatus: http.StatusBadRequest, wantErrorText: TrainingStepAPIEnvVar},
		{name: "stepped without trainingMode and with the flag off", stepped: true, flagOn: false, trainingMode: false, wantStatus: http.StatusBadRequest},
		{name: "stepped training room with the flag on", stepped: true, flagOn: true, trainingMode: true, wantStatus: http.StatusOK},
		{name: "stepped training room with teams", stepped: true, flagOn: true, trainingMode: true, teams: true, wantStatus: http.StatusOK},
		{name: "teams alone", stepped: false, flagOn: true, teams: true, wantStatus: http.StatusBadRequest, wantErrorText: "teams requires roundsToWin or stepped"},
		{name: "teams in a training room that is not stepped", stepped: false, flagOn: true, trainingMode: true, teams: true, wantStatus: http.StatusBadRequest, wantErrorText: "teams requires roundsToWin or stepped"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := NewServer(WithTrainingStepAPI(tt.flagOn))
			rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
				PlayerName:   "p",
				RoomName:     "r",
				MapType:      "default",
				TrainingMode: tt.trainingMode,
				Stepped:      tt.stepped,
				Teams:        tt.teams,
			}, nil)
			if rr.Code != tt.wantStatus {
				t.Fatalf("status = %d, want %d; body %s", rr.Code, tt.wantStatus, rr.Body.String())
			}
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}
			if tt.wantStatus != http.StatusOK {
				if resp.Success {
					t.Error("success = true on a rejected request")
				}
				if !strings.Contains(resp.Error, tt.wantErrorText) {
					t.Errorf("error = %q, want it to mention %q", resp.Error, tt.wantErrorText)
				}
				if ids := s.roomManager.GetGameRoomIDs(); len(ids) != 0 {
					t.Errorf("rejected request left rooms behind: %v", ids)
				}
				return
			}
			if !resp.Stepped {
				t.Error("response stepped = false for a stepped room")
			}
			room := mustRoom(t, s, resp.RoomID)
			if !room.IsStepped() || room.tickStopChan != nil {
				t.Errorf("room stepped = %v, tick loop running = %v; want a stepped room with no tick loop", room.IsStepped(), room.tickStopChan != nil)
			}
			if room.teams != tt.teams || room.match != nil {
				t.Errorf("room teams = %v, match = %v; want teams %v and no match", room.teams, room.match, tt.teams)
			}
			// The creator of a room with teams is on team 1
			wantTeams := map[string]int{resp.PlayerID: game_objects.NoTeam}
			if tt.teams {
				wantTeams[resp.PlayerID] = game_objects.Team1
			}
			if got := teamsOf(room); !maps.Equal(got, wantTeams) {
				t.Errorf("teams = %v, want %v", got, wantTeams)
			}
		})
	}
}

func TestHandleCreateGame_SteppedRoomCap(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	request := CreateGameHTTPRequest{PlayerName: "p", RoomName: "r", MapType: "default", TrainingMode: true, Stepped: true}
	var firstRoomID string
	for i := range MaxSteppedRooms {
		rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
		if rr.Code != http.StatusOK {
			t.Fatalf("stepped room %d: status %d, body %s", i+1, rr.Code, rr.Body.String())
		}
		if i == 0 {
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}
			firstRoomID = resp.RoomID
		}
	}

	rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
	if rr.Code != http.StatusTooManyRequests {
		t.Fatalf("stepped room %d: status = %d, want %d; body %s", MaxSteppedRooms+1, rr.Code, http.StatusTooManyRequests, rr.Body.String())
	}
	if got := len(s.roomManager.GetGameRoomIDs()); got != MaxSteppedRooms {
		t.Errorf("rooms after the rejected create = %d, want %d", got, MaxSteppedRooms)
	}

	// The cap counts rooms in existence: a wall-clock room is still allowed, and
	// removing a stepped room frees a place.
	wallClock := request
	wallClock.Stepped = false
	if rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", wallClock, nil); rr.Code != http.StatusOK {
		t.Errorf("wall-clock room at the stepped cap: status = %d, want 200", rr.Code)
	}
	s.roomManager.RemoveGameRoom(firstRoomID)
	if rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil); rr.Code != http.StatusOK {
		t.Errorf("stepped room after one was removed: status = %d, want 200", rr.Code)
	}
}

func TestSteppedRoom_LegacyInputEndpoints_Conflict(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	created := createSteppedRoom(t, s, nil)
	room := mustRoom(t, s, created.RoomID)
	auth := map[string]string{"X-Player-Token": created.PlayerToken}

	tests := []struct {
		name    string
		handler http.HandlerFunc
		path    string
		body    any
	}{
		{
			name:    "bot action",
			handler: s.HandleBotAction,
			path:    "/api/rooms/" + created.RoomID + "/players/" + created.PlayerID + "/action",
			body:    types.BotActionRequest{Actions: []types.BotAction{{Type: "key", Key: "D", IsDown: true}}},
		},
		{
			name:    "reset",
			handler: s.HandleResetGame,
			path:    "/api/rooms/" + created.RoomID + "/reset",
			body:    ResetGameHTTPRequest{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			before := room.GetAllGameObjectStates()
			episode := room.GetTrainingEpisode()

			rr := doJSON(t, tt.handler, http.MethodPost, tt.path, tt.body, auth)
			if rr.Code != http.StatusConflict {
				t.Fatalf("status = %d, want %d; body %s", rr.Code, http.StatusConflict, rr.Body.String())
			}
			var resp struct {
				Success bool   `json:"success"`
				Error   string `json:"error"`
			}
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatalf("Failed to decode response: %v", err)
			}
			if resp.Success || resp.Error == "" {
				t.Errorf("response = %+v, want success false with an error", resp)
			}
			if after := room.GetAllGameObjectStates(); !reflect.DeepEqual(before, after) {
				t.Errorf("room state changed:\nbefore %v\nafter  %v", before, after)
			}
			if got := room.GetTrainingEpisode(); got != episode {
				t.Errorf("training episode = %d, want %d (no reset)", got, episode)
			}
		})
	}
}

func TestSteppedRoom_WebSocketInput_Dropped(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	created := createSteppedRoom(t, s, nil)
	room := mustRoom(t, s, created.RoomID)
	conn := &Connection{ID: "conn", RoomID: created.RoomID, PlayerID: created.PlayerID}

	before := room.GetAllGameObjectStates()
	s.handleKeyStatus(conn, types.KeyStatusRequest{Key: "D", IsDown: true})
	s.handleClientState(conn, types.ClientStateRequest{Direction: 1.0})
	s.handlePlayerClick(conn, types.PlayerClickRequest{X: 600, Y: 200, IsDown: true, Button: 0})
	if after := room.GetAllGameObjectStates(); !reflect.DeepEqual(before, after) {
		t.Errorf("WebSocket input changed a stepped room:\nbefore %v\nafter  %v", before, after)
	}
}

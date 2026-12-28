package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// stepRoomResult is a room entry of a training step response, decoded for tests.
type stepRoomResult struct {
	RoomID       string                            `json:"roomId"`
	SimTimeMs    *int64                            `json:"simTimeMs"`
	ObjectStates map[string]map[string]interface{} `json:"objectStates"`
	PlayerStats  map[string]PlayerStats            `json:"playerStats"`
	RoomEffects  map[string]float64                `json:"roomEffects"`
	Lava         *types.LavaInfo                   `json:"lava"`
	Cloaked      map[string]map[string]interface{} `json:"cloaked"`
	ErrorCode    string                            `json:"errorCode"`
	Error        string                            `json:"error"`
}

type stepResponse struct {
	Success bool             `json:"success"`
	Rooms   []stepRoomResult `json:"rooms"`
	Error   string           `json:"error"`
}

// steppedPair is a stepped room on the default map with two players.
type steppedPair struct {
	room                    *GameRoom
	created                 CreateGameHTTPResponse
	firstID, secondID       string
	firstToken, secondToken string
}

func newSteppedPair(t *testing.T, s *Server, seed *int64) steppedPair {
	t.Helper()
	created := createSteppedRoom(t, s, seed)
	joined := joinRoom(t, s, created, "second", false)
	return steppedPair{
		room:        mustRoom(t, s, created.RoomID),
		created:     created,
		firstID:     created.PlayerID,
		secondID:    joined.PlayerID,
		firstToken:  created.PlayerToken,
		secondToken: joined.PlayerToken,
	}
}

// entry returns a non-reset room entry for the pair with the given actions.
func (p steppedPair) entry(actions map[string][]types.BotAction) TrainingStepRoomRequest {
	return TrainingStepRoomRequest{RoomID: p.room.ID, PlayerToken: p.firstToken, Actions: actions}
}

// postStepRaw posts a raw body to the training step handler.
func postStepRaw(t *testing.T, s *Server, body []byte) (*httptest.ResponseRecorder, stepResponse) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/api/training/step", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	s.HandleTrainingStep(rr, req)
	var resp stepResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("Failed to decode step response (status %d): %v; body %s", rr.Code, err, rr.Body.String())
	}
	return rr, resp
}

// postStep posts a training step request and returns the decoded response.
func postStep(t *testing.T, s *Server, req TrainingStepRequest) (*httptest.ResponseRecorder, stepResponse) {
	t.Helper()
	body, err := json.Marshal(req)
	if err != nil {
		t.Fatalf("Failed to marshal step request: %v", err)
	}
	return postStepRaw(t, s, body)
}

// mustStep posts a training step request that must succeed for every room.
func mustStep(t *testing.T, s *Server, ticks int, entries ...TrainingStepRoomRequest) []stepRoomResult {
	t.Helper()
	rr, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: ticks, Rooms: entries})
	if rr.Code != http.StatusOK || !resp.Success {
		t.Fatalf("step: status %d, body %s", rr.Code, rr.Body.String())
	}
	for _, room := range resp.Rooms {
		if room.ErrorCode != "" {
			t.Fatalf("step: room %s failed: %s %s", room.RoomID, room.ErrorCode, room.Error)
		}
	}
	return resp.Rooms
}

func keyAction(key string, isDown bool) types.BotAction {
	return types.BotAction{Type: "key", Key: key, IsDown: isDown}
}

func stateFloat(t *testing.T, states map[string]map[string]interface{}, id, key string) float64 {
	t.Helper()
	state, ok := states[id]
	if !ok {
		t.Fatalf("object %s missing from objectStates", id)
	}
	value, ok := state[key].(float64)
	if !ok {
		t.Fatalf("object %s state %q = %v, want a number", id, key, state[key])
	}
	return value
}

func storedDx(t *testing.T, room *GameRoom, playerID string) float64 {
	t.Helper()
	dx, _ := roomPlayer(t, room, playerID).GetStateValue(constants.StateDx)
	return dx.(float64)
}

func TestHandleTrainingStep_HeldRight_AdvancesEightyMillis(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	// Put the first player in open air, clear of every block, so nothing stops it.
	first := roomPlayer(t, pair.room, pair.firstID)
	first.SetState(constants.StateX, 400.0)
	first.SetState(constants.StateY, 200.0)
	simBefore := pair.room.SimTimeMs()

	results := mustStep(t, s, 4, pair.entry(map[string][]types.BotAction{pair.firstID: {keyAction("D", true)}}))

	got := results[0]
	if got.SimTimeMs == nil || *got.SimTimeMs != simBefore+80 {
		t.Fatalf("simTimeMs = %v, want %d", got.SimTimeMs, simBefore+80)
	}
	if moved := stateFloat(t, got.ObjectStates, pair.firstID, constants.StateX) - 400.0; math.Abs(moved-24) > 1e-9 {
		t.Errorf("player moved %v px along x, want 24 (300 px/s over 80 ms)", moved)
	}
}

func TestHandleTrainingStep_Kill_StatsAndEventInSameResponse(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	killer, victim := roomPlayer(t, pair.room, pair.firstID), roomPlayer(t, pair.room, pair.secondID)
	placeArrowOnVictim(t, pair.room, killer, victim)

	results := mustStep(t, s, 1, pair.entry(nil))

	stats := results[0].PlayerStats
	if stats[pair.firstID].Kills != 1 || stats[pair.firstID].Deaths != 0 {
		t.Errorf("shooter stats = %+v, want 1 kill and no deaths", stats[pair.firstID])
	}
	if stats[pair.secondID].Deaths != 1 || stats[pair.secondID].Kills != 0 {
		t.Errorf("victim stats = %+v, want 1 death and no kills", stats[pair.secondID])
	}
	if dead, _ := results[0].ObjectStates[pair.secondID][constants.StateDead].(bool); !dead {
		t.Errorf("victim state dead = %v in the same response, want true", results[0].ObjectStates[pair.secondID][constants.StateDead])
	}
}

func TestHandleTrainingStep_DisableRespawn_DeadUntilReset(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
		PlayerName:          "first",
		RoomName:            "stepped",
		MapType:             "default",
		TrainingMode:        true,
		Stepped:             true,
		DisableRespawnTimer: true,
		DisableRespawn:      true,
	}, nil)
	var created CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil || rr.Code != http.StatusOK {
		t.Fatalf("create stepped room: status %d, error %v, body %s", rr.Code, err, rr.Body.String())
	}
	if !created.DisableRespawn {
		t.Error("the response does not confirm disableRespawn")
	}
	victimID := joinRoom(t, s, created, "second", false).PlayerID
	room := mustRoom(t, s, created.RoomID)
	placeArrowOnVictim(t, room, roomPlayer(t, room, created.PlayerID), roomPlayer(t, room, victimID))
	entry := TrainingStepRoomRequest{RoomID: room.ID, PlayerToken: created.PlayerToken}

	// 10 s of sim time, twice the respawn time
	var result stepRoomResult
	for range 10 {
		result = mustStep(t, s, 50, entry)[0]
	}
	if !stateBool(t, result.ObjectStates, victimID, constants.StateDead) {
		t.Error("the victim has respawned, want it dead until the reset")
	}
	if deaths := result.PlayerStats[victimID].Deaths; deaths != 1 {
		t.Errorf("victim deaths = %d, want 1", deaths)
	}

	entry.Reset = true
	if result = mustStep(t, s, 1, entry)[0]; stateBool(t, result.ObjectStates, victimID, constants.StateDead) {
		t.Error("the victim is dead after the reset, want it alive")
	}
}

func TestHandleCreateGame_DisableRespawnWithoutStepped_BadRequest(t *testing.T) {
	t.Parallel()

	rr := doJSON(t, newSteppedServer(t).HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
		PlayerName:     "first",
		RoomName:       "training",
		MapType:        "default",
		TrainingMode:   true,
		DisableRespawn: true,
	}, nil)
	if rr.Code != http.StatusBadRequest || !strings.Contains(rr.Body.String(), "disableRespawn requires stepped") {
		t.Errorf("status %d, body %s, want 400 naming stepped", rr.Code, rr.Body.String())
	}
}

func TestHandleTrainingStep_Stomp_CountsOnce(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
		PlayerName:          "first",
		RoomName:            "stepped",
		MapType:             "default",
		TrainingMode:        true,
		Stepped:             true,
		DisableRespawnTimer: true,
	}, nil)
	var created CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil || rr.Code != http.StatusOK {
		t.Fatalf("create stepped room: status %d, error %v, body %s", rr.Code, err, rr.Body.String())
	}
	victimID := joinRoom(t, s, created, "second", false).PlayerID
	room := mustRoom(t, s, created.RoomID)
	stomper := roomPlayer(t, room, created.PlayerID)
	placePlayer(room, stomper, openX, groundY-60)
	stomper.SetState(constants.StateDy, fastestFall)
	placePlayer(room, roomPlayer(t, room, victimID), openX, groundY)

	// The first tick checks where they are, the second one brings them together, and the
	// rest must not count it again
	results := mustStep(t, s, 10, TrainingStepRoomRequest{RoomID: room.ID, PlayerToken: created.PlayerToken})

	want := map[string]PlayerStats{created.PlayerID: stompStats(1), victimID: {Deaths: 1}}
	if stats := results[0].PlayerStats; !reflect.DeepEqual(stats, want) {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}
	if stateBool(t, results[0].ObjectStates, victimID, constants.StateDead) {
		t.Error("the victim is dead after the step, want it respawned at once")
	}
	if kills := room.GetKillCount(); kills != 1 {
		t.Errorf("training kill count = %d, want 1", kills)
	}
}

func TestHandleTrainingStep_ActionCounts_CountEachActionOnce(t *testing.T) {
	t.Parallel()

	rightClick := types.BotAction{Type: "click", IsDown: true, Button: 2, X: 400, Y: 400}
	// A step takes 1 s, and a held shot breaks in the second one
	const stepTicks = 50
	press := func(key string) []types.BotAction {
		return []types.BotAction{keyAction(key, true), keyAction(key, false)}
	}
	tests := []struct {
		name string
		// prepare changes the room before the first step
		prepare func(t *testing.T, pair steppedPair)
		// steps holds the first player's actions in each step
		steps [][]types.BotAction
		want  game_objects.ActionCounts
	}{
		{name: "nothing", steps: [][]types.BotAction{nil}},
		{name: "drawing a shot", steps: [][]types.BotAction{{clickAction(true)}}},
		{name: "shot", steps: [][]types.BotAction{{clickAction(true)}, {clickAction(false)}, nil},
			want: game_objects.ActionCounts{ArrowsShot: 1}},
		{name: "cancelled shot", steps: [][]types.BotAction{{clickAction(true)}, {rightClick, clickAction(false)}, nil}},
		{name: "broken shot", steps: [][]types.BotAction{{clickAction(true)}, nil, {clickAction(false)}, nil}},
		{name: "dash", steps: [][]types.BotAction{press("SPACE"), nil},
			want: game_objects.ActionCounts{Dashes: 1}},
		{name: "second dash during the cooldown", steps: [][]types.BotAction{append(press("SPACE"), press("SPACE")...), nil},
			want: game_objects.ActionCounts{Dashes: 1}},
		{name: "dash with no air move left", steps: [][]types.BotAction{append(append(press("W"), press("W")...), press("SPACE")...), nil}},
		{name: "catch", steps: [][]types.BotAction{{rightClick}, nil},
			prepare: func(t *testing.T, pair steppedPair) {
				placeArrowOnVictim(t, pair.room, roomPlayer(t, pair.room, pair.secondID), roomPlayer(t, pair.room, pair.firstID))
			},
			want: game_objects.ActionCounts{Catches: 1}},
		{name: "catch window with no arrow", steps: [][]types.BotAction{{rightClick}, nil}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			pair := newSteppedPair(t, s, nil)
			// The first shoots down to the right, and its arrow lands on the floor clear of both
			placePlayer(pair.room, roomPlayer(t, pair.room, pair.firstID), openX-200, openY)
			placePlayer(pair.room, roomPlayer(t, pair.room, pair.secondID), openX+200, openY)
			if tt.prepare != nil {
				tt.prepare(t, pair)
			}

			var stats map[string]PlayerStats
			for _, actions := range tt.steps {
				stats = mustStep(t, s, stepTicks, pair.entry(map[string][]types.BotAction{pair.firstID: actions}))[0].PlayerStats
			}

			want := map[string]PlayerStats{pair.firstID: {ActionCounts: tt.want}, pair.secondID: {}}
			if !reflect.DeepEqual(stats, want) {
				t.Errorf("stats = %+v, want %+v", stats, want)
			}

			// A reset clears every count
			reset := TrainingStepRoomRequest{RoomID: pair.room.ID, PlayerToken: pair.firstToken, Reset: true}
			want = map[string]PlayerStats{pair.firstID: {}, pair.secondID: {}}
			if stats := mustStep(t, s, 1, reset)[0].PlayerStats; !reflect.DeepEqual(stats, want) {
				t.Errorf("stats after a reset = %+v, want %+v", stats, want)
			}
		})
	}
}

func TestHandleTrainingStep_ActionCounts_OutliveDeath(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	shooter, dasher := roomPlayer(t, pair.room, pair.firstID), roomPlayer(t, pair.room, pair.secondID)
	placePlayer(pair.room, dasher, openX, openY)
	mustStep(t, s, 1, pair.entry(map[string][]types.BotAction{pair.secondID: {keyAction("SPACE", true)}}))
	// Let the dash end, then hold the player still for the arrow
	mustStep(t, s, 20, pair.entry(nil))
	placePlayer(pair.room, dasher, openX, openY)
	placeArrowOnVictim(t, pair.room, shooter, dasher)

	stats := mustStep(t, s, 1, pair.entry(nil))[0].PlayerStats

	// The arrow was put in the room, not shot, and its kill is no stomp
	want := map[string]PlayerStats{
		pair.firstID:  {Kills: 1},
		pair.secondID: {Deaths: 1, ActionCounts: game_objects.ActionCounts{Dashes: 1}},
	}
	if !reflect.DeepEqual(stats, want) {
		t.Errorf("stats = %+v, want %+v", stats, want)
	}
}

func TestHandleTrainingStep_StompKill_ClearedByReset(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	stomper := roomPlayer(t, pair.room, pair.firstID)
	placePlayer(pair.room, stomper, openX, groundY-60)
	stomper.SetState(constants.StateDy, fastestFall)
	placePlayer(pair.room, roomPlayer(t, pair.room, pair.secondID), openX, groundY)

	if got := mustStep(t, s, 10, pair.entry(nil))[0].PlayerStats[pair.firstID]; got != stompStats(1) {
		t.Errorf("stomper stats = %+v, want %+v", got, stompStats(1))
	}
	reset := TrainingStepRoomRequest{RoomID: pair.room.ID, PlayerToken: pair.firstToken, Reset: true}
	if got := mustStep(t, s, 1, reset)[0].PlayerStats[pair.firstID]; got != (PlayerStats{}) {
		t.Errorf("stomper stats after a reset = %+v, want zeros", got)
	}
}

func TestHandleTrainingStep_Reset_ReturnsFullInitialState(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	killer, victim := roomPlayer(t, pair.room, pair.firstID), roomPlayer(t, pair.room, pair.secondID)
	placeArrowOnVictim(t, pair.room, killer, victim)
	results := mustStep(t, s, 3, pair.entry(map[string][]types.BotAction{pair.firstID: {keyAction("D", true)}}))
	if results[0].PlayerStats[pair.secondID].Deaths != 1 {
		t.Fatalf("setup: victim deaths = %d, want 1", results[0].PlayerStats[pair.secondID].Deaths)
	}
	simBefore := *results[0].SimTimeMs

	seed := int64(9)
	results = mustStep(t, s, 4, TrainingStepRoomRequest{RoomID: pair.room.ID, PlayerToken: pair.firstToken, Reset: true, Seed: &seed})
	got := results[0]

	if got.SimTimeMs == nil || *got.SimTimeMs != simBefore {
		t.Errorf("simTimeMs after reset = %v, want %d (a reset advances no ticks and does not rewind)", got.SimTimeMs, simBefore)
	}
	for _, id := range []string{pair.firstID, pair.secondID} {
		state := got.ObjectStates[id]
		if dead, _ := state[constants.StateDead].(bool); dead {
			t.Errorf("player %s dead after reset", id)
		}
		x, y := stateFloat(t, got.ObjectStates, id, constants.StateX), stateFloat(t, got.ObjectStates, id, constants.StateY)
		if !isRespawnLocation(pair.room, x, y) {
			t.Errorf("player %s at (%v, %v) after reset, want a spawn location", id, x, y)
		}
		if stats := got.PlayerStats[id]; stats != (PlayerStats{}) {
			t.Errorf("player %s stats after reset = %+v, want zero", id, stats)
		}
	}
	blocks := pair.room.currentMap().GetObjects()
	if len(blocks) == 0 {
		t.Fatal("default map has no blocks")
	}
	for id := range blocks {
		if _, ok := got.ObjectStates[id]; !ok {
			t.Errorf("block %s missing from the reset step's objectStates", id)
		}
	}

	// A step that is not a reset carries no block.
	results = mustStep(t, s, 1, pair.entry(nil))
	for id := range blocks {
		if _, ok := results[0].ObjectStates[id]; ok {
			t.Errorf("block %s present in a non-reset step's objectStates", id)
			break
		}
	}

	// Nor a jump pad or spikes, but every crumbling platform, which can change on any step
	assertNonResetStepOnFoundry(t, s)
}

func TestHandleTrainingStep_UnencodableState_ErrorNotEmptyBody(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	healthy, broken := newSteppedPair(t, s, nil), newSteppedPair(t, s, nil)
	// A NaN cannot be encoded as JSON.
	roomPlayer(t, broken.room, broken.firstID).SetState(constants.StateX, math.NaN())

	rr, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{
		healthy.entry(nil),
		broken.entry(nil),
		{RoomID: "no-such-room", PlayerToken: healthy.firstToken},
	}})
	if rr.Code != http.StatusInternalServerError {
		t.Errorf("status = %d, want 500", rr.Code)
	}
	if resp.Success {
		t.Errorf("response = %+v, want success false", resp)
	}
	wantMessage := fmt.Sprintf("failed to encode the state of rooms [%s]; the other rooms were stepped, except rooms [no-such-room], whose entries failed validation and were not advanced", broken.room.ID)
	if resp.Error != wantMessage {
		t.Errorf("error = %q, want %q", resp.Error, wantMessage)
	}
	if got := healthy.room.SimTimeMs(); got != 20 {
		t.Errorf("healthy room sim time = %d, want 20: it was stepped", got)
	}
}

func TestHandleTrainingStep_OneBadRoom_OthersStillStep(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	first, third := newSteppedPair(t, s, nil), newSteppedPair(t, s, nil)
	body, err := json.Marshal(TrainingStepRequest{TicksPerStep: 2, Rooms: []TrainingStepRoomRequest{
		first.entry(nil),
		{RoomID: "no-such-room", PlayerToken: first.firstToken},
		third.entry(nil),
	}})
	if err != nil {
		t.Fatalf("Failed to marshal request: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/training/step", bytes.NewReader(body))
	rr := httptest.NewRecorder()
	s.HandleTrainingStep(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body %s", rr.Code, rr.Body.String())
	}
	var raw struct {
		Success bool                         `json:"success"`
		Rooms   []map[string]json.RawMessage `json:"rooms"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &raw); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}
	if !raw.Success || len(raw.Rooms) != 3 {
		t.Fatalf("success = %v with %d rooms, want true with 3", raw.Success, len(raw.Rooms))
	}
	for i, want := range []string{first.room.ID, "no-such-room", third.room.ID} {
		var roomID string
		_ = json.Unmarshal(raw.Rooms[i]["roomId"], &roomID)
		if roomID != want {
			t.Errorf("rooms[%d].roomId = %q, want %q (request order)", i, roomID, want)
		}
	}
	for _, i := range []int{0, 2} {
		var simTimeMs int64
		if err := json.Unmarshal(raw.Rooms[i]["simTimeMs"], &simTimeMs); err != nil || simTimeMs != 40 {
			t.Errorf("rooms[%d].simTimeMs = %s, want 40", i, raw.Rooms[i]["simTimeMs"])
		}
		if _, ok := raw.Rooms[i]["errorCode"]; ok {
			t.Errorf("rooms[%d] carries errorCode on success", i)
		}
		if _, ok := raw.Rooms[i]["objectStates"]; !ok {
			t.Errorf("rooms[%d] has no objectStates", i)
		}
	}
	var errorCode string
	_ = json.Unmarshal(raw.Rooms[1]["errorCode"], &errorCode)
	if errorCode != TrainingStepErrorNotFound {
		t.Errorf("rooms[1].errorCode = %q, want %q", errorCode, TrainingStepErrorNotFound)
	}
	for _, key := range []string{"simTimeMs", "objectStates", "playerStats"} {
		if _, ok := raw.Rooms[1][key]; ok {
			t.Errorf("rooms[1] (unknown room) carries %s", key)
		}
	}
}

func TestHandleTrainingStep_BadOrSpectatorToken_RoomNotAdvanced(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	other := newSteppedPair(t, s, nil)
	spectator := joinRoom(t, s, pair.created, "watcher", true)

	tests := []struct {
		name  string
		token string
	}{
		{name: "unknown token", token: "not-a-token"},
		{name: "token of a player of another room", token: other.firstToken},
		{name: "spectator token", token: spectator.PlayerToken},
		{name: "empty token", token: ""},
		{name: "token of a player who joined the room", token: pair.secondToken},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			simBefore := pair.room.SimTimeMs()
			entry := pair.entry(map[string][]types.BotAction{pair.firstID: {keyAction("D", true)}})
			entry.PlayerToken = tt.token
			rr, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 4, Rooms: []TrainingStepRoomRequest{entry}})

			if rr.Code != http.StatusOK || !resp.Success {
				t.Fatalf("status %d success %v, want 200 and true", rr.Code, resp.Success)
			}
			if got := resp.Rooms[0]; got.ErrorCode != TrainingStepErrorForbidden || got.SimTimeMs != nil || got.ObjectStates != nil {
				t.Errorf("room entry = %+v, want errorCode %q and no state", got, TrainingStepErrorForbidden)
			}
			if got := pair.room.SimTimeMs(); got != simBefore {
				t.Errorf("room sim time moved from %d to %d", simBefore, got)
			}
			if dx := storedDx(t, pair.room, pair.firstID); dx != 0 {
				t.Errorf("player dx = %v, want 0: the rejected entry's action was applied", dx)
			}
		})
	}

	// The creator's token still steps the room
	simBefore := pair.room.SimTimeMs()
	results := mustStep(t, s, 4, pair.entry(nil))
	if got := *results[0].SimTimeMs; got != simBefore+4*DefaultTickInterval.Milliseconds() {
		t.Errorf("the creator's step moved the sim time from %d to %d, want 4 ticks on", simBefore, got)
	}
}

func TestHandleTrainingStep_RequestValidation(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	held := map[string][]types.BotAction{pair.firstID: {keyAction("D", true)}}

	tooManyRooms := []TrainingStepRoomRequest{pair.entry(held)}
	for i := range MaxTrainingStepRooms {
		tooManyRooms = append(tooManyRooms, TrainingStepRoomRequest{RoomID: fmt.Sprintf("room-%d", i)})
	}
	marshal := func(req TrainingStepRequest) []byte {
		body, err := json.Marshal(req)
		if err != nil {
			t.Fatalf("Failed to marshal request: %v", err)
		}
		return body
	}
	// A valid request padded past 1 MiB with a field the handler ignores.
	oversized := marshal(TrainingStepRequest{TicksPerStep: 4, Rooms: []TrainingStepRoomRequest{pair.entry(held)}})
	oversized = append(oversized[:len(oversized)-1], []byte(`,"padding":"`+strings.Repeat("x", 1<<20)+`"}`)...)

	tests := []struct {
		name string
		body []byte
	}{
		{name: "ticksPerStep 0", body: marshal(TrainingStepRequest{TicksPerStep: 0, Rooms: []TrainingStepRoomRequest{pair.entry(held)}})},
		{name: "ticksPerStep 51", body: marshal(TrainingStepRequest{TicksPerStep: 51, Rooms: []TrainingStepRoomRequest{pair.entry(held)}})},
		{name: "257 rooms", body: marshal(TrainingStepRequest{TicksPerStep: 4, Rooms: tooManyRooms})},
		{name: "same room twice", body: marshal(TrainingStepRequest{TicksPerStep: 4, Rooms: []TrainingStepRoomRequest{pair.entry(held), pair.entry(nil)}})},
		{name: "no rooms", body: marshal(TrainingStepRequest{TicksPerStep: 4})},
		{name: "body over 1 MiB", body: oversized},
		{name: "malformed JSON", body: []byte(`{"ticksPerStep": 4, "rooms": [`)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			simBefore := pair.room.SimTimeMs()
			rr, resp := postStepRaw(t, s, tt.body)
			if rr.Code != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", rr.Code)
			}
			if resp.Success || resp.Error == "" || resp.Rooms != nil {
				t.Errorf("response = %+v, want success false with an error and no rooms", resp)
			}
			if got := pair.room.SimTimeMs(); got != simBefore {
				t.Errorf("room sim time moved from %d to %d", simBefore, got)
			}
			if dx := storedDx(t, pair.room, pair.firstID); dx != 0 {
				t.Errorf("player dx = %v, want 0: the rejected request's action was applied", dx)
			}
		})
	}

	t.Run("method not allowed", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/training/step", nil)
		rr := httptest.NewRecorder()
		s.HandleTrainingStep(rr, req)
		if rr.Code != http.StatusMethodNotAllowed {
			t.Errorf("GET status = %d, want 405", rr.Code)
		}
		if origin := rr.Header().Get("Access-Control-Allow-Origin"); origin != "" {
			t.Errorf("Access-Control-Allow-Origin = %q, want no CORS headers", origin)
		}
	})
}

func TestHandleTrainingStep_RoomValidation_NothingApplied(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	seed := int64(1)
	d := keyAction("D", true)
	tooMany := make([]types.BotAction, MaxTrainingStepActionsPerPlayer+1)
	for i := range tooMany {
		tooMany[i] = d
	}

	tests := []struct {
		name  string
		entry func(p steppedPair, spectatorID string) TrainingStepRoomRequest
	}{
		{name: "actions key that is not a player", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			return p.entry(map[string][]types.BotAction{p.firstID: {d}, "nobody": {d}})
		}},
		{name: "actions key that is a spectator", entry: func(p steppedPair, spectatorID string) TrainingStepRoomRequest {
			return p.entry(map[string][]types.BotAction{p.firstID: {d}, spectatorID: {d}})
		}},
		{name: "unknown action type", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			return p.entry(map[string][]types.BotAction{p.firstID: {d, {Type: "teleport"}}})
		}},
		{name: "invalid key", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			return p.entry(map[string][]types.BotAction{p.firstID: {d, keyAction("Q", true)}})
		}},
		{name: "17 actions for one player", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			return p.entry(map[string][]types.BotAction{p.firstID: tooMany})
		}},
		{name: "actions with reset", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			e := p.entry(map[string][]types.BotAction{p.firstID: {d}})
			e.Reset = true
			return e
		}},
		{name: "seed without reset", entry: func(p steppedPair, _ string) TrainingStepRoomRequest {
			e := p.entry(map[string][]types.BotAction{p.firstID: {d}})
			e.Seed = &seed
			return e
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			pair := newSteppedPair(t, s, nil)
			spectator := joinRoom(t, s, pair.created, "watcher", true)
			episode := pair.room.GetTrainingEpisode()

			rr, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 4, Rooms: []TrainingStepRoomRequest{tt.entry(pair, spectator.PlayerID)}})
			if rr.Code != http.StatusOK || !resp.Success {
				t.Fatalf("status %d success %v, want 200 and true", rr.Code, resp.Success)
			}
			if got := resp.Rooms[0]; got.ErrorCode != TrainingStepErrorInvalid || got.Error == "" || got.SimTimeMs != nil {
				t.Errorf("room entry = %+v, want errorCode %q with an error and no state", got, TrainingStepErrorInvalid)
			}
			if got := pair.room.SimTimeMs(); got != 0 {
				t.Errorf("room sim time = %d, want 0", got)
			}
			if dx := storedDx(t, pair.room, pair.firstID); dx != 0 {
				t.Errorf("player dx = %v, want 0: an action of the rejected entry was applied", dx)
			}
			if got := pair.room.GetTrainingEpisode(); got != episode {
				t.Errorf("training episode = %d, want %d: the rejected entry reset the room", got, episode)
			}
		})
	}

	t.Run("wall-clock room", func(t *testing.T) {
		t.Parallel()
		rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
			PlayerName: "p", RoomName: "r", MapType: "default", TrainingMode: true,
		}, nil)
		var created CreateGameHTTPResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &created); err != nil || !created.Success {
			t.Fatalf("create wall-clock room: status %d, body %s", rr.Code, rr.Body.String())
		}
		room := mustRoom(t, s, created.RoomID)
		t.Cleanup(room.StopTickLoop)

		_, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 4, Rooms: []TrainingStepRoomRequest{{
			RoomID: created.RoomID, PlayerToken: created.PlayerToken,
			Actions: map[string][]types.BotAction{created.PlayerID: {d}},
		}}})
		if got := resp.Rooms[0]; got.ErrorCode != TrainingStepErrorInvalid {
			t.Errorf("room entry = %+v, want errorCode %q", got, TrainingStepErrorInvalid)
		}
		if dx := storedDx(t, room, created.PlayerID); dx != 0 {
			t.Errorf("player dx = %v, want 0: the rejected entry's action was applied", dx)
		}
	})
}

func TestHandleTrainingStep_ConcurrentRequestsSameRoom_Serialised(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	simBefore := pair.room.SimTimeMs()

	const clients, stepsPerClient = 2, 100
	body, err := json.Marshal(TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{pair.entry(nil)}})
	if err != nil {
		t.Fatalf("Failed to marshal request: %v", err)
	}
	var wg sync.WaitGroup
	failures := make(chan string, clients*stepsPerClient)
	for range clients {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range stepsPerClient {
				req := httptest.NewRequest(http.MethodPost, "/api/training/step", bytes.NewReader(body))
				rr := httptest.NewRecorder()
				s.HandleTrainingStep(rr, req)
				if rr.Code != http.StatusOK || strings.Contains(rr.Body.String(), "errorCode") {
					failures <- rr.Body.String()
				}
			}
		}()
	}
	wg.Wait()
	close(failures)
	for failure := range failures {
		t.Errorf("step failed: %s", failure)
	}

	want := simBefore + clients*stepsPerClient*DefaultTickInterval.Milliseconds()
	if got := pair.room.SimTimeMs(); got != want {
		t.Errorf("simTimeMs after %d concurrent steps = %d, want %d", clients*stepsPerClient, got, want)
	}
}

func TestTrainingStepRoute_FlagOff_NotFound(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		flagOn     bool
		wantStatus int
	}{
		{name: "flag off", flagOn: false, wantStatus: http.StatusNotFound},
		{name: "flag on", flagOn: true, wantStatus: http.StatusBadRequest},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			mux := http.NewServeMux()
			NewServer(WithTrainingStepAPI(tt.flagOn)).RegisterRoutes(mux)

			// An empty step request: 400 from the handler when it is registered.
			req := httptest.NewRequest(http.MethodPost, "/api/training/step", strings.NewReader(`{"ticksPerStep": 4, "rooms": []}`))
			rr := httptest.NewRecorder()
			mux.ServeHTTP(rr, req)
			if rr.Code != tt.wantStatus {
				t.Errorf("POST /api/training/step status = %d, want %d", rr.Code, tt.wantStatus)
			}

			// The other routes are registered either way.
			req = httptest.NewRequest(http.MethodGet, "/health", nil)
			rr = httptest.NewRecorder()
			mux.ServeHTTP(rr, req)
			if rr.Code != http.StatusOK {
				t.Errorf("GET /health status = %d, want 200", rr.Code)
			}
		})
	}
}

// scriptedStepActions returns the actions of the first and second player for
// step n: running, jumping, aiming and shooting on a 40-step cycle.
func scriptedStepActions(n int) (first, second []types.BotAction) {
	click := func(isDown bool, x, y float64) types.BotAction {
		return types.BotAction{Type: "click", IsDown: isDown, Button: 0, X: x, Y: y}
	}
	switch n % 40 {
	case 0:
		return []types.BotAction{keyAction("D", true)}, []types.BotAction{keyAction("A", true)}
	case 5:
		return []types.BotAction{keyAction("W", true), click(true, 700, 300)}, []types.BotAction{{Type: "direction", Direction: 1.2}}
	case 12:
		return []types.BotAction{click(false, 700, 400)}, []types.BotAction{keyAction("W", true), click(true, 100, 300)}
	case 20:
		return []types.BotAction{keyAction("D", false), keyAction("A", true)}, []types.BotAction{click(false, 100, 500), keyAction("A", false)}
	case 30:
		return []types.BotAction{keyAction("A", false)}, []types.BotAction{keyAction("D", true), keyAction("S", true)}
	case 35:
		return nil, []types.BotAction{keyAction("D", false)}
	}
	return nil, nil
}

// stepPositions is what two rooms are compared on at each step: the players'
// positions and velocities in join order, and the arrows' positions in order.
func stepPositions(t *testing.T, p steppedPair, result stepRoomResult) []float64 {
	t.Helper()
	var positions []float64
	for _, id := range []string{p.firstID, p.secondID} {
		for _, key := range []string{constants.StateX, constants.StateY, constants.StateDx, constants.StateDy} {
			positions = append(positions, stateFloat(t, result.ObjectStates, id, key))
		}
	}
	var arrows [][2]float64
	for id, state := range result.ObjectStates {
		// Only arrows carry an owner
		if _, isArrow := state[constants.StateArrowOwner]; isArrow {
			arrows = append(arrows, [2]float64{stateFloat(t, result.ObjectStates, id, constants.StateX), stateFloat(t, result.ObjectStates, id, constants.StateY)})
		}
	}
	slices.SortFunc(arrows, func(a, b [2]float64) int {
		if a[0] != b[0] {
			return int(math.Copysign(1, a[0]-b[0]))
		}
		return int(math.Copysign(1, a[1]-b[1]))
	})
	for _, arrow := range arrows {
		positions = append(positions, arrow[0], arrow[1])
	}
	return positions
}

func TestHandleTrainingStep_SameSeedSameActions_SameStates(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	seed := int64(11)
	rooms := []steppedPair{newSteppedPair(t, s, &seed), newSteppedPair(t, s, &seed)}

	sawArrow := false
	for n := range 200 {
		entries := make([]TrainingStepRoomRequest, len(rooms))
		for i, p := range rooms {
			if n == 100 {
				resetSeed := int64(5)
				entries[i] = TrainingStepRoomRequest{RoomID: p.room.ID, PlayerToken: p.firstToken, Reset: true, Seed: &resetSeed}
				continue
			}
			first, second := scriptedStepActions(n)
			actions := map[string][]types.BotAction{}
			if first != nil {
				actions[p.firstID] = first
			}
			if second != nil {
				actions[p.secondID] = second
			}
			entries[i] = p.entry(actions)
		}
		results := mustStep(t, s, 4, entries...)

		a, b := stepPositions(t, rooms[0], results[0]), stepPositions(t, rooms[1], results[1])
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("step %d: rooms with the same seed and actions diverged:\nroom A %v\nroom B %v", n, a, b)
		}
		for i, p := range rooms {
			for _, id := range []string{p.firstID, p.secondID} {
				if _, ok := results[i].ObjectStates[id][constants.StateShotCooldownUntil]; !ok {
					t.Fatalf("step %d: room %d player %s state has no %q", n, i, id, constants.StateShotCooldownUntil)
				}
			}
		}
		for j, id := range []string{rooms[0].firstID, rooms[0].secondID} {
			other := []string{rooms[1].firstID, rooms[1].secondID}[j]
			cooldownA := stateFloat(t, results[0].ObjectStates, id, constants.StateShotCooldownUntil)
			cooldownB := stateFloat(t, results[1].ObjectStates, other, constants.StateShotCooldownUntil)
			if cooldownA != cooldownB {
				t.Fatalf("step %d: player %d shcd diverged: room A %v, room B %v", n, j, cooldownA, cooldownB)
			}
		}
		if len(a) > 8 {
			sawArrow = true
		}
	}
	if !sawArrow {
		t.Error("no arrow was ever in flight, so the comparison did not cover arrows")
	}
}

func TestCleanupInactiveRooms_SteppedRoom_UsesLastStepTime(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	stepped, idle := newSteppedPair(t, s, nil), newSteppedPair(t, s, nil)

	// Both rooms were last active longer ago than the inactivity timeout.
	longAgo := time.Now().Add(-ROOM_INACTIVE_TIMEOUT - time.Minute)
	s.serverLock.Lock()
	s.lastActivity[stepped.room.ID] = longAgo
	s.lastActivity[idle.room.ID] = longAgo
	s.serverLock.Unlock()

	// Stepping one of them is activity.
	mustStep(t, s, 1, stepped.entry(nil))
	s.cleanupInactiveRooms()

	if _, exists := s.GetRoom(stepped.room.ID); !exists {
		t.Error("room being stepped was removed as inactive")
	}
	if _, exists := s.GetRoom(idle.room.ID); exists {
		t.Error("stepped room with no step for the inactivity timeout was not removed")
	}
}

func TestHandleTrainingStep_SuccessPath_NoPerStepLogs(t *testing.T) {
	// Not parallel: it captures the process-wide logger.
	s := newSteppedServer(t)
	pairs := []steppedPair{newSteppedPair(t, s, nil), newSteppedPair(t, s, nil), newFoundryHazardPair(t, s)}

	var buf bytes.Buffer
	var mu sync.Mutex
	previous := log.Writer()
	log.SetOutput(&lockedWriter{mu: &mu, w: &buf})
	t.Cleanup(func() { log.SetOutput(previous) })

	const steps = 50
	hazards := len(pairs) - 1
	var sawItem, sawLava bool
	for n := range steps {
		entries := make([]TrainingStepRoomRequest, len(pairs))
		for i, p := range pairs {
			// The room with hazards is reset once only, so that its items have time to drop
			if n%10 == 0 && (i != hazards || n == 0) {
				entries[i] = TrainingStepRoomRequest{RoomID: p.room.ID, PlayerToken: p.firstToken, Reset: true}
				continue
			}
			first, second := scriptedStepActions(n)
			entries[i] = p.entry(map[string][]types.BotAction{p.firstID: first, p.secondID: second})
		}
		results := mustStep(t, s, 4, entries...)
		for _, state := range results[hazards].ObjectStates {
			sawItem = sawItem || (state != nil && state["objectType"] == constants.ObjectTypeItem)
		}
		sawLava = sawLava || results[hazards].Lava != nil
	}
	if !sawItem || !sawLava {
		t.Errorf("the room with hazards showed an item %v and lava %v, want both", sawItem, sawLava)
	}

	mu.Lock()
	output := buf.String()
	mu.Unlock()
	lines := strings.Split(strings.TrimSpace(output), "\n")
	if output == "" {
		lines = nil
	}
	// Other tests' background goroutines may log while this test runs, so lines
	// that name none of this test's rooms or players are tolerated, but never one
	// per step.
	var ids []string
	for _, p := range pairs {
		ids = append(ids, p.room.ID, p.firstID, p.secondID)
	}
	for _, line := range lines {
		for _, id := range ids {
			if strings.Contains(line, id) {
				t.Errorf("success path logged about room or player %s: %q", id, line)
			}
		}
	}
	if len(lines) >= steps {
		t.Errorf("%d log lines over %d steps, want none per step: %q", len(lines), steps, output)
	}
}

// newFoundryHazardPair is a stepped pair on the Foundry whose steps carry everything a step
// result can: items drop every second, the lava rises 2 s after each reset, and the crumbling
// platform is in every result.
func newFoundryHazardPair(t *testing.T, s *Server) steppedPair {
	t.Helper()
	lavaDelaySec := 2
	created := createSteppedRoomWith(t, s, CreateGameHTTPRequest{
		MapType: "foundry", ItemDrops: true, ItemDropIntervalSec: 1, SuddenDeath: true, LavaDelaySec: &lavaDelaySec,
	})
	joined := joinRoom(t, s, created, "second", false)
	return steppedPair{
		room:        mustRoom(t, s, created.RoomID),
		created:     created,
		firstID:     created.PlayerID,
		secondID:    joined.PlayerID,
		firstToken:  created.PlayerToken,
		secondToken: joined.PlayerToken,
	}
}

// lockedWriter serialises writes to w.
type lockedWriter struct {
	mu *sync.Mutex
	w  *bytes.Buffer
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

func clickAction(isDown bool) types.BotAction {
	return types.BotAction{Type: "click", IsDown: isDown, Button: 0, X: 400, Y: 400}
}

func stateBool(t *testing.T, states map[string]map[string]interface{}, id, key string) bool {
	t.Helper()
	value, ok := states[id][key].(bool)
	if !ok {
		t.Fatalf("object %s state %q = %v, want a bool", id, key, states[id][key])
	}
	return value
}

func TestTrainingStep_HeldShot_BreaksAndCoolsDown(t *testing.T) {
	t.Parallel()

	const ticks = 4
	tickMs := DefaultTickInterval.Milliseconds()
	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	ac, _ := roomPlayer(t, pair.room, pair.firstID).GetStateValue(constants.StateArrowCount)
	arrowsBefore := float64(ac.(int))
	hasArrow := func(states map[string]map[string]interface{}) bool {
		for _, state := range states {
			// Only arrows carry an owner
			if _, isArrow := state[constants.StateArrowOwner]; isArrow {
				return true
			}
		}
		return false
	}

	// The press is applied before the step's ticks, at the room's sim time then.
	pressAtMs := pair.room.SimTimeMs()
	breakMs := int64((constants.ArrowMaxPowerTimeSec + constants.ArrowOverchargeBreakSec) * 1000)
	// The first tick at or after the break time breaks the shot.
	breakTickMs := pressAtMs + (breakMs+tickMs-1)/tickMs*tickMs

	results := mustStep(t, s, ticks, pair.entry(map[string][]types.BotAction{pair.firstID: {clickAction(true)}}))
	var broke stepRoomResult
	for step := 1; ; step++ {
		got := results[0]
		simMs := *got.SimTimeMs
		if !stateBool(t, got.ObjectStates, pair.firstID, constants.StateShooting) {
			if simMs-pressAtMs < breakMs {
				t.Fatalf("step %d: stopped shooting at %d ms of hold, want shooting until %d ms", step, simMs-pressAtMs, breakMs)
			}
			if simMs-tickMs*ticks-pressAtMs >= breakMs {
				t.Fatalf("step %d: stopped shooting at %d ms of hold, want the step that reaches %d ms", step, simMs-pressAtMs, breakMs)
			}
			broke = got
			break
		}
		if step > 100 {
			t.Fatal("held shot never broke")
		}
		results = mustStep(t, s, ticks, pair.entry(nil))
	}

	if got := stateFloat(t, broke.ObjectStates, pair.firstID, constants.StateShotCooldownUntil); got != float64(breakTickMs+1000) {
		t.Errorf("shcd on the breaking step = %v, want %d (break tick %d ms + 1000)", got, breakTickMs+1000, breakTickMs)
	}
	if got := stateFloat(t, broke.ObjectStates, pair.firstID, constants.StateArrowCount); got != arrowsBefore {
		t.Errorf("arrow count = %v, want %v (unchanged)", got, arrowsBefore)
	}
	if hasArrow(broke.ObjectStates) {
		t.Error("an arrow exists after the break, want none")
	}
	cooldownUntil := stateFloat(t, broke.ObjectStates, pair.firstID, constants.StateShotCooldownUntil)

	// A press in the next step is dropped.
	results = mustStep(t, s, ticks, pair.entry(map[string][]types.BotAction{pair.firstID: {clickAction(true)}}))
	if stateBool(t, results[0].ObjectStates, pair.firstID, constants.StateShooting) {
		t.Fatal("press in the step after the break started a charge, want it dropped")
	}

	// Step with no input until the sim time passes the cooldown, then press.
	for float64(*results[0].SimTimeMs) <= cooldownUntil {
		results = mustStep(t, s, ticks, pair.entry(nil))
	}
	results = mustStep(t, s, ticks, pair.entry(map[string][]types.BotAction{pair.firstID: {clickAction(true)}}))
	if !stateBool(t, results[0].ObjectStates, pair.firstID, constants.StateShooting) {
		t.Error("press after simTimeMs passed shcd was dropped, want a charge to start")
	}
}

func TestTrainingStep_Release_StartsShotCooldown(t *testing.T) {
	t.Parallel()

	const ticks = 4
	s := newSteppedServer(t)
	pair := newSteppedPair(t, s, nil)
	// Far enough from where its arrow lands that it does not pick the arrow up again
	placePlayer(pair.room, roomPlayer(t, pair.room, pair.firstID), openX-200, openY)
	placePlayer(pair.room, roomPlayer(t, pair.room, pair.secondID), openX+200, openY)
	press := map[string][]types.BotAction{pair.firstID: {clickAction(true)}}
	release := map[string][]types.BotAction{pair.firstID: {clickAction(false)}}
	shooting := func(result stepRoomResult) bool {
		return stateBool(t, result.ObjectStates, pair.firstID, constants.StateShooting)
	}

	results := mustStep(t, s, ticks, pair.entry(press))
	if !shooting(results[0]) {
		t.Fatal("setup: the press did not start a charge")
	}
	arrowsBefore := stateFloat(t, results[0].ObjectStates, pair.firstID, constants.StateArrowCount)

	// A step applies its events at its start, the previous response's simTimeMs.
	releaseAtMs := *results[0].SimTimeMs
	results = mustStep(t, s, ticks, pair.entry(release))
	if got := stateFloat(t, results[0].ObjectStates, pair.firstID, constants.StateArrowCount); got != arrowsBefore-1 {
		t.Fatalf("arrow count after the release = %v, want %v", got, arrowsBefore-1)
	}
	if got, want := stateFloat(t, results[0].ObjectStates, pair.firstID, constants.StateShotCooldownUntil), float64(releaseAtMs+500); got != want {
		t.Errorf("shcd in the release step's response = %v, want %v (step start %d ms + 500)", got, want, releaseAtMs)
	}

	// Step with no input until the step that starts at release + 480 ms.
	for *results[0].SimTimeMs < releaseAtMs+480 {
		results = mustStep(t, s, ticks, pair.entry(nil))
	}
	if got := *results[0].SimTimeMs; got != releaseAtMs+480 {
		t.Fatalf("setup: a step starts at %d ms, want %d", got, releaseAtMs+480)
	}
	results = mustStep(t, s, ticks, pair.entry(press))
	if shooting(results[0]) {
		t.Fatal("press in the step that starts 480 ms after the release started a charge, want it dropped")
	}
	if got := stateFloat(t, results[0].ObjectStates, pair.firstID, constants.StateArrowCount); got != arrowsBefore-1 {
		t.Errorf("arrow count after the dropped press = %v, want %v (unchanged)", got, arrowsBefore-1)
	}

	// The next step starts at release + 560 ms, after the cooldown.
	if got := *results[0].SimTimeMs; got != releaseAtMs+560 {
		t.Fatalf("setup: the next step starts at %d ms, want %d", got, releaseAtMs+560)
	}
	results = mustStep(t, s, ticks, pair.entry(press))
	if !shooting(results[0]) {
		t.Error("press in the step that starts 560 ms after the release was dropped, want a charge to start")
	}
}

func TestHandleTrainingStep_Close_RemovesRoomAndFreesPlace(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	closed, kept := newSteppedPair(t, s, nil), newSteppedPair(t, s, nil)
	entry := closed.entry(nil)
	entry.Close = true

	results := mustStep(t, s, 1, entry, kept.entry(nil))
	if results[0].RoomID != entry.RoomID || results[0].ObjectStates != nil {
		t.Errorf("close result = %+v, want only the room ID", results[0])
	}
	if _, exists := s.GetRoom(entry.RoomID); exists {
		t.Error("the closed room still exists")
	}
	mustRoom(t, s, kept.entry(nil).RoomID)
	if got := s.roomManager.steppedRooms; got != 1 {
		t.Errorf("stepped rooms counted = %d, want 1", got)
	}
	s.serverLock.Lock()
	_, tracked := s.lastActivity[entry.RoomID]
	s.serverLock.Unlock()
	if tracked {
		t.Error("the closed room's last activity is still kept")
	}

	_, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{entry}})
	if len(resp.Rooms) != 1 || resp.Rooms[0].ErrorCode != TrainingStepErrorNotFound {
		t.Errorf("second close = %+v, want %s", resp.Rooms, TrainingStepErrorNotFound)
	}
}

func TestHandleTrainingStep_InvalidClose_KeepsRoom(t *testing.T) {
	t.Parallel()

	seed := int64(1)
	tests := []struct {
		name   string
		change func(*TrainingStepRoomRequest)
		want   string
	}{
		{"wrong token", func(e *TrainingStepRoomRequest) { e.PlayerToken = "wrong" }, TrainingStepErrorForbidden},
		{"with reset", func(e *TrainingStepRoomRequest) { e.Reset = true }, TrainingStepErrorInvalid},
		{"with seed", func(e *TrainingStepRoomRequest) { e.Seed = &seed }, TrainingStepErrorInvalid},
		{"with actions", func(e *TrainingStepRoomRequest) {
			e.Actions = map[string][]types.BotAction{"p": {keyAction("D", true)}}
		}, TrainingStepErrorInvalid},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			entry := newSteppedPair(t, s, nil).entry(nil)
			entry.Close = true
			tt.change(&entry)
			_, resp := postStep(t, s, TrainingStepRequest{TicksPerStep: 1, Rooms: []TrainingStepRoomRequest{entry}})
			if len(resp.Rooms) != 1 || resp.Rooms[0].ErrorCode != tt.want {
				t.Errorf("close = %+v, want %s", resp.Rooms, tt.want)
			}
			mustRoom(t, s, entry.RoomID)
		})
	}
}

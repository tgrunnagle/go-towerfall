package server

import (
	"cmp"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// countingClock moves forward a microsecond each time it is read, so every tick gives a
// player another last update time.
type countingClock struct {
	reads atomic.Int64
}

func (c *countingClock) Now() time.Time {
	return time.Unix(0, 0).Add(time.Duration(c.reads.Add(1)) * time.Microsecond)
}

// Ticks and full updates overlap. Each update of the room carries the time the player
// last moved, which only grows, so ordering them by seq must order those times too.
func TestGameUpdate_SeqFollowsStates(t *testing.T) {
	t.Parallel()
	const ticks, fulls = 300, 100
	s := NewServer()
	room, player, err := NewGameWithPlayerAndTrainingConfig("room", "player", "testdata/flat.json", nil, nil, WithClock(&countingClock{}))
	if err != nil {
		t.Fatal(err)
	}
	s.roomManager.AddGameRoom(room) // no tick loop: the test sends every event
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)
	client := connectPlayer(t, httpServer.URL, room, player)

	go runConcurrently(ticks+fulls, func(i int) {
		if i%4 == 0 {
			s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: &types.GameUpdate{FullUpdate: true}}
		} else {
			s.processEvent(room, roomTick(room))
		}
	})

	type received struct {
		seq     int64
		full    bool
		movedAt time.Time
	}
	var updates []received
	count := map[bool]int{} // by whether the update is full
	if err := client.ws.SetReadDeadline(time.Now().Add(30 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for count[false] < ticks || count[true] < fulls {
		var msg types.Message
		if err := client.ws.ReadJSON(&msg); err != nil {
			t.Fatalf("%d of %d tick and %d of %d full updates received: %v", count[false], ticks, count[true], fulls, err)
		}
		if msg.Type != "GameState" {
			continue
		}
		var update types.GameUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			t.Fatal(err)
		}
		movedAt, err := time.Parse(time.RFC3339Nano, update.ObjectStates[player.ID][constants.StateLastLocUpdateTime].(string))
		if err != nil {
			t.Fatal(err)
		}
		updates = append(updates, received{seq: update.Seq, full: update.FullUpdate, movedAt: movedAt})
		count[update.FullUpdate]++
	}

	slices.SortFunc(updates, func(a, b received) int { return cmp.Compare(a.seq, b.seq) })
	if updates[0].seq < 1 {
		t.Errorf("first seq = %d, want at least 1", updates[0].seq)
	}
	for i := 1; i < len(updates); i++ {
		older, newer := updates[i-1], updates[i]
		if older.seq == newer.seq {
			t.Errorf("two updates with seq %d", newer.seq)
		}
		if newer.movedAt.Before(older.movedAt) {
			t.Errorf("update %d (full: %v) has states from %v, older than those of update %d (full: %v) from %v",
				newer.seq, newer.full, newer.movedAt, older.seq, older.full, older.movedAt)
		}
	}
}

// Both kinds of update carry the training info of a training room, read with its states.
func TestGameUpdate_TrainingInfo_OnlyInTrainingMode(t *testing.T) {
	t.Parallel()

	builders := map[string]func(room *GameRoom) *types.GameUpdate{
		"event update": func(room *GameRoom) *types.GameUpdate { return eventUpdate(room, roomTick(room)) },
		"full update":  fullUpdate,
	}
	tests := []struct {
		name    string
		options *TrainingOptions
		want    *types.TrainingStateInfo
	}{
		{
			name:    "training room",
			options: &TrainingOptions{Enabled: true, TickMultiplier: 4},
			want:    &types.TrainingStateInfo{Episode: 2, TotalKills: 1, ElapsedTime: 3, TickMultiplier: 4},
		},
		{name: "other room", options: nil, want: nil},
	}
	for _, tt := range tests {
		for name, build := range builders {
			t.Run(tt.name+", "+name, func(t *testing.T) {
				t.Parallel()
				room, clock := newManualClockRoom(t, tt.options)
				room.reset(nil)
				room.IncrementKillCount()
				clock.Advance(3 * time.Second)

				update := build(room)
				if update == nil {
					t.Fatal("no update")
				}
				if !reflect.DeepEqual(update.TrainingInfo, tt.want) {
					t.Errorf("TrainingInfo = %+v, want %+v", update.TrainingInfo, tt.want)
				}
			})
		}
	}
}

// A client that times shots and cooldowns needs the time the states in an update were
// read at, on the clock their own times are on.
func TestGameUpdate_SimTime_IsTheRoomsClock(t *testing.T) {
	t.Parallel()

	builders := map[string]func(room *GameRoom) *types.GameUpdate{
		"event update": func(room *GameRoom) *types.GameUpdate {
			return eventUpdate(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
				"playerId": "killer", "x": 400.0, "y": 200.0, "isDown": true, "button": 0,
			}, 1, nil))
		},
		"full update": fullUpdate,
	}
	for name, build := range builders {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			clock.Advance(1500 * time.Millisecond)

			update := build(room)
			if update == nil {
				t.Fatal("no update")
			}
			if update.SimTimeMs != 1500 {
				t.Errorf("SimTimeMs = %d, want 1500", update.SimTimeMs)
			}
			if update.FullUpdate {
				return
			}
			if started := update.ObjectStates["killer"][constants.StateShootingStartTime]; started != float64(update.SimTimeMs) {
				t.Errorf("a draw at %d ms started at %v", update.SimTimeMs, started)
			}
		})
	}
}

func TestHandleGetRoomState_SimTime_IsTheRoomsClock(t *testing.T) {
	t.Parallel()

	s := NewServer()
	room, clock := newManualClockRoom(t, nil)
	s.roomManager.AddGameRoom(room)
	clock.Advance(1500 * time.Millisecond)

	for _, tt := range []struct {
		name  string
		token string
		want  *int64
	}{
		{name: "player of the room", token: "killer-token", want: new(int64(1500))},
		{name: "refused request", token: "unknown", want: nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+room.ID+"/state", nil)
			req.Header.Set("X-Player-Token", tt.token)
			rr := httptest.NewRecorder()
			s.HandleGetRoomState(rr, req)

			var response GetRoomStateResponse
			if err := json.NewDecoder(rr.Body).Decode(&response); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(response.SimTimeMs, tt.want) {
				got, _ := json.Marshal(response.SimTimeMs)
				want, _ := json.Marshal(tt.want)
				t.Errorf("simTimeMs = %s, want %s", got, want)
			}
		})
	}
}

// A full update says which theme to draw its blocks with, and no other update does, so that
// the theme changes with the blocks.
func TestGameUpdate_MapTheme_OnlyInFullUpdates(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	wantTheme := room.currentMap().GetTheme()
	if wantTheme == "" {
		t.Fatal("the map has no theme")
	}

	themeOf := func(update *types.GameUpdate) (string, bool) {
		t.Helper()
		payload, err := json.Marshal(update)
		if err != nil {
			t.Fatal(err)
		}
		var fields map[string]any
		if err := json.Unmarshal(payload, &fields); err != nil {
			t.Fatal(err)
		}
		theme, has := fields["mapTheme"].(string)
		return theme, has
	}

	if theme, has := themeOf(fullUpdate(room)); !has || theme != wantTheme {
		t.Errorf("full update mapTheme = %q (present %v), want %q", theme, has, wantTheme)
	}
	clock.Advance(testTickInterval)
	update := eventUpdate(room, roomTick(room))
	if update == nil || update.FullUpdate {
		t.Fatalf("tick gave %+v, want an update that is not full", update)
	}
	if theme, has := themeOf(update); has {
		t.Errorf("update that is not full has mapTheme %q, want none", theme)
	}
}

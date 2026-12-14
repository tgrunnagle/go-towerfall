package server

import (
	"encoding/json"
	"maps"
	"net/http"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// roomItems returns the items that lie in the room.
func roomItems(room *GameRoom) []*game_objects.ItemGameObject {
	var items []*game_objects.ItemGameObject
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if item, ok := obj.(*game_objects.ItemGameObject); ok {
			items = append(items, item)
		}
	}
	return items
}

// onlyItem returns the one item in the room, and fails the test if there is another number.
func onlyItem(t *testing.T, room *GameRoom) *game_objects.ItemGameObject {
	t.Helper()
	items := roomItems(room)
	if len(items) != 1 {
		t.Fatalf("%d items in the room, want 1", len(items))
	}
	return items[0]
}

// runTicks ticks the room for d of sim time.
func runTicks(room *GameRoom, clock *simclock.ManualClock, d time.Duration) {
	for elapsed := time.Duration(0); elapsed < d; elapsed += testTickInterval {
		clock.Advance(testTickInterval)
		applyEvent(room, roomTick(room))
	}
}

// expectNextItem checks that no item is in the room until wait has passed, and one is then.
func expectNextItem(t *testing.T, room *GameRoom, clock *simclock.ManualClock, wait time.Duration) {
	t.Helper()
	runTicks(room, clock, wait-testTickInterval)
	if items := roomItems(room); len(items) != 0 {
		t.Fatalf("an item is in the room one tick before %v", wait)
	}
	runTicks(room, clock, testTickInterval)
	onlyItem(t, room)
}

// itemXY returns where an item is.
func itemXY(t *testing.T, item *game_objects.ItemGameObject) (float64, float64) {
	t.Helper()
	state := item.GetState()
	return state[constants.StateX].(float64), state[constants.StateY].(float64)
}

func assertHolds(t *testing.T, room *GameRoom, id, want string) {
	t.Helper()
	if got := roomPlayer(t, room, id).GetState()[constants.StateItem]; got != want {
		t.Errorf("%s holds %q, want %q", id, got, want)
	}
}

// placeItem puts a bomb into the room at (x, y), outside the room's item drops.
func placeItem(room *GameRoom, x, y float64) *game_objects.ItemGameObject {
	item := game_objects.NewItemGameObject("item", constants.ItemKindBomb, x, y)
	room.addObject(item)
	return item
}

func TestItemDrops_Timing_OneAtATime(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops())

	expectNextItem(t, room, clock, 10*time.Second)
	item := onlyItem(t, room)
	runTicks(room, clock, 25*time.Second)
	if onlyItem(t, room) != item {
		t.Error("another item replaced the first one")
	}

	// However long it lay there, the wait starts when it is taken
	x, y := itemXY(t, item)
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	update := tickUpdate(t, room, clock)
	assertHolds(t, room, "victim", constants.ItemKindBomb)
	if state, sent := update.ObjectStates[item.GetID()]; !sent || state != nil {
		t.Errorf("the update has state %v for the taken item (sent: %v), want it removed", state, sent)
	}
	expectNextItem(t, room, clock, 10*time.Second)
}

func TestItemDrops_Item_AppearsAtFreeSpawnLocation(t *testing.T) {
	t.Parallel()
	for seed := range int64(20) {
		room, clock := newManualClockRoom(t, nil, WithItemDrops(), WithSeed(seed))
		runTicks(room, clock, 10*time.Second-testTickInterval)
		occupied := room.Map.GetRespawnLocations()[0]
		placePlayer(room, roomPlayer(t, room, "victim"), occupied.X, occupied.Y)
		update := tickUpdate(t, room, clock)

		item := onlyItem(t, room)
		x, y := itemXY(t, item)
		if !isRespawnLocation(room, x, y) || (x == occupied.X && y == occupied.Y) {
			t.Errorf("seed %d: the item is at (%v, %v), want the free spawn location", seed, x, y)
		}
		state := update.ObjectStates[item.GetID()]
		if state["objectType"] != "item" || state["kind"] != "bomb" || state["rad"] != 12.0 {
			t.Errorf("seed %d: the update has state %v for the item", seed, state)
		}
	}
}

func TestItemDrops_OffByDefault(t *testing.T) {
	t.Parallel()

	for name, options := range map[string]*TrainingOptions{
		"live room":     nil,
		"training room": {Enabled: true, DisableRespawnTimer: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, options)
			for range 30 {
				runTicks(room, clock, time.Second)
				if items := roomItems(room); len(items) != 0 {
					t.Fatalf("%d items in the room, want none", len(items))
				}
			}
		})
	}

	t.Run("training room refuses the option", func(t *testing.T) {
		t.Parallel()
		_, err := NewGameRoomWithTrainingConfig("id", "room", "PASSWORD", "ABCD", "meta/default.json", nil, &TrainingOptions{Enabled: true}, WithItemDrops())
		if err == nil {
			t.Error("a training room with item drops was created")
		}
	})

	// Raw fields rather than the request struct, to check the names clients send
	requests := []struct {
		name      string
		fields    map[string]any
		wantCode  int
		wantDrops bool
	}{
		{name: "left out", wantCode: http.StatusOK},
		{name: "itemDrops", fields: map[string]any{"itemDrops": true}, wantCode: http.StatusOK, wantDrops: true},
		{name: "itemDrops false", fields: map[string]any{"itemDrops": false, "seed": 7}, wantCode: http.StatusOK},
		{name: "itemDrops with trainingMode", fields: map[string]any{"itemDrops": true, "trainingMode": true}, wantCode: http.StatusBadRequest},
		{name: "itemDrops with seed", fields: map[string]any{"itemDrops": true, "seed": 7}, wantCode: http.StatusBadRequest},
	}
	s := NewServer()
	for _, tt := range requests {
		t.Run("request: "+tt.name, func(t *testing.T) {
			t.Parallel()
			request := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(request, tt.fields)
			recorder := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
			if recorder.Code != tt.wantCode {
				t.Fatalf("status %d, want %d: %s", recorder.Code, tt.wantCode, recorder.Body)
			}
			if tt.wantCode != http.StatusOK {
				return
			}
			var created CreateGameHTTPResponse
			if err := json.Unmarshal(recorder.Body.Bytes(), &created); err != nil {
				t.Fatalf("Failed to decode create response: %v", err)
			}
			room := mustRoom(t, s, created.RoomID)
			t.Cleanup(room.StopTickLoop)
			if drops := room.itemDrops != nil; drops != tt.wantDrops {
				t.Errorf("item drops = %v, want %v", drops, tt.wantDrops)
			}
		})
	}
}

func TestItem_TwoPlayers_TakenOnce(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "killer"), openX, openY)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	placeItem(room, openX, openY)

	for range 2 {
		runTicks(room, clock, testTickInterval)
		assertHolds(t, room, "killer", constants.ItemKindBomb)
		assertHolds(t, room, "victim", "")
		if items := roomItems(room); len(items) != 0 {
			t.Error("the taken item is still in the room")
		}
	}
}

func TestItem_HolderPassesBy(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	holder := roomPlayer(t, room, "victim")
	holder.SetState(constants.StateItem, constants.ItemKindBomb)
	placePlayer(room, holder, openX, openY)
	item := placeItem(room, openX, openY)

	runTicks(room, clock, testTickInterval)
	if onlyItem(t, room) != item || item.Taken() {
		t.Error("the holder took the item")
	}
	assertHolds(t, room, "victim", constants.ItemKindBomb)

	// It is still there for somebody else
	placePlayer(room, roomPlayer(t, room, "killer"), openX, openY)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "killer", constants.ItemKindBomb)
}

func TestItem_DeadPlayer_TakesAndKeepsNone(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	victim.SetState(constants.StateItem, constants.ItemKindBomb)
	placeArrowOnVictim(t, room, roomPlayer(t, room, "killer"), victim)
	runTicks(room, clock, testTickInterval)
	if !playerDead(t, victim) {
		t.Fatal("the victim is alive")
	}
	assertHolds(t, room, "victim", "")

	x, y := playerXY(t, victim)
	item := placeItem(room, x, y)
	runTicks(room, clock, testTickInterval)
	if item.Taken() {
		t.Error("a dead player took the item")
	}
}

func TestItemDrops_Reset_StartsOver(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		before time.Duration // from the start of the room to the reset
		take   bool
	}{
		{name: "before the first item", before: 7 * time.Second},
		{name: "while an item lies there", before: 13 * time.Second},
		{name: "while a player holds it", before: 13 * time.Second, take: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, WithItemDrops())
			runTicks(room, clock, tt.before)
			if tt.take {
				x, y := itemXY(t, onlyItem(t, room))
				placePlayer(room, roomPlayer(t, room, "victim"), x, y)
				runTicks(room, clock, testTickInterval)
				assertHolds(t, room, "victim", constants.ItemKindBomb)
			}

			room.Reset()
			if items := roomItems(room); len(items) != 0 {
				t.Errorf("%d items in the room after the reset, want none", len(items))
			}
			assertHolds(t, room, "victim", "")
			expectNextItem(t, room, clock, 10*time.Second)
		})
	}
}

func TestItemDrops_NewRound_StartsOver(t *testing.T) {
	t.Parallel()
	for name, take := range map[string]bool{"while an item lies there": false, "while a player holds it": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, WithRounds(3), WithItemDrops())
			m := &matchTest{t: t, room: room, clock: clock}
			runTicks(room, clock, 11*time.Second)
			m.assertPhase(types.MatchPhasePlaying, 1)
			item := onlyItem(t, room)
			if take {
				x, y := itemXY(t, item)
				placePlayer(room, roomPlayer(t, room, "killer"), x, y)
				runTicks(room, clock, testTickInterval)
				assertHolds(t, room, "killer", constants.ItemKindBomb)
			}

			m.kill("killer", "victim")
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			runTicks(room, clock, 2*time.Second)

			m.assertPhase(types.MatchPhasePlaying, 2)
			if items := roomItems(room); len(items) != 0 {
				t.Errorf("%d items in the room at the start of the round, want none", len(items))
			}
			assertHolds(t, room, "killer", "")
			expectNextItem(t, room, clock, 10*time.Second)
		})
	}
}

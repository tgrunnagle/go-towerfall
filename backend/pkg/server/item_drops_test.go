package server

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"net/http"
	"slices"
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
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb))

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
	assertHolds(t, room, "victim", item.Kind())
	if state, sent := update.ObjectStates[item.GetID()]; !sent || state != nil {
		t.Errorf("the update has state %v for the taken item (sent: %v), want it removed", state, sent)
	}
	expectNextItem(t, room, clock, 10*time.Second)
}

func TestHandleCreateGame_ItemDropInterval(t *testing.T) {
	t.Parallel()
	s := NewServer()
	for name, tt := range map[string]struct {
		fields map[string]any
		want   time.Duration // 0 if the request is refused
	}{
		"left out":          {fields: map[string]any{"itemDrops": true}, want: 10 * time.Second},
		"zero":              {fields: map[string]any{"itemDrops": true, "itemDropIntervalSec": 0}, want: 10 * time.Second},
		"shortest":          {fields: map[string]any{"itemDrops": true, "itemDropIntervalSec": 1}, want: time.Second},
		"longest":           {fields: map[string]any{"itemDrops": true, "itemDropIntervalSec": 60}, want: time.Minute},
		"negative":          {fields: map[string]any{"itemDrops": true, "itemDropIntervalSec": -1}},
		"too long":          {fields: map[string]any{"itemDrops": true, "itemDropIntervalSec": 61}},
		"without itemDrops": {fields: map[string]any{"itemDropIntervalSec": 5}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			request := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(request, tt.fields)
			recorder := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
			if tt.want == 0 {
				if recorder.Code != http.StatusBadRequest {
					t.Errorf("status %d, want 400: %s", recorder.Code, recorder.Body)
				}
				return
			}
			if recorder.Code != http.StatusOK {
				t.Fatalf("status %d, want 200: %s", recorder.Code, recorder.Body)
			}
			var created CreateGameHTTPResponse
			if err := json.Unmarshal(recorder.Body.Bytes(), &created); err != nil {
				t.Fatalf("Failed to decode create response: %v", err)
			}
			room := mustRoom(t, s, created.RoomID)
			t.Cleanup(room.StopTickLoop)
			if got := room.itemDrops.interval; got != tt.want {
				t.Errorf("the room waits %v for an item, want %v", got, tt.want)
			}
		})
	}
}

func TestItemDrops_Interval_SetsEveryWait(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(3*time.Second))

	expectNextItem(t, room, clock, 3*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	tickUpdate(t, room, clock)
	expectNextItem(t, room, clock, 3*time.Second)
}

func TestItemDrops_Item_AppearsAtFreeSpawnLocation(t *testing.T) {
	t.Parallel()
	for seed := range int64(20) {
		room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), WithSeed(seed))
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
		if state["objectType"] != "item" || state["kind"] != item.Kind() || state["rad"] != 12.0 {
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
			room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb))
			runTicks(room, clock, tt.before)
			if tt.take {
				item := onlyItem(t, room)
				x, y := itemXY(t, item)
				placePlayer(room, roomPlayer(t, room, "victim"), x, y)
				runTicks(room, clock, testTickInterval)
				assertHolds(t, room, "victim", item.Kind())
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
			room, clock := newManualClockRoom(t, nil, WithRounds(3), WithItemDrops(constants.ItemKindBomb))
			m := &matchTest{t: t, room: room, clock: clock}
			runTicks(room, clock, 11*time.Second)
			m.assertPhase(types.MatchPhasePlaying, 1)
			item := onlyItem(t, room)
			if take {
				x, y := itemXY(t, item)
				placePlayer(room, roomPlayer(t, room, "killer"), x, y)
				runTicks(room, clock, testTickInterval)
				assertHolds(t, room, "killer", item.Kind())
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

// listedKinds returns every kind that can drop, in the order of the list.
func listedKinds() []string {
	var kinds []string
	for _, kind := range game_objects.ItemKinds() {
		kinds = append(kinds, kind.Kind)
	}
	return kinds
}

// dropKinds returns the kinds of the next n items that drop in the room, each taken away as
// soon as it appears.
func dropKinds(t *testing.T, room *GameRoom, clock *simclock.ManualClock, n int) []string {
	t.Helper()
	kinds := make([]string, 0, n)
	for range n {
		runTicks(room, clock, 10*time.Second)
		item := onlyItem(t, room)
		kinds = append(kinds, item.Kind())
		item.SetState(constants.StateDestroyed, true)
		room.removeObject(item)
		runTicks(room, clock, testTickInterval)
	}
	return kinds
}

func TestItemDrops_OnlyChosenKinds(t *testing.T) {
	t.Parallel()
	all := listedKinds()
	slices.Sort(all)

	// The room does not check the kinds, so the test needs none that work
	for name, tt := range map[string]struct{ chosen, want []string }{
		"one":            {chosen: []string{"a"}, want: []string{"a"}},
		"three":          {chosen: []string{"a", "b", "c"}, want: []string{"a", "b", "c"}},
		"swap":           {chosen: []string{constants.ItemKindSwap}, want: []string{"swap"}},
		"cloak":          {chosen: []string{constants.ItemKindCloak}, want: []string{"cloak"}},
		"hot potato":     {chosen: []string{constants.ItemKindHotPotato}, want: []string{"hotpotato"}},
		"low gravity":    {chosen: []string{constants.ItemKindLowGravity}, want: []string{"lowgravity"}},
		"blink":          {chosen: []string{constants.ItemKindBlink}, want: []string{"blink"}},
		"without a list": {want: all},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, WithItemDrops(tt.chosen...), WithSeed(1))
			got := dropKinds(t, room, clock, 30*len(tt.want))
			slices.Sort(got)
			if got = slices.Compact(got); !slices.Equal(got, tt.want) {
				t.Errorf("kinds %v dropped, want %v", got, tt.want)
			}
		})
	}
}

func TestItemDrops_NoRepeat(t *testing.T) {
	t.Parallel()
	for _, kinds := range [][]string{{"a", "b"}, {"a", "b", "c", "d"}} {
		t.Run(fmt.Sprintf("%d kinds", len(kinds)), func(t *testing.T) {
			t.Parallel()
			const drops = 4000
			d := &itemDrops{kinds: kinds}
			random := newLockedRand(1)
			counts := make(map[string]int)
			last := ""
			for range drops {
				kind := d.nextKind(random)
				if kind == last {
					t.Fatalf("%q dropped twice in a row", kind)
				}
				last = kind
				counts[kind]++
			}
			for _, kind := range kinds {
				if share := float64(counts[kind]) / drops; math.Abs(share-1/float64(len(kinds))) > 0.03 {
					t.Errorf("%q is %.2f of the drops, want all %d kinds equally often", kind, share, len(kinds))
				}
			}
		})
	}

	t.Run("in a room, also after a reset", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithItemDrops("a", "b"), WithSeed(1))
		got := dropKinds(t, room, clock, 5)
		room.Reset()
		got = append(got, dropKinds(t, room, clock, 5)...)
		if len(slices.Compact(slices.Clone(got))) != len(got) {
			t.Errorf("kinds %v dropped, want none twice in a row", got)
		}
	})
}

func TestHandleCreateGame_ItemKinds(t *testing.T) {
	t.Parallel()
	s := NewServer()
	for name, tt := range map[string]struct {
		fields map[string]any
		want   []string
	}{
		"left out": {fields: map[string]any{"itemDrops": true}, want: listedKinds()},
		"bomb":     {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"bomb"}}, want: []string{"bomb"}},
		"shield":   {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"shield"}}, want: []string{"shield"}},
		"swap":     {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"swap"}}, want: []string{"swap"}},
		"mine":     {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"mine"}}, want: []string{"mine"}},
		"ghost":    {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"ghost"}}, want: []string{"ghost"}},
		"blink":    {fields: map[string]any{"itemDrops": true, "itemKinds": []string{"blink"}}, want: []string{"blink"}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			request := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(request, tt.fields)
			recorder := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
			if recorder.Code != http.StatusOK {
				t.Fatalf("status %d, want 200: %s", recorder.Code, recorder.Body)
			}
			var created CreateGameHTTPResponse
			if err := json.Unmarshal(recorder.Body.Bytes(), &created); err != nil {
				t.Fatalf("Failed to decode create response: %v", err)
			}
			room := mustRoom(t, s, created.RoomID)
			t.Cleanup(room.StopTickLoop)
			if got := room.itemDrops.kinds; !slices.Equal(got, tt.want) {
				t.Errorf("the room drops %v, want %v", got, tt.want)
			}
		})
	}
}

// Checks the step from the request to the room with kinds that are not listed, so that it
// needs none that work.
func TestItemDropOptions_ItemKinds_ReachRoom(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		request CreateGameHTTPRequest
		want    []string // nil for a room without item drops
	}{
		"chosen":   {request: CreateGameHTTPRequest{ItemDrops: true, ItemKinds: []string{"a", "b"}}, want: []string{"a", "b"}},
		"left out": {request: CreateGameHTTPRequest{ItemDrops: true}, want: listedKinds()},
		"no drops": {},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, _ := newManualClockRoom(t, nil, itemDropOptions(&tt.request)...)
			var got []string
			if room.itemDrops != nil {
				got = room.itemDrops.kinds
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("the room drops %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHandleCreateGame_ItemKinds_Invalid(t *testing.T) {
	t.Parallel()
	s := NewServer()
	for name, fields := range map[string]map[string]any{
		"unknown kind":            {"itemDrops": true, "itemKinds": []string{"bomb", "teapot"}},
		"repeated kind":           {"itemDrops": true, "itemKinds": []string{"bomb", "bomb"}},
		"empty list":              {"itemDrops": true, "itemKinds": []string{}},
		"without itemDrops":       {"itemKinds": []string{"bomb"}},
		"with itemDrops false":    {"itemDrops": false, "itemKinds": []string{"bomb"}},
		"itemDrops, trainingMode": {"itemDrops": true, "itemKinds": []string{"bomb"}, "trainingMode": true},
		"itemDrops, seed":         {"itemDrops": true, "itemKinds": []string{"bomb"}, "seed": 7},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			request := map[string]any{"playerName": "player", "roomName": "room", "mapType": "default"}
			maps.Copy(request, fields)
			recorder := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
			if recorder.Code != http.StatusBadRequest {
				t.Errorf("status %d, want 400: %s", recorder.Code, recorder.Body)
			}
		})
	}
}

func TestHandleGetItems(t *testing.T) {
	t.Parallel()
	mux := http.NewServeMux()
	NewServer().RegisterRoutes(mux)

	recorder := doJSON(t, mux.ServeHTTP, http.MethodGet, "/api/items", nil, nil)
	if recorder.Code != http.StatusOK {
		t.Fatalf("status %d, want 200: %s", recorder.Code, recorder.Body)
	}
	// Raw fields rather than the response struct, to check the names clients read
	var response struct{ Items []map[string]string }
	if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
		t.Fatalf("Failed to decode response: %v", err)
	}
	var listed []string
	for _, item := range response.Items {
		listed = append(listed, item["kind"])
		if item["name"] == "" || item["description"] == "" {
			t.Errorf("item %v has no name or no description", item)
		}
		if !slices.Contains([]string{"arrow", "player", "room"}, item["type"]) {
			t.Errorf("item %v has an unknown type", item)
		}
	}
	// Each kind with its type, as clients know them
	for kind, wantType := range map[string]string{"bomb": "arrow", "shield": "player", "swap": "arrow", "bouncy": "arrow", "mine": "arrow", "split": "arrow", "ghost": "arrow", "blink": "arrow", "blackhole": "arrow", "recall": "arrow", "boots": "player", "magnet": "player", "cloak": "player", "giant": "player", "hotpotato": "player", "lowgravity": "room"} {
		at := slices.Index(listed, kind)
		if at < 0 {
			t.Errorf("the list has no %s", kind)
		} else if got := response.Items[at]["type"]; got != wantType {
			t.Errorf("the %s has type %q, want %q", kind, got, wantType)
		}
	}
	room, _ := newManualClockRoom(t, nil, WithItemDrops())
	if len(listed) == 0 || !slices.Equal(listed, room.itemDrops.kinds) {
		t.Errorf("the list has %v, want the kinds that drop, %v", listed, room.itemDrops.kinds)
	}

	if recorder := doJSON(t, mux.ServeHTTP, http.MethodPost, "/api/items", nil, nil); recorder.Code != http.StatusMethodNotAllowed {
		t.Errorf("POST gets status %d, want 405", recorder.Code)
	}
}

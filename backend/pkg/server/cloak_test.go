package server

import (
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

const cloakTime = 6 * time.Second

// takeCloak makes a player take a cloak where it is, in a tick, and returns that tick's update.
func takeCloak(t *testing.T, room *GameRoom, clock *simclock.ManualClock, id string) *types.GameUpdate {
	t.Helper()
	x, y := playerXY(t, roomPlayer(t, room, id))
	item := game_objects.NewItemGameObject("cloak of "+id, constants.ItemKindCloak, x, y)
	room.addObject(item)
	update := tickUpdate(t, room, clock)
	if !item.Taken() {
		t.Fatalf("%s did not take the cloak", id)
	}
	return update
}

// newCloakRoom returns a room where the victim, in the air in the middle of it, has just taken
// a cloak, with the update of that tick.
func newCloakRoom(t *testing.T, opts ...RoomOption) (*GameRoom, *simclock.ManualClock, *types.GameUpdate) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, opts...)
	placePlayer(room, roomPlayer(t, room, "killer"), 100, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	return room, clock, takeCloak(t, room, clock, "victim")
}

// stateXY returns the position in a state.
func stateXY(state map[string]interface{}) [2]float64 {
	return [2]float64{state[constants.StateX].(float64), state[constants.StateY].(float64)}
}

// assertHidden checks that a state is that of a player that shimmered at a place, and has
// nothing else that tells where it is or what it does.
func assertHidden(t *testing.T, state map[string]interface{}, place [2]float64) {
	t.Helper()
	if got := stateXY(state); got != place {
		t.Errorf("another player gets the place %v, want that of the last shimmer, %v", got, place)
	}
	for key, want := range map[string]interface{}{
		constants.StateCloaked:            true,
		constants.StateDx:                 0.0,
		constants.StateDy:                 0.0,
		constants.StateShooting:           false,
		constants.StateShootingStartTime:  0.0,
		constants.StateShotCooldownUntil:  0.0,
		constants.StateDashing:            false,
		constants.StateDashCooldownUntil:  0.0,
		constants.StateCatching:           false,
		constants.StateCatchCooldownUntil: 0.0,
	} {
		if got := state[key]; got != want {
			t.Errorf("another player gets %s = %v, want %v", key, got, want)
		}
	}
	if dir := state[constants.StateDir].(float64); dir < 4.7 || dir > 4.8 {
		t.Errorf("another player gets the aim %v, want straight up", dir)
	}
	if jumps, ok := asInt(state[constants.StateJumpCount]); !ok || jumps != 0 {
		t.Errorf("another player gets %v air moves, want 0", state[constants.StateJumpCount])
	}
}

// asInt returns an int, which JSON turns into a float64.
func asInt(value interface{}) (int, bool) {
	switch v := value.(type) {
	case int:
		return v, true
	case float64:
		return int(v), true
	}
	return 0, false
}

// assertTrue checks that a state is the true one of a player that is at a place.
func assertTrue(t *testing.T, state map[string]interface{}, place [2]float64) {
	t.Helper()
	if state[constants.StateCloaked] != false || stateXY(state) != place {
		t.Errorf("clk = %v at %v, want the true state, at %v", state[constants.StateCloaked], stateXY(state), place)
	}
}

// updateWithSeq reads a connection up to the update with a seq.
func (c *playerClient) updateWithSeq(seq int64) types.GameUpdate {
	c.t.Helper()
	if err := c.ws.SetReadDeadline(time.Now().Add(10 * time.Second)); err != nil {
		c.t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for update %d: %v", seq, err)
		}
		if msg.Type != "GameState" {
			continue
		}
		var update types.GameUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			c.t.Fatal(err)
		}
		if update.Seq == seq {
			return update
		}
	}
}

// Each recipient's own connection and token, through every way out of the server.
func TestCloak_HidesPositionPerRecipient(t *testing.T) {
	t.Parallel()
	s := NewServer()
	room, clock := newManualClockRoom(t, nil)
	room.AddPlayer("spectator", &ConnectedPlayer{ID: "spectator", Name: "spectator", Token: "spectator-token", IsSpectator: true})
	placePlayer(room, roomPlayer(t, room, "killer"), 100, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	s.roomManager.AddGameRoom(room) // no tick loop: the test sends every event
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)
	clients := make(map[string]*playerClient)
	for _, id := range []string{"killer", "victim", "spectator"} {
		player, _ := room.GetPlayer(id)
		clients[id] = connectPlayer(t, httpServer.URL, room, player)
	}

	takeCloak(t, room, clock, "victim")
	shimmered := storedXY(t, room, "victim")

	// What each gets on its connection for an update that the room sends
	sent := func(update *types.GameUpdate) map[string]map[string]interface{} {
		s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: update}
		states := make(map[string]map[string]interface{})
		for id, client := range clients {
			received := client.updateWithSeq(update.Seq)
			states[id] = received.ObjectStates["victim"]
			if stateXY(received.ObjectStates["killer"]) != stateXY(update.ObjectStates["killer"]) {
				t.Errorf("%s gets another state of the killer, who has no cloak", id)
			}
		}
		return states
	}
	waysOut := map[string]func() map[string]map[string]interface{}{
		"update":      func() map[string]map[string]interface{} { return sent(tickUpdate(t, room, clock)) },
		"full update": func() map[string]map[string]interface{} { return sent(fullUpdate(room)) },
		"/state": func() map[string]map[string]interface{} {
			states := make(map[string]map[string]interface{})
			for id := range clients {
				req := httptest.NewRequest(http.MethodGet, "/api/rooms/"+room.ID+"/state", nil)
				req.Header.Set("X-Player-Token", id+"-token")
				recorder := httptest.NewRecorder()
				s.HandleGetRoomState(recorder, req)
				var response GetRoomStateResponse
				if err := json.NewDecoder(recorder.Body).Decode(&response); err != nil {
					t.Fatal(err)
				}
				states[id] = response.ObjectStates["victim"]
			}
			return states
		},
	}

	// It falls, draws and aims meanwhile
	runTicks(room, clock, 200*time.Millisecond)
	click(room, "victim", 0, true, 100, 100)
	for name, read := range waysOut {
		states := read()
		t.Run(name, func(t *testing.T) {
			at := storedXY(t, room, "victim")
			if at == shimmered {
				t.Fatal("the victim has not moved")
			}
			assertHidden(t, states["killer"], shimmered)
			for _, id := range []string{"victim", "spectator"} {
				assertTrue(t, states[id], at)
				if states[id][constants.StateShooting] != true {
					t.Errorf("%s does not get that the victim draws", id)
				}
			}
			trueKeys, hiddenKeys := slices.Sorted(maps.Keys(states["victim"])), slices.Sorted(maps.Keys(states["killer"]))
			if !slices.Equal(trueKeys, hiddenKeys) {
				t.Errorf("another player gets the keys %v, want all of them: %v", hiddenKeys, trueKeys)
			}
		})
	}
}

func TestCloak_ShimmersOnceASecond_UntilItEnds(t *testing.T) {
	t.Parallel()
	room, clock, update := newCloakRoom(t)
	start := clock.Now()
	shimmered := storedXY(t, room, "victim")
	places := map[[2]float64]bool{shimmered: true}
	pressKey(room, "victim", "D")
	for clock.Now().Sub(start) < cloakTime-testTickInterval {
		assertHidden(t, update.For("killer").ObjectStates["victim"], shimmered)
		update = tickUpdate(t, room, clock)
		if clock.Now().Sub(start)%time.Second == 0 {
			shimmered = storedXY(t, room, "victim")
			places[shimmered] = true
		}
	}
	assertHidden(t, update.For("killer").ObjectStates["victim"], shimmered)
	if len(places) < 4 {
		t.Errorf("the victim shimmered at %v, want more places", places)
	}

	update = tickUpdate(t, room, clock)
	assertTrue(t, update.For("killer").ObjectStates["victim"], storedXY(t, room, "victim"))
	if len(update.Cloaked) != 0 || update.For("killer") != update {
		t.Error("players get an update of their own with nobody cloaked")
	}
}

func TestCloak_ActionsStayHidden(t *testing.T) {
	t.Parallel()
	for name, act := range map[string]func(room *GameRoom){
		"dash":        func(room *GameRoom) { pressKey(room, "victim", "SPACE") },
		"jump":        func(room *GameRoom) { pressKey(room, "victim", "W") },
		"draw":        func(room *GameRoom) { click(room, "victim", 0, true, 100, 100) },
		"broken shot": func(room *GameRoom) { click(room, "victim", 0, true, 100, 100) },
		"catch":       func(room *GameRoom) { click(room, "victim", 2, true, 100, 100) },
		"aim": func(room *GameRoom) {
			applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerDirection, map[string]interface{}{
				"playerId": "victim", "direction": 1.0,
			}, 1, nil))
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock, _ := newCloakRoom(t)
			shimmered := storedXY(t, room, "victim")
			act(room)
			if name == "broken shot" {
				runTicks(room, clock, 1900*time.Millisecond)
				shimmered = stateXY(fullUpdate(room).Cloaked["victim"])
			}
			for _, update := range []*types.GameUpdate{fullUpdate(room), tickUpdate(t, room, clock)} {
				assertHidden(t, update.For("killer").ObjectStates["victim"], shimmered)
			}
		})
	}
}

func TestCloak_TwoPlayers_EachSeesOnlyItself(t *testing.T) {
	t.Parallel()
	room, clock, _ := newCloakRoom(t)
	takeCloak(t, room, clock, "killer")
	runTicks(room, clock, 200*time.Millisecond)
	update := fullUpdate(room)
	for viewer, other := range map[string]string{"killer": "victim", "victim": "killer"} {
		view := update.For(viewer)
		assertTrue(t, view.ObjectStates[viewer], storedXY(t, room, viewer))
		assertHidden(t, view.ObjectStates[other], stateXY(update.Cloaked[other]))
		if at := storedXY(t, room, other); stateXY(view.ObjectStates[other]) == at {
			t.Errorf("%s gets the true place of %s, %v", viewer, other, at)
		}
	}
}

// The events that a cloaked player raises, or that move it, have the place of its last shimmer
// for the others.
func TestCloak_HidesPositionInEvents(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		event game_objects.EventType
		// setUp makes the next tick raise the event
		setUp func(t *testing.T, room *GameRoom, x, y float64)
		// hidden are the pairs of keys with the victim's position, and shown those with the
		// position of the killer, who has no cloak
		hidden, shown [][2]string
	}{
		{
			event: game_objects.EventArrowCaught, hidden: [][2]string{{"x", "y"}},
			setUp: func(t *testing.T, room *GameRoom, x, y float64) {
				t.Helper()
				click(room, "victim", 2, true, 0, 0)
				placeArrow(room, "arrow", roomPlayer(t, room, "killer"), x-35, y, false)
			},
		},
		{
			event: game_objects.EventShieldPopped, hidden: [][2]string{{"x", "y"}},
			setUp: func(t *testing.T, room *GameRoom, x, y float64) {
				t.Helper()
				effects := maps.Clone(roomPlayer(t, room, "victim").GetState()[constants.StateEffects].(map[string]float64))
				effects[constants.ItemKindShield] = 0
				roomPlayer(t, room, "victim").SetState(constants.StateEffects, effects)
				placeArrow(room, "arrow", roomPlayer(t, room, "killer"), x-35, y, false)
			},
		},
		{
			event: game_objects.EventObjectCollision, hidden: [][2]string{{"x", "y"}},
			setUp: func(t *testing.T, room *GameRoom, _, _ float64) {
				t.Helper()
				victim := roomPlayer(t, room, "victim")
				placePlayer(room, victim, openX, groundY-5)
				victim.SetState(constants.StateDy, 600.0)
			},
		},
		{
			event: game_objects.EventSwap, hidden: [][2]string{{"x2", "y2"}}, shown: [][2]string{{"x1", "y1"}},
			setUp: func(t *testing.T, room *GameRoom, x, y float64) {
				t.Helper()
				placeSwapArrow(t, room, "swap", "killer", x, y)
			},
		},
		{
			event: game_objects.EventBlink, hidden: [][2]string{{"x1", "y1"}, {"x2", "y2"}},
			setUp: func(t *testing.T, room *GameRoom, _, _ float64) {
				t.Helper()
				dropArrowOf(t, room, "blink", "victim", constants.ItemKindBlink, openX)
			},
		},
	} {
		t.Run(string(tt.event), func(t *testing.T) {
			t.Parallel()
			room, clock, _ := newCloakRoom(t)
			shimmered := storedXY(t, room, "victim")
			runTicks(room, clock, 200*time.Millisecond)
			at := storedXY(t, room, "victim")
			tt.setUp(t, room, at[0], at[1])

			update := tickUpdate(t, room, clock)

			dataIn := func(view *types.GameUpdate) map[string]interface{} {
				i := slices.IndexFunc(view.Events, func(e types.GameUpdateEvent) bool { return e.Type == tt.event })
				if i < 0 {
					t.Fatalf("no such event in %v", view.Events)
				}
				return view.Events[i].Data
			}
			truth, seen := dataIn(update), dataIn(update.For("killer"))
			for _, keys := range tt.hidden {
				if got := [2]float64{seen[keys[0]].(float64), seen[keys[1]].(float64)}; got != shimmered {
					t.Errorf("the killer gets %v = %v, want the last shimmer, %v", keys, got, shimmered)
				}
				if got := [2]float64{truth[keys[0]].(float64), truth[keys[1]].(float64)}; got == shimmered {
					t.Errorf("the truth has %v = %v too, the last shimmer", keys, got)
				}
			}
			for _, keys := range tt.shown {
				if seen[keys[0]] != truth[keys[0]] || seen[keys[1]] != truth[keys[1]] {
					t.Errorf("the killer gets %v of %v, want that of %v", keys, seen, truth)
				}
			}
			if own := dataIn(update.For("victim")); !maps.Equal(own, truth) {
				t.Errorf("the victim gets %v, want the truth, %v", own, truth)
			}
		})
	}
}

func TestCloak_ShotReveals(t *testing.T) {
	t.Parallel()
	room, clock, _ := newCloakRoom(t)
	shimmered := storedXY(t, room, "victim")
	runTicks(room, clock, 200*time.Millisecond)
	clickUpdate := func(button int, isDown bool) *types.GameUpdate {
		return eventUpdate(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
			"playerId": "victim", "isDown": isDown, "button": button, "x": 100.0, "y": 100.0,
		}, 1, nil))
	}

	// A draw does not end it, nor does one that is cancelled
	assertHidden(t, clickUpdate(0, true).For("killer").ObjectStates["victim"], shimmered)
	assertHidden(t, clickUpdate(2, true).For("killer").ObjectStates["victim"], shimmered)
	assertHidden(t, clickUpdate(0, true).For("killer").ObjectStates["victim"], shimmered)

	// The shot's own update has the truth for everybody
	update := clickUpdate(0, false)
	for _, viewer := range []string{"killer", "victim"} {
		state := update.For(viewer).ObjectStates["victim"]
		assertTrue(t, state, storedXY(t, room, "victim"))
		if effects := state[constants.StateEffects].(map[string]float64); len(effects) != 0 {
			t.Errorf("%s gets the effects %v, want none", viewer, effects)
		}
	}
	assertTrue(t, tickUpdate(t, room, clock).For("killer").ObjectStates["victim"], storedXY(t, room, "victim"))
}

func TestCloak_StillHit(t *testing.T) {
	t.Parallel()
	for _, hit := range deadlyHits {
		t.Run(hit.name, func(t *testing.T) {
			t.Parallel()
			room, clock, _ := newCloakRoom(t)
			hit.setUp(t, room)

			update := tickUpdate(t, room, clock)

			if deaths := deathsInUpdate(update); deaths["victim"] != 1 {
				t.Fatalf("deaths = %v, want one of the victim", deaths)
			}
			wantKills := 1
			if hit.name == "own blast" {
				wantKills = 0
			}
			if stats, _ := room.GetPlayerStats("killer"); stats.Kills != wantKills {
				t.Errorf("the killer has %d kills, want %d", stats.Kills, wantKills)
			}
			// Death ends the cloak, so everybody gets where it died
			view := update.For("killer")
			assertTrue(t, view.ObjectStates["victim"], storedXY(t, room, "victim"))
			for _, event := range view.Events {
				if event.Type == game_objects.EventPlayerDied && event.Data["x"] != hit.x {
					t.Errorf("the death is at x = %v, want %v", event.Data["x"], hit.x)
				}
			}
			runTicks(room, clock, 6*time.Second)
			if playerDead(t, roomPlayer(t, room, "victim")) || len(fullUpdate(room).Cloaked) != 0 {
				t.Error("the victim did not respawn without its cloak")
			}
		})
	}
}

func TestItemDrops_Cloak_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindCloak))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	update := tickUpdate(t, room, clock)
	if _, isCloaked := update.Cloaked["victim"]; !isCloaked {
		t.Error("the victim has no cloak")
	}
	assertHolds(t, room, "victim", "")
}

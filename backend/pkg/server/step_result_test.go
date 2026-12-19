package server

import (
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// rawStepKeys steps one room entry by ticks and returns the keys of its entry in the response as
// sent, so that a test can tell a key that is left out from one that is empty.
func rawStepKeys(t *testing.T, s *Server, ticks int, entry TrainingStepRoomRequest) map[string]json.RawMessage {
	t.Helper()
	body, err := json.Marshal(TrainingStepRequest{TicksPerStep: ticks, Rooms: []TrainingStepRoomRequest{entry}})
	if err != nil {
		t.Fatalf("Failed to marshal step request: %v", err)
	}
	rr, resp := postStepRaw(t, s, body)
	if rr.Code != http.StatusOK || !resp.Success || resp.Rooms[0].ErrorCode != "" {
		t.Fatalf("step: status %d, body %s", rr.Code, rr.Body.String())
	}
	var raw struct {
		Rooms []map[string]json.RawMessage `json:"rooms"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &raw); err != nil {
		t.Fatalf("Failed to decode step response: %v", err)
	}
	return raw.Rooms[0]
}

// stepEntry returns a non-reset entry of the room without actions.
func (r soloStepped) stepEntry() TrainingStepRoomRequest {
	return TrainingStepRoomRequest{RoomID: r.room.ID, PlayerToken: r.created.PlayerToken}
}

// takeFirstItem waits for the first item after a reset, puts the room's player on it, and returns
// the step in which the player takes it, with actions applied in that step.
func takeFirstItem(t *testing.T, r soloStepped, actions []types.BotAction) stepRoomResult {
	t.Helper()
	reset := r.reset(t, nil)
	item := firstItem(t, r, *reset.SimTimeMs, 2*time.Second)
	placePlayer(r.room, roomPlayer(t, r.room, r.created.PlayerID), item.x, item.y)
	entry := r.stepEntry()
	if actions != nil {
		entry.Actions = map[string][]types.BotAction{r.created.PlayerID: actions}
	}
	result := mustStep(t, r.s, 1, entry)[0]
	if items := statesOfType(result.ObjectStates, constants.ObjectTypeItem); len(items) != 0 {
		t.Fatalf("the item is still there after the player went to it: %v", items)
	}
	return result
}

func TestHandleTrainingStep_Crumble_ReportedEveryStep(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	t.Run("crumbling platforms off", func(t *testing.T) {
		t.Parallel()
		r := newSoloStepped(t, s, CreateGameHTTPRequest{MapType: "foundry", DisabledFeatures: []string{FeatureCrumblingPlatforms}})
		id := mapCrumbles(t, r.room)[0].GetID()
		r.reset(t, nil)
		placePlayer(r.room, roomPlayer(t, r.room, r.created.PlayerID), foundryCrumbleX, foundryFloorY)
		// It stays in every step, not set off, and the player stays on it
		for range ticksOf(crumbleGoDelay+crumbleBackDelay) / 10 {
			result := r.step(t, 10)
			state, ok := result.ObjectStates[id]
			if !ok || state == nil {
				t.Fatalf("step at %d ms has no state of the crumbling platform", *result.SimTimeMs)
			}
			if state[constants.StateGone] != false || state[constants.StateGoesMs] != 0.0 {
				t.Fatalf("the platform at %d ms is %v, want it in place and never set off", *result.SimTimeMs, state)
			}
			if y := stateFloat(t, result.ObjectStates, r.created.PlayerID, constants.StateY); y != foundryFloorY {
				t.Fatalf("the player at %d ms is at y %v, want it standing on the platform", *result.SimTimeMs, y)
			}
		}
	})
	t.Run("crumbling platforms on", func(t *testing.T) {
		t.Parallel()
		testCrumbleGoesAndComesBack(t, s)
	})
}

// testCrumbleGoesAndComesBack checks on the Foundry that a step 0.5 s after a player stood on the
// crumbling platform has it gone, a step 5 s later has it back, and every step holds it.
func testCrumbleGoesAndComesBack(t *testing.T, s *Server) {
	t.Helper()
	r := newSoloStepped(t, s, CreateGameHTTPRequest{MapType: "foundry"})
	crumble := mapCrumbles(t, r.room)[0]
	id := crumble.GetID()
	r.reset(t, nil)
	player := roomPlayer(t, r.room, r.created.PlayerID)
	placePlayer(r.room, player, foundryCrumbleX, foundryFloorY)

	// gone returns the platform's gone in a step result, which must hold it
	gone := func(result stepRoomResult) bool {
		t.Helper()
		state, ok := result.ObjectStates[id]
		if !ok || state == nil {
			t.Fatalf("step at %d ms has no state of the crumbling platform", *result.SimTimeMs)
		}
		return state[constants.StateGone].(bool)
	}

	// Rested on it for 0.5 s, it is gone
	start := r.room.SimTimeMs()
	var wentMs int64
	for range ticksOf(crumbleGoDelay) + 5 {
		result := r.step(t, 1)
		if gone(result) {
			wentMs = *result.SimTimeMs
			break
		}
	}
	if wentMs == 0 {
		t.Fatalf("the platform has not gone %v after the player stood on it", crumbleGoDelay+5*DefaultTickInterval)
	}
	if rested := time.Duration(wentMs-start) * time.Millisecond; rested < crumbleGoDelay || rested > crumbleGoDelay+2*DefaultTickInterval {
		t.Errorf("gone after %v on it, want %v", rested, crumbleGoDelay)
	}

	// Out of its way, the player lets it come back 5 s later, and every step in between holds it
	placePlayer(r.room, player, foundryClearX, foundryFloorY)
	for range ticksOf(crumbleBackDelay)/10 - 1 {
		if result := r.step(t, 10); !gone(result) {
			t.Fatalf("back %d ms after it went, want 5 s", *result.SimTimeMs-wentMs)
		}
	}
	if result := r.step(t, 10); gone(result) {
		t.Errorf("still gone %d ms after it went, want back 5 s after", *result.SimTimeMs-wentMs)
	}
}

func TestHandleTrainingStep_RoomEffects(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	// A seed makes where the items drop, and so what the player meets, the same on every run
	seed := int64(5)
	r := newSoloStepped(t, s, CreateGameHTTPRequest{Seed: &seed, ItemDrops: true, ItemKinds: []string{constants.ItemKindLowGravity}, ItemDropIntervalSec: 1})
	result := takeFirstItem(t, r, nil)
	want := float64(*result.SimTimeMs + 8000)
	if got := result.RoomEffects; len(got) != 1 || got[constants.ItemKindLowGravity] != want {
		t.Errorf("roomEffects of the step that took the item = %v, want %s ending at %v", got, constants.ItemKindLowGravity, want)
	}

	// After it ended. The next item lies untaken, so nothing starts it again
	r.step(t, ticksOf(8*time.Second))
	if keys := rawStepKeys(t, s, 1, r.stepEntry()); keys["roomEffects"] != nil {
		t.Errorf("a step after the low gravity ended has roomEffects %s, want none", keys["roomEffects"])
	}

	// A room without item drops
	plain := newSoloStepped(t, s, CreateGameHTTPRequest{})
	if keys := rawStepKeys(t, s, 4, plain.stepEntry()); keys["roomEffects"] != nil {
		t.Errorf("a room without item drops has roomEffects %s, want none", keys["roomEffects"])
	}
}

func TestHandleTrainingStep_Cloak_HiddenStateBesideTrueState(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	// A seed makes where the items drop, and so what the player meets, the same on every run
	seed := int64(5)
	r := newSoloStepped(t, s, CreateGameHTTPRequest{Seed: &seed, ItemDrops: true, ItemKinds: []string{constants.ItemKindCloak}, ItemDropIntervalSec: 1})
	if keys := rawStepKeys(t, s, 1, r.stepEntry()); keys["cloaked"] != nil {
		t.Fatalf("a step with nobody cloaked has cloaked %s, want none", keys["cloaked"])
	}
	id := r.created.PlayerID
	// It walks as it takes the cloak, so that its true state moves
	result := takeFirstItem(t, r, []types.BotAction{keyAction("D", true)})

	hidden, ok := result.Cloaked[id]
	if !ok {
		t.Fatalf("cloaked = %v, want the hidden state of %s", result.Cloaked, id)
	}
	if hidden[constants.StateCloaked] != true || hidden[constants.StateDx] != 0.0 {
		t.Errorf("hidden state %v, want %s true and %s 0", hidden, constants.StateCloaked, constants.StateDx)
	}
	truth := result.ObjectStates[id]
	if truth[constants.StateCloaked] != false {
		t.Errorf("objectStates has %s = %v for the player, want its true state", constants.StateCloaked, truth[constants.StateCloaked])
	}
	if dx, _ := truth[constants.StateDx].(float64); dx <= 0 {
		t.Errorf("objectStates has dx %v for the walking player, want its true velocity", truth[constants.StateDx])
	}
}

func TestHandleTrainingStep_SuddenDeath_LavaInResult(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	intPtr := func(n int) *int { return &n }
	for _, tt := range []struct {
		name  string
		req   CreateGameHTTPRequest
		delay time.Duration
		// noItems says that no item may appear: the lava rises from each reset on
		noItems bool
	}{
		{name: "default delay", req: CreateGameHTTPRequest{SuddenDeath: true}, delay: 40 * time.Second},
		{name: "lava delay 10", req: CreateGameHTTPRequest{SuddenDeath: true, LavaDelaySec: intPtr(10)}, delay: 10 * time.Second},
		{name: "lava delay 60", req: CreateGameHTTPRequest{SuddenDeath: true, LavaDelaySec: intPtr(60)}, delay: 60 * time.Second},
		{
			name:    "lava delay 0 with item drops",
			req:     CreateGameHTTPRequest{SuddenDeath: true, LavaDelaySec: intPtr(0), ItemDrops: true, ItemDropIntervalSec: 1},
			delay:   0,
			noItems: true,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r := newSoloStepped(t, s, tt.req)
			assertLava := func(result stepRoomResult, resetMs int64) {
				t.Helper()
				startMs := resetMs + tt.delay.Milliseconds()
				if got := result.Lava; got == nil || got.StartMs != startMs || got.EndMs != startMs+20000 || got.FromY != 640 || got.ToY != -40 {
					t.Errorf("lava at %d ms = %+v, want from 640 at %d to -40 at %d", *result.SimTimeMs, got, startMs, startMs+20000)
				}
				if items := statesOfType(result.ObjectStates, constants.ObjectTypeItem); tt.noItems && len(items) != 0 {
					t.Errorf("an item %v at %d ms, want none while the lava rises", items, *result.SimTimeMs)
				}
			}
			// Before the first reset its clock runs from the room's creation
			created := r.room.SimTimeMs()
			assertLava(r.step(t, 4), created)
			for range 2 {
				r.step(t, 7)
				reset := r.reset(t, nil)
				assertLava(reset, *reset.SimTimeMs)
				assertLava(r.step(t, 50), *reset.SimTimeMs)
				assertLava(r.step(t, ticksOf(tt.delay+25*time.Second)), *reset.SimTimeMs)
			}
		})
	}

	plain := newSoloStepped(t, s, CreateGameHTTPRequest{})
	if keys := rawStepKeys(t, s, 4, plain.stepEntry()); keys["lava"] != nil {
		t.Errorf("a room without sudden death has lava %s, want none", keys["lava"])
	}
}

// assertNonResetStepOnFoundry checks, in a stepped room on the Foundry, that a reset step holds
// every object of the map, and a non-reset step every crumbling platform and no block, jump pad or
// spikes object, which never change.
func assertNonResetStepOnFoundry(t *testing.T, s *Server) {
	t.Helper()
	r := newSoloStepped(t, s, CreateGameHTTPRequest{MapType: "foundry"})
	reset := r.reset(t, nil)
	result := r.step(t, 1)
	for _, object := range r.room.currentMap().GetOrderedObjects() {
		_, inReset := reset.ObjectStates[object.GetID()]
		_, inStep := result.ObjectStates[object.GetID()]
		_, isCrumble := object.(*game_objects.CrumbleGameObject)
		if !inReset {
			t.Errorf("%s %s missing from the reset step", object.GetObjectType(), object.GetID())
		}
		if inStep != isCrumble {
			t.Errorf("%s %s in a non-reset step = %v, want %v: only crumbling platforms change", object.GetObjectType(), object.GetID(), inStep, isCrumble)
		}
	}
	if crumbles := statesOfType(result.ObjectStates, constants.ObjectTypeCrumble); len(crumbles) != len(mapCrumbles(t, r.room)) {
		t.Errorf("a non-reset step has %d crumbling platforms, want every one of the map's %d", len(crumbles), len(mapCrumbles(t, r.room)))
	}
}

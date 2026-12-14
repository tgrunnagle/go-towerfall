package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// placeSwapArrow adds a swap arrow of a player to the room that hits a player at (x, y) in the
// next tick, from the left.
func placeSwapArrow(t *testing.T, room *GameRoom, id, shooter string, x, y float64) *game_objects.ArrowGameObject {
	t.Helper()
	placeArrow(room, id, roomPlayer(t, room, shooter), x-35, y, false)
	arrow := storedArrow(t, room, id)
	arrow.SetState(constants.StateKind, constants.ItemKindSwap)
	return arrow
}

// swapsIn returns the data of the swap events of an update.
func swapsIn(update *types.GameUpdate) []map[string]interface{} {
	var swaps []map[string]interface{}
	for _, event := range update.Events {
		if event.Type == game_objects.EventSwap {
			swaps = append(swaps, event.Data)
		}
	}
	return swaps
}

// storedXY returns where a player is, as of its last event.
func storedXY(t *testing.T, room *GameRoom, id string) [2]float64 {
	t.Helper()
	x, y, _ := roomPlayer(t, room, id).Location()
	return [2]float64{x, y}
}

func assertAt(t *testing.T, room *GameRoom, id string, want [2]float64) {
	t.Helper()
	if got := storedXY(t, room, id); got != want {
		t.Errorf("%s is at %v, want %v", id, got, want)
	}
}

// Each case runs in a second room without the arrow too. There the players end up where they
// would be without a swap, and as fast.
func TestSwapArrow_Hit_TradesPlaces(t *testing.T) {
	t.Parallel()
	for name, arrowFirst := range map[string]bool{"players first": false, "arrow first": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			const shooterX, shooterY = 300.0, 100.0
			run := func(withArrow bool) (*GameRoom, *types.GameUpdate, func() *types.GameUpdate) {
				room, clock := newManualClockRoom(t, nil)
				room.RemovePlayer("victim")
				addArrow := func() {
					if withArrow {
						placeSwapArrow(t, room, "swap", "killer", openX, openY)
					}
				}
				if arrowFirst {
					addArrow()
				}
				joinAt(t, room, "victim", openX, openY)
				if !arrowFirst {
					addArrow()
				}
				// The shooter flies left with a key held, the target dashes up
				placePlayer(room, roomPlayer(t, room, "killer"), shooterX, shooterY)
				pressKey(room, "killer", "W")
				pressKey(room, "killer", "A")
				dash(room, "victim", "W")
				tick := func() *types.GameUpdate { return tickUpdate(t, room, clock) }
				return room, tick(), tick
			}
			control, _, _ := run(false)
			room, update, tick := run(true)

			shooterPlace, targetPlace := storedXY(t, control, "killer"), storedXY(t, control, "victim")
			assertAt(t, room, "killer", targetPlace)
			assertAt(t, room, "victim", shooterPlace)
			for _, id := range []string{"killer", "victim"} {
				want := roomPlayer(t, control, id)
				assertVelocity(t, room, id, storedFloat(t, want, constants.StateDx), storedFloat(t, want, constants.StateDy))
			}
			assertAir(t, room, "killer", false, 1)
			assertAir(t, room, "victim", true, 2)

			swaps := swapsIn(update)
			if len(swaps) != 1 {
				t.Fatalf("%d swap events, want 1", len(swaps))
			}
			if s := swaps[0]; s["x1"] != shooterPlace[0] || s["y1"] != shooterPlace[1] || s["x2"] != targetPlace[0] || s["y2"] != targetPlace[1] {
				t.Errorf("swap event %v, want the places %v and %v", s, shooterPlace, targetPlace)
			}
			// The clients learn the new places at once
			for id, place := range map[string][2]float64{"killer": targetPlace, "victim": shooterPlace} {
				if state := update.ObjectStates[id]; state[constants.StateX] != place[0] || state[constants.StateY] != place[1] {
					t.Errorf("the update has %s at (%v, %v), want %v", id, state[constants.StateX], state[constants.StateY], place)
				}
			}
			// The arrow is used up, and an ordinary one lies where it hit
			if flying, grounded := usableArrows(room); flying != 0 || grounded != 1 {
				t.Errorf("%d arrows flying and %d landed, want 0 and 1", flying, grounded)
			}
			for id, state := range update.ObjectStates {
				if state["objectType"] != constants.ObjectTypeArrow || state[constants.StateArrowGrounded] != true {
					continue
				}
				if state[constants.StateKind] != "" || state[constants.StateX] != openX || state[constants.StateY] != openY {
					t.Errorf("arrow %s has state %v, want an ordinary one at (%v, %v)", id, state, openX, openY)
				}
			}

			// The held key still steers the shooter, and nothing swaps or dies later
			for range 5 {
				update := tick()
				if len(swapsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
					t.Error("the arrow swapped again or killed")
				}
			}
			if x := storedXY(t, room, "killer")[0]; x >= targetPlace[0] {
				t.Errorf("the shooter is at x = %v, want it left of %v", x, targetPlace[0])
			}
			for _, id := range []string{"killer", "victim"} {
				if playerDead(t, roomPlayer(t, room, id)) {
					t.Errorf("%s is dead", id)
				}
				if stats, _ := room.GetPlayerStats(id); stats.Kills != 0 || stats.Deaths != 0 {
					t.Errorf("stats of %s = %+v, want no kill and no death", id, *stats)
				}
			}
			if obj, _ := room.ObjectManager.GetObject("swap"); obj != nil {
				t.Error("the swap arrow is still in the room")
			}
		})
	}
}

// The shooter swaps down, past a third player, and the target up.
func TestSwapArrow_NoStompFromSwap(t *testing.T) {
	t.Parallel()
	for name, shooterY := range map[string]float64{"shooter above": openY - 100, "shooter below": openY + 100} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			targetY := 2*openY - shooterY
			joinAt(t, room, "bystander", openX, openY)
			placePlayer(room, roomPlayer(t, room, "killer"), openX, shooterY)
			placePlayer(room, roomPlayer(t, room, "victim"), openX, targetY)
			placeSwapArrow(t, room, "swap", "killer", openX, targetY)

			if swaps := swapsIn(tickUpdate(t, room, clock)); len(swaps) != 1 {
				t.Fatalf("%d swaps, want 1", len(swaps))
			}
			for range 3 {
				if deaths := deathsInUpdate(tickUpdate(t, room, clock)); len(deaths) != 0 {
					t.Errorf("deaths = %v, want none", deaths)
				}
			}
			for _, id := range []string{"killer", "victim", "bystander"} {
				if dy := storedFloat(t, roomPlayer(t, room, id), constants.StateDy); dy < 0 {
					t.Errorf("%s bounced: dy = %v", id, dy)
				}
			}
		})
	}
}

func TestSwapArrow_DeadShooter_NoSwap(t *testing.T) {
	t.Parallel()
	for name, remove := range map[string]func(*testing.T, *GameRoom){
		"dead": func(t *testing.T, room *GameRoom) {
			roomPlayer(t, room, "killer").SetState(constants.StateDead, true)
		},
		"left the room": func(_ *testing.T, room *GameRoom) { room.RemovePlayer("killer") },
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			shooter, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
			placePlayer(room, shooter, 300, 100)
			placePlayer(room, victim, openX, openY)
			placeSwapArrow(t, room, "swap", "killer", openX, openY)
			remove(t, room)

			update := tickUpdate(t, room, clock)

			if len(swapsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
				t.Error("the arrow swapped or killed")
			}
			assertAt(t, room, "victim", [2]float64{openX, openY})
			if x, y, _ := shooter.Location(); x != 300 || y != 100 {
				t.Errorf("the shooter is at (%v, %v), want (300, 100)", x, y)
			}
			if playerDead(t, victim) {
				t.Error("the victim is dead")
			}
			if flying, grounded := usableArrows(room); flying != 0 || grounded != 1 {
				t.Errorf("%d arrows flying and %d landed, want 0 and 1", flying, grounded)
			}
		})
	}
}

// A death of the same tick counts, whichever comes first.
func TestSwapArrow_DiesInSameTick_NoSwap(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		dies string
		kill func(*testing.T, *GameRoom)
	}{
		{name: "target, by an arrow", dies: "victim", kill: func(t *testing.T, room *GameRoom) {
			placeArrow(room, "arrow", roomPlayer(t, room, "third"), openX-35, openY, false)
		}},
		{name: "shooter, by an arrow", dies: "killer", kill: func(t *testing.T, room *GameRoom) {
			placeArrow(room, "arrow", roomPlayer(t, room, "third"), openX-35, 100, false)
		}},
		{name: "shooter, in a blast", dies: "killer", kill: func(t *testing.T, room *GameRoom) {
			placePlayer(room, roomPlayer(t, room, "killer"), openX, 520)
			dropBombArrowOf(t, room, "bomb", "third", openX)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			joinAt(t, room, "third", 600, 100)
			placePlayer(room, roomPlayer(t, room, "killer"), openX, 100)
			placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
			placeSwapArrow(t, room, "swap", "killer", openX, openY)
			tt.kill(t, room)

			update := tickUpdate(t, room, clock)

			if swaps := swapsIn(update); len(swaps) != 0 {
				t.Errorf("%d swaps, want none", len(swaps))
			}
			if deaths := deathsInUpdate(update); len(deaths) != 1 || deaths[tt.dies] != 1 {
				t.Errorf("deaths = %v, want one of %s", deaths, tt.dies)
			}
			assertAt(t, room, "victim", [2]float64{openX, openY})
		})
	}
}

// Several swaps of a tick are applied one after another.
func TestSwapArrow_TwoHitsInOneTick(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	joinAt(t, room, "third", 600, 100)
	placePlayer(room, roomPlayer(t, room, "killer"), 300, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	placeSwapArrow(t, room, "first", "killer", openX, openY)
	placeSwapArrow(t, room, "second", "third", openX, openY)

	if swaps := swapsIn(tickUpdate(t, room, clock)); len(swaps) != 2 {
		t.Errorf("%d swaps, want 2", len(swaps))
	}
	assertAt(t, room, "killer", [2]float64{openX, openY})
	assertAt(t, room, "victim", [2]float64{600, 100})
	assertAt(t, room, "third", [2]float64{300, 100})
}

func TestSwapArrow_Lands_IsOrdinary(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	dropBombArrow(t, room)
	arrow := storedArrow(t, room, "bomb")
	arrow.SetState(constants.StateKind, constants.ItemKindSwap)

	update := tickUpdate(t, room, clock)

	state := update.ObjectStates["bomb"]
	if state[constants.StateKind] != "" || state[constants.StateArrowGrounded] != true {
		t.Errorf("the update has state %v for the arrow, want an ordinary landed one", state)
	}
	if len(swapsIn(update)) != 0 || len(explosionsIn(update)) != 0 {
		t.Error("the arrow did something where it landed")
	}
	victim := roomPlayer(t, room, "victim")
	placePlayer(room, victim, openX, 520)
	victim.SetState(constants.StateArrowCount, 0)
	tickUpdate(t, room, clock)
	if got := storedArrowCount(t, victim); got != 1 {
		t.Errorf("%d arrows after the pickup, want 1", got)
	}
}

func TestSwapArrow_Caught_MovesToCatcher(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	placeSwapArrow(t, room, "swap", "killer", openX, openY)
	click(room, "victim", 2, true, openX, openY)

	for range 3 {
		if update := tickUpdate(t, room, clock); len(swapsIn(update)) != 0 {
			t.Error("the caught arrow swapped")
		}
	}
	assertHolds(t, room, "victim", constants.ItemKindSwap)
	if kind := arrowKind(shoot(t, room, "victim", openX+100, openY)); kind != constants.ItemKindSwap {
		t.Errorf("the catcher's arrow has kind %q, want a swap arrow", kind)
	}
	assertHolds(t, room, "victim", "")
}

// In a late tick an arrow can fly through a player that has handled the tick before it, and
// land behind. That player finds out one tick later, and is swapped, not killed.
func TestSwapArrow_LongMove_PlayerOnItStillSwaps(t *testing.T) {
	t.Parallel()
	const victimY = 300.0
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "killer"), 200, 100)
	arrow := placeSwapArrow(t, room, "swap", "killer", openX+35, 250)
	arrow.SetState(constants.StateDx, 0.0)
	arrow.SetState(constants.StateDy, 800.0)
	clock.Advance(400 * time.Millisecond)
	placePlayer(room, roomPlayer(t, room, "killer"), 200, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, victimY)

	late := tickUpdate(t, room, clock)
	if arrow.GetState()[constants.StateArrowGrounded] != true || arrowKind(arrow) != constants.ItemKindSwap {
		t.Fatal("the arrow did not land in the late tick, or did not wait for the player")
	}
	if len(swapsIn(late)) != 0 {
		t.Fatal("the swap came too early")
	}
	placePlayer(room, roomPlayer(t, room, "killer"), 200, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, victimY)
	next := tickUpdate(t, room, clock)

	if len(swapsIn(next)) != 1 || len(deathsInUpdate(next)) != 0 {
		t.Errorf("%d swaps and deaths %v, want 1 and none", len(swapsIn(next)), deathsInUpdate(next))
	}
	assertAt(t, room, "killer", [2]float64{openX, victimY})
	assertAt(t, room, "victim", [2]float64{200, 100})
}

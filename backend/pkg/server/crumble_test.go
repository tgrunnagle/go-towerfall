package server

import (
	"math"
	"reflect"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// A crumbling platform of 4 cells in the open air of the flat test map, 140 px above its ground.
const (
	crumbleLeft  = 360.0
	crumbleTop   = 400.0
	crumbleCells = 4
	crumbleMidX  = crumbleLeft + crumbleCells*tileSize/2
	// The y of a player that stands on it
	onCrumbleY = crumbleTop - constants.PlayerRadius
)

const (
	crumbleGoDelay   = time.Duration(constants.CrumbleGoSec * float64(time.Second))
	crumbleBackDelay = time.Duration(constants.CrumbleBackSec * float64(time.Second))
)

// rectAt returns the corner points of a rectangle, top left first and clockwise.
func rectAt(left, top, width, height float64) []*geo.Point {
	return []*geo.Point{
		geo.NewPoint(left, top), geo.NewPoint(left+width, top),
		geo.NewPoint(left+width, top+height), geo.NewPoint(left, top+height),
	}
}

// crumbleRoom returns a room on the flat test map whose two first players are dead for good, with a
// crumbling platform "crumble" of 4 cells and a player "player" at rest in its middle.
func crumbleRoom(t *testing.T) (*GameRoom, *simclock.ManualClock, *game_objects.PlayerGameObject, *game_objects.CrumbleGameObject) {
	t.Helper()
	room, clock, player := tileRoom(t, crumbleMidX, onCrumbleY)
	crumble := game_objects.NewCrumbleGameObject("crumble", rectAt(crumbleLeft, crumbleTop, crumbleCells*tileSize, tileSize))
	room.addObject(crumble)
	return room, clock, player, crumble
}

// crumbleState returns a platform's gone and goesMs.
func crumbleState(t *testing.T, crumble game_objects.GameObject) (gone bool, goesMs int64) {
	t.Helper()
	state := crumble.GetState()
	return state[constants.StateGone].(bool), state[constants.StateGoesMs].(int64)
}

// isSolid reports whether an object is solid now.
func isSolid(obj game_objects.GameObject) bool {
	solid, exists := obj.GetProperty(game_objects.GameObjectPropertyIsSolid)
	return exists && solid.(bool)
}

// sentGone returns the gone of a platform in an update, and whether the update has its state.
func sentGone(update *types.GameUpdate, id string) (gone, sent bool) {
	state, sent := update.ObjectStates[id]
	if !sent || state == nil {
		return false, false
	}
	return state[constants.StateGone].(bool), true
}

// solidOverlap returns how deep a player is in the solid objects of the room, 0 if in none.
func solidOverlap(room *GameRoom, player *game_objects.PlayerGameObject) float64 {
	x, y, _ := player.Location()
	radius := player.GetState()[constants.StateRadius].(float64)
	center := geo.NewPoint(x, y)
	deepest := 0.0
	for _, obj := range room.ObjectManager.GetAllObjects() {
		polygon, ok := obj.GetBoundingShape().(*geo.Polygon)
		if !ok || !isSolid(obj) {
			continue
		}
		nearest := polygon.NearestBoundaryPoint(center)
		dist := math.Hypot(x-nearest.X, y-nearest.Y)
		if polygon.Contains(center) {
			dist = -dist
		}
		deepest = math.Max(deepest, radius-dist)
	}
	return deepest
}

// tickUntil runs ticks until the clock reads at, calling check, if not nil, with each update.
func tickUntil(t *testing.T, room *GameRoom, clock *simclock.ManualClock, at time.Time, check func(*types.GameUpdate)) {
	t.Helper()
	for clock.Now().Before(at) {
		update := tickUpdate(t, room, clock)
		if check != nil {
			check(update)
		}
	}
}

func TestCrumble_GoesAndReturns(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name    string
		jumpOff bool
	}{
		{name: "the player stands still"},
		{name: "the player jumps off at once", jumpOff: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock, player, crumble := crumbleRoom(t)

			update := tickUpdate(t, room, clock)
			goesAt := clock.Now().Add(crumbleGoDelay)
			if gone, goesMs := crumbleState(t, crumble); gone || goesMs != goesAt.UnixMilli() {
				t.Fatalf("after the first tick on it gone = %v and goesMs = %d, want false and %d", gone, goesMs, goesAt.UnixMilli())
			}
			if state := update.ObjectStates["crumble"]; state == nil || state[constants.StateGoesMs] != goesAt.UnixMilli() {
				t.Errorf("the update of the tick has %v, want the platform with its goesMs", state)
			}
			if tt.jumpOff {
				pressKey(room, "player", "W")
			}

			tickUntil(t, room, clock, goesAt.Add(-testTickInterval), func(*types.GameUpdate) {
				if !isSolid(crumble) {
					t.Fatalf("gone %v after it was set off, want 0.5 s", clock.Now().Sub(goesAt.Add(-crumbleGoDelay)))
				}
				if _, y, _ := player.Location(); !tt.jumpOff && math.Abs(y-onCrumbleY) > 1e-6 {
					t.Fatalf("the player is at y = %v before the platform went, want %v", y, onCrumbleY)
				}
			})
			if _, y, _ := player.Location(); tt.jumpOff && y >= onCrumbleY {
				t.Fatalf("the player is at y = %v, want it off the platform", y)
			}
			update = tickUpdate(t, room, clock)
			if gone, sent := sentGone(update, "crumble"); !gone || !sent || isSolid(crumble) {
				t.Fatalf("0.5 s after it was set off the update has gone = %v (sent %v), want it gone", gone, sent)
			}

			if !tt.jumpOff {
				runTicks(room, clock, 5*testTickInterval)
				if _, y, _ := player.Location(); y <= onCrumbleY+1 {
					t.Errorf("the player is at y = %v 0.1 s after the platform went, want it falling", y)
				}
			}

			backAt := goesAt.Add(crumbleBackDelay)
			tickUntil(t, room, clock, backAt.Add(-testTickInterval), func(*types.GameUpdate) {
				if isSolid(crumble) {
					t.Fatalf("back %v after it went, want 5 s", clock.Now().Sub(goesAt))
				}
			})
			update = tickUpdate(t, room, clock)
			if gone, sent := sentGone(update, "crumble"); gone || !sent || !isSolid(crumble) {
				t.Fatalf("5 s after it went the update has gone = %v (sent %v), want it back", gone, sent)
			}
			if _, goesMs := crumbleState(t, crumble); goesMs != 0 {
				t.Errorf("goesMs = %d once back, want 0", goesMs)
			}
		})
	}
}

func TestCrumble_ReturnsWhenFree(t *testing.T) {
	t.Parallel()
	room, clock, player, crumble := crumbleRoom(t)
	// A block right under the platform: the player that falls through stands in its place
	room.addObject(game_objects.NewBlockGameObject("under", rectAt(crumbleLeft, crumbleTop+tileSize, crumbleCells*tileSize, tileSize)))
	noneInside := func(*types.GameUpdate) {
		if depth := solidOverlap(room, player); depth > 1e-6 {
			t.Fatalf("the player is %v px inside a solid at %v", depth, clock.Now())
		}
	}

	tickUpdate(t, room, clock)
	goesAt := clock.Now().Add(crumbleGoDelay)
	tickUntil(t, room, clock, goesAt, noneInside)
	if !crumble.Gone() {
		t.Fatal("the platform has not gone")
	}
	tickUntil(t, room, clock, goesAt.Add(crumbleBackDelay+time.Second), noneInside)
	if _, y, _ := player.Location(); math.Abs(y-crumbleTop) > 1e-6 {
		t.Fatalf("the player is at y = %v, want %v, in the place of the platform", y, crumbleTop)
	}
	if !crumble.Gone() {
		t.Fatal("the platform came back with the player in its place")
	}

	// It comes back as soon as the player has left
	pressKey(room, "player", "D")
	var backAt time.Time
	tickUntil(t, room, clock, clock.Now().Add(2*time.Second), func(update *types.GameUpdate) {
		noneInside(update)
		if gone, sent := sentGone(update, "crumble"); sent && !gone {
			backAt = clock.Now()
			x, _, _ := player.Location()
			if left := crumbleLeft + crumbleCells*tileSize; x-constants.PlayerRadius < left {
				t.Errorf("back with the player at x = %v, want it clear of x = %v", x, left)
			}
		}
	})
	if backAt.IsZero() || crumble.Gone() {
		t.Fatal("the platform did not come back once the player had left")
	}
}

// distanceTo returns how far a point is from a rectangle, 0 inside it.
func distanceTo(x, y, left, top, width, height float64) float64 {
	dx := math.Max(0, math.Max(left-x, x-(left+width)))
	dy := math.Max(0, math.Max(top-y, y-(top+height)))
	return math.Hypot(dx, dy)
}

func TestCrumble_ReturnsWhenFree_DeadPlayersDoNotHoldIt(t *testing.T) {
	t.Parallel()
	room, clock, player, crumble := crumbleRoom(t)
	tickUpdate(t, room, clock)
	goesAt := clock.Now().Add(crumbleGoDelay)
	tickUntil(t, room, clock, goesAt, nil)
	if !crumble.Gone() {
		t.Fatal("the platform has not gone")
	}
	placePlayer(room, player, 100, groundY)
	// A dead player lies in its place
	placePlayer(room, roomPlayer(t, room, "killer"), crumbleMidX, crumbleTop+tileSize/2)
	tickUntil(t, room, clock, goesAt.Add(crumbleBackDelay), nil)
	if crumble.Gone() {
		t.Error("the platform waits for a dead player to leave its place")
	}
}

func TestCrumble_Arrows(t *testing.T) {
	t.Parallel()

	t.Run("an arrow stuck in a block beside it stays, and one that landed on it goes", func(t *testing.T) {
		t.Parallel()
		room, clock, player, crumble := crumbleRoom(t)
		right := crumbleLeft + crumbleCells*tileSize
		room.addObject(game_objects.NewBlockGameObject("next block", rectAt(right, crumbleTop, 2*tileSize, tileSize)))
		tickUpdate(t, room, clock)
		goesAt := clock.Now().Add(crumbleGoDelay)
		placePlayer(room, player, 100, groundY)
		fly := func(id string, x, dx float64) *game_objects.ArrowGameObject {
			placeArrow(room, id, roomPlayer(t, room, "killer"), x, crumbleTop-28, false)
			arrow := storedArrow(t, room, id)
			arrow.SetState(constants.StateDx, dx)
			arrow.SetState(constants.StateDy, 400.0)
			return arrow
		}
		on := fly("on", crumbleMidX, 0)
		beside := fly("beside", right-4, 150)
		runTicks(room, clock, 5*testTickInterval)
		for _, arrow := range []*game_objects.ArrowGameObject{on, beside} {
			if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); grounded != true {
				t.Fatalf("arrow %s has not landed", arrow.GetID())
			}
		}
		// Its place is as near the platform as that of one that lies on it
		state := beside.GetState()
		x, y := state[constants.StateX].(float64), state[constants.StateY].(float64)
		if d := distanceTo(x, y, crumbleLeft, crumbleTop, crumbleCells*tileSize, tileSize); d > constants.ArrowLengthPx {
			t.Fatalf("the arrow beside the platform lies %v px from it, want an arrow's length at most", d)
		}

		tickUntil(t, room, clock, goesAt.Add(-testTickInterval), nil)
		going := tickUpdate(t, room, clock)
		if !crumble.Gone() {
			t.Fatal("the platform has not gone")
		}
		var destroyed []string
		for _, data := range eventsOf(going, game_objects.EventObjectDestroyed) {
			destroyed = append(destroyed, data["objectID"].(string))
		}
		if want := []string{"on"}; !reflect.DeepEqual(destroyed, want) {
			t.Errorf("object_destroyed for %v as the platform goes, want %v", destroyed, want)
		}
		if obj, _ := room.ObjectManager.GetObject("beside"); obj == nil {
			t.Error("the arrow stuck in the block beside the platform has gone")
		}
	})

	t.Run("an arrow flies through while it is gone", func(t *testing.T) {
		t.Parallel()
		room, clock, player, crumble := crumbleRoom(t)
		tickUpdate(t, room, clock)
		tickUntil(t, room, clock, clock.Now().Add(crumbleGoDelay), nil)
		if !crumble.Gone() {
			t.Fatal("the platform has not gone")
		}
		placePlayer(room, player, 200, groundY)
		placeArrow(room, "arrow", roomPlayer(t, room, "killer"), crumbleMidX, crumbleTop-60, false)
		arrow := storedArrow(t, room, "arrow")
		arrow.SetState(constants.StateDx, 0.0)
		arrow.SetState(constants.StateDy, 600.0)

		runTicks(room, clock, time.Second)
		state := arrow.GetState()
		if state[constants.StateArrowGrounded] != true || state[constants.StateY].(float64) <= crumbleTop+tileSize {
			t.Errorf("the arrow is at y = %v, grounded %v, want it landed under the platform", state[constants.StateY], state[constants.StateArrowGrounded])
		}
	})

	t.Run("the arrows that lie on it go with it, and nothing explodes", func(t *testing.T) {
		t.Parallel()
		room, clock, player, crumble := crumbleRoom(t)
		placeLying := func(id, kind string, x, y float64) {
			placeArrow(room, id, player, x, y, true)
			storedArrow(t, room, id).SetState(constants.StateKind, kind)
		}
		placeLying("plain", "", crumbleLeft+10, crumbleTop-10)
		placeLying("mine", constants.ItemKindMine, crumbleLeft+30, crumbleTop-10)
		placeLying("hole", constants.ItemKindBlackHole, crumbleLeft+60, crumbleTop-10)
		placeLying("elsewhere", "", 200, groundY+5)
		var updates []*types.GameUpdate
		collect := func(update *types.GameUpdate) { updates = append(updates, update) }

		collect(tickUpdate(t, room, clock))
		goesAt := clock.Now().Add(crumbleGoDelay)
		// Set off: the player goes, out of reach of the mine and the black hole
		placePlayer(room, player, 100, groundY)
		// Landed later, so that it waits to fly back when the platform goes
		tickUntil(t, room, clock, goesAt.Add(-200*time.Millisecond), collect)
		placeLying("recall", constants.ItemKindRecall, crumbleLeft+70, crumbleTop-10)
		if mine, _ := storedArrow(t, room, "mine").GetStateValue(constants.StateKind); mine != constants.ItemKindMine {
			t.Fatalf("the mine has kind %v before the platform goes", mine)
		}
		if reach, _ := storedArrow(t, room, "hole").GetStateValue(constants.StateReach); reach != constants.BlackHoleReachPx {
			t.Fatalf("the black hole has reach %v before the platform goes, want it open", reach)
		}
		tickUntil(t, room, clock, goesAt.Add(-testTickInterval), collect)
		if grounded, _ := storedArrow(t, room, "recall").GetStateValue(constants.StateArrowGrounded); grounded != true {
			t.Fatal("the recall arrow has left before the platform goes")
		}

		going := tickUpdate(t, room, clock)
		if !crumble.Gone() {
			t.Fatal("the platform has not gone")
		}
		var destroyed []string
		for _, data := range eventsOf(going, game_objects.EventObjectDestroyed) {
			destroyed = append(destroyed, data["objectID"].(string))
		}
		if want := []string{"plain", "mine", "hole", "recall"}; !reflect.DeepEqual(destroyed, want) {
			t.Errorf("object_destroyed for %v as the platform goes, want %v", destroyed, want)
		}
		for _, id := range []string{"plain", "mine", "hole", "recall"} {
			if state, sent := going.ObjectStates[id]; !sent || state != nil {
				t.Errorf("the update has %v for arrow %s, want it removed", state, id)
			}
			if obj, _ := room.ObjectManager.GetObject(id); obj != nil {
				t.Errorf("arrow %s is still in the room", id)
			}
		}
		if obj, _ := room.ObjectManager.GetObject("elsewhere"); obj == nil {
			t.Error("the arrow that lies elsewhere has gone too")
		}

		collect(going)
		runTicks(room, clock, 2*time.Second)
		collect(tickUpdate(t, room, clock))
		for _, update := range updates {
			if explosions := explosionsIn(update); len(explosions) != 0 {
				t.Errorf("explosions %v, want none", explosions)
			}
		}
	})
}

func TestCrumble_OnlyFromAbove(t *testing.T) {
	t.Parallel()
	// Left of the platform, its side flush against the platform's side
	const besideX, besideY = crumbleLeft - constants.PlayerRadius, crumbleTop + tileSize/2
	for _, tt := range []struct {
		name string
		// setUp puts the player in place for the ticks
		setUp func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject)
	}{
		{
			name: "a touch from below",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				placePlayer(room, player, crumbleMidX, crumbleTop+tileSize+constants.PlayerRadius+5)
				player.SetState(constants.StateDy, -400.0)
			},
		},
		{
			name: "a touch from the side",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				placePlayer(room, player, besideX, besideY)
				pressKey(room, "player", "D")
			},
		},
		{
			name: "standing beside it, on a block, against its side",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				room.addObject(game_objects.NewBlockGameObject("step", rectAt(crumbleLeft-3*tileSize, crumbleTop+tileSize, 3*tileSize, tileSize)))
				placePlayer(room, player, besideX, crumbleTop)
				pressKey(room, "player", "D")
			},
		},
		{
			name: "standing under it, on a block, its head against it",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				const headroom = 2 * constants.PlayerRadius
				room.addObject(game_objects.NewBlockGameObject("floor", rectAt(crumbleLeft, crumbleTop+tileSize+headroom, crumbleCells*tileSize, tileSize)))
				placePlayer(room, player, crumbleMidX, crumbleTop+tileSize+constants.PlayerRadius)
			},
		},
		{
			name: "a dead player on it",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				player.StartDead()
				// A living player elsewhere, so that every tick sends an update
				joinAt(t, room, "watcher", 100, groundY)
			},
		},
		{
			name: "a wall jump off its side",
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				placePlayer(room, player, besideX, besideY)
				pressKey(room, "player", "W")
				if dx := stateNumber(t, player, constants.StateDx); dx >= 0 {
					t.Fatalf("dx = %v after the jump, want a kick away from the platform", dx)
				}
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock, player, crumble := crumbleRoom(t)
			tt.setUp(t, room, player)
			tickUntil(t, room, clock, clock.Now().Add(time.Second), func(*types.GameUpdate) {
				if _, goesMs := crumbleState(t, crumble); goesMs != 0 {
					t.Fatalf("set off at %v, want never", clock.Now())
				}
			})
			if !isSolid(crumble) {
				t.Error("the platform has gone")
			}
		})
	}
}

// foundryRoom builds a room on the Foundry, on a manual clock, with two players, "killer" and
// "victim".
func foundryRoom(t *testing.T, opts ...RoomOption) (*GameRoom, *simclock.ManualClock) {
	t.Helper()
	clock := simclock.NewManualClock()
	opts = append([]RoomOption{WithClock(clock)}, opts...)
	room, err := NewGameRoomWithTrainingConfig("room-id", "room", "PASSWORD", "ABCD", "meta/foundry.json", nil, nil, opts...)
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	for _, id := range []string{"killer", "victim"} {
		addPlayer(t, room, id)
	}
	return room, clock
}

// mapCrumbles returns the crumbling platforms of the room's map, in its order.
func mapCrumbles(t *testing.T, room *GameRoom) []*game_objects.CrumbleGameObject {
	t.Helper()
	var crumbles []*game_objects.CrumbleGameObject
	for _, obj := range room.currentMap().GetOrderedObjects() {
		if crumble, ok := obj.(*game_objects.CrumbleGameObject); ok {
			crumbles = append(crumbles, crumble)
		}
	}
	if len(crumbles) == 0 {
		t.Fatalf("the map %s has no crumbling platform", room.currentMap().GetName())
	}
	return crumbles
}

// The Foundry's crumbling platform, in its floor: a player that stands in its middle is at
// (foundryCrumbleX, foundryFloorY)
const foundryCrumbleX, foundryFloorY = 400.0, 480.0

func TestCrumble_NewRound_AllBack(t *testing.T) {
	t.Parallel()
	for name, restart := range map[string]func(room *GameRoom){
		"reset": (*GameRoom).Reset,
		"new round": func(room *GameRoom) {
			room.simLock.Lock()
			defer room.simLock.Unlock()
			room.startRound(room.clock.Now())
		},
	} {
		for _, tt := range []struct {
			name string
			wait time.Duration
		}{
			{name: "set off", wait: 100 * time.Millisecond},
			{name: "gone", wait: crumbleGoDelay + 100*time.Millisecond},
		} {
			t.Run(name+" after it was "+tt.name, func(t *testing.T) {
				t.Parallel()
				room, clock := foundryRoom(t, WithRounds(3))
				// The first tick starts a match, which resets the players, and its countdown
				runTicks(room, clock, testTickInterval+roundCountdown)
				crumble := mapCrumbles(t, room)[0]
				placePlayer(room, roomPlayer(t, room, "victim"), foundryCrumbleX, foundryFloorY)
				runTicks(room, clock, tt.wait)
				if _, goesMs := crumbleState(t, crumble); goesMs == 0 {
					t.Fatal("the platform was not set off")
				}
				if gone, _ := crumbleState(t, crumble); gone != (tt.wait > crumbleGoDelay) {
					t.Fatalf("gone = %v %v after it was set off", gone, tt.wait)
				}

				restart(room)

				for _, crumble := range mapCrumbles(t, room) {
					if gone, goesMs := crumbleState(t, crumble); gone || goesMs != 0 || !isSolid(crumble) {
						t.Errorf("after the restart gone = %v and goesMs = %d, want it in place", gone, goesMs)
					}
					state := fullUpdate(room).ObjectStates[crumble.GetID()]
					if state[constants.StateGone] != false || state[constants.StateGoesMs] != int64(0) {
						t.Errorf("the full update has %v, want it in place", state)
					}
				}
				// Nobody spawns on it, and nothing is left of the last time
				runTicks(room, clock, time.Second)
				if gone, goesMs := crumbleState(t, crumble); gone || goesMs != 0 {
					t.Errorf("a second after the restart gone = %v and goesMs = %d, want it untouched", gone, goesMs)
				}
			})
		}
	}
}

func TestCrumble_Deterministic(t *testing.T) {
	t.Parallel()
	// change is one change of a platform: its index in the map's order, when, and to what
	type change struct {
		index  int
		atMs   int64
		gone   bool
		goesMs int64
	}
	// startAt moves the clock before anything happens, so that a read of any other clock than the
	// room's would show as a difference
	run := func(startAt time.Duration) []change {
		room, clock := foundryRoom(t, WithSeed(7))
		clock.Advance(startAt)
		start := clock.Now().UnixMilli()
		crumbles := mapCrumbles(t, room)
		placePlayer(room, roomPlayer(t, room, "victim"), foundryCrumbleX-30, foundryFloorY)
		placePlayer(room, roomPlayer(t, room, "killer"), foundryCrumbleX+80, foundryFloorY)
		var changes []change
		for tick := range 400 {
			switch tick {
			case 3:
				pressKey(room, "killer", "A")
			case 15:
				releaseKey(room, "killer", "A")
				pressKey(room, "victim", "W")
			case 200:
				pressKey(room, "victim", "D")
			}
			update := tickUpdate(t, room, clock)
			for index, crumble := range crumbles {
				if _, sent := update.ObjectStates[crumble.GetID()]; !sent {
					continue
				}
				gone, goesMs := crumbleState(t, crumble)
				if goesMs != 0 {
					goesMs -= start
				}
				changes = append(changes, change{index: index, atMs: clock.Now().UnixMilli() - start, gone: gone, goesMs: goesMs})
			}
		}
		return changes
	}

	first, second := run(0), run(37*time.Hour)
	if len(first) < 3 {
		t.Fatalf("%d changes %v, want the platform set off, gone and back", len(first), first)
	}
	if !reflect.DeepEqual(first, second) {
		t.Errorf("two runs changed the platforms differently:\n%v\n%v", first, second)
	}
}

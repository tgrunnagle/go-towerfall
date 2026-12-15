package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/types"
)

// Where the shooter of a blink arrow starts, clear of the blocks of every case.
const blinkShooterX, blinkShooterY = 150.0, 450.0

// placeBlinkArrow adds a blink arrow of a player to the room at (x, y) with velocity (dx, dy).
func placeBlinkArrow(t *testing.T, room *GameRoom, id, shooter string, x, y, dx, dy float64) *game_objects.ArrowGameObject {
	t.Helper()
	placeArrow(room, id, roomPlayer(t, room, shooter), x, y, false)
	arrow := storedArrow(t, room, id)
	arrow.SetState(constants.StateKind, constants.ItemKindBlink)
	arrow.SetState(constants.StateDx, dx)
	arrow.SetState(constants.StateDy, dy)
	return arrow
}

// addBlock adds a solid block with the corners (left, top) and (right, bottom) to the room.
func addBlock(room *GameRoom, id string, left, top, right, bottom float64) {
	room.addObject(game_objects.NewBlockGameObject(id, []*geo.Point{
		geo.NewPoint(left, top), geo.NewPoint(right, top), geo.NewPoint(right, bottom), geo.NewPoint(left, bottom),
	}))
}

// blinksIn returns the data of the blink events of an update.
func blinksIn(update *types.GameUpdate) []map[string]interface{} {
	var blinks []map[string]interface{}
	for _, event := range update.Events {
		if event.Type == game_objects.EventBlink {
			blinks = append(blinks, event.Data)
		}
	}
	return blinks
}

// tickUntilBlink runs ticks of the room until one has a blink, and returns that update.
func tickUntilBlink(t *testing.T, tick func() *types.GameUpdate) *types.GameUpdate {
	t.Helper()
	for range 100 {
		if update := tick(); len(blinksIn(update)) > 0 {
			return update
		}
	}
	t.Fatal("no blink in 100 ticks")
	return nil
}

// assertClearOfBlocks checks that a player at its stored place overlaps no block of the room.
func assertClearOfBlocks(t *testing.T, room *GameRoom, id string) {
	t.Helper()
	at := storedXY(t, room, id)
	center := geo.NewPoint(at[0], at[1])
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if obj.GetObjectType() != constants.ObjectTypeBlock {
			continue
		}
		block := obj.GetBoundingShape().(*geo.Polygon)
		nearest := block.NearestBoundaryPoint(center)
		if distance := math.Hypot(center.X-nearest.X, center.Y-nearest.Y); block.Contains(center) || distance < constants.PlayerRadius-1e-3 {
			t.Errorf("%s at %v is in a block, %v px from its side", id, at, distance)
		}
	}
}

// blinkRoom builds a room with the killer, who is to shoot blink arrows, at blinkShooterX and
// blinkShooterY and the victim far from every case. It returns it with a function that runs
// one tick of it.
func blinkRoom(t *testing.T) (*GameRoom, func() *types.GameUpdate) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "killer"), blinkShooterX, blinkShooterY)
	placePlayer(room, roomPlayer(t, room, "victim"), 700, 540)
	return room, func() *types.GameUpdate { return tickUpdate(t, room, clock) }
}

// The default map has its floor from y = 560. The other surfaces are blocks of the case.
func TestBlinkArrow_Lands_ShooterFits(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		blocks       [][4]float64
		x, y, dx, dy float64
		minX, maxX   float64
		minY, maxY   float64
		shortOfArrow bool // no player fits near where the arrow lies
	}{
		"floor":            {x: 400, y: 500, dy: 500, minX: 399, maxX: 401, minY: 539, maxY: 540},
		"floor at a slant": {x: 300, y: 450, dx: 500, dy: 500, minX: 340, maxX: 420, minY: 539, maxY: 540},
		"floor at a graze": {x: 300, y: 530, dx: 800, dy: 20, minX: 540, maxX: 600, minY: 539, maxY: 540},
		// Shots of a player that stands on the floor, whose arrow starts no higher than it does
		"level from the floor": {x: 100, y: 540, dx: 400, minX: 190, maxX: 250, minY: 539, maxY: 540},
		"down from the floor":  {x: 100, y: 540, dx: 394, dy: 69, minX: 140, maxX: 190, minY: 539, maxY: 540},
		"up from the floor":    {x: 100, y: 540, dx: 398, dy: -35, minX: 230, maxX: 290, minY: 539, maxY: 540},
		"wall on the right":    {blocks: [][4]float64{{600, 100, 620, 400}}, x: 450, y: 250, dx: 800, minX: 579, maxX: 580, minY: 240, maxY: 280},
		"wall on the left":     {blocks: [][4]float64{{200, 100, 220, 400}}, x: 350, y: 250, dx: -800, minX: 240, maxX: 241, minY: 240, maxY: 280},
		"ceiling":              {blocks: [][4]float64{{200, 100, 600, 120}}, x: 400, y: 250, dy: -800, minX: 399, maxX: 401, minY: 140, maxY: 141},
		"corner":               {blocks: [][4]float64{{600, 100, 620, 560}}, x: 500, y: 460, dx: 600, dy: 600, minX: 560, maxX: 580, minY: 520, maxY: 540},
		"past the room's edge": {blocks: [][4]float64{{40, 100, 60, 400}}, x: 800, y: 250, dx: 800, minX: -1, maxX: 20, minY: 240, maxY: 280},
		// Too low for a player: the first place back along the way that fits is at its mouth
		"end of a slot": {
			blocks: [][4]float64{{500, 265, 600, 285}, {500, 315, 600, 335}, {600, 240, 620, 360}},
			x:      350, y: 298, dx: 800, minX: 485, maxX: 488, minY: 290, maxY: 312, shortOfArrow: true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, tick := blinkRoom(t)
			for i, b := range tt.blocks {
				addBlock(room, "block-"+string(rune('a'+i)), b[0], b[1], b[2], b[3])
			}
			arrow := placeBlinkArrow(t, room, "blink", "killer", tt.x, tt.y, tt.dx, tt.dy)

			update := tickUntilBlink(t, tick)

			blinks := blinksIn(update)
			if len(blinks) != 1 {
				t.Fatalf("%d blinks, want 1", len(blinks))
			}
			at := storedXY(t, room, "killer")
			if at[0] < tt.minX || at[0] > tt.maxX || at[1] < tt.minY || at[1] > tt.maxY {
				t.Errorf("the shooter is at %v, want x in [%v, %v] and y in [%v, %v]", at, tt.minX, tt.maxX, tt.minY, tt.maxY)
			}
			assertClearOfBlocks(t, room, "killer")
			x, _ := arrow.GetStateValue(constants.StateX)
			y, _ := arrow.GetStateValue(constants.StateY)
			if distance := math.Hypot(at[0]-x.(float64), at[1]-y.(float64)); !tt.shortOfArrow && distance > constants.BlinkArrowMaxPushPx+1e-3 {
				t.Errorf("the shooter is %v px from the arrow, want it beside the arrow", distance)
			}
			b := blinks[0]
			if b["x2"] != at[0] || b["y2"] != at[1] || b["x1"] == at[0] && b["y1"] == at[1] {
				t.Errorf("blink event %v, want one from the old place to %v", b, at)
			}
			// The clients learn the new place at once, and that the arrow is an ordinary one
			if state := update.ObjectStates["killer"]; state[constants.StateX] != at[0] || state[constants.StateY] != at[1] {
				t.Errorf("the update has the shooter at (%v, %v), want %v", state[constants.StateX], state[constants.StateY], at)
			}
			if state := update.ObjectStates["blink"]; state[constants.StateKind] != "" || arrowKind(arrow) != "" {
				t.Errorf("the update has state %v for the arrow, want an ordinary one", state)
			}

			for range 5 {
				if len(blinksIn(tick())) != 0 {
					t.Error("the arrow blinked again")
				}
				assertClearOfBlocks(t, room, "killer")
			}
		})
	}
}

// The shooter stops where it arrives, also out of a dash, and keeps its air moves.
func TestBlinkArrow_Lands_StopsAndKeepsAirMoves(t *testing.T) {
	t.Parallel()
	room, tick := blinkRoom(t)
	addBlock(room, "wall", 600, 100, 620, 400)
	placePlayer(room, roomPlayer(t, room, "killer"), 150, 200)
	pressKey(room, "killer", "A")
	// A dash towards A, which stays held
	dash(room, "killer")
	placeBlinkArrow(t, room, "blink", "killer", 570, 250, 800, 0)

	tickUntilBlink(t, tick)

	assertVelocity(t, room, "killer", 0, 0)
	assertAir(t, room, "killer", false, 1)
	// Gravity takes over from rest. A dash that went on would move the shooter sideways from the
	// second tick: the first only ends it
	start := storedXY(t, room, "killer")
	tick()
	tick()
	if at := storedXY(t, room, "killer"); at[0] != start[0] {
		t.Errorf("the shooter moved sideways from %v to %v", start, at)
	}
	// A is still held: once D is let go, the shooter walks left
	pressKey(room, "killer", "D")
	releaseKey(room, "killer", "D")
	if dx := storedFloat(t, roomPlayer(t, room, "killer"), constants.StateDx); dx >= 0 {
		t.Errorf("dx = %v, want the held A to count", dx)
	}
}

func TestBlinkArrow_Lands_EndsWallJumpLock(t *testing.T) {
	t.Parallel()
	room, tick := blinkRoom(t)
	addBlock(room, "wall", 600, 100, 620, 400)
	addBlock(room, "ceiling", 200, 100, 400, 120)
	// Beside the wall in mid-air, so that a jump kicks off it
	placePlayer(room, roomPlayer(t, room, "killer"), 578, 250)
	pressKey(room, "killer", "W")
	releaseKey(room, "killer", "W")
	if dx := storedFloat(t, roomPlayer(t, room, "killer"), constants.StateDx); dx >= 0 {
		t.Fatalf("dx = %v, want a wall jump to the left", dx)
	}
	placeBlinkArrow(t, room, "blink", "killer", 300, 145, 0, -800)

	// Well before the lock would end by itself
	if len(blinksIn(tick())) != 1 {
		t.Fatal("no blink in the first tick")
	}
	pressKey(room, "killer", "D")

	if dx := storedFloat(t, roomPlayer(t, room, "killer"), constants.StateDx); dx <= 0 {
		t.Errorf("dx = %v, want D to steer", dx)
	}
}

// Lower than a player all the way: nobody moves, and the arrow is an ordinary one.
func TestBlinkArrow_NoPlaceFits_ShooterStays(t *testing.T) {
	t.Parallel()
	room, tick := blinkRoom(t)
	addBlock(room, "above", 200, 265, 600, 285)
	addBlock(room, "below", 200, 315, 600, 335)
	addBlock(room, "end", 600, 240, 620, 360)
	arrow := placeBlinkArrow(t, room, "blink", "killer", 350, 298, 800, 0)

	for range 30 {
		if len(blinksIn(tick())) != 0 {
			t.Fatal("the arrow blinked")
		}
	}

	if arrow.GetState()[constants.StateArrowGrounded] != true || arrowKind(arrow) != "" {
		t.Errorf("arrow state %v, want an ordinary landed one", arrow.GetState())
	}
	if x, _ := playerXY(t, roomPlayer(t, room, "killer")); x != blinkShooterX {
		t.Errorf("the shooter is at x = %v, want %v", x, blinkShooterX)
	}
}

// startBlinkHit builds a room in which a blink arrow of the killer hits the victim in the
// first tick; arrowFirst says that it handles ticks before the victim.
func startBlinkHit(t *testing.T, arrowFirst bool) (*GameRoom, func() *types.GameUpdate) {
	t.Helper()
	room, tick := blinkRoom(t)
	room.RemovePlayer("victim")
	place := func() { placeBlinkArrow(t, room, "blink", "killer", openX-35, openY, 500, 0) }
	if arrowFirst {
		place()
	}
	joinAt(t, room, "victim", openX, openY)
	if !arrowFirst {
		place()
	}
	return room, tick
}

func TestBlinkArrow_Hit_KillsAndMoves(t *testing.T) {
	t.Parallel()
	forEachArrowOrder(t, func(t *testing.T, arrowFirst bool) {
		room, tick := startBlinkHit(t, arrowFirst)
		victim := roomPlayer(t, room, "victim")

		update := tick()

		if deaths := deathsInUpdate(update); deaths["victim"] != 1 || len(deaths) != 1 {
			t.Errorf("deaths = %v, want the victim's", deaths)
		}
		if !playerDead(t, victim) {
			t.Error("the victim is alive")
		}
		if stats, _ := room.GetPlayerStats("killer"); stats.Kills != 1 {
			t.Errorf("%d kills, want 1", stats.Kills)
		}
		if len(blinksIn(update)) != 1 {
			t.Fatalf("%d blinks, want 1", len(blinksIn(update)))
		}
		at := storedXY(t, room, "killer")
		x, y := playerXY(t, victim)
		if at != [2]float64{x, y} {
			t.Errorf("the shooter is at %v, want where the victim was, (%v, %v)", at, x, y)
		}
		for range 3 {
			if len(blinksIn(tick())) != 0 {
				t.Error("the arrow blinked again")
			}
		}
	})
}

// The shield saves the target, and the arrow has hit it all the same.
func TestBlinkArrow_HitsShield_Moves(t *testing.T) {
	t.Parallel()
	forEachArrowOrder(t, func(t *testing.T, arrowFirst bool) {
		room, tick := startBlinkHit(t, arrowFirst)
		giveShield(t, room, "victim")

		update := tick()

		if len(deathsInUpdate(update)) != 0 || len(popsIn(update)) != 1 || len(blinksIn(update)) != 1 {
			t.Errorf("deaths %v, %d pops, %d blinks, want none, 1 and 1", deathsInUpdate(update), len(popsIn(update)), len(blinksIn(update)))
		}
		assertAt(t, room, "killer", storedXY(t, room, "victim"))
	})
}

func TestBlinkArrow_Caught_MovesToCatcher(t *testing.T) {
	t.Parallel()
	room, tick := startBlinkHit(t, false)
	click(room, "victim", 2, true, openX, openY)

	for range 3 {
		if len(blinksIn(tick())) != 0 {
			t.Error("the caught arrow moved its shooter")
		}
	}
	assertHolds(t, room, "victim", constants.ItemKindBlink)
}

func TestBlinkArrow_DeadShooter_Stays(t *testing.T) {
	t.Parallel()
	for name, remove := range map[string]func(*testing.T, *GameRoom){
		"dead": func(t *testing.T, room *GameRoom) {
			roomPlayer(t, room, "killer").SetState(constants.StateDead, true)
		},
		"left the room": func(_ *testing.T, room *GameRoom) { room.RemovePlayer("killer") },
	} {
		t.Run(name+", lands", func(t *testing.T) {
			t.Parallel()
			room, tick := blinkRoom(t)
			shooter := roomPlayer(t, room, "killer")
			placeBlinkArrow(t, room, "blink", "killer", 400, 530, 0, 500)
			remove(t, room)

			for range 3 {
				if len(blinksIn(tick())) != 0 {
					t.Error("the arrow blinked")
				}
			}

			if x, y := playerXY(t, shooter); x != blinkShooterX || y != blinkShooterY {
				t.Errorf("the shooter is at (%v, %v), want where it was", x, y)
			}
			arrow := storedArrow(t, room, "blink")
			if arrow.GetState()[constants.StateArrowGrounded] != true || arrowKind(arrow) != "" {
				t.Errorf("arrow state %v, want an ordinary landed one", arrow.GetState())
			}
		})
		t.Run(name+", hits", func(t *testing.T) {
			t.Parallel()
			room, tick := startBlinkHit(t, false)
			shooter := roomPlayer(t, room, "killer")
			remove(t, room)

			update := tick()

			if len(blinksIn(update)) != 0 || deathsInUpdate(update)["victim"] != 1 {
				t.Errorf("%d blinks and deaths %v, want none and the victim's", len(blinksIn(update)), deathsInUpdate(update))
			}
			if x, y := playerXY(t, shooter); x != blinkShooterX || y != blinkShooterY {
				t.Errorf("the shooter is at (%v, %v), want where it was", x, y)
			}
		})
	}
}

// A shooter that died while its arrow flew, and has respawned since, is not moved either.
func TestBlinkArrow_RespawnedShooter_Stays(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	shooter := roomPlayer(t, room, "killer")
	placePlayer(room, shooter, blinkShooterX, blinkShooterY)
	placePlayer(room, roomPlayer(t, room, "victim"), 700, 540)
	arrow := placeBlinkArrow(t, room, "blink", "killer", openX, 100, 0, 0)
	placeArrow(room, "kill", roomPlayer(t, room, "victim"), blinkShooterX-35, blinkShooterY, false)
	if deathsInUpdate(tickUpdate(t, room, clock))["killer"] != 1 {
		t.Fatal("the shooter did not die")
	}
	// The blink arrow comes down in the tick that respawns the shooter
	clock.Advance(time.Duration(constants.PlayerRespawnTimeSec * float64(time.Second)))
	for key, value := range map[string]interface{}{
		constants.StateX: openX, constants.StateY: 530.0, constants.StateDx: 0.0, constants.StateDy: 500.0,
		constants.StateLastLocUpdateTime: room.Clock().Now(),
	} {
		arrow.SetState(key, value)
	}

	update := tickUpdate(t, room, clock)

	if playerDead(t, shooter) {
		t.Fatal("the shooter did not respawn")
	}
	if len(blinksIn(update)) != 0 {
		t.Error("the arrow blinked")
	}
	if x, y := playerXY(t, shooter); !isRespawnLocation(room, x, y) {
		t.Errorf("the shooter is at (%v, %v), want the spawn location it came back at", x, y)
	}
	if arrow.GetState()[constants.StateArrowGrounded] != true || arrowKind(arrow) != "" {
		t.Errorf("arrow state %v, want an ordinary landed one", arrow.GetState())
	}
}

// A death takes the blink away from the arrows shot before it only.
func TestBlinkArrow_AfterRespawn_Moves(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	shooter := roomPlayer(t, room, "killer")
	placePlayer(room, shooter, blinkShooterX, blinkShooterY)
	placePlayer(room, roomPlayer(t, room, "victim"), 700, 540)
	placeArrow(room, "kill", roomPlayer(t, room, "victim"), blinkShooterX-35, blinkShooterY, false)
	if deathsInUpdate(tickUpdate(t, room, clock))["killer"] != 1 {
		t.Fatal("the shooter did not die")
	}
	clock.Advance(time.Duration(constants.PlayerRespawnTimeSec * float64(time.Second)))
	tickUpdate(t, room, clock)
	if playerDead(t, shooter) {
		t.Fatal("the shooter did not respawn")
	}
	placePlayer(room, shooter, blinkShooterX, blinkShooterY)
	placeBlinkArrow(t, room, "blink", "killer", openX, 500, 0, 500)

	tickUntilBlink(t, func() *types.GameUpdate { return tickUpdate(t, room, clock) })

	if at := storedXY(t, room, "killer"); at[0] != openX {
		t.Errorf("the shooter is at %v, want it at x = %v, where the arrow landed", at, openX)
	}
}

// A death in the tick of the landing counts, though the arrow moved before it.
func TestBlinkArrow_DiesInSameTick_Stays(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	startStomp(t, room,
		stompPlayer{id: "killer", x: openX, y: openY},
		stompPlayer{id: "victim", x: openX, y: openY - 41, dy: fastestFall},
	)
	placeBlinkArrow(t, room, "blink", "killer", 600, 530, 0, 500)

	update := tickUpdate(t, room, clock)

	if deathsInUpdate(update)["killer"] != 1 || len(blinksIn(update)) != 0 {
		t.Errorf("deaths %v and %d blinks, want the shooter's and none", deathsInUpdate(update), len(blinksIn(update)))
	}
	assertAt(t, room, "killer", [2]float64{openX, openY})
}

// The shooter goes from above a player to below it, which is no fall on its head.
func TestBlinkArrow_NoStompFromBlink(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "killer"), openX, 100)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, 400)
	// A first tick, so that the stomp check has seen the players
	tickUpdate(t, room, clock)
	placeBlinkArrow(t, room, "blink", "killer", openX, 540, 0, 500)

	if len(blinksIn(tickUpdate(t, room, clock))) != 1 {
		t.Fatal("no blink")
	}
	for range 3 {
		if deaths := deathsInUpdate(tickUpdate(t, room, clock)); len(deaths) != 0 {
			t.Errorf("deaths = %v, want none", deaths)
		}
	}
}

// A player that stands where the arrow lands, and handles the tick after it, does not take
// the arrow before it has moved its shooter.
func TestBlinkArrow_Lands_NotPickedUpFirst(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placeBlinkArrow(t, room, "blink", "killer", openX, 535, 0, 1000)
	picker := joinAt(t, room, "picker", openX+25, 540)
	picker.SetState(constants.StateArrowCount, 0)

	if len(blinksIn(tickUpdate(t, room, clock))) != 1 {
		t.Fatal("no blink")
	}
	if got := storedArrowCount(t, picker); got != 0 {
		t.Errorf("%d arrows, want none before the blink", got)
	}
}

// In a late tick an arrow can fly through a player that has handled the tick before it, and
// land behind. That player finds out one tick later. The blink waits for it.
func TestBlinkArrow_LongMove_PlayerOnItStillDecides(t *testing.T) {
	t.Parallel()
	const victimY = 300.0
	for name, tt := range map[string]struct {
		aside      float64 // how far to the side of the arrow's way the player is
		wantDeaths int
	}{
		"hit":    {wantDeaths: 1},
		"missed": {aside: 100},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victimPlace := [2]float64{openX + tt.aside, victimY}
			place := func() {
				placePlayer(room, roomPlayer(t, room, "killer"), 200, 100)
				placePlayer(room, roomPlayer(t, room, "victim"), victimPlace[0], victimPlace[1])
			}
			arrow := placeBlinkArrow(t, room, "blink", "killer", openX, 250, 0, 800)
			// Too late for the arrow, which has not moved since, to come down in short moves
			clock.Advance(400 * time.Millisecond)
			place()

			late := tickUpdate(t, room, clock)
			if arrow.GetState()[constants.StateArrowGrounded] != true || arrowKind(arrow) != constants.ItemKindBlink {
				t.Fatal("the arrow did not land in the late tick, or did not wait for the player")
			}
			if len(blinksIn(late)) != 0 {
				t.Fatal("the blink came too early")
			}
			place()
			next := tickUpdate(t, room, clock)

			if len(blinksIn(next)) != 1 || deathsInUpdate(next)["victim"] != tt.wantDeaths {
				t.Fatalf("%d blinks and deaths %v, want 1 and %d", len(blinksIn(next)), deathsInUpdate(next), tt.wantDeaths)
			}
			if tt.wantDeaths == 1 {
				assertAt(t, room, "killer", victimPlace)
				return
			}
			if at := storedXY(t, room, "killer"); at[1] < 500 {
				t.Errorf("the shooter is at %v, want it on the floor", at)
			}
			assertClearOfBlocks(t, room, "killer")
		})
	}
}

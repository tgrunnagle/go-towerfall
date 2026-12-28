package server

import (
	"fmt"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
)

const (
	// Written out, so that the tests check the rules and not the constants
	giantTime    = 8 * time.Second
	giantRadius  = 40.0
	normalRadius = 20.0
	throwDy      = -240.0
	// A giant that stands on the ground of the flat test map
	giantGroundY = groundY - 20
)

// makeGiant lets a player take the giant item where it is, in a tick that takes no time.
func makeGiant(t *testing.T, room *GameRoom, id string) {
	t.Helper()
	x, y := playerXY(t, roomPlayer(t, room, id))
	item := game_objects.NewItemGameObject("giant item", constants.ItemKindGiant, x, y)
	room.addObject(item)
	applyEvent(room, roomTick(room))
	if !item.Taken() {
		t.Fatalf("%s did not take the giant item", id)
	}
	room.removeObject(item)
}

// newGiantRoom builds a room on a manual clock where only the giant is, standing at (x, groundY)
// when it took the item.
func newGiantRoom(t *testing.T, x float64) (*GameRoom, *simclock.ManualClock) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil)
	room.RemovePlayer("killer")
	room.RemovePlayer("victim")
	joinAt(t, room, "giant", x, groundY)
	makeGiant(t, room, "giant")
	return room, clock
}

func assertSize(t *testing.T, room *GameRoom, id string, wantRadius, wantY float64) {
	t.Helper()
	state := roomPlayer(t, room, id).GetState()
	radius, y := state[constants.StateRadius].(float64), state[constants.StateY].(float64)
	if radius != wantRadius || math.Abs(y-wantY) > 1e-3 {
		t.Errorf("%s has radius %v at y = %v, want %v at %v", id, radius, y, wantRadius, wantY)
	}
}

// giantEnd returns the sim time in ms at which the player's time as a giant ends, if it runs.
func giantEnd(t *testing.T, room *GameRoom, id string) (float64, bool) {
	t.Helper()
	end, active := roomPlayer(t, room, id).GetState()[constants.StateEffects].(map[string]float64)[constants.ItemKindGiant]
	return end, active
}

func TestGiant_GrowsWhereItFits(t *testing.T) {
	t.Parallel()

	t.Run("in the open it grows from its feet up, and shrinks towards them", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		assertSize(t, room, "giant", giantRadius, giantGroundY)
		if end, active := giantEnd(t, room, "giant"); !active || end != float64(giantTime.Milliseconds()) {
			t.Errorf("the time ends at %v (runs: %v), want %v", end, active, giantTime.Milliseconds())
		}
		runTicks(room, clock, giantTime-testTickInterval)
		assertSize(t, room, "giant", giantRadius, giantGroundY)
		runTicks(room, clock, testTickInterval)
		assertSize(t, room, "giant", normalRadius, groundY)
		if _, active := giantEnd(t, room, "giant"); active {
			t.Error("the effect is still there after 8 s")
		}
	})

	t.Run("a second item starts the time again", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		runTicks(room, clock, 5*time.Second)
		makeGiant(t, room, "giant")
		assertSize(t, room, "giant", giantRadius, giantGroundY)
		runTicks(room, clock, giantTime-testTickInterval)
		assertSize(t, room, "giant", giantRadius, giantGroundY)
		runTicks(room, clock, testTickInterval)
		assertSize(t, room, "giant", normalRadius, groundY)
	})

	const floorY = groundY + normalRadius
	for name, addBlocks := range map[string]func(room *GameRoom){
		"under a low ceiling": func(room *GameRoom) { addBlock(room, "ceiling", 340, floorY-100, 460, floorY-60) },
		"beside a wall":       func(room *GameRoom) { addBlock(room, "wall", 420, 300, 440, floorY) },
	} {
		t.Run(name+" it waits for room, and the time runs on", func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			addBlocks(room)
			placePlayer(room, roomPlayer(t, room, "victim"), openX, groundY)
			makeGiant(t, room, "victim")
			runTicks(room, clock, 3*time.Second)
			assertSize(t, room, "victim", normalRadius, groundY)

			pressKey(room, "victim", "A")
			runTicks(room, clock, time.Second)
			releaseKey(room, "victim", "A")
			assertSize(t, room, "victim", giantRadius, giantGroundY)

			runTicks(room, clock, giantTime-4*time.Second-testTickInterval)
			assertSize(t, room, "victim", giantRadius, giantGroundY)
			runTicks(room, clock, testTickInterval)
			assertSize(t, room, "victim", normalRadius, groundY)
		})
	}

	t.Run("it cannot enter a gap that is too low", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		addBlock(room, "ceiling", 500, 300, 600, floorY-60)
		pressKey(room, "giant", "D")
		runTicks(room, clock, 2*time.Second)
		if x, _ := playerXY(t, roomPlayer(t, room, "giant")); math.Abs(x-500) > giantRadius {
			t.Errorf("the giant is at x = %v, want it stopped at the gap", x)
		}
		assertSize(t, room, "giant", giantRadius, giantGroundY)
		// Once it is small it walks on through
		runTicks(room, clock, giantTime-2*time.Second)
		pressKey(room, "giant", "D")
		runTicks(room, clock, 500*time.Millisecond)
		if x, _ := playerXY(t, roomPlayer(t, room, "giant")); x < 560 {
			t.Errorf("the player is at x = %v after its time, want it in the gap", x)
		}
	})

	t.Run("past the wrap line it waits", func(t *testing.T) {
		t.Parallel()
		room, _ := newManualClockRoom(t, nil)
		// Its centre as a giant would be 10 px past the line
		placePlayer(room, roomPlayer(t, room, "victim"), openX, -30)
		makeGiant(t, room, "victim")
		assertSize(t, room, "victim", normalRadius, -30)
	})
}

// A gap of three blocks is too narrow to fall into, and its two corners are too steep to stand
// on one of them alone.
func TestGiant_OnNarrowGap_StandsAndJumps(t *testing.T) {
	t.Parallel()
	for _, gap := range []float64{20, 40, 60} {
		room, clock := newManualClockRoom(t, nil)
		room.RemovePlayer("killer")
		addBlock(room, "left", openX-gap/2-100, 300, openX-gap/2, 320)
		addBlock(room, "right", openX+gap/2, 300, openX+gap/2+100, 320)
		placePlayer(room, roomPlayer(t, room, "victim"), openX, 180)
		makeGiant(t, room, "victim")
		runTicks(room, clock, time.Second)

		wantY := 300 - math.Sqrt(giantRadius*giantRadius-gap*gap/4)
		assertSize(t, room, "victim", giantRadius, wantY)
		for range 3 {
			// More often than it has air moves
			pressKey(room, "victim", "W")
			assertAir(t, room, "victim", false, 1)
			runTicks(room, clock, 2*time.Second)
			assertAir(t, room, "victim", false, 0)
			assertSize(t, room, "victim", giantRadius, wantY)
		}
		runTicks(room, clock, 1500*time.Millisecond)
		if _, y := playerXY(t, roomPlayer(t, room, "victim")); gap > 20 && y < 320 {
			t.Errorf("gap %v: the player is at y = %v once it is small, want it through the gap", gap, y)
		}
	}
}

func TestGiant_DeathAndReset_EndIt(t *testing.T) {
	t.Parallel()
	for name, end := range map[string]func(room *GameRoom, clock *simclock.ManualClock){
		"reset":       func(room *GameRoom, _ *simclock.ManualClock) { room.Reset() },
		"a new round": func(room *GameRoom, _ *simclock.ManualClock) { room.restartPlayers() },
		"a death": func(room *GameRoom, clock *simclock.ManualClock) {
			placeArrow(room, "arrow", joinAt(t, room, "killer", 100, groundY), openX-30, giantGroundY, false)
			runTicks(room, clock, testTickInterval)
			assertSize(t, room, "giant", normalRadius, groundY)
			runTicks(room, clock, 5*time.Second)
		},
	} {
		t.Run(name, func(t *testing.T) {
			room, clock := newGiantRoom(t, openX)
			end(room, clock)
			giant := roomPlayer(t, room, "giant")
			radius := storedFloat(t, giant, constants.StateRadius)
			if _, active := giantEnd(t, room, "giant"); active || radius != normalRadius || playerDead(t, giant) {
				t.Errorf("radius %v (effect: %v, dead: %v), want a living player of the normal size", radius, active, playerDead(t, giant))
			}
		})
	}
}

// startLanding makes a player come down on the ground in the next tick at a speed. standY is
// where its centre is once it stands there.
func startLanding(t *testing.T, room *GameRoom, id string, standY, dy float64) {
	t.Helper()
	player := roomPlayer(t, room, id)
	x, _ := playerXY(t, player)
	placePlayer(room, player, x, standY-1)
	player.SetState(constants.StateDy, dy)
}

func TestGiant_LandingShakes(t *testing.T) {
	t.Parallel()
	const hard, soft = 200.0, 199.0

	// The centre of a player on the ground is 20 px below that of the giant
	edge := math.Sqrt(160*160 - 20*20)
	t.Run("throws up grounded players in reach and no others", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		for id, at := range map[string][2]float64{
			"near":    {openX + 50, groundY},
			"edge":    {openX - edge + 0.1, groundY},
			"outside": {openX + edge + 0.1, groundY},
			"air":     {openX - 80, 400},
			"dead":    {openX + 90, groundY},
		} {
			joinAt(t, room, id, at[0], at[1])
		}
		runTicks(room, clock, testTickInterval)
		placePlayer(room, roomPlayer(t, room, "air"), openX-80, 400)
		roomPlayer(t, room, "dead").StartDead()
		startLanding(t, room, "giant", giantGroundY, hard)
		clock.Advance(testTickInterval)
		result := applyEvent(room, roomTick(room))

		for _, id := range []string{"near", "edge"} {
			assertVelocity(t, room, id, 0, throwDy)
			if result.UpdatedObjects[id] == nil {
				t.Errorf("%s is not among the updated objects", id)
			}
		}
		assertVelocity(t, room, "outside", 0, 0)
		assertVelocity(t, room, "dead", 0, 0)
		assertVelocity(t, room, "giant", 0, 0)
		if dy := storedFloat(t, roomPlayer(t, room, "air"), constants.StateDy); dy < 0 {
			t.Errorf("the player in the air has dy %v, want it falling on", dy)
		}
		if deaths := deathsIn(t, result); len(deaths) != 0 {
			t.Errorf("deaths = %v, want none", deaths)
		}
		// It can steer and jump on its way
		pressKey(room, "near", "D")
		pressKey(room, "near", "W")
		assertVelocity(t, room, "near", walkPxPerSec, -jumpPxPerSec)

		// Only once
		runTicks(room, clock, 100*time.Millisecond)
		assertVelocity(t, room, "outside", 0, 0)
		if y := storedXY(t, room, "edge")[1]; y > groundY-15 {
			t.Errorf("the thrown player is at y = %v after 0.1 s, want it above the ground", y)
		}
		runTicks(room, clock, time.Second)
		assertVelocity(t, room, "edge", 0, 0)
	})

	for name, tt := range map[string]struct {
		dy        float64
		giant     bool
		small     bool
		tick      time.Duration
		byKey     bool
		wantThrow bool
	}{
		"a fall of 10 m/s":                      {giant: true, dy: hard, wantThrow: true},
		"a slower fall":                         {giant: true, dy: soft},
		"standing through a long tick":          {giant: true, tick: time.Second},
		"a player of the normal size":           {dy: 600},
		"a holder that had no room to grow":     {giant: true, small: true, dy: 600},
		"landing and jumping between two ticks": {giant: true, dy: 600, byKey: true, wantThrow: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			placePlayer(room, roomPlayer(t, room, "killer"), openX, groundY)
			placePlayer(room, roomPlayer(t, room, "victim"), openX+100, groundY)
			standY := groundY
			if tt.small {
				addBlock(room, "wall", openX-40, 300, openX-20, groundY+20)
			} else if tt.giant {
				standY = giantGroundY
			}
			if tt.giant {
				makeGiant(t, room, "killer")
			}
			runTicks(room, clock, testTickInterval)
			startLanding(t, room, "killer", standY, tt.dy)
			if tt.byKey {
				clock.Advance(testTickInterval / 2)
				pressKey(room, "killer", "W")
				clock.Advance(testTickInterval / 2)
			} else {
				clock.Advance(max(tt.tick, testTickInterval))
			}
			applyEvent(room, roomTick(room))

			wantDy := 0.0
			if tt.wantThrow {
				wantDy = throwDy
			}
			assertVelocity(t, room, "victim", 0, wantDy)
		})
	}

	t.Run("two giants that land together throw each other", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		joinAt(t, room, "other", openX+100, groundY)
		makeGiant(t, room, "other")
		startLanding(t, room, "giant", giantGroundY, hard)
		startLanding(t, room, "other", giantGroundY, hard)
		runTicks(room, clock, testTickInterval)
		assertVelocity(t, room, "giant", 0, throwDy)
		assertVelocity(t, room, "other", 0, throwDy)
	})

	t.Run("two giants do not throw each other in turn", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		joinAt(t, room, "other", openX+100, groundY)
		makeGiant(t, room, "other")
		startLanding(t, room, "giant", giantGroundY, hard)
		throws := map[string]int{}
		for elapsed := time.Duration(0); elapsed < giantTime-10*testTickInterval; elapsed += testTickInterval {
			before := map[string]float64{}
			for _, id := range []string{"giant", "other"} {
				before[id] = storedFloat(t, roomPlayer(t, room, id), constants.StateDy)
			}
			runTicks(room, clock, testTickInterval)
			for id, dy := range before {
				if dy >= 0 && storedFloat(t, roomPlayer(t, room, id), constants.StateDy) < 0 {
					throws[id]++
				}
			}
		}
		if throws["giant"] != 0 || throws["other"] != 1 {
			t.Errorf("throws = %v, want only the other giant thrown, once", throws)
		}
		assertSize(t, room, "other", giantRadius, giantGroundY)

		// Its next fall is its own
		startLanding(t, room, "other", giantGroundY, hard)
		runTicks(room, clock, testTickInterval)
		assertVelocity(t, room, "giant", 0, throwDy)
	})

	for name, act := range map[string]func(room *GameRoom){
		"a jump": func(room *GameRoom) { pressKey(room, "other", "W") },
		// Upwards, as it aims
		"a dash":      func(room *GameRoom) { dash(room, "other") },
		"a fast-fall": func(room *GameRoom) { pressKey(room, "other", "S") },
	} {
		t.Run("a thrown giant shakes after "+name, func(t *testing.T) {
			t.Parallel()
			room, clock := newGiantRoom(t, openX)
			joinAt(t, room, "other", openX+100, groundY)
			makeGiant(t, room, "other")
			startLanding(t, room, "giant", giantGroundY, hard)
			runTicks(room, clock, 10*testTickInterval)
			act(room)
			thrown := false
			for range 100 {
				runTicks(room, clock, testTickInterval)
				thrown = thrown || storedFloat(t, roomPlayer(t, room, "giant"), constants.StateDy) < 0
			}
			if !thrown {
				t.Error("the first giant was not thrown up by the landing of the other one")
			}
		})
	}

	t.Run("a dash along the ground ends", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		joinAt(t, room, "other", openX+50, groundY)
		runTicks(room, clock, testTickInterval)
		pressKey(room, "other", "D")
		pressKey(room, "other", "SPACE")
		startLanding(t, room, "giant", giantGroundY, hard)
		runTicks(room, clock, testTickInterval)
		assertVelocity(t, room, "other", walkPxPerSec, throwDy)
		assertAir(t, room, "other", false, 0)
	})
}

func TestGiant_Stomps(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		giants []string
		// contact is how far apart the centres of the two are when they touch, and minHeight how
		// far the stomper's is above the other's at least
		contact, minHeight float64
	}{
		"normal players": {contact: 40, minHeight: 28},
		"by a giant":     {giants: []string{"stomper"}, contact: 60, minHeight: 42},
		"of a giant":     {giants: []string{"victim"}, contact: 60, minHeight: 42},
		"two giants":     {giants: []string{"stomper", "victim"}, contact: 80, minHeight: 56},
	} {
		for _, side := range []float64{-1, 1} {
			for above, wantKill := range map[float64]bool{1: true, -1: false} {
				t.Run(fmt.Sprintf("%s, side %v, height %v", name, side, tt.minHeight+above), func(t *testing.T) {
					t.Parallel()
					room, tick := newStompRoom(t, nil)
					joinAt(t, room, "stomper", 200, 200)
					joinAt(t, room, "victim", 600, 200)
					for _, id := range tt.giants {
						makeGiant(t, room, id)
					}
					height := tt.minHeight + above
					offX := side * math.Sqrt(tt.contact*tt.contact-height*height)
					const victimY = 400
					startStomp(t, room,
						stompPlayer{id: "stomper", x: openX + offX, y: victimY - height - 2, dy: fastestFall},
						stompPlayer{id: "victim", x: openX, y: victimY})

					deaths := deathsIn(t, tick())

					if killed := deaths["victim"] == "stomper"; killed != wantKill || len(deaths) > 1 {
						t.Errorf("deaths = %v at a height of %v, want the victim killed: %v", deaths, height, wantKill)
					}
					if wantKill {
						assertVelocity(t, room, "stomper", 0, bounceDy)
					}
				})
			}
		}
	}

	t.Run("growing under a player is no stomp", func(t *testing.T) {
		t.Parallel()
		room, tick := newStompRoom(t, nil)
		startStomp(t, room,
			stompPlayer{id: "above", x: openX, y: groundY - 50, dy: 200},
			stompPlayer{id: "grower", x: openX, y: groundY})
		room.addObject(game_objects.NewItemGameObject("giant item", constants.ItemKindGiant, openX, groundY+10))
		if deaths := deathsIn(t, tick()); len(deaths) != 0 {
			t.Errorf("deaths = %v, want none", deaths)
		}
		assertSize(t, room, "grower", giantRadius, giantGroundY)
	})

	t.Run("growing in the tick of a stomp does not prevent it", func(t *testing.T) {
		t.Parallel()
		room, tick := newStompRoom(t, nil)
		startStomp(t, room,
			stompPlayer{id: "stomper", x: openX, y: giantGroundY - 65, dy: fastestFall},
			stompPlayer{id: "grower", x: openX, y: groundY})
		room.addObject(game_objects.NewItemGameObject("giant item", constants.ItemKindGiant, openX, groundY+10))
		if deaths := deathsIn(t, tick()); deaths["grower"] != "stomper" {
			t.Errorf("deaths = %v, want the grower killed", deaths)
		}
	})

	t.Run("growing in the tick of its own stomp does not prevent it", func(t *testing.T) {
		t.Parallel()
		room, tick := newStompRoom(t, nil)
		startStomp(t, room,
			stompPlayer{id: "grower", x: openX, y: groundY - 45, dy: fastestFall},
			stompPlayer{id: "victim", x: openX, y: groundY})
		room.addObject(game_objects.NewItemGameObject("giant item", constants.ItemKindGiant, openX, groundY-45-10))
		if deaths := deathsIn(t, tick()); deaths["victim"] != "grower" {
			t.Errorf("deaths = %v, want the victim killed", deaths)
		}
		if radius := storedFloat(t, roomPlayer(t, room, "grower"), constants.StateRadius); radius != giantRadius {
			t.Errorf("the grower has radius %v, want a giant", radius)
		}
	})

	t.Run("shrinking onto a player it overlaps is no stomp", func(t *testing.T) {
		t.Parallel()
		room, clock := newGiantRoom(t, openX)
		runTicks(room, clock, giantTime-testTickInterval)
		startStomp(t, room,
			stompPlayer{id: "giant", x: openX, y: giantGroundY},
			stompPlayer{id: "other", x: openX, y: giantGroundY + 50})
		clock.Advance(testTickInterval)
		if deaths := deathsIn(t, applyEvent(room, roomTick(room))); len(deaths) != 0 {
			t.Errorf("deaths = %v, want none", deaths)
		}
		assertSize(t, room, "giant", normalRadius, groundY)
	})
}

// The bigger circle counts for arrows too, in flight and on the ground.
func TestGiant_Arrows(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		offY     float64
		grounded bool
		giant    bool
		touches  bool
	}{
		"flight over a normal player":   {offY: -50},
		"flight into a giant":           {offY: -50, giant: true, touches: true},
		"flight inside a giant":         {offY: -20, giant: true, touches: true},
		"pickup beside a normal player": {offY: -55, grounded: true},
		"pickup at the edge of a giant": {offY: -55, grounded: true, giant: true, touches: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victim := roomPlayer(t, room, "victim")
			placePlayer(room, victim, openX, groundY)
			if tt.giant {
				makeGiant(t, room, "victim")
			}
			victim.SetState(constants.StateArrowCount, 0)
			placeArrow(room, "arrow", roomPlayer(t, room, "killer"), openX-20, groundY+tt.offY, tt.grounded)
			runTicks(room, clock, testTickInterval)

			if died := playerDead(t, victim); died != (tt.touches && !tt.grounded) {
				t.Errorf("dead: %v, want %v", died, tt.touches && !tt.grounded)
			}
			if took := storedArrowCount(t, victim) == 1; took != (tt.touches && tt.grounded) {
				t.Errorf("picked up: %v, want %v", took, tt.touches && tt.grounded)
			}
		})
	}
}

// A swap trades the places of the feet, and a giant that does not fit in the other one's place
// is small there until it does.
func TestGiant_Swap(t *testing.T) {
	t.Parallel()
	for name, lowCeiling := range map[string]bool{"in the open": false, "under a low ceiling": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newGiantRoom(t, 200)
			joinAt(t, room, "target", 600, groundY)
			wantRadius, wantY := giantRadius, float64(giantGroundY)
			if lowCeiling {
				addBlock(room, "ceiling", 540, 300, 660, groundY-40)
				wantRadius, wantY = normalRadius, groundY
			}
			placeSwapArrow(t, room, "swap", "giant", 600, groundY)
			runTicks(room, clock, testTickInterval)

			assertSize(t, room, "giant", wantRadius, wantY)
			assertSize(t, room, "target", normalRadius, groundY)
			if x := storedXY(t, room, "giant")[0]; x != 600 {
				t.Fatalf("the giant is at x = %v, want it swapped to 600", x)
			}
			if lowCeiling {
				pressKey(room, "giant", "A")
				runTicks(room, clock, time.Second)
				assertSize(t, room, "giant", giantRadius, giantGroundY)
			}
		})
	}
}

// A giant that shoots a blink arrow into a narrow place comes out where it fits.
func TestGiant_Blink_GoesWhereItFits(t *testing.T) {
	t.Parallel()
	room, clock := newGiantRoom(t, 200)
	addBlock(room, "ceiling", 500, 300, 700, groundY-40)
	addBlock(room, "wall", 660, groundY-40, 700, groundY+20)
	placeArrow(room, "arrow", roomPlayer(t, room, "giant"), 420, groundY, false)
	arrow := storedArrow(t, room, "arrow")
	arrow.SetState(constants.StateKind, constants.ItemKindBlink)
	arrow.SetState(constants.StateDx, 800.0)
	arrow.SetState(constants.StateDy, -60.0)
	runTicks(room, clock, time.Second)

	x, _ := playerXY(t, roomPlayer(t, room, "giant"))
	if x < 400 || x > 500 {
		t.Errorf("the giant is at x = %v, want it in front of the low place", x)
	}
	assertSize(t, room, "giant", giantRadius, giantGroundY)
}

func TestItemDrops_Giant_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindGiant))
	runTicks(room, clock, 10*time.Second)
	item := onlyItem(t, room)
	x, y := itemXY(t, item)
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	if _, active := giantEnd(t, room, "victim"); item.Kind() != constants.ItemKindGiant || !active {
		t.Errorf("the victim took a %q, want a giant item acting on it", item.Kind())
	}
	assertHolds(t, room, "victim", "")
}

// The other players learn of a cloaked player's size what they learn of its place: how it was at
// its last shimmer.
func TestGiant_Cloaked_OthersSeeSizeOfLastShimmer(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "killer"), 100, groundY)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, groundY)
	takeCloak(t, room, clock, "victim")
	makeGiant(t, room, "victim")
	assertSize(t, room, "victim", giantRadius, giantGroundY)

	assertOthersSee := func(wantRadius, wantY float64) {
		t.Helper()
		state := tickUpdate(t, room, clock).For("killer").ObjectStates["victim"]
		if state[constants.StateCloaked] != true || state[constants.StateRadius] != wantRadius || math.Abs(state[constants.StateY].(float64)-wantY) > 1e-3 {
			t.Errorf("another player gets %v, want a cloaked player of radius %v at y = %v", state, wantRadius, wantY)
		}
	}
	assertOthersSee(normalRadius, groundY)
	runTicks(room, clock, time.Second)
	assertOthersSee(giantRadius, giantGroundY)
}

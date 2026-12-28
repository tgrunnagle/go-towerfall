package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
)

const (
	magnetTime     = 5 * time.Second
	magnetPxPerSec = 300.0
)

// magnetTicks are the tick lengths that the way of an arrow is tested with: the usual one, and a
// late one in which it moves further than a player is wide.
var magnetTicks = []time.Duration{testTickInterval, 250 * time.Millisecond}

// magnetRoom is a room whose players hover where at has them.
type magnetRoom struct {
	*GameRoom
	clock *simclock.ManualClock
	at    map[string][2]float64
}

// newMagnetRoom builds a magnetRoom in which the holder has taken a magnet at (x, y) and has so
// many arrows. The room's first two players are full and out of the way.
func newMagnetRoom(t *testing.T, x, y float64, arrows int) *magnetRoom {
	t.Helper()
	room, clock := newManualClockRoom(t, nil)
	r := &magnetRoom{GameRoom: room, clock: clock, at: map[string][2]float64{"killer": {760, 60}, "victim": {700, 60}}}
	r.join(t, "holder", x, y, arrows)
	r.giveMagnet(t, "holder")
	return r
}

func (r *magnetRoom) join(t *testing.T, id string, x, y float64, arrows int) {
	t.Helper()
	joinAt(t, r.GameRoom, id, x, y).SetState(constants.StateArrowCount, arrows)
	r.at[id] = [2]float64{x, y}
}

// giveMagnet puts a magnet where the player is, and runs the tick that takes it.
func (r *magnetRoom) giveMagnet(t *testing.T, id string) {
	t.Helper()
	item := game_objects.NewItemGameObject("magnet", constants.ItemKindMagnet, r.at[id][0], r.at[id][1])
	r.addObject(item)
	r.tick(t, testTickInterval)
	if !item.Taken() || !r.hasMagnet(t, id) {
		t.Fatalf("%s did not take the magnet", id)
	}
}

func (r *magnetRoom) hasMagnet(t *testing.T, id string) bool {
	t.Helper()
	_, has := roomPlayer(t, r.GameRoom, id).GetState()[constants.StateEffects].(map[string]float64)[constants.ItemKindMagnet]
	return has
}

// tick runs one tick of length d, with every player where at has it, and fails the test if
// anybody dies.
func (r *magnetRoom) tick(t *testing.T, d time.Duration) {
	t.Helper()
	for id, at := range r.at {
		placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, id), at[0], at[1])
	}
	r.clock.Advance(d)
	applyEvent(r.GameRoom, roomTick(r.GameRoom))
	for id := range r.at {
		if playerDead(t, roomPlayer(t, r.GameRoom, id)) {
			t.Fatalf("%s is dead: these arrows hurt nobody", id)
		}
	}
}

// run runs ticks of length tick for d of sim time.
func (r *magnetRoom) run(t *testing.T, d, tick time.Duration) {
	t.Helper()
	for elapsed := time.Duration(0); elapsed < d; elapsed += tick {
		r.tick(t, tick)
	}
}

func (r *magnetRoom) arrows(t *testing.T, id string) int {
	t.Helper()
	return storedArrowCount(t, roomPlayer(t, r.GameRoom, id))
}

func assertArrowAt(t *testing.T, arrow *game_objects.ArrowGameObject, x, y float64) {
	t.Helper()
	if got := arrowXY(arrow); math.Abs(got[0]-x) > 1e-6 || math.Abs(got[1]-y) > 1e-6 {
		t.Errorf("arrow %s is at %v, want (%v, %v)", arrow.GetID(), got, x, y)
	}
}

func TestMagnet_PullsUntilFull(t *testing.T) {
	t.Parallel()
	for _, tick := range magnetTicks {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			r := newMagnetRoom(t, 100, 300, constants.PlayerMaxArrows-1)
			// A wall on the way of both
			addBlock(r.GameRoom, "wall", 300, 0, 340, 560)
			near := placeLooseArrow(t, r.GameRoom, "near", 400, 300)
			far := placeLooseArrow(t, r.GameRoom, "far", 700, 540)

			r.tick(t, tick)
			move := magnetPxPerSec * tick.Seconds()
			assertArrowAt(t, near, 400-move, 300)
			offX, offY := -600.0, -240.0
			part := move / math.Hypot(offX, offY)
			assertArrowAt(t, far, 700+part*offX, 540+part*offY)

			r.run(t, 1500*time.Millisecond, tick)
			if inRoom(r.GameRoom, near) || r.arrows(t, "holder") != constants.PlayerMaxArrows {
				t.Fatalf("the holder has %d arrows, want the near one picked up", r.arrows(t, "holder"))
			}

			// Full: the other arrow waits where it is
			at := arrowXY(far)
			if at == [2]float64{700, 540} {
				t.Fatal("the far arrow has not moved")
			}
			r.run(t, time.Second, tick)
			if got := arrowXY(far); got != at {
				t.Errorf("the far arrow went from %v to %v while the holder is full", at, got)
			}

			// It comes on once there is room
			roomPlayer(t, r.GameRoom, "holder").SetState(constants.StateArrowCount, 0)
			r.run(t, 1500*time.Millisecond, tick)
			if inRoom(r.GameRoom, far) || r.arrows(t, "holder") != 1 {
				t.Errorf("the holder has %d arrows and the far one is at %v, want it picked up", r.arrows(t, "holder"), arrowXY(far))
			}
		})
	}
}

// Arrows that nobody can pick up stay where they are, and so does one in flight on its way.
func TestMagnet_OtherArrowsStay(t *testing.T) {
	t.Parallel()
	for _, kind := range []string{constants.ItemKindMine, constants.ItemKindBlackHole, constants.ItemKindRecall} {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			r := newMagnetRoom(t, 100, 100, 0)
			dropArrowOf(t, r.GameRoom, "arrow", "killer", kind, openX)
			arrow := storedArrow(t, r.GameRoom, "arrow")
			r.tick(t, testTickInterval)
			at := arrowXY(arrow)
			r.run(t, 300*time.Millisecond, testTickInterval)
			if got := arrowXY(arrow); got != at || arrow.GetState()[constants.StateKind] != kind {
				t.Errorf("the arrow went from %v to %v, with state %v", at, got, arrow.GetState())
			}
		})
	}

	t.Run("in flight", func(t *testing.T) {
		t.Parallel()
		r := newMagnetRoom(t, 100, 100, 0)
		placeArrow(r.GameRoom, "arrow", roomPlayer(t, r.GameRoom, "killer"), 300, 200, false)
		arrow := storedArrow(t, r.GameRoom, "arrow")
		r.run(t, 200*time.Millisecond, testTickInterval)
		if got := arrowXY(arrow); got[0] <= 300 || got[1] <= 200 {
			t.Errorf("the arrow is at %v, want it flying on to the right and down", got)
		}
	})
}

func TestMagnet_OtherPlayerTakesArrow(t *testing.T) {
	t.Parallel()
	for _, tick := range magnetTicks {
		for _, tt := range []struct {
			name      string
			arrows    int
			dead      bool
			wantTaker string
		}{
			{name: "with room", arrows: 0, wantTaker: "other"},
			{name: "full", arrows: constants.PlayerMaxArrows, wantTaker: "holder"},
			{name: "dead", dead: true, wantTaker: "holder"},
		} {
			t.Run(tt.name+", "+tick.String(), func(t *testing.T) {
				t.Parallel()
				r := newMagnetRoom(t, 100, 300, 0)
				// Shot by neither: it would kill both if it were in flight. The whole moves of the
				// late ticks end at x = 385 and 310, where it touches the other player at neither
				arrow := placeLooseArrow(t, r.GameRoom, "arrow", 610, 300)
				r.join(t, "other", 350, 300, tt.arrows)
				if tt.dead {
					roomPlayer(t, r.GameRoom, "other").StartDead()
					delete(r.at, "other")
				}
				before := r.arrows(t, tt.wantTaker)

				r.run(t, 2*time.Second, tick)
				if got := r.arrows(t, tt.wantTaker); inRoom(r.GameRoom, arrow) || got != before+1 {
					t.Errorf("%s has %d arrows and the arrow is at %v, want it picked up", tt.wantTaker, got, arrowXY(arrow))
				}
				// The holder's item is its magnet
				want := map[string]PlayerStats{"holder": {ActionCounts: game_objects.ActionCounts{ItemPickups: 1}}}
				taker := want[tt.wantTaker]
				taker.ArrowPickups = 1
				want[tt.wantTaker] = taker
				for _, id := range []string{"holder", "other", "killer"} {
					assertStats(t, r.GameRoom, id, want[id])
				}
			})
		}
	}
}

func TestMagnet_Two_NearerWithRoomPulls(t *testing.T) {
	t.Parallel()
	r := newMagnetRoom(t, 100, 300, 0)
	r.join(t, "near", 700, 300, 0)
	r.giveMagnet(t, "near")
	arrow := placeLooseArrow(t, r.GameRoom, "arrow", 450, 300)

	move := magnetPxPerSec * testTickInterval.Seconds()
	r.tick(t, testTickInterval)
	assertArrowAt(t, arrow, 450+move, 300)

	// A full one pulls nothing
	near := roomPlayer(t, r.GameRoom, "near")
	near.SetState(constants.StateArrowCount, constants.PlayerMaxArrows)
	r.tick(t, testTickInterval)
	assertArrowAt(t, arrow, 450, 300)

	// Nor does the other one then: the arrow waits, as both magnets still act
	roomPlayer(t, r.GameRoom, "holder").SetState(constants.StateArrowCount, constants.PlayerMaxArrows)
	r.run(t, 200*time.Millisecond, testTickInterval)
	assertArrowAt(t, arrow, 450, 300)

	// The first one was taken a tick earlier, and ends while the second still acts
	r.run(t, magnetTime-260*time.Millisecond, testTickInterval)
	if r.hasMagnet(t, "holder") || !r.hasMagnet(t, "near") {
		t.Fatal("want only the second magnet left")
	}
	assertArrowAt(t, arrow, 450, 300)
	near.SetState(constants.StateArrowCount, 0)
	r.tick(t, testTickInterval)
	assertArrowAt(t, arrow, 450+move, 300)
}

func TestMagnet_Ends_ArrowsClearOfBlocks(t *testing.T) {
	t.Parallel()
	const left, right = 300.0, 500.0
	ends := []struct {
		name string
		// remaining is the time that the magnet has left when end runs
		remaining time.Duration
		end       func(t *testing.T, r *magnetRoom)
	}{
		{name: "time is up", remaining: testTickInterval, end: func(t *testing.T, r *magnetRoom) {
			r.tick(t, testTickInterval)
		}},
		{name: "holder dies", remaining: 3 * time.Second, end: func(t *testing.T, r *magnetRoom) {
			at := r.at["holder"]
			delete(r.at, "holder")
			placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, "holder"), at[0], at[1])
			placeArrow(r.GameRoom, "deadly", roomPlayer(t, r.GameRoom, "victim"), at[0]-35, at[1], false)
			r.tick(t, testTickInterval)
			assertStats(t, r.GameRoom, "holder", PlayerStats{Deaths: 1, ActionCounts: game_objects.ActionCounts{ItemPickups: 1}})
		}},
		{name: "holder leaves", remaining: 3 * time.Second, end: func(t *testing.T, r *magnetRoom) {
			delete(r.at, "holder")
			r.RemovePlayer("holder")
			r.tick(t, testTickInterval)
		}},
	}
	for _, tt := range ends {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r := newMagnetRoom(t, 100, 300, 0)
			addBlock(r.GameRoom, "wall", left, 200, right, 400)
			r.run(t, magnetTime-time.Second-tt.remaining, testTickInterval)
			// In 1 s they come 300 px: one into the wall, one to before it, one past it
			inside := placeLooseArrow(t, r.GameRoom, "inside", 700, 300)
			before := placeLooseArrow(t, r.GameRoom, "before", 820, 300)
			past := placeLooseArrow(t, r.GameRoom, "past", 500+60, 300)
			arrows := []*game_objects.ArrowGameObject{inside, before, past}
			// Under the place where one falls
			r.join(t, "below", 520, 520, constants.PlayerMaxArrows)
			r.run(t, time.Second, testTickInterval)
			if x := arrowXY(inside)[0]; x <= left || x >= right {
				t.Fatalf("the arrow is at x = %v, want it inside the wall", x)
			}

			tt.end(t, r)
			for _, arrow := range arrows {
				if at := arrowXY(arrow); at[0] > left && at[0] < right && at[1] > 200 && at[1] < 400 {
					t.Errorf("arrow %s is left inside the wall, at %v", arrow.GetID(), at)
				}
			}
			if x := arrowXY(inside)[0]; x < right || x > right+magnetPxPerSec*testTickInterval.Seconds() {
				t.Errorf("the arrow from the wall is at x = %v, want the last clear place on its way, just before %v", x, right)
			}

			// They fall from there, slowly at first
			var dropped [][2]float64
			for _, arrow := range arrows {
				dropped = append(dropped, arrowXY(arrow))
			}
			r.run(t, 3*testTickInterval, testTickInterval)
			for i, arrow := range arrows {
				at := arrowXY(arrow)
				if fell := at[1] - dropped[i][1]; arrow.GetState()[constants.StateArrowGrounded] != false || at[0] != dropped[i][0] || fell <= 0 || fell > 2 {
					t.Errorf("arrow %s went from %v to %v in three ticks, want it to start to fall", arrow.GetID(), dropped[i], at)
				}
			}

			// They land on the ground, past the player, point down and lie there for anyone
			r.run(t, 2*time.Second, testTickInterval)
			for _, arrow := range arrows {
				at := arrowXY(arrow)
				if arrow.GetState()[constants.StateArrowGrounded] != true || at[1] < 540 || at[1] >= 560 {
					t.Errorf("arrow %s is at %v, want it on the ground", arrow.GetID(), at)
				}
				if dir := arrow.GetState()[constants.StateDir]; dir != math.Pi/2 {
					t.Errorf("arrow %s has direction %v, want it to point down", arrow.GetID(), dir)
				}
			}
			below := roomPlayer(t, r.GameRoom, "below")
			below.SetState(constants.StateArrowCount, 0)
			at := arrowXY(inside)
			r.at["below"] = [2]float64{at[0], 530}
			r.run(t, 2*testTickInterval, testTickInterval)
			if inRoom(r.GameRoom, inside) || r.arrows(t, "below") == 0 {
				t.Error("a fallen arrow cannot be picked up")
			}
		})
	}
}

// A late tick after the end makes the fall one long move, which hits nobody either.
func TestMagnet_Ends_LateFall_HurtsNobody(t *testing.T) {
	t.Parallel()
	r := newMagnetRoom(t, 100, 100, 0)
	arrow := placeLooseArrow(t, r.GameRoom, "arrow", 700, 200)
	r.run(t, time.Second, testTickInterval)
	// One that handles a tick after the arrow, and one that does so before it
	r.join(t, "after", arrowXY(arrow)[0], 400, constants.PlayerMaxArrows)
	r.at["victim"] = [2]float64{arrowXY(arrow)[0], 300}
	delete(r.at, "holder")
	r.RemovePlayer("holder")
	for range 8 {
		r.tick(t, 400*time.Millisecond)
	}
	if arrow.GetState()[constants.StateArrowGrounded] != true {
		t.Error("the arrow has not landed")
	}
}

// The room is open from top to bottom at its sides, so an arrow dropped there never lands.
func TestMagnet_Ends_EndlessFall_CanBeTaken(t *testing.T) {
	t.Parallel()
	const openColumnX = 5.0
	for _, tick := range magnetTicks {
		// The shooter of the arrow, and another player
		for _, taker := range []string{"killer", "victim"} {
			t.Run(taker+", "+tick.String(), func(t *testing.T) {
				t.Parallel()
				r := newMagnetRoom(t, openColumnX, 100, 0)
				arrow := placeLooseArrow(t, r.GameRoom, "arrow", openColumnX, 500)
				r.run(t, 500*time.Millisecond, testTickInterval)
				delete(r.at, "holder")
				r.RemovePlayer("holder")
				r.run(t, 10*time.Second, tick)
				if arrow.GetState()[constants.StateArrowGrounded] != false {
					t.Fatalf("the arrow landed at %v, want it falling", arrowXY(arrow))
				}

				roomPlayer(t, r.GameRoom, taker).SetState(constants.StateArrowCount, 1)
				// Halfway down the arrow's next move, so that a late tick carries it past the taker
				for arrowXY(arrow)[1] > 500 {
					r.tick(t, tick)
				}
				const fallPxPerSec = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
				r.at[taker] = [2]float64{openColumnX, arrowXY(arrow)[1] + fallPxPerSec*tick.Seconds()/2}
				r.run(t, 2*tick, tick)
				if got := r.arrows(t, taker); inRoom(r.GameRoom, arrow) || got != 2 {
					t.Errorf("%s has %d arrows and the arrow is at %v, want it picked up", taker, got, arrowXY(arrow))
				}
			})
		}
	}
}

// A landed arrow reports no change of its own, so the pull has to.
func TestMagnet_UpdatesHaveArrows(t *testing.T) {
	t.Parallel()
	r := newMagnetRoom(t, 100, 300, 0)
	placeLooseArrow(t, r.GameRoom, "arrow", 700, 300)

	state := tickUpdate(t, r.GameRoom, r.clock).ObjectStates["arrow"]
	if x := 700 - magnetPxPerSec*testTickInterval.Seconds(); state == nil || math.Abs(state[constants.StateX].(float64)-x) > 0.1 || state[constants.StateArrowGrounded] != true {
		t.Errorf("the update has state %v for the pulled arrow, want it landed near x = %v", state, x)
	}

	r.RemovePlayer("holder")
	state = tickUpdate(t, r.GameRoom, r.clock).ObjectStates["arrow"]
	if state == nil || state[constants.StateArrowGrounded] != false {
		t.Errorf("the update has state %v for the dropped arrow, want it in flight", state)
	}
}

// The pull lasts exactly its time, also when a late tick passes the end.
func TestMagnet_LastsItsTime(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{testTickInterval, 300 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			r := newMagnetRoom(t, 50, 100, 0)
			r.run(t, 4*time.Second, testTickInterval)
			arrow := placeLooseArrow(t, r.GameRoom, "arrow", 700, 100)
			ticks := 0
			for r.hasMagnet(t, "holder") {
				r.tick(t, tick)
				ticks++
			}
			if want := int(math.Ceil(1 / tick.Seconds())); ticks != want {
				t.Errorf("the magnet ended after %d ticks, want %d", ticks, want)
			}
			assertArrowAt(t, arrow, 700-magnetPxPerSec, 100)

			// Nothing is pulled any more
			late := placeLooseArrow(t, r.GameRoom, "late", 600, 100)
			r.tick(t, tick)
			assertArrowAt(t, late, 600, 100)
		})
	}

	t.Run("a second one starts the time again", func(t *testing.T) {
		t.Parallel()
		r := newMagnetRoom(t, 50, 100, constants.PlayerMaxArrows)
		r.run(t, 3*time.Second, testTickInterval)
		r.giveMagnet(t, "holder")
		r.run(t, magnetTime-testTickInterval, testTickInterval)
		if !r.hasMagnet(t, "holder") {
			t.Error("the second magnet ended early")
		}
		// It pulls until then too
		roomPlayer(t, r.GameRoom, "holder").SetState(constants.StateArrowCount, 0)
		arrow := placeLooseArrow(t, r.GameRoom, "arrow", 700, 100)
		r.tick(t, testTickInterval)
		assertArrowAt(t, arrow, 700-magnetPxPerSec*testTickInterval.Seconds(), 100)
		if r.hasMagnet(t, "holder") {
			t.Error("the second magnet has not ended")
		}
	})
}

func TestItemDrops_Magnet_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindMagnet))
	runTicks(room, clock, 10*time.Second)
	item := onlyItem(t, room)
	x, y := itemXY(t, item)
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	r := &magnetRoom{GameRoom: room, clock: clock}
	if item.Kind() != constants.ItemKindMagnet || !r.hasMagnet(t, "victim") {
		t.Errorf("the victim took a %q, want a magnet acting on it", item.Kind())
	}
	assertHolds(t, room, "victim", "")
}

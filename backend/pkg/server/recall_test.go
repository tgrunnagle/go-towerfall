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
	recallDelay    = 500 * time.Millisecond
	recallMaxTime  = 3 * time.Second
	recallPxPerSec = 500.0
)

// recallTicks are the tick lengths that the flight of a recall arrow is tested with: the
// usual one, and a late one in which it flies much further than its length.
var recallTicks = []time.Duration{testTickInterval, 250 * time.Millisecond}

// recallRoom is a room in which a recall arrow of the killer lands and flies back. Its players
// hover where hold puts them.
type recallRoom struct {
	*GameRoom
	clock *simclock.ManualClock
	arrow *game_objects.ArrowGameObject
	at    map[string][2]float64
}

// newRecallRoom builds a recallRoom whose arrow has just landed on the floor near
// (arrowX, floorTop). The killer, at (killerX, killerY), has three arrows left, and the victim
// is far away. With arrowFirst the arrow handles ticks before the victim.
func newRecallRoom(t *testing.T, arrowX, killerX, killerY float64, arrowFirst bool) *recallRoom {
	t.Helper()
	return newRecallRoomWithOptions(t, nil, arrowX, killerX, killerY, arrowFirst)
}

func newRecallRoomWithOptions(t *testing.T, options *TrainingOptions, arrowX, killerX, killerY float64, arrowFirst bool) *recallRoom {
	t.Helper()
	room, clock := newManualClockRoom(t, options)
	r := &recallRoom{GameRoom: room, clock: clock, at: map[string][2]float64{
		"killer": {killerX, killerY}, "victim": {760, 60},
	}}
	if arrowFirst {
		room.RemovePlayer("victim")
	}
	dropArrowOf(t, room, "recall", "killer", constants.ItemKindRecall, arrowX)
	if arrowFirst {
		joinAt(t, room, "victim", 760, 60)
	}
	r.arrow = storedArrow(t, room, "recall")
	roomPlayer(t, room, "killer").SetState(constants.StateArrowCount, constants.PlayerMaxArrows-1)
	for range 10 {
		r.tick(t, testTickInterval)
		if r.landed() {
			return r
		}
	}
	t.Fatal("the arrow did not land")
	return nil
}

// tick runs one tick of length d, with every player where at has it.
func (r *recallRoom) tick(t *testing.T, d time.Duration) {
	t.Helper()
	for id, at := range r.at {
		placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, id), at[0], at[1])
	}
	r.clock.Advance(d)
	applyEvent(r.GameRoom, roomTick(r.GameRoom))
}

// takeOff runs ticks until the arrow has left the floor.
func (r *recallRoom) takeOff(t *testing.T) {
	t.Helper()
	for elapsed := time.Duration(0); elapsed <= recallDelay; elapsed += testTickInterval {
		r.tick(t, testTickInterval)
		if !r.landed() {
			return
		}
	}
	t.Fatalf("the arrow still lies there %v after it landed", recallDelay)
}

// killShooter makes an arrow of the victim kill the killer in one tick, far from the recall
// arrow. The killer then stays where it is.
func (r *recallRoom) killShooter(t *testing.T) {
	t.Helper()
	at := r.at["killer"]
	placeArrow(r.GameRoom, "deadly", roomPlayer(t, r.GameRoom, "victim"), at[0]-35, at[1], false)
	r.tick(t, testTickInterval)
	delete(r.at, "killer")
	assertStats(t, r.GameRoom, "killer", PlayerStats{Deaths: 1})
}

// reachShooter runs ticks until the arrow waits beside the killer to be handed back.
func (r *recallRoom) reachShooter(t *testing.T) {
	t.Helper()
	for range 100 {
		r.tick(t, testTickInterval)
		at := arrowXY(r.arrow)
		x, y := playerXY(t, roomPlayer(t, r.GameRoom, "killer"))
		if math.Abs(math.Hypot(x-at[0], y-at[1])-constants.PlayerRadius-constants.ArrowLengthPx) < 1e-6 {
			if r.used() {
				t.Fatal("the arrow was handed back in the tick in which it got to the shooter")
			}
			return
		}
	}
	t.Fatal("the arrow did not get to the shooter")
}

func (r *recallRoom) landed() bool {
	return r.arrow.GetState()[constants.StateArrowGrounded].(bool)
}

func (r *recallRoom) used() bool {
	destroyed, exists := r.arrow.GetStateValue(constants.StateDestroyed)
	return exists && destroyed.(bool)
}

func (r *recallRoom) killerArrows(t *testing.T) int {
	t.Helper()
	return storedArrowCount(t, roomPlayer(t, r.GameRoom, "killer"))
}

func TestRecallArrow_ReturnsToShooter(t *testing.T) {
	t.Parallel()
	for _, tick := range recallTicks {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			r := newRecallRoom(t, 100, 300, 300, false)
			// A wall between the arrow and the place that the shooter moves to
			addBlock(r.GameRoom, "wall", 400, 0, 440, 560)
			start := arrowXY(r.arrow)

			// Nobody can pick it up while it lies there, neither its shooter nor another player
			r.at["killer"], r.at["victim"] = start, start
			roomPlayer(t, r.GameRoom, "victim").SetState(constants.StateArrowCount, 0)
			for elapsed := testTickInterval; elapsed < recallDelay; elapsed += testTickInterval {
				r.tick(t, testTickInterval)
				if !r.landed() || r.used() {
					t.Fatalf("the arrow has state %v after %v, want it lying there", r.arrow.GetState(), elapsed)
				}
			}
			r.at["victim"] = [2]float64{760, 60}
			r.at["killer"] = [2]float64{300, 300}
			for range 5 {
				r.tick(t, tick)
			}
			if r.landed() {
				t.Fatal("the arrow has not left")
			}

			// It follows the shooter, that has moved to the other side of the wall
			r.at["killer"] = [2]float64{650, 200}
			for elapsed := time.Duration(0); elapsed < 2*time.Second && !r.used(); elapsed += tick {
				before := arrowXY(r.arrow)
				r.tick(t, tick)
				after := arrowXY(r.arrow)
				if moved := math.Hypot(after[0]-before[0], after[1]-before[1]); moved > recallPxPerSec*tick.Seconds()+1e-6 {
					t.Fatalf("moved %v px in a tick, want at most %v", moved, recallPxPerSec*tick.Seconds())
				}
			}
			if got := r.killerArrows(t); !r.used() || got != constants.PlayerMaxArrows {
				t.Fatalf("the shooter has %d arrows, and the arrow state %v, want its arrow back", got, r.arrow.GetState())
			}
			r.tick(t, tick)
			if flying, grounded := usableArrows(r.GameRoom); flying != 0 || grounded != 0 || inRoom(r.GameRoom, r.arrow) {
				t.Errorf("%d flying and %d grounded arrows are left, want none", flying, grounded)
			}
			if got := r.killerArrows(t); got != constants.PlayerMaxArrows {
				t.Errorf("the shooter has %d arrows a tick later", got)
			}
			assertStats(t, r.GameRoom, "killer", PlayerStats{})
			assertStats(t, r.GameRoom, "victim", PlayerStats{})
		})
	}
}

// The arrow leaves exactly recallDelay after it landed, also within a late tick, and flies
// straight at its speed, with no gravity.
func TestRecallArrow_Return_StraightAtItsSpeed(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{100 * time.Millisecond, 700 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			r := newRecallRoom(t, 100, 700, 100, false)
			start := arrowXY(r.arrow)
			for elapsed := time.Duration(0); elapsed < 700*time.Millisecond; elapsed += tick {
				r.tick(t, tick)
			}
			offX, offY := 700-start[0], 100-start[1]
			part := recallPxPerSec * 0.2 / math.Hypot(offX, offY)
			got := arrowXY(r.arrow)
			if math.Abs(got[0]-start[0]-part*offX) > 1e-6 || math.Abs(got[1]-start[1]-part*offY) > 1e-6 {
				t.Errorf("0.2 s after it left it is at %v, want (%v, %v)", got, start[0]+part*offX, start[1]+part*offY)
			}
		})
	}
}

// The shorter way to the shooter is across the side edge of the room.
func TestRecallArrow_Return_IgnoresWrap(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 40, 780, 300, false)
	r.takeOff(t)
	x := arrowXY(r.arrow)[0]
	for range 10 {
		r.tick(t, testTickInterval)
		next := arrowXY(r.arrow)[0]
		if next <= x {
			t.Fatalf("the arrow flies from x = %v to %v, want it to the right", x, next)
		}
		x = next
	}
}

func TestRecallArrow_KillsOnReturn(t *testing.T) {
	t.Parallel()
	for _, tick := range recallTicks {
		for _, tt := range []struct {
			name   string
			victim [2]float64
		}{
			{name: "on its way", victim: [2]float64{400, 540}},
			// The arrow passes it in the tick in which it gets to its shooter
			{name: "beside the shooter", victim: [2]float64{655, 540}},
		} {
			for _, arrowFirst := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s at %v ticks, arrow first %v", tt.name, tick, arrowFirst), func(t *testing.T) {
					t.Parallel()
					r := newRecallRoom(t, 100, 700, 540, arrowFirst)
					r.takeOff(t)
					r.at["victim"] = tt.victim
					victim := roomPlayer(t, r.GameRoom, "victim")
					for elapsed := time.Duration(0); elapsed < 2*time.Second && !playerDead(t, victim); elapsed += tick {
						r.tick(t, tick)
					}
					assertStats(t, r.GameRoom, "killer", PlayerStats{Kills: 1})
					assertStats(t, r.GameRoom, "victim", PlayerStats{Deaths: 1})

					// The kill ends it like any arrow: the dead player dropped one of its own
					delete(r.at, "victim")
					for range 3 {
						r.tick(t, tick)
					}
					if got := r.killerArrows(t); got != constants.PlayerMaxArrows-1 || inRoom(r.GameRoom, r.arrow) {
						t.Errorf("the shooter has %d arrows, want the recall arrow used up", got)
					}
					if flying, grounded := usableArrows(r.GameRoom); flying != 0 || grounded != 1 {
						t.Errorf("%d flying and %d grounded arrows are left, want the dropped one", flying, grounded)
					}
				})
			}
		}
	}
}

func TestRecallArrow_KillsOnWayOut_Ends(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
	placePlayer(room, killer, 100, 540)
	placePlayer(room, victim, openX, openY)
	killer.SetState(constants.StateArrowCount, 3)
	placeArrow(room, "recall", killer, openX-35, openY, false)
	storedArrow(t, room, "recall").SetState(constants.StateKind, constants.ItemKindRecall)
	runTicks(room, clock, time.Second)

	assertStats(t, room, "killer", PlayerStats{Kills: 1})
	if flying, grounded := usableArrows(room); flying != 0 || grounded != 1 || storedArrowCount(t, killer) != 3 {
		t.Errorf("%d flying and %d grounded arrows, and the shooter has %d, want only the victim's dropped one",
			flying, grounded, storedArrowCount(t, killer))
	}
}

// The shooter dies while the arrow is inside a block, above the floor of the map.
func TestRecallArrow_DeadShooter_Drops(t *testing.T) {
	t.Parallel()
	const left, right, top, bottom, floorTop = 300.0, 500.0, 380.0, 520.0, 560.0
	for _, tt := range []struct {
		name string
		lose func(t *testing.T, r *recallRoom)
	}{
		{name: "dead", lose: func(t *testing.T, r *recallRoom) {
			t.Helper()
			r.killShooter(t)
		}},
		{name: "left the room", lose: func(t *testing.T, r *recallRoom) {
			t.Helper()
			r.RemovePlayer("killer")
			delete(r.at, "killer")
		}},
	} {
		for _, tick := range recallTicks {
			t.Run(fmt.Sprintf("%s at %v ticks", tt.name, tick), func(t *testing.T) {
				t.Parallel()
				r := newRecallRoom(t, 100, 700, 300, false)
				addBlock(r.GameRoom, "thick", left, top, right, bottom)
				r.takeOff(t)
				for arrowXY(r.arrow)[0] < 400 {
					r.tick(t, testTickInterval)
				}
				tt.lose(t, r)

				for elapsed := time.Duration(0); elapsed < 4*time.Second && !r.landed(); elapsed += tick {
					r.tick(t, tick)
					at := arrowXY(r.arrow)
					inside := at[0] > left && at[0] < right && at[1] > top && at[1] < bottom
					if inside && arrowKind(r.arrow) != constants.ItemKindRecall {
						t.Fatalf("an ordinary arrow inside the block, at %v", at)
					}
				}
				assertOrdinaryLanded(t, r.arrow.GetState())
				at := arrowXY(r.arrow)
				if at[0] > left && at[0] < right && at[1] > top && at[1] < bottom {
					t.Errorf("it lies inside the block, at %v", at)
				}

				// Anybody can pick it up, once a late tick can no longer turn out to have hit them
				r.tick(t, testTickInterval)
				victim := roomPlayer(t, r.GameRoom, "victim")
				victim.SetState(constants.StateArrowCount, 0)
				r.at["victim"] = at
				r.tick(t, testTickInterval)
				if got := storedArrowCount(t, victim); got != 1 || !r.used() {
					t.Errorf("a player on it has %d arrows, want it picked up", got)
				}
			})
		}
	}
}

// The shooter dies while the arrow waits beside it, before the arrow's next tick.
func TestRecallArrow_ShooterDiesBesideArrow_Drops(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 100, 700, 300, false)
	r.takeOff(t)
	r.reachShooter(t)
	r.killShooter(t)
	for elapsed := time.Duration(0); elapsed < 2*time.Second && !r.landed(); elapsed += testTickInterval {
		r.tick(t, testTickInterval)
	}
	if r.used() {
		t.Fatal("the dead shooter took the arrow back")
	}
	assertOrdinaryLanded(t, r.arrow.GetState())
}

// The shooter dies in the tick in which it would get the arrow back, and after the arrow has
// handled that tick: a stomp is resolved once every object has moved.
func TestRecallArrow_ShooterStompedInHandBackTick_KeepsNone(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 100, 700, 300, false)
	r.takeOff(t)
	r.at["victim"] = [2]float64{700, 300 - 41}
	r.reachShooter(t)

	for id, at := range r.at {
		placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, id), at[0], at[1])
	}
	roomPlayer(t, r.GameRoom, "victim").SetState(constants.StateDy, fastestFall)
	r.clock.Advance(testTickInterval)
	applyEvent(r.GameRoom, roomTick(r.GameRoom))

	assertStats(t, r.GameRoom, "killer", PlayerStats{Deaths: 1})
	if r.used() {
		t.Error("the dead shooter took the arrow back")
	}
}

// An arrow whose shooter has died since the shot never takes off, also once the shooter lives
// again: it is an ordinary one where it landed.
func TestRecallArrow_ShooterDiedBeforeReturn_StaysDown(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 100, 700, 100, false)
	start := arrowXY(r.arrow)
	r.killShooter(t)
	for elapsed := time.Duration(0); elapsed < 6*time.Second; elapsed += testTickInterval {
		r.tick(t, testTickInterval)
		if inRoom(r.GameRoom, r.arrow) {
			assertOrdinaryLanded(t, r.arrow.GetState())
		}
	}
	if playerDead(t, roomPlayer(t, r.GameRoom, "killer")) {
		t.Fatal("the shooter has not respawned")
	}
	if at := arrowXY(r.arrow); at != start {
		t.Errorf("the arrow is at %v, want it at %v, where it landed", at, start)
	}
}

// A shooter that respawns in the tick in which it dies is never seen dead by the arrow.
func TestRecallArrow_ShooterDiedAndRespawned_NotCalledBack(t *testing.T) {
	t.Parallel()
	r := newRecallRoomWithOptions(t, &TrainingOptions{Enabled: true, DisableRespawnTimer: true}, 100, 700, 300, false)
	r.takeOff(t)
	for range 5 {
		r.tick(t, testTickInterval)
	}
	r.killShooter(t)
	assertStats(t, r.GameRoom, "killer", PlayerStats{Deaths: 1})
	if playerDead(t, roomPlayer(t, r.GameRoom, "killer")) {
		t.Fatal("the shooter has not respawned")
	}
	if kind := arrowKind(r.arrow); kind != "" || r.landed() {
		t.Errorf("the arrow has state %v, want an ordinary one in flight", r.arrow.GetState())
	}
}

// The return ends in the middle of a late tick: the arrow flies level until then, and falls
// for the rest of the tick.
func TestRecallArrow_TimeUp_WithinOneTick(t *testing.T) {
	t.Parallel()
	r := newLastReturnTickRoom(t)
	r.tick(t, lastReturnTick)
	want := (lastReturnTick / 2).Seconds() * constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter
	if dy := r.arrow.GetState()[constants.StateDy].(float64); arrowKind(r.arrow) != "" || math.Abs(dy-want) > 1e-6 {
		t.Errorf("kind %q and dy %v, want an ordinary arrow that falls at %v", arrowKind(r.arrow), dy, want)
	}
}

// A player on the part of that tick's way that the arrow still flew back on is hit.
func TestRecallArrow_TimeUp_WithinOneTick_KillsOnReturnPart(t *testing.T) {
	t.Parallel()
	r := newLastReturnTickRoom(t)
	at := arrowXY(r.arrow)
	r.at["victim"] = [2]float64{at[0] + math.Copysign(60, r.at["killer"][0]-at[0]), at[1]}
	r.tick(t, lastReturnTick)
	assertStats(t, r.GameRoom, "killer", PlayerStats{Kills: 1})
	assertStats(t, r.GameRoom, "victim", PlayerStats{Deaths: 1})
}

// An arrow that reaches its shooter in the tick in which the time runs out has made it.
func TestRecallArrow_ReachesShooterAsTimeRunsOut_GoesBack(t *testing.T) {
	t.Parallel()
	r := newLastReturnTickRoom(t)
	at := arrowXY(r.arrow)
	r.at["killer"] = [2]float64{at[0] + math.Copysign(100, r.at["killer"][0]-at[0]), at[1]}
	r.tick(t, lastReturnTick)
	r.tick(t, testTickInterval)
	if got := r.killerArrows(t); !r.used() || got != constants.PlayerMaxArrows {
		t.Errorf("the shooter has %d arrows, and the arrow state %v, want its arrow back", got, r.arrow.GetState())
	}
}

// lastReturnTick is the tick length of newLastReturnTickRoom.
const lastReturnTick = 400 * time.Millisecond

// newLastReturnTickRoom builds a recallRoom whose arrow flies back level at the killer, and
// whose return ends halfway through the next tick of lastReturnTick. The arrow handles ticks
// before the victim.
func newLastReturnTickRoom(t *testing.T) *recallRoom {
	t.Helper()
	const tick, level = lastReturnTick, 300.0
	r := newRecallRoom(t, 100, 700, level, true)
	r.takeOff(t)
	r.arrow.SetState(constants.StateY, level)
	for flown := tick; flown < recallMaxTime; flown += tick {
		r.tick(t, tick)
		if kind, dy := arrowKind(r.arrow), r.arrow.GetState()[constants.StateDy]; kind != constants.ItemKindRecall || dy != 0.0 {
			t.Fatalf("kind %q and dy %v after %v, want it level on its way back", kind, dy, flown)
		}
		// The shooter keeps away from it
		if x := arrowXY(r.arrow)[0]; x > 450 {
			r.at["killer"] = [2]float64{100, level}
		} else if x < 350 {
			r.at["killer"] = [2]float64{700, level}
		}
	}
	return r
}

// The shooter keeps away from the arrow until its time is up.
func TestRecallArrow_TimeUp_TurnsOrdinary(t *testing.T) {
	t.Parallel()
	for _, tick := range recallTicks {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			r := newRecallRoom(t, 100, 700, 300, false)
			r.takeOff(t)
			var flown time.Duration
			for arrowKind(r.arrow) == constants.ItemKindRecall && flown < 2*recallMaxTime {
				if at := arrowXY(r.arrow); at[0] > 450 {
					r.at["killer"] = [2]float64{100, 300}
				} else if at[0] < 350 {
					r.at["killer"] = [2]float64{700, 300}
				}
				r.tick(t, tick)
				flown += tick
			}
			if flown < recallMaxTime-testTickInterval || flown > recallMaxTime+tick {
				t.Errorf("turned ordinary %v after it left, want about %v", flown, recallMaxTime)
			}
			if got := r.killerArrows(t); r.used() || got != constants.PlayerMaxArrows-1 {
				t.Errorf("the shooter has %d arrows, want no arrow back", got)
			}
			for elapsed := time.Duration(0); elapsed < 2*time.Second && !r.landed(); elapsed += testTickInterval {
				r.tick(t, testTickInterval)
			}
			assertOrdinaryLanded(t, r.arrow.GetState())
		})
	}
}

func TestRecallArrow_FullShooter_DropsThere(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 100, 300, 300, false)
	killer := roomPlayer(t, r.GameRoom, "killer")
	killer.SetState(constants.StateArrowCount, constants.PlayerMaxArrows)
	r.takeOff(t)
	for elapsed := time.Duration(0); elapsed < time.Second && !r.landed(); elapsed += testTickInterval {
		r.tick(t, testTickInterval)
	}
	assertOrdinaryLanded(t, r.arrow.GetState())
	at := arrowXY(r.arrow)
	if x, y := playerXY(t, killer); at != [2]float64{x, y} {
		t.Errorf("it lies at %v, want at the shooter, (%v, %v)", at, x, y)
	}
	r.tick(t, testTickInterval)
	if r.used() || r.killerArrows(t) != constants.PlayerMaxArrows {
		t.Fatal("a shooter with no room took the arrow")
	}
	killer.SetState(constants.StateArrowCount, 1)
	r.tick(t, testTickInterval)
	if got := r.killerArrows(t); got != 2 {
		t.Errorf("the shooter has %d arrows once it has room, want 2", got)
	}
}

func TestRecallArrow_CaughtOnReturn_PassesItem(t *testing.T) {
	t.Parallel()
	r := newRecallRoom(t, 100, 700, 540, false)
	r.takeOff(t)
	at := arrowXY(r.arrow)
	r.at["victim"] = [2]float64{at[0] + 60, 540}
	click(r.GameRoom, "victim", 2, true, openX, openY)
	for range 6 {
		r.tick(t, testTickInterval)
	}
	if playerDead(t, roomPlayer(t, r.GameRoom, "victim")) {
		t.Fatal("the arrow killed a player in its catch window")
	}
	assertHolds(t, r.GameRoom, "victim", constants.ItemKindRecall)
	if !r.used() {
		t.Error("the caught arrow flies on")
	}
}

func TestItemDrops_Recall_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindRecall))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "victim", constants.ItemKindRecall)

	arrow := shoot(t, room, "victim", x, y-100)
	if kind := arrowKind(arrow); kind != constants.ItemKindRecall {
		t.Errorf("the arrow has kind %q, want a recall arrow", kind)
	}
	assertHolds(t, room, "victim", "")
}

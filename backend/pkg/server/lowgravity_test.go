package server

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

const lowGravityTime = 8 * time.Second

// newLowGravityRoom builds a room where only the low gravity item drops, and lets the killer
// take the first one. It returns the room, its clock, the sim time of the take, and the
// update of the tick that took it.
func newLowGravityRoom(t *testing.T, opts ...RoomOption) (*GameRoom, *simclock.ManualClock, time.Time, *types.GameUpdate) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, append([]RoomOption{WithItemDrops(constants.ItemKindLowGravity)}, opts...)...)
	// A match room starts the countdown of its first round on its first tick, and the wait for an
	// item after it
	runTicks(room, clock, roundCountdown+11*time.Second)
	item := onlyItem(t, room)
	if item.Kind() != constants.ItemKindLowGravity {
		t.Fatalf("a %s dropped, want a low gravity item", item.Kind())
	}
	x, y := itemXY(t, item)
	placePlayer(room, roomPlayer(t, room, "killer"), x, y)
	update := tickUpdate(t, room, clock)
	if items := roomItems(room); len(items) != 0 {
		t.Fatalf("%d items in the room after the take, want none", len(items))
	}
	assertHolds(t, room, "killer", "")
	return room, clock, clock.Now(), update
}

// assertRoomEffects checks the room effects of an update: a low gravity that ends at end, or
// none if end is zero.
func assertRoomEffects(t *testing.T, update *types.GameUpdate, end time.Time) {
	t.Helper()
	if end.IsZero() {
		if update.RoomEffects != nil {
			t.Errorf("the update has room effects %v, want none", update.RoomEffects)
		}
		return
	}
	want := float64(end.UnixMilli())
	if len(update.RoomEffects) != 1 || update.RoomEffects[constants.ItemKindLowGravity] != want {
		t.Errorf("the update has room effects %v, want a low gravity that ends at %v", update.RoomEffects, want)
	}
}

// fallOneTick puts the player at rest in the air and a flying arrow above it, runs one tick,
// and returns how fast each of them falls after it. It returns that tick's update too.
func fallOneTick(t *testing.T, room *GameRoom, clock *simclock.ManualClock, id string) (playerDy, arrowDy float64, update *types.GameUpdate) {
	t.Helper()
	player := roomPlayer(t, room, id)
	placePlayer(room, player, openX, openY)
	placeArrow(room, "falling-arrow", roomPlayer(t, room, "killer"), openX, openY-100, false)
	arrow, _ := room.ObjectManager.GetObject("falling-arrow")
	arrow.SetState(constants.StateDy, 0.0)

	update = tickUpdate(t, room, clock)

	playerDy = player.GetState()[constants.StateDy].(float64)
	arrowDy = arrow.GetState()[constants.StateDy].(float64)
	room.removeObject(arrow)
	return playerDy, arrowDy, update
}

// assertFall checks how fast a player and an arrow fall after one tick from rest, under ratio
// times the normal gravity.
func assertFall(t *testing.T, what string, playerDy, arrowDy, ratio float64) {
	t.Helper()
	tick := testTickInterval.Seconds()
	wantPlayer := constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter * ratio * tick
	wantArrow := constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter * ratio * tick
	if math.Abs(playerDy-wantPlayer) > 1e-9 || math.Abs(arrowDy-wantArrow) > 1e-9 {
		t.Errorf("%s: the player falls at %v and the arrow at %v px/s, want %v and %v", what, playerDy, arrowDy, wantPlayer, wantArrow)
	}
}

// runTicksUntil ticks the room until the sim clock reads at.
func runTicksUntil(room *GameRoom, clock *simclock.ManualClock, at time.Time) {
	runTicks(room, clock, at.Sub(clock.Now()))
}

func TestLowGravity_PlayersAndArrows(t *testing.T) {
	t.Parallel()
	room, clock, takenAt, update := newLowGravityRoom(t)
	end := takenAt.Add(lowGravityTime)
	assertRoomEffects(t, update, end)

	playerDy, arrowDy, update := fallOneTick(t, room, clock, "victim")
	assertFall(t, "the first tick", playerDy, arrowDy, constants.LowGravityRatio)
	assertRoomEffects(t, update, end)

	// The last tick before the end, and the first after it
	runTicksUntil(room, clock, end.Add(-testTickInterval))
	playerDy, arrowDy, update = fallOneTick(t, room, clock, "victim")
	assertFall(t, "the last tick", playerDy, arrowDy, constants.LowGravityRatio)
	if !clock.Now().Equal(end) {
		t.Fatalf("the clock reads %v, want the end %v", clock.Now(), end)
	}
	assertRoomEffects(t, update, time.Time{})

	playerDy, arrowDy, update = fallOneTick(t, room, clock, "victim")
	assertFall(t, "after the end", playerDy, arrowDy, 1)
	assertRoomEffects(t, update, time.Time{})
}

func TestLowGravity_SecondOne_StartsTheTimeAgain(t *testing.T) {
	t.Parallel()
	room, clock, takenAt, _ := newLowGravityRoom(t)
	runTicksUntil(room, clock, takenAt.Add(5*time.Second))
	x, y := playerXY(t, roomPlayer(t, room, "killer"))
	room.addObject(game_objects.NewItemGameObject("second", constants.ItemKindLowGravity, x, y))
	update := tickUpdate(t, room, clock)
	// The room's drops do not know of the item placed by hand. Start their wait again as
	// a take of a dropped one would, so that no drop lands, and is taken, before the end
	room.itemDrops.restart(clock.Now())
	end := clock.Now().Add(lowGravityTime)
	assertRoomEffects(t, update, end)

	// When the first one would have ended
	runTicksUntil(room, clock, takenAt.Add(lowGravityTime))
	playerDy, arrowDy, _ := fallOneTick(t, room, clock, "victim")
	assertFall(t, "after the first one's 8 s", playerDy, arrowDy, constants.LowGravityRatio)

	runTicksUntil(room, clock, end.Add(-testTickInterval))
	playerDy, arrowDy, _ = fallOneTick(t, room, clock, "victim")
	assertFall(t, "the last tick of the second one", playerDy, arrowDy, constants.LowGravityRatio)
	playerDy, arrowDy, _ = fallOneTick(t, room, clock, "victim")
	assertFall(t, "after the second one", playerDy, arrowDy, 1)
}

func TestLowGravity_JoinerSeesIt(t *testing.T) {
	t.Parallel()
	room, clock, takenAt, _ := newLowGravityRoom(t)
	runTicks(room, clock, 3*time.Second)
	joinAt(t, room, "joiner", openX, openY)

	update := fullUpdate(room)

	if !update.FullUpdate {
		t.Fatal("not a full update")
	}
	assertRoomEffects(t, update, takenAt.Add(lowGravityTime))
	encoded, err := json.Marshal(update)
	if err != nil {
		t.Fatal(err)
	}
	var raw struct {
		RoomEffects map[string]float64 `json:"roomEffects"`
	}
	if err := json.Unmarshal(encoded, &raw); err != nil {
		t.Fatal(err)
	}
	if len(raw.RoomEffects) != 1 {
		t.Errorf("the update reads %s, want a field roomEffects with the low gravity", encoded)
	}
	playerDy, arrowDy, _ := fallOneTick(t, room, clock, "joiner")
	assertFall(t, "the joiner", playerDy, arrowDy, constants.LowGravityRatio)
}

func TestLowGravity_Reset_EndsIt(t *testing.T) {
	t.Parallel()
	room, clock, _, _ := newLowGravityRoom(t)
	room.Reset()

	assertRoomEffects(t, fullUpdate(room), time.Time{})
	playerDy, arrowDy, _ := fallOneTick(t, room, clock, "victim")
	assertFall(t, "after the reset", playerDy, arrowDy, 1)
}

func TestLowGravity_NewRound_EndsIt(t *testing.T) {
	t.Parallel()
	room, clock, _, _ := newLowGravityRoom(t, WithRounds(3))
	m := &matchTest{t: t, room: room, clock: clock}
	m.assertPhase(types.MatchPhasePlaying, 1)

	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	runTicks(room, clock, roundOverTime)
	m.playRound(2)

	assertRoomEffects(t, fullUpdate(room), time.Time{})
	playerDy, arrowDy, _ := fallOneTick(t, room, clock, "victim")
	assertFall(t, "in the new round", playerDy, arrowDy, 1)
}

// startLowGravityIn starts a low gravity in the room: a player who is not in the way takes the
// item in one tick, and leaves.
func startLowGravityIn(t *testing.T, room *GameRoom, clock *simclock.ManualClock) {
	t.Helper()
	joinAt(t, room, "taker", 700, groundY)
	room.addObject(game_objects.NewItemGameObject("low-gravity", constants.ItemKindLowGravity, 700, groundY))
	clock.Advance(testTickInterval)
	applyEvent(room, roomTick(room))
	room.RemovePlayer("taker")
	if room.effects.Active(clock.Now()) == nil {
		t.Fatal("the low gravity did not start")
	}
}

func TestPlayerStomp_LowGravity_SmallerSlack(t *testing.T) {
	t.Parallel()
	// The stomper falls 6 px/s faster than the victim: more than the slack under low gravity
	// (3.8 px/s at a 20 ms tick), less than under the normal one (8 px/s)
	for name, tt := range map[string]struct {
		low      bool
		wantKill bool
	}{
		"normal gravity": {low: false, wantKill: false},
		"low gravity":    {low: true, wantKill: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			if tt.low {
				startLowGravityIn(t, room, clock)
			}
			startStomp(t, room,
				stompPlayer{id: "killer", x: openX, y: openY - 40.1, dy: 306},
				stompPlayer{id: "victim", x: openX, y: openY, dy: 300})
			clock.Advance(testTickInterval)
			deaths := deathsIn(t, applyEvent(room, roomTick(room)))
			if killed := deaths["victim"] == "killer"; killed != tt.wantKill || len(deaths) > 1 {
				t.Errorf("deaths = %v, want the victim stomped: %v", deaths, tt.wantKill)
			}
		})
	}
}

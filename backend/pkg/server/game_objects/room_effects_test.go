package game_objects

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

const (
	playerGravityPxPerSec2 = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	arrowGravityPxPerSec2  = constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter
)

// gravityChanges are the two ways the gravity changes: the low gravity starts, or it ends.
var gravityChanges = []struct {
	name string
	// before and after are the gravity ratios on each side of the change
	before, after float64
	// makeChange makes the low gravity start or end at the given time
	makeChange func(e *RoomEffects, at time.Time)
}{
	{name: "start", before: 1, after: constants.LowGravityRatio, makeChange: func(e *RoomEffects, at time.Time) { e.startLowGravity(at) }},
	{name: "end", before: constants.LowGravityRatio, after: 1, makeChange: func(e *RoomEffects, at time.Time) { e.startLowGravity(at.Add(-lowGravityDuration)) }},
}

func TestLowGravity_EndsMidTick(t *testing.T) {
	t.Parallel()
	const half = 0.01 // seconds, from the last move to the change and from there to now
	for _, change := range gravityChanges {
		// Each part of the move goes by the velocity at its start, so the fall over the
		// second part shows the gravity of the first
		for _, mover := range []struct {
			name    string
			gravity float64
			// setUp starts the mover at the player's place and returns a function that
			// returns where the mover is at now, and its vertical velocity there
			setUp func(t *testing.T, player *PlayerGameObject) func(now time.Time) (y, dy float64)
		}{
			{name: "player", gravity: playerGravityPxPerSec2, setUp: func(t *testing.T, player *PlayerGameObject) func(time.Time) (float64, float64) {
				return func(now time.Time) (float64, float64) {
					m := player.moveTo(now, nil)
					return m.y, m.dy
				}
			}},
			{name: "arrow", gravity: arrowGravityPxPerSec2, setUp: func(t *testing.T, player *PlayerGameObject) func(time.Time) (float64, float64) {
				arrow := NewArrowGameObject("arrow", player, 200, 100, 0.5, player.wrapPosition, player.clock)
				return func(now time.Time) (float64, float64) {
					_, y, _, dy, err := GetExtrapolatedPosition(arrow, now, arrow.roomEffects)
					if err != nil {
						t.Fatal(err)
					}
					return y, dy
				}
			}},
			{name: "bouncy arrow", gravity: arrowGravityPxPerSec2, setUp: func(t *testing.T, player *PlayerGameObject) func(time.Time) (float64, float64) {
				arrow := NewArrowGameObject("arrow", player, 200, 100, 0.5, player.wrapPosition, player.clock)
				arrow.SetState(constants.StateKind, constants.ItemKindBouncy)
				return func(now time.Time) (float64, float64) {
					flight := arrow.flyBouncy(now, nil)
					if len(flight.legs) != 2 {
						t.Errorf("%d legs, want 2, one on each side of the change", len(flight.legs))
					}
					return flight.y, flight.dy
				}
			}},
		} {
			t.Run(change.name+", "+mover.name, func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, 5, 100, 100)
				effects := NewRoomEffects()
				player.SetRoomEffects(effects)
				move := mover.setUp(t, player)
				step := time.Duration(half * float64(time.Second))
				change.makeChange(effects, clock.Now().Add(step))
				clock.Advance(2 * step)

				y, dy := move(clock.Now())

				assertNear(t, "dy", dy, mover.gravity*(change.before+change.after)*half)
				assertNear(t, "y", y, 100+mover.gravity*change.before*half*half)
			})
		}
	}
}

func TestRoomEffects_GravityPhases(t *testing.T) {
	t.Parallel()
	base := time.UnixMilli(1_000_000)
	at := func(sec float64) time.Time { return base.Add(time.Duration(sec * float64(time.Second))) }
	low := constants.LowGravityRatio
	tests := []struct {
		name     string
		effects  *RoomEffects
		from, to float64
		want     []gravityPhase
	}{
		{name: "no room", from: 0, to: 1, want: []gravityPhase{{1, 1}}},
		{name: "none started", effects: NewRoomEffects(), from: 0, to: 1, want: []gravityPhase{{1, 1}}},
		{name: "before", effects: lowFrom(at(2)), from: 0, to: 1, want: []gravityPhase{{1, 1}}},
		{name: "up to the start", effects: lowFrom(at(2)), from: 1, to: 2, want: []gravityPhase{{1, 1}}},
		{name: "from the start", effects: lowFrom(at(2)), from: 2, to: 3, want: []gravityPhase{{1, low}}},
		{name: "across the start", effects: lowFrom(at(2)), from: 1.5, to: 3, want: []gravityPhase{{0.5, 1}, {1, low}}},
		{name: "across the end", effects: lowFrom(at(2)), from: 9.5, to: 10.5, want: []gravityPhase{{0.5, low}, {0.5, 1}}},
		{name: "across both", effects: lowFrom(at(2)), from: 1, to: 11, want: []gravityPhase{{1, 1}, {8, low}, {1, 1}}},
		{name: "from the end", effects: lowFrom(at(2)), from: 10, to: 11, want: []gravityPhase{{1, 1}}},
		{name: "no time", effects: lowFrom(at(2)), from: 2, to: 2, want: []gravityPhase{{0, low}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := tt.effects.gravityPhases(at(tt.from), at(tt.to))
			if len(got) != len(tt.want) {
				t.Fatalf("phases %v, want %v", got, tt.want)
			}
			for i := range got {
				assertNear(t, "seconds", got[i].seconds, tt.want[i].seconds)
				assertNear(t, "ratio", got[i].ratio, tt.want[i].ratio)
			}
		})
	}
}

// lowFrom returns room effects with a low gravity that starts at start.
func lowFrom(start time.Time) *RoomEffects {
	effects := NewRoomEffects()
	effects.startLowGravity(start)
	return effects
}

func TestRoomEffects_Active(t *testing.T) {
	t.Parallel()
	start := time.UnixMilli(1_000_000)
	end := float64(start.Add(lowGravityDuration).UnixMilli())
	effects := lowFrom(start)
	for _, tt := range []struct {
		name string
		at   time.Time
		want map[string]float64
	}{
		{name: "before", at: start.Add(-time.Millisecond)},
		{name: "at the start", at: start, want: map[string]float64{constants.ItemKindLowGravity: end}},
		{name: "before the end", at: start.Add(lowGravityDuration - time.Millisecond), want: map[string]float64{constants.ItemKindLowGravity: end}},
		{name: "at the end", at: start.Add(lowGravityDuration)},
	} {
		got := effects.Active(tt.at)
		if len(got) != len(tt.want) || got[constants.ItemKindLowGravity] != tt.want[constants.ItemKindLowGravity] {
			t.Errorf("%s: active %v, want %v", tt.name, got, tt.want)
		}
	}
	if got := (*RoomEffects)(nil).Active(start); got != nil {
		t.Errorf("no room: active %v, want none", got)
	}
}

func TestRoomEffects_SecondStart_RestartsTheTime(t *testing.T) {
	t.Parallel()
	start := time.UnixMilli(1_000_000)
	effects := lowFrom(start)
	again := start.Add(5 * time.Second)
	effects.startLowGravity(again)

	if got := effects.gravityPhases(start.Add(-time.Second), again.Add(9*time.Second)); len(got) != 3 ||
		got[0].seconds != 1 || got[1].seconds != 13 || got[2].seconds != 1 {
		t.Errorf("phases %v, want 1 s normal, 13 s low, then 1 s normal", got)
	}
}

func TestRoomEffects_Clear_EndsTheLowGravity(t *testing.T) {
	t.Parallel()
	start := time.UnixMilli(1_000_000)
	effects := lowFrom(start)
	effects.Clear()

	if got := effects.gravityPhases(start, start.Add(time.Second)); len(got) != 1 || got[0].ratio != 1 {
		t.Errorf("phases %v, want normal gravity", got)
	}
	if got := effects.Active(start); got != nil {
		t.Errorf("active %v, want none", got)
	}
}

func TestStompPath_SpeedSlack_FollowsRoomGravity(t *testing.T) {
	t.Parallel()
	const tick = 20 * time.Millisecond
	// Half of what the normal gravity adds to the speed in a tick
	normalPart := playerGravityPxPerSec2 * tick.Seconds() / 2
	tests := []struct {
		name string
		// lowFrom is when the low gravity starts, relative to the start of the path; nil for none
		lowFrom *time.Duration
		want    float64
	}{
		{name: "normal gravity", want: stompSpeedSlopPxPerSec + normalPart},
		{name: "low gravity", lowFrom: new(-time.Second), want: stompSpeedSlopPxPerSec + constants.LowGravityRatio*normalPart},
		{name: "starts in the middle", lowFrom: new(tick / 2), want: stompSpeedSlopPxPerSec + (1+constants.LowGravityRatio)/2*normalPart},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, 5, 100, 100)
			player.SetRoomEffects(NewRoomEffects())
			from := clock.Now()
			if tt.lowFrom != nil {
				player.roomEffects.startLowGravity(from.Add(*tt.lowFrom))
			}
			path := &stompPath{player: player, from: stompCheckpoint{at: from}, to: stompCheckpoint{at: from.Add(tick)}}

			assertNear(t, "slack", path.speedSlack(), tt.want)
		})
	}
}

// A bouncy arrow that bounces off a wall and then crosses a change of the gravity in the
// same tick keeps the rest of the phase after the bounce, and moves on to the next phase at
// the change.
func TestFlyBouncy_BounceBeforeGravityChange_KeepsRestOfPhase(t *testing.T) {
	t.Parallel()
	const g = arrowGravityPxPerSec2
	// It flies right at 500 px/s from x = 500 and meets the wall at x = 580 after 0.12 s; the
	// gravity changes at 0.16 s, and the tick ends at 0.2 s
	const toWall, toChange, tick = 0.12, 0.16, 0.2
	for _, change := range gravityChanges {
		t.Run(change.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			arrow := bouncyArrowAt(t, clock, 500, 300, 500, 0)
			arrow.roomEffects = NewRoomEffects()
			change.makeChange(arrow.roomEffects, clock.Now().Add(time.Duration(toChange*float64(time.Second))))
			clock.Advance(time.Duration(tick * float64(time.Second)))

			flight := arrow.flyBouncy(clock.Now(), testBox(580, 380))

			// At the wall it keeps 90% of its speed; then it falls for the rest of the first
			// phase, and for the second phase with the other gravity
			dyAtWall := g * change.before * toWall * constants.BouncyArrowSpeedRatio
			dyAtChange := dyAtWall + g*change.before*(toChange-toWall)
			wantDy := dyAtChange + g*change.after*(tick-toChange)
			wantY := 300 + dyAtWall*(toChange-toWall) + dyAtChange*(tick-toChange)
			if len(flight.legs) != 3 || flight.bounces != 1 || flight.landed {
				t.Errorf("%d legs, %d bounces, landed %v; want 3 legs (to the wall, to the change, after it), 1 bounce, flying",
					len(flight.legs), flight.bounces, flight.landed)
			}
			assertNear(t, "dy", flight.dy, wantDy)
			assertNear(t, "y", flight.y, wantY)
		})
	}
}

func TestLowGravity_WithFeatherBoots_Multiplies(t *testing.T) {
	t.Parallel()
	const low, slow = constants.LowGravityRatio, constants.FeatherBootsFallGravityRatio
	const ms = time.Millisecond
	// Each case moves the player for 30 ms from a vertical velocity of startDy
	for _, tt := range []struct {
		name              string
		startDy           float64
		lowEnds, bootsEnd time.Duration // from the start of the move
		// wantRatio is the part of the normal gravity that acts over the whole move
		wantRatio float64
	}{
		{name: "moving down", lowEnds: time.Second, bootsEnd: time.Second, wantRatio: low * slow},
		{name: "moving up", startDy: -300, lowEnds: time.Second, bootsEnd: time.Second, wantRatio: low},
		{name: "the boots end first", lowEnds: 20 * ms, bootsEnd: 10 * ms, wantRatio: (low*slow + low + 1) / 3},
		{name: "the low gravity ends first", lowEnds: 10 * ms, bootsEnd: 20 * ms, wantRatio: (low*slow + slow + 1) / 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			clock.Advance(time.Minute)
			player := newTestPlayer(t, clock, 5, 100, 100)
			player.SetState(constants.StateDy, tt.startDy)
			start := clock.Now()
			player.SetRoomEffects(lowFrom(start.Add(tt.lowEnds - lowGravityDuration)))
			player.startTimedEffect(constants.ItemKindFeatherBoots, tt.bootsEnd, start)

			m := player.moveTo(start.Add(30*ms), nil)

			assertNear(t, "dy", m.dy, tt.startDy+playerGravityPxPerSec2*0.03*tt.wantRatio)
		})
	}
}

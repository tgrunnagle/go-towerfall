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

func TestLowGravity_EndsMidTick(t *testing.T) {
	t.Parallel()
	const low = constants.LowGravityRatio
	const half = 0.01 // seconds, from the last move to the change and from there to now
	for _, change := range []struct {
		name string
		// before and after are the gravity ratios on each side of the change
		before, after float64
		// start makes the change at the given time
		start func(e *RoomEffects, at time.Time)
	}{
		{name: "start", before: 1, after: low, start: func(e *RoomEffects, at time.Time) { e.startLowGravity(at) }},
		{name: "end", before: low, after: 1, start: func(e *RoomEffects, at time.Time) { e.startLowGravity(at.Add(-lowGravityDuration)) }},
	} {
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
				change.start(effects, clock.Now().Add(step))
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

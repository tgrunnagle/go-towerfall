package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

func playerValue(t *testing.T, player *PlayerGameObject, key string) float64 {
	t.Helper()
	value, ok := player.GetStateValue(key)
	if !ok {
		t.Fatalf("player has no %q state", key)
	}
	return value.(float64)
}

func pressKey(player *PlayerGameObject, key string, roomObjects []GameObject) {
	player.Handle(NewGameEvent("room-1", EventPlayerKeyInput, map[string]interface{}{
		"playerId": player.GetID(),
		"key":      key,
		"isDown":   true,
	}, 1, nil), roomObjects)
}

func TestPlayerTick_HitsCornerDiagonally_StaysOutside(t *testing.T) {
	t.Parallel()
	for _, dy := range []float64{-300, -200, 200, 300} {
		clock := simclock.NewManualClock()
		// Aim the player's center near the block's left corners
		player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 455, 210-math.Copysign(50, dy))
		player.SetState(constants.StateDx, 300.0)
		player.SetState(constants.StateDy, dy)
		block := NewBlockGameObject("block", rectPoints(500, 200, 520, 220))
		for range 30 {
			clock.Advance(20 * time.Millisecond)
			player.Handle(tickEvent(), []GameObject{player, block})
			x, y := playerValue(t, player, constants.StateX), playerValue(t, player, constants.StateY)
			if overlapsAny(x, y, solidPolygons([]GameObject{block})) {
				t.Fatalf("dy %v: player at (%v, %v) overlaps the block", dy, x, y)
			}
		}
	}
}

func TestPlayerKeyInput_BetweenTicksAtWall_StaysOutside(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 479, 200)
	player.SetState(constants.StateDx, 300.0)
	wall := NewBlockGameObject("wall", rectPoints(500, 0, 520, 400))
	clock.Advance(15 * time.Millisecond)
	pressKey(player, "W", []GameObject{player, wall})
	if x := playerValue(t, player, constants.StateX); math.Abs(x-480) > 1e-6 {
		t.Errorf("x = %v, want 480 (flush with the wall)", x)
	}
}

func TestPlayerTick_LongTick_DoesNotSkipThroughWall(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 200)
	player.SetState(constants.StateDx, 300.0)
	wall := NewBlockGameObject("wall", rectPoints(500, 0, 520, 400))
	clock.Advance(time.Second)
	player.Handle(tickEvent(), []GameObject{player, wall})
	if x := playerValue(t, player, constants.StateX); math.Abs(x-480) > 1e-6 {
		t.Errorf("x = %v, want 480 (flush with the wall)", x)
	}
}

func TestPlayerTick_StartsInsideWall_IsPushedOut(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 505, 200)
	wall := NewBlockGameObject("wall", rectPoints(500, 0, 520, 400))
	clock.Advance(20 * time.Millisecond)
	player.Handle(tickEvent(), []GameObject{player, wall})
	if x := playerValue(t, player, constants.StateX); math.Abs(x-480) > 1e-6 {
		t.Errorf("x = %v, want 480 (pushed out of the near side)", x)
	}
}

func TestPlayerTick_RestingOnGround_IsStillAndCanJumpTwice(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		x    float64
	}{
		{name: "middle of a block", x: 300},
		{name: "seam between blocks", x: 400},
		{name: "edge of the platform", x: 510},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.x, 250)
			objects := []GameObject{
				player,
				NewBlockGameObject("a", rectPoints(200, 300, 400, 320)),
				NewBlockGameObject("b", rectPoints(400, 300, 500, 320)),
			}
			for range 50 {
				clock.Advance(20 * time.Millisecond)
				player.Handle(tickEvent(), objects)
			}
			restY := playerValue(t, player, constants.StateY)
			clock.Advance(20 * time.Millisecond)
			result := player.Handle(tickEvent(), objects)
			if result.StateChanged || len(result.RaisedEvents) != 0 {
				t.Errorf("resting tick: changed = %v with %d events, want no change and none", result.StateChanged, len(result.RaisedEvents))
			}
			if x := playerValue(t, player, constants.StateX); x != tt.x {
				t.Errorf("x = %v, want %v (keeps its footing)", x, tt.x)
			}

			// Two jumps, even at one instant, use up the jump count; a third is refused
			for range 3 {
				pressKey(player, "W", objects)
			}
			if count, _ := player.GetStateValue(constants.StateJumpCount); count != constants.PlayerMaxJumps {
				t.Errorf("jump count = %v, want %v", count, constants.PlayerMaxJumps)
			}
			clock.Advance(20 * time.Millisecond)
			player.Handle(tickEvent(), objects)
			if y := playerValue(t, player, constants.StateY); y >= restY {
				t.Errorf("y = %v after jumping, want above %v", y, restY)
			}
		})
	}
}

func TestPlayerTick_WrapOntoBlock_IsBlocked(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		block []*geo.Point
		wantX float64
	}{
		{name: "free landing wraps", block: rectPoints(700, 500, 840, 540), wantX: 840},
		{name: "blocked landing stays", block: rectPoints(700, 0, 900, 540), wantX: -39},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, -39, 200)
			player.wrapPosition = func(x, y float64) (float64, float64) {
				if x < -40 {
					return 840, y
				}
				return x, y
			}
			player.SetState(constants.StateDx, -300.0)
			block := NewBlockGameObject("block", tt.block)
			clock.Advance(20 * time.Millisecond)
			player.Handle(tickEvent(), []GameObject{player, block})
			if x := playerValue(t, player, constants.StateX); x != tt.wantX {
				t.Errorf("x = %v, want %v", x, tt.wantX)
			}
		})
	}
}

func TestNearestBoundaryPoint_InsideAndOutside(t *testing.T) {
	t.Parallel()
	polygon := geo.NewPolygon(rectPoints(0, 0, 100, 40))
	tests := []struct{ x, y, wantX, wantY float64 }{
		{50, -10, 50, 0},
		{110, 50, 100, 40},
		{50, 35, 50, 40},
	}
	for _, tt := range tests {
		if got := polygon.NearestBoundaryPoint(geo.NewPoint(tt.x, tt.y)); got.X != tt.wantX || got.Y != tt.wantY {
			t.Errorf("nearest to (%v, %v) = (%v, %v), want (%v, %v)", tt.x, tt.y, got.X, got.Y, tt.wantX, tt.wantY)
		}
	}
}

// Clients extrapolate from the last state they were sent, and a resting player's
// ticks send none, so a state read between ticks must not show the player falling.
func TestPlayerGetState_RestingBetweenTicks_IsNotFalling(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 250)
	objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(200, 300, 400, 320))}
	tickFor(player, clock, objects, time.Second)

	restY := playerValue(t, player, constants.StateY)
	clock.Advance(15 * time.Millisecond)
	state := player.GetState()
	if dy := stateFloat(t, state, constants.StateDy); dy != 0 {
		t.Errorf("resting: dy = %v, want 0", dy)
	}
	if y := stateFloat(t, state, constants.StateY); y != restY {
		t.Errorf("resting: y = %v, want %v", y, restY)
	}

	// Off the ground, gravity shows between ticks again
	pressKey(player, "W", objects)
	clock.Advance(10 * time.Millisecond)
	jumpDy := -constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
	if dy := stateFloat(t, player.GetState(), constants.StateDy); dy <= jumpDy || dy >= 0 {
		t.Errorf("jumping: dy = %v, want between %v and 0", dy, jumpDy)
	}
	player.Reset(300, 100)
	clock.Advance(10 * time.Millisecond)
	if dy := stateFloat(t, player.GetState(), constants.StateDy); dy <= 0 {
		t.Errorf("reset in the air: dy = %v, want > 0", dy)
	}
}

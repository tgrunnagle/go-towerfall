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

func sendKey(player *PlayerGameObject, key string, isDown bool, roomObjects []GameObject) *GameObjectHandleEventResult {
	return player.Handle(NewGameEvent("room-1", EventPlayerKeyInput, map[string]interface{}{
		"playerId": player.GetID(),
		"key":      key,
		"isDown":   isDown,
	}, 1, nil), roomObjects)
}

func pressKey(player *PlayerGameObject, key string, roomObjects []GameObject) *GameObjectHandleEventResult {
	return sendKey(player, key, true, roomObjects)
}

func releaseKey(player *PlayerGameObject, key string, roomObjects []GameObject) *GameObjectHandleEventResult {
	return sendKey(player, key, false, roomObjects)
}

func assertNear(t *testing.T, what string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-6 {
		t.Errorf("%s = %v, want %v", what, got, want)
	}
}

// assertOneCollisionAt checks that result raised one collision event, at (x, y).
func assertOneCollisionAt(t *testing.T, result *GameObjectHandleEventResult, x, y float64) {
	t.Helper()
	var collisions []*GameEvent
	for _, event := range result.RaisedEvents {
		if event.EventType == EventObjectCollision {
			collisions = append(collisions, event)
		}
	}
	if len(collisions) != 1 {
		t.Fatalf("got %d collision events, want 1", len(collisions))
	}
	assertNear(t, "collision x", collisions[0].Data["x"].(float64), x)
	assertNear(t, "collision y", collisions[0].Data["y"].(float64), y)
}

func TestPlayerTick_HitsCornerDiagonally_SlidesPast(t *testing.T) {
	t.Parallel()
	// The block spans (500, 200) to (520, 220). A steep path ends up flush with its
	// left side and continues along it; a shallow one clears the block to the right.
	tests := []struct {
		startY, dy float64
		past       func(x, y float64) bool
		want       string
	}{
		{startY: 270, dy: -400, past: func(x, y float64) bool { return math.Abs(x-480) < 1 && y < 180 }, want: "x about 480, y < 180"},
		{startY: 255, dy: -250, past: func(x, _ float64) bool { return x > 540 }, want: "x > 540"},
		{startY: 160, dy: 200, past: func(x, _ float64) bool { return x > 540 }, want: "x > 540"},
		{startY: 160, dy: 300, past: func(x, y float64) bool { return math.Abs(x-480) < 1 && y > 240 }, want: "x about 480, y > 240"},
	}
	for _, tt := range tests {
		dy := tt.dy
		clock := simclock.NewManualClock()
		// Aim the player's center near the block's left corners
		player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 455, tt.startY)
		player.SetState(constants.StateDx, 300.0)
		player.SetState(constants.StateDy, dy)
		block := NewBlockGameObject("block", rectPoints(500, 200, 520, 220))
		for range 30 {
			clock.Advance(20 * time.Millisecond)
			player.Handle(tickEvent(), []GameObject{player, block})
			x, y := playerValue(t, player, constants.StateX), playerValue(t, player, constants.StateY)
			if overlapsAny(x, y, constants.PlayerRadius, solidPolygons([]GameObject{block})) {
				t.Fatalf("dy %v: player at (%v, %v) overlaps the block", dy, x, y)
			}
		}
		x, y := playerValue(t, player, constants.StateX), playerValue(t, player, constants.StateY)
		if !tt.past(x, y) {
			t.Errorf("dy %v: player ended at (%v, %v), want %s", dy, x, y, tt.want)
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
	result := pressKey(player, "W", []GameObject{player, wall})
	assertOneCollisionAt(t, result, 500, 200)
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
	result := player.Handle(tickEvent(), []GameObject{player, wall})
	assertOneCollisionAt(t, result, 500, 200)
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
			if !result.StateChanged {
				t.Error("resting tick reported no change, want one on every tick (live bots act on updates)")
			}
			if len(result.RaisedEvents) != 0 {
				t.Errorf("resting tick raised %d events, want none", len(result.RaisedEvents))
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

func TestPlayerJump_HeightAndAirtime(t *testing.T) {
	t.Parallel()
	const tick = 20 * time.Millisecond
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 280)
	objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(200, 300, 400, 320))}
	tickFor(player, clock, objects, tick)
	groundY := playerValue(t, player, constants.StateY)

	pressKey(player, "W", objects)
	var height float64
	var airtime time.Duration
	for landed := false; !landed; {
		if airtime > 3*time.Second {
			t.Fatalf("player has not landed after %v", airtime)
		}
		tickFor(player, clock, objects, tick)
		airtime += tick
		height = math.Max(height, groundY-playerValue(t, player, constants.StateY))
		count, _ := player.GetStateValue(constants.StateJumpCount)
		landed = count == 0
	}
	if height < 195 || height > 210 {
		t.Errorf("jump height = %v px, want 195 to 210", height)
	}
	if airtime < 1400*time.Millisecond || airtime > 1600*time.Millisecond {
		t.Errorf("airtime = %v, want 1.4s to 1.6s", airtime)
	}
	if y := playerValue(t, player, constants.StateY); math.Abs(y-groundY) > 1e-3 {
		t.Errorf("landed at y = %v, want %v", y, groundY)
	}
}

func TestPlayerTick_LandsAfterDoubleJump_CanJumpAgain(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 280)
	objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(200, 300, 400, 320))}
	pressKey(player, "W", objects)
	pressKey(player, "W", objects)
	if count, _ := player.GetStateValue(constants.StateJumpCount); count != constants.PlayerMaxJumps {
		t.Fatalf("jump count in the air = %v, want %v", count, constants.PlayerMaxJumps)
	}

	tickFor(player, clock, objects, 3*time.Second)
	if count, _ := player.GetStateValue(constants.StateJumpCount); count != 0 {
		t.Errorf("jump count after landing = %v, want 0", count)
	}
	pressKey(player, "W", objects)
	if dy := playerValue(t, player, constants.StateDy); dy >= 0 {
		t.Errorf("dy after jumping again = %v, want < 0", dy)
	}
}

func TestPlayerKeyInput_LandedSinceLastTick_CanJump(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 278)
	player.SetState(constants.StateDy, 300.0)
	player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
	floor := NewBlockGameObject("floor", rectPoints(200, 300, 400, 320))

	clock.Advance(15 * time.Millisecond) // it lands after 7 ms
	pressKey(player, "W", []GameObject{player, floor})
	if dy := playerValue(t, player, constants.StateDy); dy >= 0 {
		t.Errorf("dy = %v, want < 0 (jumped)", dy)
	}
	if count, _ := player.GetStateValue(constants.StateJumpCount); count != 1 {
		t.Errorf("jump count = %v, want 1", count)
	}
}

func TestPlayerTick_Wrap_BlockedOnlyByDeepOverlap(t *testing.T) {
	t.Parallel()
	const gravityDy = 14.0 // the dy one 20 ms tick of gravity adds
	type motion struct{ x, y, dx, dy float64 }
	tests := []struct {
		name  string
		block []*geo.Point
		start motion
		want  motion
	}{
		{
			name:  "free landing wraps",
			block: rectPoints(700, 500, 840, 540),
			start: motion{x: -39, y: 200, dx: -300},
			want:  motion{x: 840, y: 200, dx: -300, dy: gravityDy},
		},
		{
			name:  "slight overlap wraps and is pushed clear",
			block: rectPoints(700, 100, 825, 300),
			start: motion{x: -39, y: 200, dx: -300},
			want:  motion{x: 845, y: 200, dx: 0, dy: gravityDy},
		},
		{
			name:  "deep overlap blocks a horizontal wrap",
			block: rectPoints(700, 0, 900, 540),
			start: motion{x: -39, y: 200, dx: -300},
			want:  motion{x: -39, y: 200, dx: 0, dy: gravityDy},
		},
		{
			name:  "deep overlap blocks a vertical wrap",
			block: rectPoints(200, 600, 400, 640),
			start: motion{x: 300, y: -39, dx: 50, dy: -300},
			want:  motion{x: 301, y: -39, dx: 50, dy: 0},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.start.x, tt.start.y)
			player.wrapPosition = func(x, y float64) (float64, float64) {
				if x < -40 {
					x = 840
				}
				if y < -40 {
					y = 640
				}
				return x, y
			}
			player.SetState(constants.StateDx, tt.start.dx)
			player.SetState(constants.StateDy, tt.start.dy)
			block := NewBlockGameObject("block", tt.block)
			clock.Advance(20 * time.Millisecond)
			player.Handle(tickEvent(), []GameObject{player, block})
			assertNear(t, "x", playerValue(t, player, constants.StateX), tt.want.x)
			assertNear(t, "y", playerValue(t, player, constants.StateY), tt.want.y)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.want.dx)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), tt.want.dy)
		})
	}
}

// Clients extrapolate from the last state they were sent, so a state read between
// ticks must not show a resting player falling.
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

// Arrows have a higher cap than players.
func TestPlayerFall_KeepsPlayerCap(t *testing.T) {
	t.Parallel()
	const maxDy = 600.0 // 30 m/s
	const tick = 20 * time.Millisecond
	gravityDy := constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter * tick.Seconds()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
	for i := 1; i <= 100; i++ {
		clock.Advance(tick)
		player.Handle(tickEvent(), []GameObject{player})
		assertNear(t, "dy", playerValue(t, player, constants.StateDy), math.Min(float64(i)*gravityDy, maxDy))
	}
}

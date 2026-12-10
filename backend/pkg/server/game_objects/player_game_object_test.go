package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// newTestPlayer builds a player on clock that always respawns at (spawnX, spawnY)
// and never wraps its position.
func newTestPlayer(t *testing.T, clock Clock, respawnTimeSec float64, spawnX, spawnY float64) *PlayerGameObject {
	t.Helper()
	return NewPlayerGameObjectWithRespawnTime(
		"player-1",
		"Player 1",
		"token-1",
		func() (float64, float64) { return spawnX, spawnY },
		func(x, y float64) (float64, float64) { return x, y },
		respawnTimeSec,
		clock,
	)
}

func tickEvent() *GameEvent {
	return NewGameEvent("room-1", EventGameTick, nil, 1, nil)
}

func clickEvent(playerID string, isDown bool, x, y float64) *GameEvent {
	return NewGameEvent("room-1", EventPlayerClickInput, map[string]interface{}{
		"playerId": playerID,
		"isDown":   isDown,
		"button":   0,
		"x":        x,
		"y":        y,
	}, 1, nil)
}

func stateFloat(t *testing.T, state map[string]interface{}, key string) float64 {
	t.Helper()
	value, ok := state[key].(float64)
	if !ok {
		t.Fatalf("state[%q] = %v (%T), want float64", key, state[key], state[key])
	}
	return value
}

func TestPlayerGetState_ManualClockNotAdvanced_PositionUnchanged(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
	player.SetState(constants.StateDx, 300.0)
	player.SetState(constants.StateDy, -200.0)

	first := player.GetState()
	time.Sleep(50 * time.Millisecond)
	second := player.GetState()

	for _, key := range []string{constants.StateX, constants.StateY, constants.StateDx, constants.StateDy} {
		if a, b := stateFloat(t, first, key), stateFloat(t, second, key); a != b {
			t.Errorf("%s changed with real time alone: %v then %v", key, a, b)
		}
	}
}

func TestPlayerTick_ManualClockAdvanced_MovesByVelocityTimesElapsed(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		dx      float64
		advance time.Duration
		wantDx  float64
	}{
		{name: "300 px/s for 1 s", dx: 300, advance: time.Second, wantDx: 300},
		{name: "-300 px/s for 1 s", dx: -300, advance: time.Second, wantDx: -300},
		{name: "300 px/s for 20 ms", dx: 300, advance: 20 * time.Millisecond, wantDx: 6},
		{name: "300 px/s with no advance", dx: 300, advance: 0, wantDx: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
			player.SetState(constants.StateDx, tt.dx)
			startX := stateFloat(t, player.GetState(), constants.StateX)

			clock.Advance(tt.advance)
			player.Handle(tickEvent(), []GameObject{player})

			gotX, _ := player.GetStateValue(constants.StateX)
			if moved := gotX.(float64) - startX; math.Abs(moved-tt.wantDx) > 1e-9 {
				t.Errorf("player moved %v px along x, want %v", moved, tt.wantDx)
			}
		})
	}
}

func TestPlayerClick_ManualClockChargeOneSecond_HalfPower(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	roomObjects := []GameObject{player}

	// Press, hold for 1 s of sim time, release, aiming horizontally to the right.
	player.Handle(clickEvent(player.GetID(), true, 600, 400), roomObjects)
	if shts, _ := player.GetStateValue(constants.StateShootingStartTime); shts.(float64) != 0 {
		t.Errorf("shooting start time = %v, want 0 sim milliseconds", shts)
	}
	clock.Advance(time.Second)
	result := player.Handle(clickEvent(player.GetID(), false, 600, 400), roomObjects)

	if len(result.RaisedEvents) != 1 || result.RaisedEvents[0].EventType != EventObjectCreated {
		t.Fatalf("release raised %v, want one %s event", result.RaisedEvents, EventObjectCreated)
	}
	arrow, ok := result.RaisedEvents[0].Data["object"].(*ArrowGameObject)
	if !ok {
		t.Fatalf("created object is %T, want *ArrowGameObject", result.RaisedEvents[0].Data["object"])
	}

	dx, _ := arrow.GetStateValue(constants.StateDx)
	dy, _ := arrow.GetStateValue(constants.StateDy)
	speed := math.Hypot(dx.(float64), dy.(float64))
	if math.Abs(speed-632) > 1 {
		t.Errorf("arrow speed at creation = %v px/s, want 632 (+/-1)", speed)
	}
	// Invert E = 0.5*m*v^2 = powerRatio*maxPower to recover the power ratio.
	speedMps := speed / constants.PxPerMeter
	powerRatio := 0.5 * constants.ArrowMassKg * speedMps * speedMps / constants.ArrowMaxPowerNewton
	if math.Abs(powerRatio-0.5) > 1e-9 {
		t.Errorf("power ratio = %v, want 0.5", powerRatio)
	}

	// The first tick caps each axis at the maximum velocity, as before.
	clock.Advance(20 * time.Millisecond)
	arrow.Handle(tickEvent(), []GameObject{arrow})
	cappedDx, _ := arrow.GetStateValue(constants.StateDx)
	if maxV := constants.MaxVelocityMetersPerSec * constants.PxPerMeter; cappedDx.(float64) != maxV {
		t.Errorf("arrow dx after first tick = %v, want %v", cappedDx, maxV)
	}
}

func rectPoints(x0, y0, x1, y1 float64) []*geo.Point {
	return []*geo.Point{geo.NewPoint(x0, y0), geo.NewPoint(x1, y0), geo.NewPoint(x1, y1), geo.NewPoint(x0, y1)}
}

func TestPlayerTick_WalkIntoWall_StopsAtWall(t *testing.T) {
	t.Parallel()

	const playerY = 200.0
	tests := []struct {
		name   string
		wall   []*geo.Point
		startX float64
		dx     float64
	}{
		{name: "right, tall wall", wall: rectPoints(500, 0, 520, 400), startX: 450, dx: 300},
		{name: "left, tall wall", wall: rectPoints(280, 0, 300, 400), startX: 350, dx: -300},
		{name: "right, wide merged wall", wall: rectPoints(500, 0, 580, 400), startX: 450, dx: 300},
		{name: "left, wide merged wall", wall: rectPoints(220, 0, 300, 400), startX: 350, dx: -300},
		{name: "left, block touching upper half", wall: rectPoints(280, 170, 300, 195), startX: 350, dx: -300},
		{name: "left, block touching lower half", wall: rectPoints(280, 205, 300, 230), startX: 350, dx: -300},
		{name: "right, block touching upper half", wall: rectPoints(500, 170, 520, 195), startX: 450, dx: 300},
		{name: "right, block touching lower half", wall: rectPoints(500, 205, 520, 230), startX: 450, dx: 300},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.startX, playerY)
			wall := NewBlockGameObject("wall", tt.wall)
			wallLeft, wallRight := tt.wall[0].X, tt.wall[1].X

			const tick = 20 * time.Millisecond
			for range 50 {
				player.SetState(constants.StateDx, tt.dx)
				player.SetState(constants.StateDy, 0.0)
				clock.Advance(tick)
				player.Handle(tickEvent(), []GameObject{player, wall})
			}

			// The player stops within one tick of travel short of touching the
			// wall: it has moved, and it has not sunk into the wall.
			step := math.Abs(tt.dx) * tick.Seconds()
			gotX, _ := player.GetStateValue(constants.StateX)
			x := gotX.(float64)
			if tt.dx > 0 {
				touching := wallLeft - constants.PlayerRadius
				if x < touching-step || x > touching {
					t.Errorf("x = %v, want in [%v, %v] (stopped against the wall's left side)", x, touching-step, touching)
				}
			} else {
				touching := wallRight + constants.PlayerRadius
				if x < touching || x > touching+step {
					t.Errorf("x = %v, want in [%v, %v] (stopped against the wall's right side)", x, touching, touching+step)
				}
			}
		})
	}
}

func TestPlayerTick_JumpIntoCeiling_StopsBelowCeiling(t *testing.T) {
	t.Parallel()

	// A wide block above the player; its bottom is y=150.
	const startX, startY, dy = 300.0, 200.0, -300.0
	const ceilingBottom = 150.0
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, startX, startY)
	ceiling := NewBlockGameObject("ceiling", rectPoints(200, 100, 400, ceilingBottom))

	const tick = 20 * time.Millisecond
	for range 50 {
		player.SetState(constants.StateDx, 0.0)
		player.SetState(constants.StateDy, dy)
		clock.Advance(tick)
		player.Handle(tickEvent(), []GameObject{player, ceiling})
	}

	step := math.Abs(dy) * tick.Seconds()
	touching := ceilingBottom + constants.PlayerRadius
	gotY, _ := player.GetStateValue(constants.StateY)
	if y := gotY.(float64); y < touching || y > touching+step {
		t.Errorf("y = %v, want in [%v, %v] (stopped below the ceiling)", y, touching, touching+step)
	}
	gotDy, _ := player.GetStateValue(constants.StateDy)
	if gotDy.(float64) != 0 {
		t.Errorf("dy = %v, want 0 (stopped by the ceiling)", gotDy)
	}
}

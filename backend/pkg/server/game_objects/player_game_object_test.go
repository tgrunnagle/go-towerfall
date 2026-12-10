package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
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
			player.Handle(tickEvent(), map[string]GameObject{player.GetID(): player})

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
	roomObjects := map[string]GameObject{player.GetID(): player}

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
	arrow.Handle(tickEvent(), map[string]GameObject{arrow.GetID(): arrow})
	cappedDx, _ := arrow.GetStateValue(constants.StateDx)
	if maxV := constants.MaxVelocityMetersPerSec * constants.PxPerMeter; cappedDx.(float64) != maxV {
		t.Errorf("arrow dx after first tick = %v, want %v", cappedDx, maxV)
	}
}

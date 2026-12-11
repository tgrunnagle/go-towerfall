package game_objects

import (
	"math"
	"reflect"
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

// Shot charge, cancel, break and cooldown

// shotTargetX and shotTargetY are an in-room point to aim and click at.
const shotTargetX, shotTargetY = 600.0, 400.0

func rightClickEvent(playerID string, isDown bool) *GameEvent {
	return NewGameEvent("room-1", EventPlayerClickInput, map[string]interface{}{
		"playerId": playerID,
		"isDown":   isDown,
		"button":   2,
		"x":        shotTargetX,
		"y":        shotTargetY,
	}, 1, nil)
}

func pressShot(player *PlayerGameObject, roomObjects []GameObject) *GameObjectHandleEventResult {
	return player.Handle(clickEvent(player.GetID(), true, shotTargetX, shotTargetY), roomObjects)
}

func releaseShot(player *PlayerGameObject, roomObjects []GameObject) *GameObjectHandleEventResult {
	return player.Handle(clickEvent(player.GetID(), false, shotTargetX, shotTargetY), roomObjects)
}

func isShooting(t *testing.T, player *PlayerGameObject) bool {
	t.Helper()
	shooting, ok := player.GetStateValue(constants.StateShooting)
	if !ok {
		t.Fatal("player has no shooting state")
	}
	return shooting.(bool)
}

func arrowCount(t *testing.T, player *PlayerGameObject) int {
	t.Helper()
	count, ok := player.GetStateValue(constants.StateArrowCount)
	if !ok {
		t.Fatal("player has no arrow count state")
	}
	return count.(int)
}

func shotCooldownUntil(t *testing.T, player *PlayerGameObject) float64 {
	t.Helper()
	until, ok := player.GetStateValue(constants.StateShotCooldownUntil)
	if !ok {
		t.Fatalf("player has no %q state", constants.StateShotCooldownUntil)
	}
	value, ok := until.(float64)
	if !ok {
		t.Fatalf("%q = %v (%T), want float64", constants.StateShotCooldownUntil, until, until)
	}
	return value
}

func nowMs(clock Clock) float64 {
	return float64(clock.Now().UnixMilli())
}

// raisedArrow reports whether result raised the creation of an arrow.
func raisedArrow(result *GameObjectHandleEventResult) bool {
	for _, event := range result.RaisedEvents {
		if event.EventType == EventObjectCreated && event.Data["type"] == constants.ObjectTypeArrow {
			return true
		}
	}
	return false
}

// tickFor advances clock in 20 ms ticks, handling each on player, until d has
// passed. It reports whether any tick raised an arrow.
func tickFor(player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject, d time.Duration) bool {
	const tick = 20 * time.Millisecond
	sawArrow := false
	for elapsed := time.Duration(0); elapsed < d; {
		step := min(tick, d-elapsed)
		clock.Advance(step)
		elapsed += step
		if raisedArrow(player.Handle(tickEvent(), roomObjects)) {
			sawArrow = true
		}
	}
	return sawArrow
}

func TestPlayerGameObject_InitialAndReset_NoCooldown(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		setup func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject
	}{
		{name: "new player on a fresh clock", setup: func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject {
			return newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
		}},
		{name: "new player on an advanced clock", setup: func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject {
			clock.Advance(1234 * time.Millisecond)
			return newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
		}},
		{name: "reset player with a cooldown in the future", setup: func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject {
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			clock.Advance(500 * time.Millisecond)
			player.SetState(constants.StateShotCooldownUntil, nowMs(clock)+1000)
			player.Reset()
			return player
		}},
		{name: "reset player mid-charge", setup: func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject {
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			pressShot(player, []GameObject{player})
			clock.Advance(1500 * time.Millisecond)
			player.Reset()
			return player
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := tt.setup(t, clock)

			if got, want := shotCooldownUntil(t, player), nowMs(clock); got != want {
				t.Errorf("shcd = %v, want the clock's reading %v", got, want)
			}
			if isShooting(t, player) {
				t.Fatal("player is shooting before any press")
			}
			if result := pressShot(player, []GameObject{player}); !result.StateChanged {
				t.Error("press did not report a state change")
			}
			if !isShooting(t, player) {
				t.Error("press right after creation or reset was dropped, want a charge to start")
			}
		})
	}
}

func TestPlayerGameObject_RightClick_CancelsWithoutCost(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		hold time.Duration
	}{
		{name: "right after the press", hold: 0},
		{name: "half charged", hold: time.Second},
		{name: "fully charged", hold: 2 * time.Second},
		{name: "just before the break", hold: 2999 * time.Millisecond},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			arrowsBefore, cooldownBefore := arrowCount(t, player), shotCooldownUntil(t, player)

			pressShot(player, roomObjects)
			sawArrow := tickFor(player, clock, roomObjects, tt.hold)
			if !isShooting(t, player) {
				t.Fatalf("player stopped shooting after a %v hold, before the cancel", tt.hold)
			}

			result := player.Handle(rightClickEvent(player.GetID(), true), roomObjects)
			if !result.StateChanged {
				t.Error("cancel did not report a state change")
			}
			if sawArrow || raisedArrow(result) {
				t.Error("an arrow was created, want none")
			}
			if isShooting(t, player) {
				t.Error("player still shooting after a right-click")
			}
			if got := arrowCount(t, player); got != arrowsBefore {
				t.Errorf("arrow count = %d, want %d (unchanged)", got, arrowsBefore)
			}
			if got := shotCooldownUntil(t, player); got != cooldownBefore {
				t.Errorf("shcd = %v, want %v (unchanged: a cancel starts no cooldown)", got, cooldownBefore)
			}

			// A press on the next tick starts a new charge.
			tickFor(player, clock, roomObjects, 20*time.Millisecond)
			pressShot(player, roomObjects)
			if !isShooting(t, player) {
				t.Error("press on the tick after a cancel was dropped, want a new charge")
			}
		})
	}
}

func TestPlayerGameObject_DeathWhileCharging_ClearsCharge(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		respawnTimeSec float64
	}{
		{name: "respawn after 5 s", respawnTimeSec: 5.0},
		{name: "instant respawn", respawnTimeSec: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, tt.respawnTimeSec, testSpawnX, testSpawnY)
			roomObjects := []GameObject{player}
			arrowsBefore, cooldownBefore := arrowCount(t, player), shotCooldownUntil(t, player)

			pressShot(player, roomObjects)
			tickFor(player, clock, roomObjects, 1500*time.Millisecond)
			killTestPlayer(t, player)

			if isShooting(t, player) {
				t.Error("player still shooting right after death")
			}
			// Tick through the respawn and well past when the held shot would have broken.
			if tickFor(player, clock, roomObjects, 6*time.Second) {
				t.Error("an arrow was created while dead or after respawn, want none")
			}
			if isDead(t, player) {
				t.Fatal("player still dead 6 s after death")
			}
			if isShooting(t, player) {
				t.Error("player shooting after respawn, want the charge gone")
			}
			if got := shotCooldownUntil(t, player); got != cooldownBefore {
				t.Errorf("shcd = %v, want %v (unchanged: no break or cooldown)", got, cooldownBefore)
			}
			if got := arrowCount(t, player); got != arrowsBefore {
				t.Errorf("arrow count = %d, want %d (unchanged)", got, arrowsBefore)
			}
		})
	}
}

func TestPlayerGameObject_RightClickIdle_NoChange(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		isDown bool
	}{
		{name: "right press", isDown: true},
		{name: "right release", isDown: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			clock.Advance(100 * time.Millisecond)
			before := player.BaseGameObject.GetState()

			result := player.Handle(rightClickEvent(player.GetID(), tt.isDown), roomObjects)
			if result.StateChanged || len(result.RaisedEvents) != 0 {
				t.Errorf("right-click while idle returned changed=%v events=%v, want no change", result.StateChanged, result.RaisedEvents)
			}
			if after := player.BaseGameObject.GetState(); !reflect.DeepEqual(before, after) {
				t.Errorf("state changed from %v to %v", before, after)
			}
		})
	}
}

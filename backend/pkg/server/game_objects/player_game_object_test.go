package game_objects

import (
	"encoding/json"
	"math"
	"reflect"
	"slices"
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

func TestPlayerClick_ChargeTime_SetsLaunchSpeed(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		hold      time.Duration
		wantSpeed float64 // px/s
	}{
		{name: "released at the press time", hold: 0, wantSpeed: 300},
		{name: "100 ms", hold: 100 * time.Millisecond, wantSpeed: 362.5},
		{name: "half charge", hold: 400 * time.Millisecond, wantSpeed: 550},
		{name: "just before full charge", hold: 799 * time.Millisecond, wantSpeed: 799.375},
		{name: "full charge", hold: 800 * time.Millisecond, wantSpeed: 800},
		{name: "over-charged", hold: 1300 * time.Millisecond, wantSpeed: 800},
		{name: "just before the break", hold: 1799 * time.Millisecond, wantSpeed: 800},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}

			// Press, hold on the sim clock, release, aiming horizontally to the right.
			player.Handle(clickEvent(player.GetID(), true, 600, 400), roomObjects)
			if shts, _ := player.GetStateValue(constants.StateShootingStartTime); shts.(float64) != 0 {
				t.Errorf("shooting start time = %v, want 0 sim milliseconds", shts)
			}
			clock.Advance(tt.hold)
			arrow := shotArrow(t, player.Handle(clickEvent(player.GetID(), false, 600, 400), roomObjects))

			assertNear(t, "dx", arrowValue(t, arrow, constants.StateDx), tt.wantSpeed)
			assertNear(t, "dy", arrowValue(t, arrow, constants.StateDy), 0)
		})
	}
}

// shotArrow returns the arrow whose creation is the only event result raised.
func shotArrow(t *testing.T, result *GameObjectHandleEventResult) *ArrowGameObject {
	t.Helper()
	if len(result.RaisedEvents) != 1 || !raisedArrow(result) {
		t.Fatalf("release raised %v, want one arrow creation", result.RaisedEvents)
	}
	return result.RaisedEvents[0].Data["object"].(*ArrowGameObject)
}

func arrowValue(t *testing.T, arrow *ArrowGameObject, key string) float64 {
	t.Helper()
	value, exists := arrow.GetStateValue(key)
	if !exists {
		t.Fatalf("arrow has no %q state", key)
	}
	return value.(float64)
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

			// The player stops flush with the wall. Where the block ends above or
			// below the player's center, the round player touches its corner, a
			// little closer than its face.
			offY := math.Max(0, math.Max(tt.wall[0].Y-playerY, playerY-tt.wall[2].Y))
			reach := math.Sqrt(constants.PlayerRadius*constants.PlayerRadius - offY*offY)
			gotX, _ := player.GetStateValue(constants.StateX)
			x := gotX.(float64)
			if tt.dx > 0 {
				if want := wallLeft - reach; math.Abs(x-want) > 1e-6 {
					t.Errorf("x = %v, want %v (flush with the wall's left side)", x, want)
				}
			} else {
				if want := wallRight + reach; math.Abs(x-want) > 1e-6 {
					t.Errorf("x = %v, want %v (flush with the wall's right side)", x, want)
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
			player.Reset(400, 400)
			return player
		}},
		{name: "reset player mid-charge", setup: func(t *testing.T, clock *simclock.ManualClock) *PlayerGameObject {
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			pressShot(player, []GameObject{player})
			clock.Advance(400 * time.Millisecond)
			player.Reset(400, 400)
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
		{name: "half charged", hold: 400 * time.Millisecond},
		{name: "fully charged", hold: 800 * time.Millisecond},
		{name: "just before the break", hold: 1799 * time.Millisecond},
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

// The button that canceled a shot is often released only after the next one started.
func TestPlayerGameObject_RightRelease_KeepsShot(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	roomObjects := []GameObject{player}
	pressShot(player, roomObjects)
	player.Handle(rightClickEvent(player.GetID(), true), roomObjects)
	pressShot(player, roomObjects)

	result := player.Handle(rightClickEvent(player.GetID(), false), roomObjects)
	if result.StateChanged || len(result.RaisedEvents) != 0 {
		t.Errorf("right release returned changed=%v events=%v, want no change", result.StateChanged, result.RaisedEvents)
	}
	if !isShooting(t, player) {
		t.Error("the right release ended the shot")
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

func TestPlayerGameObject_RightReleaseIdle_NoChange(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	clock.Advance(100 * time.Millisecond)
	before := player.BaseGameObject.GetState()

	result := player.Handle(rightClickEvent(player.GetID(), false), []GameObject{player})
	if result.StateChanged || len(result.RaisedEvents) != 0 {
		t.Errorf("right release while idle returned changed=%v events=%v, want no change", result.StateChanged, result.RaisedEvents)
	}
	if after := player.BaseGameObject.GetState(); !reflect.DeepEqual(before, after) {
		t.Errorf("state changed from %v to %v", before, after)
	}
	if isCatching(t, player) {
		t.Error("the release opened a catch window")
	}
}

// advanceTo moves clock forward to ms milliseconds of sim time.
func advanceTo(t *testing.T, clock *simclock.ManualClock, ms int64) {
	t.Helper()
	now := clock.Now().UnixMilli()
	if ms < now {
		t.Fatalf("cannot move the clock back from %d ms to %d ms", now, ms)
	}
	clock.Advance(time.Duration(ms-now) * time.Millisecond)
}

// breakHeldShot presses and holds a shot on 20 ms ticks until it breaks, and
// returns the sim time of the breaking tick in milliseconds.
func breakHeldShot(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject) int64 {
	t.Helper()
	pressShot(player, roomObjects)
	if !isShooting(t, player) {
		t.Fatal("setup: press did not start a charge")
	}
	for range 200 {
		clock.Advance(20 * time.Millisecond)
		player.Handle(tickEvent(), roomObjects)
		if !isShooting(t, player) {
			return clock.Now().UnixMilli()
		}
	}
	t.Fatal("setup: held shot never broke")
	return 0
}

func TestPlayerGameObject_HeldPastBreak_BreaksAndStartsCooldown(t *testing.T) {
	t.Parallel()

	every := func(from, to, step int64) []int64 {
		var ticks []int64
		for ms := from; ms <= to; ms += step {
			ticks = append(ticks, ms)
		}
		return ticks
	}

	tests := []struct {
		name      string
		pressAtMs int64
		ticksMs   []int64 // sim times of the ticks, in ms; a tick at pressAt+1799 is added
		breakAtMs int64   // sim time of the first tick at or after pressAt+1800
	}{
		{name: "20 ms ticks, press on a tick", pressAtMs: 0, ticksMs: every(20, 1900, 20), breakAtMs: 1800},
		{name: "20 ms ticks, press between ticks", pressAtMs: 7, ticksMs: every(20, 1900, 20), breakAtMs: 1820},
		{name: "7 ms ticks", pressAtMs: 0, ticksMs: every(7, 1900, 7), breakAtMs: 1806},
		{name: "tick at 1799 ms then 1800 ms", pressAtMs: 0, ticksMs: []int64{1800}, breakAtMs: 1800},
		{name: "stalled ticks, first after 1800 ms at 2300 ms", pressAtMs: 1000, ticksMs: []int64{3300}, breakAtMs: 3300},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			arrowsBefore := arrowCount(t, player)

			advanceTo(t, clock, tt.pressAtMs)
			pressShot(player, roomObjects)
			if !isShooting(t, player) {
				t.Fatal("press did not start a charge")
			}

			ticks := append([]int64{tt.pressAtMs + 1799}, tt.ticksMs...)
			slices.Sort(ticks)
			ticks = slices.Compact(ticks)
			broke := false
			for _, ms := range ticks {
				advanceTo(t, clock, ms)
				result := player.Handle(tickEvent(), roomObjects)
				if raisedArrow(result) {
					t.Fatalf("tick at %d ms created an arrow, want none", ms)
				}
				if ms < tt.breakAtMs {
					if !isShooting(t, player) {
						t.Fatalf("stopped shooting at %d ms (%d ms after the press), want still shooting until %d ms", ms, ms-tt.pressAtMs, tt.breakAtMs)
					}
					continue
				}
				if isShooting(t, player) {
					t.Fatalf("still shooting at %d ms (%d ms after the press), want broken", ms, ms-tt.pressAtMs)
				}
				if got, want := shotCooldownUntil(t, player), float64(ms+1000); got != want {
					t.Errorf("shcd = %v, want %v (break tick time + 1000 ms)", got, want)
				}
				if got := arrowCount(t, player); got != arrowsBefore {
					t.Errorf("arrow count = %d, want %d (unchanged)", got, arrowsBefore)
				}
				broke = true
				break
			}
			if !broke {
				t.Fatal("no tick reached the break")
			}
		})
	}
}

func TestPlayerGameObject_ReleaseBeforeBreak_FiresFullPower(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		hold time.Duration
	}{
		{name: "at full charge", hold: 800 * time.Millisecond},
		{name: "half a second past full charge", hold: 1300 * time.Millisecond},
		{name: "on the last tick before the break", hold: 1780 * time.Millisecond},
		{name: "just before the break", hold: 1799 * time.Millisecond},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			arrowsBefore := arrowCount(t, player)

			pressShot(player, roomObjects)
			if tickFor(player, clock, roomObjects, tt.hold) {
				t.Fatal("a tick during the hold created an arrow")
			}
			releaseAtMs := nowMs(clock)
			arrow := shotArrow(t, releaseShot(player, roomObjects))

			speed := math.Hypot(arrowValue(t, arrow, constants.StateDx), arrowValue(t, arrow, constants.StateDy))
			assertNear(t, "arrow speed", speed, constants.ArrowMaxLaunchSpeedMetersPerSec*constants.PxPerMeter)
			if isShooting(t, player) {
				t.Error("player still shooting after the release")
			}
			if got := arrowCount(t, player); got != arrowsBefore-1 {
				t.Errorf("arrow count = %d, want %d", got, arrowsBefore-1)
			}
			if got, want := shotCooldownUntil(t, player), releaseAtMs+500; got != want {
				t.Errorf("shcd = %v, want %v (release time + 500 ms)", got, want)
			}
		})
	}
}

func TestPlayerGameObject_Release_StartsShotCooldown(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		hold time.Duration
	}{
		{name: "at the press time", hold: 0},
		{name: "one 80 ms step after the press", hold: 80 * time.Millisecond},
		{name: "half charged", hold: 400 * time.Millisecond},
		{name: "at full charge", hold: 800 * time.Millisecond},
		{name: "just before the break", hold: 1799 * time.Millisecond},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			arrowsBefore := arrowCount(t, player)

			pressShot(player, roomObjects)
			if tickFor(player, clock, roomObjects, tt.hold) {
				t.Fatal("a tick during the hold created an arrow")
			}
			releaseAtMs := nowMs(clock)
			result := releaseShot(player, roomObjects)

			shotArrow(t, result)
			if !result.StateChanged {
				t.Error("release did not report a state change")
			}
			if got := arrowCount(t, player); got != arrowsBefore-1 {
				t.Errorf("arrow count = %d, want %d", got, arrowsBefore-1)
			}
			if got, want := shotCooldownUntil(t, player), releaseAtMs+500; got != want {
				t.Errorf("shcd = %v, want %v (release time + 500 ms)", got, want)
			}
		})
	}
}

func TestPlayerGameObject_ReleaseWithNoArrows_StartsNoCooldown(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	roomObjects := []GameObject{player}
	cooldownBefore := shotCooldownUntil(t, player)

	pressShot(player, roomObjects)
	tickFor(player, clock, roomObjects, 400*time.Millisecond)
	// The arrows are gone before the release
	player.SetState(constants.StateArrowCount, 0)
	result := releaseShot(player, roomObjects)

	if raisedArrow(result) {
		t.Error("a release with no arrows fired one")
	}
	if isShooting(t, player) {
		t.Error("player still shooting after the release")
	}
	if got := shotCooldownUntil(t, player); got != cooldownBefore {
		t.Errorf("shcd = %v, want %v (unchanged: nothing fired)", got, cooldownBefore)
	}
}

func TestPlayerGameObject_PressAfterRelease_DroppedUntilCooldownEnds(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		afterRelease time.Duration
		wantShooting bool
	}{
		{name: "right after the release", afterRelease: 0, wantShooting: false},
		{name: "80 ms after the release", afterRelease: 80 * time.Millisecond, wantShooting: false},
		{name: "499 ms after the release", afterRelease: 499 * time.Millisecond, wantShooting: false},
		{name: "500 ms after the release", afterRelease: 500 * time.Millisecond, wantShooting: true},
		{name: "640 ms after the release", afterRelease: 640 * time.Millisecond, wantShooting: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}

			pressShot(player, roomObjects)
			tickFor(player, clock, roomObjects, 80*time.Millisecond)
			shotArrow(t, releaseShot(player, roomObjects))
			arrowsAfterShot := arrowCount(t, player)

			tickFor(player, clock, roomObjects, tt.afterRelease)
			result := pressShot(player, roomObjects)

			if got := isShooting(t, player); got != tt.wantShooting {
				t.Errorf("shooting after a press %v after the release = %v, want %v", tt.afterRelease, got, tt.wantShooting)
			}
			if result.StateChanged != tt.wantShooting {
				t.Errorf("press reported state changed = %v, want %v", result.StateChanged, tt.wantShooting)
			}
			if got := arrowCount(t, player); got != arrowsAfterShot {
				t.Errorf("arrow count = %d, want %d (a press spends none)", got, arrowsAfterShot)
			}
		})
	}
}

func TestPlayerGameObject_PressDuringCooldown_Dropped(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		afterBreak   time.Duration
		wantShooting bool
	}{
		{name: "right after the break", afterBreak: 0, wantShooting: false},
		{name: "500 ms after the break", afterBreak: 500 * time.Millisecond, wantShooting: false},
		{name: "999 ms after the break", afterBreak: 999 * time.Millisecond, wantShooting: false},
		{name: "1000 ms after the break", afterBreak: time.Second, wantShooting: true},
		{name: "1500 ms after the break", afterBreak: 1500 * time.Millisecond, wantShooting: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			breakAtMs := breakHeldShot(t, player, clock, roomObjects)

			tickFor(player, clock, roomObjects, tt.afterBreak)
			if got := clock.Now().UnixMilli() - breakAtMs; got != tt.afterBreak.Milliseconds() {
				t.Fatalf("setup: press at %d ms after the break, want %d", got, tt.afterBreak.Milliseconds())
			}
			result := pressShot(player, roomObjects)

			if got := isShooting(t, player); got != tt.wantShooting {
				t.Errorf("shooting after a press %v after the break = %v, want %v", tt.afterBreak, got, tt.wantShooting)
			}
			if result.StateChanged != tt.wantShooting {
				t.Errorf("press reported state changed = %v, want %v", result.StateChanged, tt.wantShooting)
			}
		})
	}
}

// pinInPlace stops player and marks its location as updated now, so that a tick
// at the clock's current time moves nothing and changes nothing through physics.
func pinInPlace(player *PlayerGameObject, clock Clock) {
	player.SetState(constants.StateDx, 0.0)
	player.SetState(constants.StateDy, 0.0)
	player.SetState(constants.StateLastLocUpdateTime, clock.Now())
}

func TestPlayerGameObject_Break_ReportsStateChange(t *testing.T) {
	t.Parallel()

	// Under gravity every tick of a live player reports a change, so the player is
	// pinned in place before each tick: a tick then reports a change only on
	// account of the shot.
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	roomObjects := []GameObject{player}

	pinInPlace(player, clock)
	if result := player.Handle(tickEvent(), roomObjects); result.StateChanged {
		t.Fatal("setup: a tick of a pinned, idle player reported a state change")
	}

	pressAtMs := clock.Now().UnixMilli()
	pressShot(player, roomObjects)
	for range 200 {
		clock.Advance(20 * time.Millisecond)
		pinInPlace(player, clock)
		result := player.Handle(tickEvent(), roomObjects)
		heldMs := clock.Now().UnixMilli() - pressAtMs
		if heldMs < 1800 {
			if result.StateChanged {
				t.Fatalf("tick %d ms into the hold reported a state change, want none before the break", heldMs)
			}
			continue
		}
		if isShooting(t, player) {
			t.Fatalf("still shooting %d ms into the hold", heldMs)
		}
		if !result.StateChanged {
			t.Error("the breaking tick did not report a state change")
		}
		// The tick after the break, during the cooldown, reports no change.
		clock.Advance(20 * time.Millisecond)
		pinInPlace(player, clock)
		if result := player.Handle(tickEvent(), roomObjects); result.StateChanged {
			t.Error("a tick during the cooldown reported a state change")
		}
		return
	}
	t.Fatal("held shot never broke")
}

func TestPlayerGameObject_RightClickDuringCooldown_OnlyStartsCatch(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		startCooldown func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject)
	}{
		{name: "cooldown a break started", startCooldown: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject) {
			breakHeldShot(t, player, clock, roomObjects)
		}},
		{name: "cooldown a release started", startCooldown: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject) {
			pressShot(player, roomObjects)
			tickFor(player, clock, roomObjects, 400*time.Millisecond)
			shotArrow(t, releaseShot(player, roomObjects))
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := []GameObject{player}
			tt.startCooldown(t, player, clock, roomObjects)
			clock.Advance(300 * time.Millisecond)
			cooldownBefore := shotCooldownUntil(t, player)
			if nowMs(clock) >= cooldownBefore {
				t.Fatal("setup: no shot cooldown is active")
			}

			result := player.Handle(rightClickEvent(player.GetID(), true), roomObjects)
			if !result.StateChanged || !isCatching(t, player) {
				t.Errorf("right-click during a shot cooldown: changed=%v catching=%v, want both", result.StateChanged, isCatching(t, player))
			}
			if got := shotCooldownUntil(t, player); got != cooldownBefore {
				t.Errorf("shcd = %v, want %v (unchanged)", got, cooldownBefore)
			}
		})
	}
}

func TestPlayerTick_KilledWithArrows_DropsOneAtRest(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	victim := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	killer := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	arrow := NewArrowGameObject("killing-arrow", killer, 600, 400, 1, func(x, y float64) (float64, float64) { return x, y }, clock)

	result := victim.Handle(tickEvent(), []GameObject{victim, arrow})

	if !isDead(t, victim) {
		t.Fatal("setup: the arrow did not kill the player")
	}
	var dropped *ArrowGameObject
	for _, event := range result.RaisedEvents {
		if event.EventType == EventObjectCreated {
			dropped = event.Data["object"].(*ArrowGameObject)
		}
	}
	if dropped == nil {
		t.Fatal("a player killed with arrows dropped none")
	}
	for key, want := range map[string]float64{
		constants.StateX: 400, constants.StateY: 400, constants.StateDx: 0, constants.StateDy: 0,
	} {
		if got := arrowValue(t, dropped, key); got != want {
			t.Errorf("dropped arrow %s = %v, want %v", key, got, want)
		}
	}
	if grounded, _ := dropped.GetStateValue(constants.StateArrowGrounded); !grounded.(bool) {
		t.Error("dropped arrow is flying, want it grounded")
	}
	if _, err := json.Marshal(dropped.GetState()); err != nil {
		t.Errorf("dropped arrow state does not encode as JSON: %v", err)
	}
}

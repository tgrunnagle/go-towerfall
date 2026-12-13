package game_objects

import (
	"fmt"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

const dashPxPerSec = constants.PlayerDashSpeedMetersPerSec * constants.PxPerMeter

// isDashing reports the state key clients see.
func isDashing(t *testing.T, player *PlayerGameObject) bool {
	t.Helper()
	dashing, ok := player.GetState()[constants.StateDashing].(bool)
	if !ok {
		t.Fatalf("state has no boolean %q", constants.StateDashing)
	}
	return dashing
}

func setAim(player *PlayerGameObject, direction float64) {
	player.Handle(NewGameEvent("room-1", EventPlayerDirection, map[string]interface{}{
		"playerId": player.GetID(), "direction": direction,
	}, 1, nil), []GameObject{player})
}

// ticksUntil advances clock by d, handling a tick each time another full tick has
// passed. The time after the last full tick passes without one.
func ticksUntil(player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject, tick, d time.Duration) {
	for ; d >= tick; d -= tick {
		clock.Advance(tick)
		player.Handle(tickEvent(), roomObjects)
	}
	clock.Advance(d)
}

func TestPlayerDash_EachDirection_TravelsFixedDistance(t *testing.T) {
	t.Parallel()
	diagonal := 90 / math.Sqrt2
	tests := []struct {
		name         string
		keys         []string
		wantX, wantY float64
	}{
		{name: "right", keys: []string{"D"}, wantX: 90},
		{name: "left", keys: []string{"A"}, wantX: -90},
		{name: "up", keys: []string{"W"}, wantY: -90},
		{name: "down", keys: []string{"S"}, wantY: 90},
		{name: "up right", keys: []string{"D", "W"}, wantX: diagonal, wantY: -diagonal},
		{name: "up left", keys: []string{"W", "A"}, wantX: -diagonal, wantY: -diagonal},
		{name: "down right", keys: []string{"S", "D"}, wantX: diagonal, wantY: diagonal},
		{name: "down left", keys: []string{"A", "S"}, wantX: -diagonal, wantY: diagonal},
		{name: "last of A and D", keys: []string{"A", "D"}, wantX: 90},
	}
	for _, tt := range tests {
		for _, tick := range []time.Duration{10 * time.Millisecond, 20 * time.Millisecond, 100 * time.Millisecond} {
			t.Run(fmt.Sprintf("%s/%v", tt.name, tick), func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
				objects := []GameObject{player}
				for _, key := range tt.keys {
					pressKey(player, key, objects)
				}
				pressKey(player, "SPACE", objects)
				if !isDashing(t, player) {
					t.Fatal("not dashing after the press")
				}

				ticksUntil(player, clock, objects, tick, dashDuration)
				state := player.GetState()
				if gotX := stateFloat(t, state, constants.StateX) - 400; math.Abs(gotX-tt.wantX) > 0.01 {
					t.Errorf("moved %v px to the right, want %v", gotX, tt.wantX)
				}
				if gotY := stateFloat(t, state, constants.StateY) - 400; math.Abs(gotY-tt.wantY) > 0.01 {
					t.Errorf("moved %v px down, want %v", gotY, tt.wantY)
				}
				if state[constants.StateDashing] != false {
					t.Error("still dashing at the end time")
				}
			})
		}
	}
}

func TestPlayerDash_NoHeldDirection_FollowsAim(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		keys []string
		aim  float64
	}{
		{name: "no key, aim right", aim: 0},
		{name: "no key, aim down", aim: math.Pi / 2},
		{name: "no key, aim up", aim: -math.Pi / 2},
		{name: "no key, aim in between", aim: 2.5},
		{name: "W and S cancel out", keys: []string{"W", "S"}, aim: 0.3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			objects := []GameObject{player}
			for _, key := range tt.keys {
				pressKey(player, key, objects)
			}
			player.SetState(constants.StateJumpCount, 0)
			setAim(player, tt.aim)
			pressKey(player, "SPACE", objects)
			tickFor(player, clock, objects, dashDuration)
			assertNear(t, "distance to the right", playerValue(t, player, constants.StateX)-400, 90*math.Cos(tt.aim))
			assertNear(t, "distance down", playerValue(t, player, constants.StateY)-400, 90*math.Sin(tt.aim))
		})
	}
}

func TestPlayerDash_End_SetsVelocity(t *testing.T) {
	t.Parallel()
	const half = dashPxPerSec / 2
	diagonalHalf := half / math.Sqrt2
	wall := NewBlockGameObject("wall", rectPoints(450, 0, 470, 800))       // touched at x=430
	ceiling := NewBlockGameObject("ceiling", rectPoints(0, 330, 800, 350)) // touched at y=370
	tests := []struct {
		name string
		keys []string
		// released are keys let go during the dash
		released       []string
		jumpCount      int // before the dash
		blocks         []GameObject
		wantDuration   time.Duration // 0 means the full dash
		wantDx, wantDy float64
	}{
		{name: "uncommitted, D held", keys: []string{"D"}, wantDx: walkPxPerSec},
		{name: "uncommitted, D held up the diagonal", keys: []string{"D", "W"}, wantDx: walkPxPerSec, wantDy: -diagonalHalf},
		{name: "uncommitted, nothing held any more", keys: []string{"D", "S"}, released: []string{"D"}, wantDy: diagonalHalf},
		{name: "uncommitted, A held since", keys: []string{"A", "D"}, released: []string{"D"}, wantDx: -walkPxPerSec},
		{name: "committed", keys: []string{"D"}, jumpCount: 1, wantDx: half},
		{name: "committed, D released", keys: []string{"D", "W"}, released: []string{"D"}, jumpCount: 1, wantDx: diagonalHalf, wantDy: -diagonalHalf},
		{name: "committed, wall stops one axis", keys: []string{"D", "W"}, jumpCount: 1, blocks: []GameObject{wall}, wantDy: -diagonalHalf},
		{name: "committed, ceiling stops one axis", keys: []string{"D", "W"}, jumpCount: 1, blocks: []GameObject{ceiling}, wantDx: diagonalHalf},
		// 30 px on each axis at 424 px/s take 71 ms, so the fourth tick stops it
		{name: "committed, corner stops both axes", keys: []string{"D", "W"}, jumpCount: 1, blocks: []GameObject{wall, ceiling}, wantDuration: 80 * time.Millisecond},
		// 30 px at 600 px/s take 50 ms
		{name: "committed, wall stops the only axis", keys: []string{"D"}, jumpCount: 1, blocks: []GameObject{wall}, wantDuration: 50 * time.Millisecond},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			const tick = 10 * time.Millisecond
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			objects := append([]GameObject{player}, tt.blocks...)
			for _, key := range tt.keys {
				pressKey(player, key, objects)
			}
			player.SetState(constants.StateJumpCount, tt.jumpCount)
			pressKey(player, "SPACE", objects)
			clock.Advance(tick)
			player.Handle(tickEvent(), objects)
			for _, key := range tt.released {
				releaseKey(player, key, objects)
			}

			elapsed := tick
			for ; isDashing(t, player); elapsed += tick {
				clock.Advance(tick)
				player.Handle(tickEvent(), objects)
			}
			want := tt.wantDuration
			if want == 0 {
				want = dashDuration
			}
			if elapsed != want {
				t.Errorf("dash ended after %v, want %v", elapsed, want)
			}
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), tt.wantDy)
		})
	}
}

// A dash that surfaces stop inside a tick ends there, and the player falls for the rest
// of the tick.
func TestPlayerDash_StoppedInsideTick_FallsForTheRest(t *testing.T) {
	t.Parallel()
	const tick = 100 * time.Millisecond
	const gravity = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	wall := NewBlockGameObject("wall", rectPoints(450, 0, 470, 800))       // touched at x=430
	ceiling := NewBlockGameObject("ceiling", rectPoints(0, 330, 800, 350)) // touched at y=370
	tests := []struct {
		name         string
		keys         []string
		blocks       []GameObject
		wantX, wantY float64
		// contact is when the surfaces stop the dash, known to within one movement step
		contact, step time.Duration
	}{
		{name: "level into a wall", keys: []string{"D"}, blocks: []GameObject{wall}, wantX: 430, wantY: 400, contact: 50 * time.Millisecond},
		// With no key held it goes along the aim, which points straight up at first
		{name: "up into a ceiling along the aim", blocks: []GameObject{ceiling}, wantX: 400, wantY: 370, contact: 50 * time.Millisecond},
		// 42.4 px on the diagonal at 600 px/s, in steps of 10 px
		{name: "into a corner", keys: []string{"D", "W"}, blocks: []GameObject{wall, ceiling}, wantX: 430, wantY: 370, contact: 70710 * time.Microsecond, step: 16667 * time.Microsecond},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			objects := append([]GameObject{player}, tt.blocks...)
			for _, key := range tt.keys {
				pressKey(player, key, objects)
			}
			player.SetState(constants.StateJumpCount, 1)
			pressKey(player, "SPACE", objects)
			clock.Advance(tick)
			player.Handle(tickEvent(), objects)

			if isDashing(t, player) {
				t.Error("still dashing after the surfaces stopped it")
			}
			assertNear(t, "x", playerValue(t, player, constants.StateX), tt.wantX)
			assertNear(t, "y", playerValue(t, player, constants.StateY), tt.wantY)
			most := gravity * (tick - tt.contact).Seconds()
			least := most - gravity*tt.step.Seconds()
			if dy := playerValue(t, player, constants.StateDy); dy < least-1e-6 || dy > most+1e-6 {
				t.Errorf("dy = %v, want %v to %v", dy, least, most)
			}
		})
	}
}

// A block behind the wrap line stops a dash as a wall there would, so the end rule
// applies on that tick.
func TestPlayerDash_BlockedWrap_EndsDash(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, -39, 200)
	player.wrapPosition = func(x, y float64) (float64, float64) {
		if x < -constants.RoomWrapDistancePx {
			x = constants.RoomSizePixelsX + constants.RoomWrapDistancePx
		}
		return x, y
	}
	objects := []GameObject{player, NewBlockGameObject("block", rectPoints(700, 0, 900, 540))}
	pressKey(player, "A", objects)
	pressKey(player, "SPACE", objects)
	tickFor(player, clock, objects, 20*time.Millisecond)

	if player.dashing {
		t.Error("still dashing after the blocked wrap")
	}
	assertNear(t, "x", playerValue(t, player, constants.StateX), -39)
	assertNear(t, "dx", playerValue(t, player, constants.StateDx), -walkPxPerSec)
}

func TestPlayerDash_DuringCooldown_Dropped(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		at        time.Duration
		wantDash  bool
		wantCount int
	}{
		{at: 0, wantCount: 1},
		{at: 100 * time.Millisecond, wantCount: 1}, // still dashing
		{at: 300 * time.Millisecond, wantCount: 1},
		{at: 499 * time.Millisecond, wantCount: 1},
		{at: 500 * time.Millisecond, wantDash: true, wantCount: 2},
	} {
		t.Run(tt.at.String(), func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
			objects := []GameObject{player}
			pressKey(player, "D", objects)
			pressKey(player, "SPACE", objects)
			until := playerValue(t, player, constants.StateDashCooldownUntil)
			if until != 500 {
				t.Errorf("%s = %v after a dash at 0 ms, want 500", constants.StateDashCooldownUntil, until)
			}
			releaseKey(player, "SPACE", objects) // a release does nothing
			ticksUntil(player, clock, objects, 20*time.Millisecond, tt.at)

			before := player.GetState()
			pressKey(player, "SPACE", objects)
			after := player.GetState()
			if count := jumpCount(t, player); count != tt.wantCount {
				t.Errorf("jump count = %d, want %d", count, tt.wantCount)
			}
			if tt.wantDash {
				if after[constants.StateDashing] != true || stateFloat(t, after, constants.StateDx) != dashPxPerSec {
					t.Errorf("state after the press = %v, want a dash to the right", after)
				}
				return
			}
			for _, key := range []string{constants.StateX, constants.StateY, constants.StateDx, constants.StateDy, constants.StateDashing, constants.StateDashCooldownUntil} {
				if before[key] != after[key] {
					t.Errorf("%s changed from %v to %v", key, before[key], after[key])
				}
			}
		})
	}
}

func TestPlayerDash_NoAirMoveLeft_Dropped(t *testing.T) {
	t.Parallel()
	player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 100)
	objects := []GameObject{player}
	for _, key := range []string{"W", "W", "SPACE"} {
		pressKey(player, key, objects)
	}
	if isDashing(t, player) {
		t.Error("dashing with no air move left")
	}
	if until := playerValue(t, player, constants.StateDashCooldownUntil); until != 0 {
		t.Errorf("%s = %v, want 0 (no cooldown for a dropped press)", constants.StateDashCooldownUntil, until)
	}
}

func TestPlayerGetState_AcrossDashEnd_MatchesTick(t *testing.T) {
	t.Parallel()
	const axisSpeed = dashPxPerSec / math.Sqrt2
	const gravity = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	for _, jumpsBefore := range []int{0, 1} {
		for _, at := range []time.Duration{0, 70, 149, 150, 151, 180, 260} {
			at *= time.Millisecond
			t.Run(fmt.Sprintf("%d jumps before/%v", jumpsBefore, at), func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
				objects := []GameObject{player}
				for _, key := range []string{"D", "W"} {
					pressKey(player, key, objects)
				}
				player.SetState(constants.StateJumpCount, jumpsBefore)
				pressKey(player, "SPACE", objects)

				clock.Advance(at)
				read := player.GetState()
				player.Handle(tickEvent(), objects)
				ticked := player.GetState()
				for _, key := range []string{constants.StateX, constants.StateY, constants.StateDx, constants.StateDy} {
					assertNear(t, key, stateFloat(t, read, key), stateFloat(t, ticked, key))
				}

				// Both come from the same code, so check the values against the rules too
				wantDx, wantDy := axisSpeed, -axisSpeed
				dashSec, after := min(at, dashDuration).Seconds(), (at - dashDuration).Seconds()
				wantX, wantY := 400+wantDx*dashSec, 400+wantDy*dashSec
				if at >= dashDuration {
					wantDx, wantDy = walkPxPerSec, -axisSpeed/2
					if jumpsBefore == 1 {
						wantDx = axisSpeed / 2 // committed
					}
					wantX, wantY = wantX+wantDx*after, wantY+wantDy*after
					wantDy += gravity * after
				}
				assertNear(t, "x against the rules", stateFloat(t, read, constants.StateX), wantX)
				assertNear(t, "y against the rules", stateFloat(t, read, constants.StateY), wantY)
				assertNear(t, "dx against the rules", stateFloat(t, read, constants.StateDx), wantDx)
				assertNear(t, "dy against the rules", stateFloat(t, read, constants.StateDy), wantDy)
				if want := at < dashDuration; read[constants.StateDashing] != want || ticked[constants.StateDashing] != want {
					t.Errorf("dashing = %v before the tick and %v after, want %v", read[constants.StateDashing], ticked[constants.StateDashing], want)
				}
			})
		}
	}
}

func TestPlayerDash_AcrossWrapLine_Continues(t *testing.T) {
	t.Parallel()
	const low, high = -constants.RoomWrapDistancePx, constants.RoomSizePixelsX + constants.RoomWrapDistancePx
	wrap := func(v float64) float64 {
		switch {
		case v > high:
			return low
		case v < low:
			return high
		default:
			return v
		}
	}
	tests := []struct {
		key            string
		startX, startY float64
		wantX, wantY   float64
	}{
		// At 12 px a tick the fourth tick crosses, 70 ms before the dash ends: 42 px
		{key: "D", startX: 800, startY: 400, wantX: low + 42, wantY: 400},
		{key: "A", startX: 0, startY: 400, wantX: high - 42, wantY: 400},
		{key: "S", startX: 400, startY: 800, wantX: 400, wantY: low + 42},
		{key: "W", startX: 400, startY: 0, wantX: 400, wantY: high - 42},
	}
	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.startX, tt.startY)
			player.wrapPosition = func(x, y float64) (float64, float64) { return wrap(x), wrap(y) }
			objects := []GameObject{player}
			pressKey(player, tt.key, objects)
			pressKey(player, "SPACE", objects)
			tickFor(player, clock, objects, 80*time.Millisecond)
			if !isDashing(t, player) {
				t.Fatal("the dash ended at the wrap line")
			}
			tickFor(player, clock, objects, 70*time.Millisecond)
			assertNear(t, "x", playerValue(t, player, constants.StateX), tt.wantX)
			assertNear(t, "y", playerValue(t, player, constants.StateY), tt.wantY)
		})
	}
}

// During a dash the keys steer nothing: they count when it ends.
func TestPlayerDash_SteeringKeys_OnlyUpdateHeldKeys(t *testing.T) {
	t.Parallel()
	for _, key := range []string{"A", "D", "S"} {
		t.Run(key, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			objects := []GameObject{player}
			setAim(player, 0)
			pressKey(player, "SPACE", objects)
			clock.Advance(20 * time.Millisecond)
			pressKey(player, key, objects)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), dashPxPerSec)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), 0)
			if count := jumpCount(t, player); count != 1 {
				t.Errorf("jump count = %d, want 1", count)
			}
			releaseKey(player, key, objects)
			assertNear(t, "dx after the release", playerValue(t, player, constants.StateDx), dashPxPerSec)
		})
	}
}

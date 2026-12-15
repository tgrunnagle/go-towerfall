package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

const (
	// The 8 s and the 0.6 are written out, so that the tests check the rules and not the constants
	bootsTime            = 8 * time.Second
	gravityPxPerSec2     = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	slowGravityPxPerSec2 = gravityPxPerSec2 * 0.6
)

// takeBoots puts feather boots at the player's place and ticks with no time passed, so that it
// takes them now.
func takeBoots(t *testing.T, player *PlayerGameObject) {
	t.Helper()
	item := NewItemGameObject("boots", constants.ItemKindFeatherBoots,
		playerValue(t, player, constants.StateX), playerValue(t, player, constants.StateY))
	player.Handle(tickEvent(), []GameObject{player, item})
	if !item.Taken() {
		t.Fatal("the player did not take the boots")
	}
}

// bootsPlayer returns a player in the air that took feather boots at sim time 0, and has been
// put at rest at (400, 300) after that time passed and jumps air moves.
func bootsPlayer(t *testing.T, after time.Duration, jumps int) (*PlayerGameObject, *simclock.ManualClock, []GameObject) {
	t.Helper()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	takeBoots(t, player)
	objects := []GameObject{player}
	tickFor(player, clock, objects, after)
	placeInAir(player, 400, 300, 0, jumps)
	return player, clock, objects
}

func TestFeatherBoots_AirMovesAndFall(t *testing.T) {
	t.Parallel()
	const tick = 20 * time.Millisecond

	for name, tt := range map[string]struct {
		after     time.Duration
		wantMoves int
	}{
		"at once":            {wantMoves: 3},
		"1 ms before 8 s":    {after: bootsTime - time.Millisecond, wantMoves: 3},
		"after exactly 8 s":  {after: bootsTime, wantMoves: 2},
		"long after the 8 s": {after: 3 * bootsTime, wantMoves: 2},
	} {
		t.Run("air moves, "+name, func(t *testing.T) {
			t.Parallel()
			player, _, objects := bootsPlayer(t, tt.after, 0)
			for move := 1; move <= 4; move++ {
				player.SetState(constants.StateDy, 0.0)
				pressKey(player, "W", objects)
				wantDy := -jumpPxPerSec
				if move > tt.wantMoves {
					wantDy = 0
				}
				assertNear(t, "dy after a jump", playerValue(t, player, constants.StateDy), wantDy)
				if count, want := jumpCount(t, player), min(move, tt.wantMoves); count != want {
					t.Errorf("jump count = %d after %d presses, want %d", count, move, want)
				}
				// It steers until it has used the last one
				wantDx := walkPxPerSec
				if move >= tt.wantMoves {
					wantDx = 0
				}
				pressKey(player, "D", objects)
				assertNear(t, "dx with D held", playerValue(t, player, constants.StateDx), wantDx)
				releaseKey(player, "D", objects)
			}
		})
	}

	t.Run("a dash is an air move", func(t *testing.T) {
		t.Parallel()
		player, clock, objects := bootsPlayer(t, 0, 2)
		pressKey(player, "SPACE", objects)
		if !isDashing(t, player) || jumpCount(t, player) != 3 {
			t.Fatalf("dashing = %v with jump count %d, want a third air move", isDashing(t, player), jumpCount(t, player))
		}
		tickFor(player, clock, objects, time.Second)
		pressKey(player, "SPACE", objects)
		if isDashing(t, player) {
			t.Error("a fourth air move")
		}
	})

	for name, tt := range map[string]struct {
		after   time.Duration
		startDy float64
		// wantDy is the speed a tick later
		wantDy float64
	}{
		"from rest":            {wantDy: slowGravityPxPerSec2 * 0.02},
		"moving down":          {startDy: 100, wantDy: 100 + slowGravityPxPerSec2*0.02},
		"moving up":            {startDy: -100, wantDy: -100 + gravityPxPerSec2*0.02},
		"turning in the tick":  {startDy: -7, wantDy: slowGravityPxPerSec2 * 0.01},
		"last tick of the 8 s": {after: bootsTime - tick, wantDy: slowGravityPxPerSec2 * 0.02},
		"after 8 s":            {after: bootsTime, wantDy: gravityPxPerSec2 * 0.02},
	} {
		t.Run("fall, "+name, func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, tt.after, 0)
			player.SetState(constants.StateDy, tt.startDy)
			clock.Advance(tick)
			assertNear(t, "dy between ticks", stateFloat(t, player.GetState(), constants.StateDy), tt.wantDy)
			player.Handle(tickEvent(), objects)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), tt.wantDy)
			assertNear(t, "y", playerValue(t, player, constants.StateY), 300+tt.startDy*0.02)
		})
	}

	t.Run("a jump is as high and falls longer", func(t *testing.T) {
		t.Parallel()
		jump := func(withBoots bool) (height float64, airtime time.Duration) {
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 280)
			objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(200, 300, 400, 320))}
			if withBoots {
				takeBoots(t, player)
			}
			tickFor(player, clock, objects, tick)
			pressKey(player, "W", objects)
			for jumpCount(t, player) != 0 {
				if airtime > 3*time.Second {
					t.Fatalf("player has not landed after %v", airtime)
				}
				tickFor(player, clock, objects, tick)
				airtime += tick
				height = math.Max(height, 280-playerValue(t, player, constants.StateY))
			}
			return height, airtime
		}
		height, airtime := jump(false)
		bootsHeight, bootsAirtime := jump(true)
		assertNear(t, "height of a jump with boots", bootsHeight, height)
		// The half of the time in which it falls is longer by 1/sqrt(0.6)
		if want := airtime.Seconds() / 2 * (1 + 1/math.Sqrt(0.6)); math.Abs(bootsAirtime.Seconds()-want) > 0.05 {
			t.Errorf("airtime with boots = %v, want about %.2f s", bootsAirtime, want)
		}
	})
}

// The boots end 8 ms into a tick of 20 ms.
func TestFeatherBoots_EndsMidTick(t *testing.T) {
	t.Parallel()
	const (
		tick   = 20 * time.Millisecond
		before = 8 * time.Millisecond
		after  = tick - before
	)

	for name, tt := range map[string]struct {
		startDy, wantY, wantDy float64
	}{
		"moving down": {
			startDy: 100,
			wantY:   300 + 100*0.008 + (100+slowGravityPxPerSec2*0.008)*0.012,
			wantDy:  100 + slowGravityPxPerSec2*0.008 + gravityPxPerSec2*0.012,
		},
		"moving up": {
			startDy: -100,
			wantY:   300 - 100*0.008 + (-100+gravityPxPerSec2*0.008)*0.012,
			wantDy:  -100 + gravityPxPerSec2*0.02,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, bootsTime-before, 0)
			player.SetState(constants.StateDy, tt.startDy)
			clock.Advance(tick)
			state := player.GetState()
			assertNear(t, "y between ticks", stateFloat(t, state, constants.StateY), tt.wantY)
			assertNear(t, "dy between ticks", stateFloat(t, state, constants.StateDy), tt.wantDy)
			if effects := state[constants.StateEffects].(map[string]float64); len(effects) != 0 {
				t.Errorf("effects %v between ticks, want none", effects)
			}

			player.Handle(tickEvent(), objects)
			assertNear(t, "y", playerValue(t, player, constants.StateY), tt.wantY)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), tt.wantDy)
			if effects := player.effects(); len(effects) != 0 {
				t.Errorf("effects %v after the tick, want none", effects)
			}
		})
	}

	for name, tt := range map[string]struct {
		jumps      int
		wantSteers bool
	}{
		"1 air move used":  {jumps: 1, wantSteers: true},
		"2 air moves used": {jumps: 2},
		"3 air moves used": {jumps: 3},
	} {
		t.Run(name+", committed until it lands", func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, bootsTime-before, tt.jumps)
			player.SetState(constants.StateDx, 150.0)
			tickFor(player, clock, objects, tick)
			assertNear(t, "dx at the end", playerValue(t, player, constants.StateDx), 150)

			pressKey(player, "A", objects)
			pressKey(player, "W", objects)
			wantDx, wantCount := 150.0, tt.jumps
			if tt.wantSteers {
				wantDx, wantCount = -walkPxPerSec, 2
			}
			assertNear(t, "dx with A held", playerValue(t, player, constants.StateDx), wantDx)
			if count := jumpCount(t, player); count != wantCount {
				t.Errorf("jump count = %d, want %d", count, wantCount)
			}

			player.SetState(constants.StateDy, 0.0)
			tickFor(player, clock, []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 320, 800, 340))}, tick)
			if count := jumpCount(t, player); count != 0 {
				t.Errorf("jump count = %d on the ground, want 0", count)
			}
			assertNear(t, "dx on the ground", playerValue(t, player, constants.StateDx), -walkPxPerSec)
		})
	}

	// The second air move is a dash that ends in the same tick. D is let go, so the end rule
	// keeps half the dash velocity or stops the player. Only a dash that ends after the boots
	// commits it.
	for name, tt := range map[string]struct {
		dashEndsAfter time.Duration // the start of the tick
		wantDx        float64
	}{
		"dash ends before the boots": {dashEndsAfter: before - 2*time.Millisecond},
		"dash ends after the boots":  {dashEndsAfter: before + 2*time.Millisecond, wantDx: dashPxPerSec / 2},
		"dash goes on":               {dashEndsAfter: tick + time.Millisecond, wantDx: dashPxPerSec},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, bootsTime-before-(dashDuration-tt.dashEndsAfter), 1)
			pressKey(player, "D", objects)
			pressKey(player, "SPACE", objects)
			releaseKey(player, "D", objects)
			tickFor(player, clock, objects, dashDuration-tt.dashEndsAfter)
			tickFor(player, clock, objects, tick)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)

			tickFor(player, clock, objects, tick)
			wantDx := tt.wantDx
			if wantDx == dashPxPerSec {
				// The dash has ended since, without boots
				wantDx = dashPxPerSec / 2
			}
			assertNear(t, "dx a tick later", playerValue(t, player, constants.StateDx), wantDx)
		})
	}

	for name, lockEndsAfter := range map[string]time.Duration{
		"wall jump's lock ends before the boots": before - 2*time.Millisecond,
		"wall jump's lock ends after the boots":  before + 2*time.Millisecond,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, bootsTime-before-(wallLock-lockEndsAfter), 2)
			pressKey(player, "W", []GameObject{player, wallOn(wallLeft, 400-constants.PlayerRadius)})
			assertKicked(t, player, wallLeft)
			pressKey(player, "A", objects)
			tickFor(player, clock, objects, wallLock-lockEndsAfter)
			player.SetState(constants.StateX, 400.0)
			player.SetState(constants.StateDy, 100.0)
			tickFor(player, clock, objects, tick)

			// It moves away from the wall until the lock ends, and back from then on
			lockSec, restSec := lockEndsAfter.Seconds(), (tick - lockEndsAfter).Seconds()
			assertNear(t, "x", playerValue(t, player, constants.StateX), 400+walkPxPerSec*(lockSec-restSec))
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), -walkPxPerSec)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), 100+slowGravityPxPerSec2*before.Seconds()+gravityPxPerSec2*after.Seconds())
		})
	}
}

func TestFeatherBoots_TakenCommitted_SteersAgain(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	objects := []GameObject{player}
	placeInAir(player, 400, 300, 0, constants.PlayerMaxJumps)
	player.SetState(constants.StateDx, 150.0)
	pressKey(player, "A", objects)
	assertNear(t, "dx of a committed player", playerValue(t, player, constants.StateDx), 150)

	takeBoots(t, player)
	assertNear(t, "dx with boots", playerValue(t, player, constants.StateDx), -walkPxPerSec)
	pressKey(player, "W", objects)
	if count := jumpCount(t, player); count != 3 {
		t.Errorf("jump count = %d, want a third air move", count)
	}
	pressKey(player, "D", objects)
	assertNear(t, "dx after the third", playerValue(t, player, constants.StateDx), -walkPxPerSec)
}

// During a dash the end rule decides, and then the player has an air move left.
func TestFeatherBoots_TakenInLastDash_DashGoesOn(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	objects := []GameObject{player}
	placeInAir(player, 400, 300, 0, 1)
	pressKey(player, "D", objects)
	pressKey(player, "SPACE", objects)
	releaseKey(player, "D", objects)

	takeBoots(t, player)
	assertNear(t, "dx in the dash", playerValue(t, player, constants.StateDx), dashPxPerSec)
	tickFor(player, clock, objects, dashDuration)
	assertNear(t, "dx after the dash", playerValue(t, player, constants.StateDx), 0)
}

// So that clients learn of the end also when nothing else about the player changes.
func TestFeatherBoots_End_ReportsStateChange(t *testing.T) {
	t.Parallel()
	player, clock, objects := bootsPlayer(t, bootsTime-time.Millisecond, 0)
	for _, wantChange := range []bool{false, true, false} {
		pinInPlace(player, clock)
		if got := player.Handle(tickEvent(), objects).StateChanged; got != wantChange {
			t.Errorf("state changed = %v at %v ms, want %v", got, clock.Now().UnixMilli(), wantChange)
		}
		clock.Advance(time.Millisecond)
	}
}

// Without boots this jump commits the player at the dx it has. With them it can still steer, so
// it follows the keys it holds without a new press.
func TestFeatherBoots_JumpInWallJumpLock_FollowsHeldKeys(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		after  time.Duration // the boots were taken
		wantDx float64
	}{
		"with boots":      {wantDx: -walkPxPerSec},
		"after the boots": {after: bootsTime, wantDx: walkPxPerSec},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player, clock, objects := bootsPlayer(t, tt.after, 0)
			pressKey(player, "W", []GameObject{player, wallOn(wallLeft, 400-constants.PlayerRadius)})
			assertKicked(t, player, wallLeft)
			pressKey(player, "A", objects)
			tickFor(player, clock, objects, wallLock/2)

			pressKey(player, "W", objects)
			assertNear(t, "dx after the jump", playerValue(t, player, constants.StateDx), tt.wantDx)
			tickFor(player, clock, objects, wallLock)
			assertNear(t, "dx after the lock", playerValue(t, player, constants.StateDx), tt.wantDx)
		})
	}
}

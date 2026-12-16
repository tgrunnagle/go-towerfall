package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// fallUntilLanding ticks player until it lands, and reports the dx it had on each tick
// before that. It fails the test if the player is not committed until then.
func fallUntilLanding(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, roomObjects []GameObject) []float64 {
	t.Helper()
	var speeds []float64
	for range 500 {
		tickFor(player, clock, roomObjects, 20*time.Millisecond)
		switch count := jumpCount(t, player); count {
		case constants.PlayerMaxJumps:
			speeds = append(speeds, playerValue(t, player, constants.StateDx))
		case 0:
			return speeds
		default:
			t.Fatalf("jump count = %d in the air, want %d until the landing", count, constants.PlayerMaxJumps)
		}
	}
	t.Fatal("player has not landed after 10 s")
	return nil
}

func TestPlayerCommit_SecondAirMove_LocksSteering(t *testing.T) {
	t.Parallel()
	const half = dashPxPerSec / 2
	tests := []struct {
		name  string
		moves []string
		// wantDx is the velocity after the moves and the end of any dash, with D held
		wantDx float64
		steers bool
	}{
		{name: "jump", moves: []string{"W"}, wantDx: walkPxPerSec, steers: true},
		{name: "dash", moves: []string{"SPACE"}, wantDx: walkPxPerSec, steers: true},
		{name: "jump, jump", moves: []string{"W", "W"}, wantDx: walkPxPerSec},
		{name: "jump, dash", moves: []string{"W", "SPACE"}, wantDx: half},
		{name: "dash, jump", moves: []string{"SPACE", "W"}, wantDx: walkPxPerSec},
		{name: "dash, dash", moves: []string{"SPACE", "SPACE"}, wantDx: half},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
			objects := []GameObject{player}
			pressKey(player, "D", objects)
			for _, key := range tt.moves {
				// Each move starts 500 ms after the last, when a dash is over and cooled down
				pressKey(player, key, objects)
				releaseKey(player, key, objects)
				tickFor(player, clock, objects, 500*time.Millisecond)
			}
			if count := jumpCount(t, player); count != len(tt.moves) {
				t.Errorf("jump count = %d, want %d", count, len(tt.moves))
			}
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)

			for _, step := range []struct {
				key    string
				isDown bool
				freeDx float64 // the dx of a player that steers
			}{
				{"D", false, 0}, {"A", true, -walkPxPerSec}, {"D", true, walkPxPerSec},
				{"D", true, walkPxPerSec}, {"D", false, -walkPxPerSec}, {"A", false, 0},
			} {
				want := tt.wantDx
				if tt.steers {
					want = step.freeDx
				}
				sendKey(player, step.key, step.isDown, objects)
				assertNear(t, "dx after "+step.key, playerValue(t, player, constants.StateDx), want)
			}
		})
	}
}

func TestPlayerDash_JumpCancelsDash(t *testing.T) {
	t.Parallel()
	const at = 50 * time.Millisecond

	// The end rule runs while the player still has an air move, so dx follows the held key
	// instead of keeping half the dash velocity. Half of a level dash is 300 px/s, as is
	// the walking speed, so only the rows where the two differ show the order.
	for _, tt := range []struct {
		name    string
		hold    []string // pressed before the dash
		release []string // let go during the dash
		press   []string // pressed during the dash
		wantDx  float64
	}{
		{name: "D held", hold: []string{"D"}, wantDx: 300},
		{name: "along the aim with no key held", wantDx: 0},
		{name: "turned from D to A", hold: []string{"D"}, release: []string{"D"}, press: []string{"A"}, wantDx: -300},
	} {
		t.Run("in the air, "+tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			objects := []GameObject{player}
			setAim(player, 0)
			for _, key := range tt.hold {
				pressKey(player, key, objects)
			}
			pressKey(player, "SPACE", objects)
			for _, key := range tt.release {
				releaseKey(player, key, objects)
			}
			for _, key := range tt.press {
				pressKey(player, key, objects)
			}
			clock.Advance(at)
			pressKey(player, "W", objects)

			if isDashing(t, player) {
				t.Error("still dashing after the jump")
			}
			assertNear(t, "x", playerValue(t, player, constants.StateX), 400+dashPxPerSec*at.Seconds())
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), -jumpPxPerSec)
			if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
				t.Errorf("jump count = %d, want %d", count, constants.PlayerMaxJumps)
			}
			for _, key := range []string{"A", "D"} {
				releaseKey(player, key, objects)
			}
			tickFor(player, clock, objects, 200*time.Millisecond)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
		})
	}

	t.Run("in the air with no air move left", func(t *testing.T) {
		t.Parallel()
		clock := simclock.NewManualClock()
		player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
		objects := []GameObject{player}
		for _, key := range []string{"W", "D", "SPACE"} {
			pressKey(player, key, objects)
		}
		before := player.GetState()
		pressKey(player, "W", objects)
		if after := player.GetState(); !isDashing(t, player) || after[constants.StateDy] != before[constants.StateDy] {
			t.Errorf("state after W = %v, want the dash to go on", after)
		}
	})

	t.Run("along the ground", func(t *testing.T) {
		t.Parallel()
		clock := simclock.NewManualClock()
		player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 280)
		objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 300, 800, 320))}
		tickFor(player, clock, objects, 20*time.Millisecond)
		pressKey(player, "D", objects)
		pressKey(player, "SPACE", objects)
		if count := jumpCount(t, player); count != 1 {
			t.Errorf("jump count = %d when the dash starts, want 1", count)
		}
		clock.Advance(at)
		pressKey(player, "W", objects)

		if count := jumpCount(t, player); count != 1 {
			t.Errorf("jump count = %d after the jump, want 1", count)
		}
		assertNear(t, "dy", playerValue(t, player, constants.StateDy), -jumpPxPerSec)
		pressKey(player, "A", objects)
		assertNear(t, "dx", playerValue(t, player, constants.StateDx), -walkPxPerSec)
	})
}

func TestPlayerCommit_Landing_FollowsHeldKey(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		held   []string
		wantDx float64
	}{
		{name: "D held", held: []string{"D"}, wantDx: walkPxPerSec},
		{name: "A pressed last", held: []string{"D", "A"}, wantDx: -walkPxPerSec},
		{name: "nothing held", wantDx: 0},
	}
	seenBy := map[string]func(player *PlayerGameObject, objects []GameObject){
		"tick": func(player *PlayerGameObject, objects []GameObject) { player.Handle(tickEvent(), objects) },
		// The release of a key that is not held changes nothing itself
		"key": func(player *PlayerGameObject, objects []GameObject) { releaseKey(player, "W", objects) },
	}
	for _, tt := range tests {
		for by, see := range seenBy {
			t.Run(tt.name+"/seen by a "+by, func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 278)
				objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 300, 800, 320))}
				player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
				player.SetState(constants.StateDx, 123.0)
				player.SetState(constants.StateDy, 300.0)
				for _, key := range tt.held {
					pressKey(player, key, objects)
				}
				assertNear(t, "dx in the air", playerValue(t, player, constants.StateDx), 123)

				clock.Advance(15 * time.Millisecond) // it lands after 7 ms
				see(player, objects)
				assertNear(t, "dx after landing", playerValue(t, player, constants.StateDx), tt.wantDx)
				if count := jumpCount(t, player); count != 0 {
					t.Errorf("jump count = %d, want 0", count)
				}
				x := playerValue(t, player, constants.StateX)
				tickFor(player, clock, objects, 100*time.Millisecond)
				assertNear(t, "distance walked", playerValue(t, player, constants.StateX)-x, tt.wantDx/10)
			})
		}
	}
}

// Ground touched during a dash ends the commitment at once, but the dash goes on.
func TestPlayerCommit_LandingDuringDash_EndRuleSetsVelocity(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{10 * time.Millisecond, 100 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 260)
			objects := []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 300, 800, 320))}
			for _, key := range []string{"W", "S", "D"} {
				pressKey(player, key, objects)
			}
			releaseKey(player, "W", objects)
			pressKey(player, "SPACE", objects)
			if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
				t.Fatalf("jump count = %d, want %d", count, constants.PlayerMaxJumps)
			}

			ticksUntil(player, clock, objects, tick, 100*time.Millisecond)
			if count := jumpCount(t, player); count != 0 || !isDashing(t, player) {
				t.Errorf("jump count = %d, dashing = %v after touching ground, want 0 and true", count, isDashing(t, player))
			}
			assertNear(t, "dx while dashing", playerValue(t, player, constants.StateDx), dashPxPerSec/math.Sqrt2)
			ticksUntil(player, clock, objects, tick, 100*time.Millisecond)
			assertNear(t, "dx after the dash", playerValue(t, player, constants.StateDx), walkPxPerSec)
		})
	}
}

func TestPlayerCommit_HitsWall_FallsUntilLanding(t *testing.T) {
	t.Parallel()
	for _, secondMove := range []string{"W", "SPACE"} {
		t.Run(secondMove, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 440, 300)
			objects := []GameObject{
				player,
				NewBlockGameObject("wall", rectPoints(500, -400, 520, 600)), // touched at x=480
				NewBlockGameObject("floor", rectPoints(0, 600, 800, 620)),
			}
			for _, key := range []string{"D", "W", secondMove} {
				pressKey(player, key, objects)
			}
			speeds := fallUntilLanding(t, player, clock, objects)
			// It keeps the velocity it committed with, then none from the wall on
			atWall := false
			for i, dx := range speeds {
				if atWall && dx != 0 {
					t.Fatalf("tick %d: dx = %v after the wall, want 0", i, dx)
				}
				atWall = dx == 0
			}
			if !atWall {
				t.Fatal("the player never met the wall")
			}
			assertNear(t, "x", playerValue(t, player, constants.StateX), 480)
		})
	}
}

func TestPlayerCommit_Respawn_ClearsMovement(t *testing.T) {
	t.Parallel()
	die := func(t *testing.T, player, killer *PlayerGameObject, clock *simclock.ManualClock) {
		t.Helper()
		clock.Advance(20 * time.Millisecond)
		x, y := playerValue(t, player, constants.StateX), playerValue(t, player, constants.StateY)
		arrow := NewArrowGameObject("arrow", killer, x, y, 0, player.wrapPosition, clock)
		arrow.SetState(constants.StateX, x)
		arrow.SetState(constants.StateY, y)
		player.Handle(tickEvent(), []GameObject{player, arrow})
	}
	tests := []struct {
		name           string
		respawnTimeSec float64
		revive         func(t *testing.T, player, killer *PlayerGameObject, clock *simclock.ManualClock)
	}{
		{name: "respawn after the respawn time", respawnTimeSec: 0.1, revive: func(t *testing.T, player, killer *PlayerGameObject, clock *simclock.ManualClock) {
			die(t, player, killer, clock)
			clock.Advance(100 * time.Millisecond) // the dash and its cooldown would still run
			player.Handle(tickEvent(), []GameObject{player})
		}},
		{name: "instant respawn", respawnTimeSec: 0, revive: die},
		{name: "reset", respawnTimeSec: 5, revive: func(_ *testing.T, player, _ *PlayerGameObject, _ *simclock.ManualClock) {
			player.Reset(testSpawnX, testSpawnY)
		}},
	}
	// What the player does before that
	befores := map[string]func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock){
		"committed and dashing": func(t *testing.T, player *PlayerGameObject, _ *simclock.ManualClock) {
			for _, key := range []string{"D", "W", "SPACE"} {
				pressKey(player, key, []GameObject{player})
			}
			if jumpCount(t, player) != constants.PlayerMaxJumps || !isDashing(t, player) {
				t.Fatal("player is not committed and dashing")
			}
		},
		"resting on the ground": func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			player.SetState(constants.StateX, 400.0)
			player.SetState(constants.StateY, 480.0)
			tickFor(player, clock, []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 500, 800, 520))}, 20*time.Millisecond)
			if !player.onGround {
				t.Fatal("player is not on the ground")
			}
		},
	}
	for _, tt := range tests {
		for before, prepare := range befores {
			t.Run(tt.name+"/"+before, func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, tt.respawnTimeSec, testSpawnX, testSpawnY)
				killer := newTestPlayer(t, clock, tt.respawnTimeSec, 700, 700)
				objects := []GameObject{player}
				prepare(t, player, clock)

				tt.revive(t, player, killer, clock)
				assertRespawned(t, player)
				state := player.GetState()
				if state[constants.StateDx] != 0.0 || state[constants.StateDy] != 0.0 {
					t.Errorf("velocity = (%v, %v), want none", state[constants.StateDx], state[constants.StateDy])
				}
				if count := jumpCount(t, player); count != 0 {
					t.Errorf("jump count = %d, want 0", count)
				}
				if state[constants.StateDashing] != false {
					t.Error("dashing after the respawn")
				}
				if player.held != (heldKeys{}) {
					t.Errorf("held keys = %+v, want none", player.held)
				}
				// Nothing holds it up in the air: a dash or ground left over would
				const fallSec = 0.02
				clock.Advance(20 * time.Millisecond)
				assertNear(t, "dy 20 ms later", stateFloat(t, player.GetState(), constants.StateDy),
					constants.PlayerGravityMetersPerSec2*constants.PxPerMeter*fallSec)
				pressKey(player, "SPACE", objects)
				if !isDashing(t, player) {
					t.Error("a dash cooldown outlived the respawn")
				}
			})
		}
	}
}

func TestPlayerFastFall_CostsNoAirMove(t *testing.T) {
	t.Parallel()
	floor := NewBlockGameObject("floor", rectPoints(0, 500, 800, 520))
	tests := []struct {
		name      string
		y, dy     float64
		jumpCount int
		wantDy    float64
	}{
		{name: "rising", y: 300, dy: -200, jumpCount: 1, wantDy: jumpPxPerSec},
		{name: "falling slowly", y: 300, dy: 100, wantDy: jumpPxPerSec},
		{name: "falling faster already", y: 300, dy: 580, jumpCount: 1, wantDy: 580},
		{name: "committed", y: 300, dy: -200, jumpCount: 2, wantDy: jumpPxPerSec},
		{name: "on the ground", y: 480, wantDy: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, tt.y)
			objects := []GameObject{player, floor}
			player.SetState(constants.StateDx, 150.0)
			player.SetState(constants.StateDy, tt.dy)
			player.SetState(constants.StateJumpCount, tt.jumpCount)
			pressKey(player, "S", objects)
			releaseKey(player, "s", objects)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), tt.wantDy)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), 150)
			if count := jumpCount(t, player); count != tt.jumpCount {
				t.Errorf("jump count = %d, want %d", count, tt.jumpCount)
			}
		})
	}
}

// A lost connection releases the keys, but a committed or dashing player flies on.
func TestPlayerKeysReleased_CannotSteer_KeepsVelocity(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		keys   []string
		wantDx float64
	}{
		{name: "walking", keys: []string{"D"}, wantDx: 0},
		{name: "committed", keys: []string{"D", "W", "W"}, wantDx: walkPxPerSec},
		{name: "dashing", keys: []string{"D", "SPACE"}, wantDx: dashPxPerSec},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 100)
			objects := []GameObject{player}
			for _, key := range tt.keys {
				pressKey(player, key, objects)
			}
			player.Handle(NewGameEvent("room-1", EventPlayerKeysReleased,
				map[string]interface{}{"playerId": player.GetID()}, 1, nil), objects)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
			if player.held != (heldKeys{}) {
				t.Errorf("held keys = %+v, want none", player.held)
			}
		})
	}
}

// testWrap wraps a position 40 px past each edge of an 800 by 600 px room.
func testWrap(x, y float64) (float64, float64) {
	switch {
	case x < -40:
		x = 840
	case x > 840:
		x = -40
	}
	switch {
	case y < -40:
		y = 640
	case y > 640:
		y = -40
	}
	return x, y
}

// A committed player that falls through a gap with nothing under it wraps to the top
// of the room over and over. Once it has crossed the whole room, by wrapping the same way
// twice without landing, its commitment ends, so it can steer out of the gap. The first
// wrap of a fall, a wrap back the other way and one across a side do not end it.
func TestPlayerCommit_LoopThroughRoom_EndsCommitment(t *testing.T) {
	t.Parallel()
	const committed, uncommitted = constants.PlayerMaxJumps, constants.PlayerMaxJumps - 1
	tests := []struct {
		name string
		// x, y, dx and dy start the player just short of a wrap line
		x, y, dx, dy float64
		lastWrap     wrapWay
		wantCount    int
		wantDx       float64
		wantLastWrap wrapWay
	}{
		{name: "first wrap down", x: 300, y: 639, dy: 600,
			wantCount: committed, wantLastWrap: wrapDown},
		{name: "second wrap down", x: 300, y: 639, dy: 600, lastWrap: wrapDown,
			wantCount: uncommitted, wantDx: walkPxPerSec, wantLastWrap: wrapDown},
		{name: "second wrap up", x: 300, y: -39, dy: -600, lastWrap: wrapUp,
			wantCount: uncommitted, wantDx: walkPxPerSec, wantLastWrap: wrapUp},
		{name: "down after up", x: 300, y: 639, dy: 600, lastWrap: wrapUp,
			wantCount: committed, wantLastWrap: wrapDown},
		{name: "through a side", x: -39, y: 300, dx: -walkPxPerSec, lastWrap: wrapDown,
			wantCount: committed, wantDx: -walkPxPerSec, wantLastWrap: wrapDown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.x, tt.y)
			player.wrapPosition = testWrap
			objects := []GameObject{player}
			player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
			player.SetState(constants.StateDx, tt.dx)
			player.SetState(constants.StateDy, tt.dy)
			player.lastWrap = tt.lastWrap
			// A committed player's keys steer nothing until the commitment ends
			pressKey(player, "D", objects)
			assertNear(t, "dx before the wrap", playerValue(t, player, constants.StateDx), tt.dx)

			tickFor(player, clock, objects, 20*time.Millisecond)

			if count := jumpCount(t, player); count != tt.wantCount {
				t.Errorf("jump count = %d, want %d", count, tt.wantCount)
			}
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
			if player.lastWrap != tt.wantLastWrap {
				t.Errorf("last wrap = %v, want %v", player.lastWrap, tt.wantLastWrap)
			}
		})
	}
}

// A committed player that falls out of the room, through it and out again steers from
// the second wrap on. A landing, a respawn or a swap in between starts the count again.
func TestPlayerCommit_LoopThroughRoom_CountsFromLastLanding(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		between  func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock)
		wantLoop bool
	}{
		{name: "nothing", wantLoop: true},
		{name: "landing", between: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			t.Helper()
			floor := NewBlockGameObject("floor", rectPoints(0, 300, 800, 340))
			player.SetState(constants.StateY, 300-constants.PlayerRadius)
			player.SetState(constants.StateDy, 0.0)
			tickFor(player, clock, []GameObject{player, floor}, 20*time.Millisecond)
			if jumpCount(t, player) != 0 {
				t.Fatal("player did not land")
			}
		}},
		{name: "respawn", between: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			t.Helper()
			player.clearMovement()
		}},
		{name: "swap", between: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			t.Helper()
			player.swapTo(geo.NewCircle(geo.NewPoint(300, 300), constants.PlayerRadius), nil)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 300, 639)
			player.wrapPosition = testWrap
			objects := []GameObject{player}
			fallOut := func() {
				player.SetState(constants.StateX, 300.0)
				player.SetState(constants.StateY, 639.0)
				player.SetState(constants.StateDx, 0.0)
				player.SetState(constants.StateDy, 600.0)
				player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
				tickFor(player, clock, objects, 20*time.Millisecond)
			}
			pressKey(player, "D", objects)
			fallOut()
			if jumpCount(t, player) != constants.PlayerMaxJumps {
				t.Fatal("first wrap ended the commitment")
			}
			if tt.between != nil {
				tt.between(t, player, clock)
			}
			fallOut()
			if looped := jumpCount(t, player) != constants.PlayerMaxJumps; looped != tt.wantLoop {
				t.Errorf("second wrap ended the commitment = %v, want %v", looped, tt.wantLoop)
			}
		})
	}
}

package game_objects

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

// wallLock is how long a wall jump takes the steering away.
const wallLock = 200 * time.Millisecond

// wallOn returns a tall wall whose face is at faceX, on the given side of a player that
// is next to it. A player touches it when its center is 20 px from faceX.
func wallOn(side wallSide, faceX float64) GameObject {
	if side == wallLeft {
		return NewBlockGameObject("left wall", rectPoints(faceX-20, -2000, faceX, 3000))
	}
	return NewBlockGameObject("right wall", rectPoints(faceX, -2000, faceX+20, 3000))
}

// assertKicked checks that the player has just kicked off a wall on that side.
func assertKicked(t *testing.T, player *PlayerGameObject, side wallSide) {
	t.Helper()
	assertNear(t, "dx", playerValue(t, player, constants.StateDx), -float64(side)*walkPxPerSec)
	assertNear(t, "dy", playerValue(t, player, constants.StateDy), -jumpPxPerSec)
	if count := jumpCount(t, player); count != 1 {
		t.Errorf("jump count = %d after a wall jump, want 1", count)
	}
}

// placeInAir puts the player in the air at (x, y), falling with dy after jumps air moves.
func placeInAir(player *PlayerGameObject, x, y, dy float64, jumps int) {
	player.SetState(constants.StateX, x)
	player.SetState(constants.StateY, y)
	player.SetState(constants.StateDx, 0.0)
	player.SetState(constants.StateDy, dy)
	player.SetState(constants.StateJumpCount, jumps)
}

func TestPlayerWallJump_InReach_KicksAway(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		side  wallSide
		gap   float64
		jumps int
		kicks bool
	}{
		{name: "left, flush", side: wallLeft, gap: 0, kicks: true},
		{name: "left, 4 px", side: wallLeft, gap: 4, kicks: true},
		{name: "left, 5 px", side: wallLeft, gap: 5},
		{name: "right, flush", side: wallRight, gap: 0, kicks: true},
		{name: "right, 4 px", side: wallRight, gap: 4, kicks: true},
		{name: "right, 5 px", side: wallRight, gap: 5},
		{name: "right, after one air move", side: wallRight, gap: 2, jumps: 1, kicks: true},
		{name: "left, committed", side: wallLeft, gap: 2, jumps: 2, kicks: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 300)
			placeInAir(player, 400, 300, 100, tt.jumps)
			objects := []GameObject{player, wallOn(tt.side, 400+float64(tt.side)*(constants.PlayerRadius+tt.gap))}
			pressKey(player, "W", objects)
			if tt.kicks {
				assertKicked(t, player, tt.side)
				return
			}
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), 0)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), -jumpPxPerSec)
			if count := jumpCount(t, player); count != tt.jumps+1 {
				t.Errorf("jump count = %d, want %d", count, tt.jumps+1)
			}
		})
	}
}

// Only blocks are walls: the room's wrap line, other players and surfaces above or below
// the player are not.
func TestPlayerWallJump_NotAWall_PlainJump(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		x     float64
		other func(t *testing.T, clock Clock) GameObject
	}{
		{name: "beside the wrap line", x: -constants.RoomWrapDistancePx + 1},
		{name: "beside another player", x: 400, other: func(t *testing.T, clock Clock) GameObject {
			t.Helper()
			return NewPlayerGameObject("other", "other", "token",
				func() (float64, float64) { return 360, 300 }, func(x, y float64) (float64, float64) { return x, y }, clock)
		}},
		{name: "under a ceiling", x: 400, other: func(*testing.T, Clock) GameObject {
			return NewBlockGameObject("ceiling", rectPoints(0, 250, 800, 278))
		}},
		{name: "just above a floor", x: 400, other: func(*testing.T, Clock) GameObject {
			return NewBlockGameObject("floor", rectPoints(0, 322, 800, 342))
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, tt.x, 300)
			objects := []GameObject{player}
			if tt.other != nil {
				objects = append(objects, tt.other(t, clock))
			}
			placeInAir(player, tt.x, 300, 10, 1)
			pressKey(player, "W", objects)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), 0)
			if count := jumpCount(t, player); count != 2 {
				t.Errorf("jump count = %d, want 2 after a plain jump", count)
			}
		})
	}
}

func TestPlayerWallJump_Committed_RestoresOneAirMove(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		nextMove string
		wantDx   float64 // after the move and the end of any dash, with D held
	}{
		{nextMove: "W", wantDx: walkPxPerSec},
		{nextMove: "SPACE", wantDx: dashPxPerSec / 2},
	} {
		t.Run(tt.nextMove, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
			objects := []GameObject{player, wallOn(wallLeft, 378)}
			pressKey(player, "SPACE", []GameObject{player}) // up, along the aim
			tickFor(player, clock, []GameObject{player}, 500*time.Millisecond)
			pressKey(player, "W", []GameObject{player}) // a plain jump, with no wall yet
			pressKey(player, "D", objects)
			if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
				t.Fatalf("jump count = %d, want %d", count, constants.PlayerMaxJumps)
			}
			assertNear(t, "dx while committed", playerValue(t, player, constants.StateDx), 0)

			pressKey(player, "W", objects)
			releaseKey(player, "W", objects)
			assertKicked(t, player, wallLeft)
			tickFor(player, clock, objects, wallLock)
			for _, key := range []struct {
				name   string
				isDown bool
				wantDx float64
			}{{"A", true, -walkPxPerSec}, {"A", false, walkPxPerSec}, {"D", false, 0}, {"D", true, walkPxPerSec}} {
				sendKey(player, key.name, key.isDown, objects)
				assertNear(t, "dx after "+key.name, playerValue(t, player, constants.StateDx), key.wantDx)
			}

			pressKey(player, tt.nextMove, objects)
			tickFor(player, clock, objects, 200*time.Millisecond)
			if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
				t.Errorf("jump count = %d after the next air move, want %d", count, constants.PlayerMaxJumps)
			}
			pressKey(player, "A", objects)
			assertNear(t, "dx when committed again", playerValue(t, player, constants.StateDx), tt.wantDx)
		})
	}
}

func TestPlayerWallJump_SameSideTwice_Refused(t *testing.T) {
	t.Parallel()
	for _, side := range []wallSide{wallLeft, wallRight} {
		t.Run(map[wallSide]string{wallLeft: "left", wallRight: "right"}[side], func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
			same := []GameObject{player, wallOn(side, 400+float64(side)*22)}
			opposite := []GameObject{player, wallOn(-side, 400-float64(side)*22)}
			backAtWall := func(jumps int) {
				tickFor(player, clock, []GameObject{player}, 300*time.Millisecond)
				placeInAir(player, 400, 300, 0, jumps)
			}

			pressKey(player, "W", same)
			assertKicked(t, player, side)
			backAtWall(1)
			pressKey(player, "W", same)
			if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
				t.Errorf("jump count = %d after W at the same wall, want %d (a plain jump)", count, constants.PlayerMaxJumps)
			}
			assertNear(t, "dx after W at the same wall", playerValue(t, player, constants.StateDx), 0)
			backAtWall(constants.PlayerMaxJumps)
			pressKey(player, "W", same)
			assertNear(t, "dy after W at the same wall, committed", playerValue(t, player, constants.StateDy), 0)

			pressKey(player, "W", opposite)
			assertKicked(t, player, -side)
			backAtWall(1)
			pressKey(player, "W", same)
			assertKicked(t, player, side)
		})
	}
}

func TestPlayerWallJump_HeldKey_SteersAfterDelay(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		key    string        // held from before the kick
		resend time.Duration // the interval at which the key-down is sent again
		wantDx float64       // after the delay
	}{
		{name: "towards the wall", key: "A", wantDx: -walkPxPerSec},
		{name: "towards the wall, sent again", key: "A", resend: 80 * time.Millisecond, wantDx: -walkPxPerSec},
		{name: "away from the wall", key: "D", wantDx: walkPxPerSec},
		{name: "nothing held"},
	}
	for _, tt := range tests {
		for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
			// The kick comes between two ticks in the second case, so the delay ends inside one
			for _, kickAt := range []time.Duration{0, 13 * time.Millisecond} {
				t.Run(tt.name+"/"+tick.String()+"/kick at "+kickAt.String(), func(t *testing.T) {
					t.Parallel()
					checkSteeringAfterKick(t, tt.key, tt.resend, tt.wantDx, tick, kickAt)
				})
			}
		}
	}
}

// checkSteeringAfterKick kicks a player that holds key, if any, off a wall on its left,
// kickAt after a tick. It checks the player's position and dx every millisecond: away from
// the wall for the delay, then at wantDx. The key-down is sent again every resend, if set.
func checkSteeringAfterKick(t *testing.T, key string, resend time.Duration, wantDx float64, tick, kickAt time.Duration) {
	t.Helper()
	const startX = 402.0
	const step = time.Millisecond
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, startX, 300)
	objects := []GameObject{player, wallOn(wallLeft, startX-constants.PlayerRadius)}
	if key != "" {
		// No wall yet, and no time passes, so the player does not move
		pressKey(player, key, []GameObject{player})
	}
	pressKey(player, "W", objects)
	assertKicked(t, player, wallLeft)

	for at := step; at <= 350*time.Millisecond && !t.Failed(); at += step {
		clock.Advance(step)
		if resend > 0 && at%resend == 0 {
			pressKey(player, key, objects)
		}
		if (at+kickAt)%tick == 0 {
			player.Handle(tickEvent(), objects)
		}
		away := min(at, wallLock)
		x := startX + walkPxPerSec*away.Seconds() + wantDx*(at-away).Seconds()
		dx := walkPxPerSec
		if at >= wallLock {
			dx = wantDx
		}
		state := player.GetState()
		assertNear(t, "x "+at.String()+" after the kick", stateFloat(t, state, constants.StateX), x)
		assertNear(t, "dx "+at.String()+" after the kick", stateFloat(t, state, constants.StateDx), dx)
	}
}

// During the delay A, D and a lost connection change only the held keys. A dash, a jump
// or a landing ends it early.
func TestPlayerWallJump_InputDuringDelay_OnlyMovesAndLandingEndIt(t *testing.T) {
	t.Parallel()
	const at = 50 * time.Millisecond
	tests := []struct {
		name string
		act  func(player *PlayerGameObject, clock *simclock.ManualClock, objects []GameObject)
		// wantDx is the velocity just after act, and wantLater once the delay would be over
		wantDx, wantLater float64
		wantJumps         int
	}{
		{name: "D let go and A pressed", act: func(player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			releaseKey(player, "D", objects)
			pressKey(player, "A", objects)
		}, wantDx: walkPxPerSec, wantLater: -walkPxPerSec, wantJumps: 1},
		{name: "keys released", act: func(player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			player.Handle(NewGameEvent("room-1", EventPlayerKeysReleased,
				map[string]interface{}{"playerId": player.GetID()}, 1, nil), objects)
		}, wantDx: walkPxPerSec, wantLater: 0, wantJumps: 1},
		{name: "jump", act: func(player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "A", objects)
			pressKey(player, "W", objects)
		}, wantDx: walkPxPerSec, wantLater: walkPxPerSec, wantJumps: 2},
		{name: "dash", act: func(player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "A", objects)
			pressKey(player, "SPACE", objects)
			// The held D would now steer right if the delay ran on
			releaseKey(player, "A", objects)
		}, wantDx: -dashPxPerSec, wantLater: -dashPxPerSec / 2, wantJumps: 2},
		{name: "landing", act: func(player *PlayerGameObject, clock *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "A", objects)
			player.SetState(constants.StateY, 478.0)
			player.SetState(constants.StateDy, 300.0)
			tickFor(player, clock, append(objects, NewBlockGameObject("floor", rectPoints(0, 500, 800, 520))), 20*time.Millisecond)
		}, wantDx: -walkPxPerSec, wantLater: -walkPxPerSec, wantJumps: 0},
		{name: "stomp", act: func(player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "A", objects)
			player.bounce()
		}, wantDx: -walkPxPerSec, wantLater: -walkPxPerSec, wantJumps: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
			alone := []GameObject{player}
			pressKey(player, "D", alone)
			pressKey(player, "W", []GameObject{player, wallOn(wallLeft, 380)})
			releaseKey(player, "W", alone)
			assertKicked(t, player, wallLeft)
			tickFor(player, clock, alone, at)

			tt.act(player, clock, alone)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
			if count := jumpCount(t, player); count != tt.wantJumps {
				t.Errorf("jump count = %d, want %d", count, tt.wantJumps)
			}
			tickFor(player, clock, alone, wallLock)
			assertNear(t, "dx later", playerValue(t, player, constants.StateDx), tt.wantLater)
		})
	}
}

func TestPlayerWallJump_BothWalls_PicksSide(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name              string
		last              wallSide
		leftGap, rightGap float64
		want              wallSide
	}{
		{name: "left is nearer", leftGap: 1, rightGap: 3, want: wallLeft},
		{name: "right is nearer", leftGap: 3, rightGap: 1, want: wallRight},
		{name: "tie", leftGap: 2, rightGap: 2, want: wallLeft},
		{name: "last kick off the left, which is nearer", last: wallLeft, leftGap: 1, rightGap: 3, want: wallRight},
		{name: "last kick off the right, which is nearer", last: wallRight, leftGap: 3, rightGap: 1, want: wallLeft},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 300)
			if tt.last != noWall {
				pressKey(player, "W", []GameObject{player, wallOn(tt.last, 400+float64(tt.last)*20)})
				assertKicked(t, player, tt.last)
			}
			placeInAir(player, 400, 300, 0, constants.PlayerMaxJumps)
			pressKey(player, "W", []GameObject{
				player, wallOn(wallLeft, 380-tt.leftGap), wallOn(wallRight, 420+tt.rightGap),
			})
			assertKicked(t, player, tt.want)
		})
	}
}

func TestPlayerWallJump_LastSide_Forgotten(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		forget func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock)
	}{
		{name: "landing", forget: func(_ *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			placeInAir(player, 400, 478, 300, 1)
			tickFor(player, clock, []GameObject{player, NewBlockGameObject("floor", rectPoints(0, 500, 800, 520))}, 20*time.Millisecond)
		}},
		{name: "stomp, which counts as a landing", forget: func(_ *testing.T, player *PlayerGameObject, _ *simclock.ManualClock) {
			player.bounce()
		}},
		{name: "respawn", forget: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock) {
			t.Helper()
			killTestPlayer(t, player)
			tickFor(player, clock, []GameObject{player}, 100*time.Millisecond)
		}},
		{name: "reset", forget: func(_ *testing.T, player *PlayerGameObject, _ *simclock.ManualClock) {
			player.Reset(400, 300)
		}},
	}
	for _, tt := range tests {
		for name, side := range map[string]wallSide{"same side": wallLeft, "other side": wallRight} {
			t.Run(tt.name+"/"+name, func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, 0.1, 400, 300)
				pressKey(player, "W", []GameObject{player, wallOn(wallLeft, 380)})
				assertKicked(t, player, wallLeft)

				tt.forget(t, player, clock)
				if count := jumpCount(t, player); count != 0 {
					t.Fatalf("jump count = %d, want 0", count)
				}
				// The delay of the kick before is over too
				pressKey(player, "D", []GameObject{player})
				assertNear(t, "dx", playerValue(t, player, constants.StateDx), walkPxPerSec)
				placeInAir(player, 400, 300, 0, constants.PlayerMaxJumps)
				pressKey(player, "W", []GameObject{player, wallOn(side, 400+float64(side)*20)})
				assertKicked(t, player, side)
			})
		}
	}
}

func TestPlayerWallJump_DuringDash_Kicks(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name  string
		moves []string
	}{
		{name: "with an air move left", moves: []string{"SPACE"}},
		{name: "with none left", moves: []string{"W", "SPACE"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 440, 300)
			alone := []GameObject{player}
			objects := []GameObject{player, wallOn(wallRight, 491)} // touched at x=471
			pressKey(player, "D", alone)
			for _, key := range tt.moves {
				pressKey(player, key, alone)
				releaseKey(player, key, alone)
			}
			clock.Advance(50 * time.Millisecond) // at 30 px, 1 px from the wall
			if !isDashing(t, player) {
				t.Fatal("not dashing when the key arrives")
			}
			pressKey(player, "W", objects)
			if isDashing(t, player) {
				t.Error("still dashing after the kick")
			}
			assertKicked(t, player, wallRight)
			// The end of the dash, 100 ms later, changes nothing any more
			tickFor(player, clock, objects, 150*time.Millisecond)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), -walkPxPerSec)
			assertNear(t, "x", playerValue(t, player, constants.StateX), 470-walkPxPerSec*0.15)
		})
	}
}

func TestPlayerWallJump_OnGround_PlainJump(t *testing.T) {
	t.Parallel()
	floor := NewBlockGameObject("floor", rectPoints(0, 300, 800, 320))
	tests := []struct {
		name string
		gap  float64 // to the wall on the player's left when W comes
		dash bool    // towards the wall, with A held
		// wantDx is the velocity after the jump
		wantDx float64
	}{
		{name: "flush", gap: 0},
		{name: "3 px away", gap: 3},
		{name: "dashing along the ground", gap: 2, dash: true, wantDx: -walkPxPerSec},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			const x = 400.0
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, x, 280)
			objects := []GameObject{player, floor, wallOn(wallLeft, x-constants.PlayerRadius-tt.gap)}
			if tt.dash {
				const dashTime = 50 * time.Millisecond
				player.SetState(constants.StateX, x+dashPxPerSec*dashTime.Seconds())
				pressKey(player, "A", objects)
				pressKey(player, "SPACE", objects)
				clock.Advance(dashTime)
			} else {
				tickFor(player, clock, objects, 20*time.Millisecond)
			}
			pressKey(player, "W", objects)
			assertNear(t, "x", playerValue(t, player, constants.StateX), x)
			assertNear(t, "dx", playerValue(t, player, constants.StateDx), tt.wantDx)
			assertNear(t, "dy", playerValue(t, player, constants.StateDy), -jumpPxPerSec)
			if count := jumpCount(t, player); count != 1 {
				t.Errorf("jump count = %d, want 1", count)
			}
			// It steers at once, as after any jump
			pressKey(player, "D", objects)
			assertNear(t, "dx after D", playerValue(t, player, constants.StateDx), walkPxPerSec)
		})
	}
}

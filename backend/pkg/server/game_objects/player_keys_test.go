package game_objects

import (
	"sync"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

const (
	walkPxPerSec = constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
	jumpPxPerSec = constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
)

func sendKey(player *PlayerGameObject, key string, isDown bool, roomObjects []GameObject) *GameObjectHandleEventResult {
	return player.Handle(NewGameEvent("room-1", EventPlayerKeyInput, map[string]interface{}{
		"playerId": player.GetID(),
		"key":      key,
		"isDown":   isDown,
	}, 1, nil), roomObjects)
}

func jumpCount(t *testing.T, player *PlayerGameObject) int {
	t.Helper()
	count, ok := player.GetStateValue(constants.StateJumpCount)
	if !ok {
		t.Fatal("player has no jump count state")
	}
	return count.(int)
}

func TestPlayerKeyInput_OpposingKeys_LastPressWins(t *testing.T) {
	t.Parallel()
	type step struct {
		key    string
		isDown bool
		wantDx float64
	}
	tests := []struct {
		name  string
		steps []step
	}{
		{name: "D after A, then D released", steps: []step{
			{"A", true, -walkPxPerSec}, {"D", true, walkPxPerSec}, {"D", false, -walkPxPerSec}, {"A", false, 0},
		}},
		{name: "A after D, then A released", steps: []step{
			{"D", true, walkPxPerSec}, {"A", true, -walkPxPerSec}, {"A", false, walkPxPerSec}, {"D", false, 0},
		}},
		{name: "releasing the key pressed first changes nothing", steps: []step{
			{"A", true, -walkPxPerSec}, {"D", true, walkPxPerSec}, {"A", false, walkPxPerSec}, {"D", false, 0},
		}},
		{name: "a repeated press does not count as the last", steps: []step{
			{"A", true, -walkPxPerSec}, {"D", true, walkPxPerSec}, {"A", true, walkPxPerSec}, {"D", false, -walkPxPerSec},
		}},
		{name: "pressing a released key again makes it the last", steps: []step{
			{"A", true, -walkPxPerSec}, {"D", true, walkPxPerSec}, {"A", false, walkPxPerSec}, {"A", true, -walkPxPerSec},
		}},
		{name: "lower case keys and other keys", steps: []step{
			{"a", true, -walkPxPerSec}, {"x", true, -walkPxPerSec}, {"d", true, walkPxPerSec}, {"x", false, walkPxPerSec}, {"d", false, -walkPxPerSec},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 100)
			for i, s := range tt.steps {
				sendKey(player, s.key, s.isDown, []GameObject{player})
				if dx := playerValue(t, player, constants.StateDx); dx != s.wantDx {
					t.Fatalf("step %d (%s down=%v): dx = %v, want %v", i, s.key, s.isDown, dx, s.wantDx)
				}
			}
		})
	}
}

// A wall zeroes the velocity of a player that still holds the key towards it.
func TestPlayerKeyInput_RepeatedPress_SetsVelocityAgain(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 479, 200)
	objects := []GameObject{player, NewBlockGameObject("wall", rectPoints(500, 0, 520, 220))}
	pressKey(player, "D", objects)
	tickFor(player, clock, objects, 40*time.Millisecond)
	if dx := playerValue(t, player, constants.StateDx); dx != 0 {
		t.Fatalf("dx = %v at the wall, want 0", dx)
	}
	pressKey(player, "D", objects)
	if dx := playerValue(t, player, constants.StateDx); dx != walkPxPerSec {
		t.Errorf("dx = %v after a repeated press, want %v", dx, walkPxPerSec)
	}
}

func TestPlayerHeldKeys_DeathRespawnAndReset_Cleared(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		clear func(player *PlayerGameObject, clock *simclock.ManualClock)
	}{
		{name: "death and respawn", clear: func(player *PlayerGameObject, clock *simclock.ManualClock) {
			player.handleDeath()
			clock.Advance(5 * time.Second)
			player.Handle(tickEvent(), []GameObject{player})
		}},
		{name: "reset", clear: func(player *PlayerGameObject, _ *simclock.ManualClock) { player.Reset(400, 100) }},
		{name: "keys released", clear: func(player *PlayerGameObject, _ *simclock.ManualClock) {
			player.Handle(NewGameEvent("room-1", EventPlayerKeysReleased,
				map[string]interface{}{"playerId": player.GetID()}, 1, nil), []GameObject{player})
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, 5, 400, 100)
			for _, key := range []string{"W", "S", "D"} {
				pressKey(player, key, []GameObject{player})
			}
			tt.clear(player, clock)
			if player.held != (heldKeys{}) {
				t.Errorf("held keys = %+v, want none", player.held)
			}
			if dx := playerValue(t, player, constants.StateDx); dx != 0 {
				t.Errorf("dx = %v, want 0", dx)
			}
		})
	}
}

// Presses race with ticks, each other and state reads. A tick that wrote its position and
// velocity over a key that came in between would swallow the move and still charge for it.
func TestPlayer_ConcurrentKeysAndTicks_CountsEveryAirMove(t *testing.T) {
	t.Parallel()
	const (
		rounds         = 300
		tickers        = 4
		ticksPerTicker = 10
		tick           = 100 * time.Microsecond
		maxFallDy      = tickers * ticksPerTicker * float64(tick) / float64(time.Second) *
			constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	)
	tests := []struct {
		name  string
		setup []string // pressed before the race starts
		keys  []string // pressed at once, against the ticks
		check func(t *testing.T, player *PlayerGameObject)
	}{
		{name: "jumps", keys: []string{"W", "W", "W", "W"}, check: func(t *testing.T, player *PlayerGameObject) {
			if dy := playerValue(t, player, constants.StateDy); dy > -jumpPxPerSec+2*maxFallDy {
				t.Fatalf("dy = %v, want about %v: the last jump was lost", dy, -jumpPxPerSec)
			}
		}},
		{name: "a dash after a jump", setup: []string{"D", "W"}, keys: []string{"SPACE", "SPACE", "SPACE", "SPACE"}, check: func(t *testing.T, player *PlayerGameObject) {
			if !isDashing(t, player) {
				t.Fatal("not dashing: the dash was lost")
			}
		}},
		{name: "jumps and dashes", setup: []string{"D"}, keys: []string{"W", "SPACE", "W", "SPACE"}, check: func(t *testing.T, player *PlayerGameObject) {
			if dy := playerValue(t, player, constants.StateDy); !isDashing(t, player) && dy > -jumpPxPerSec+2*maxFallDy {
				t.Fatalf("not dashing and dy = %v, want about %v: the last air move was lost", dy, -jumpPxPerSec)
			}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			for range rounds {
				clock := simclock.NewManualClock()
				player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 100)
				objects := []GameObject{player}
				for _, key := range tt.setup {
					pressKey(player, key, objects)
				}

				start := make(chan struct{})
				var wg sync.WaitGroup
				race := func(f func()) {
					wg.Go(func() {
						<-start
						f()
					})
				}
				for range tickers {
					race(func() {
						for range ticksPerTicker {
							clock.Advance(tick)
							player.Handle(tickEvent(), objects)
						}
					})
				}
				for _, key := range tt.keys {
					race(func() { pressKey(player, key, objects) })
				}
				race(func() {
					for range ticksPerTicker {
						if count := player.GetState()[constants.StateJumpCount].(int); count > constants.PlayerMaxJumps {
							t.Errorf("jump count = %d, want at most %d", count, constants.PlayerMaxJumps)
						}
					}
				})
				close(start)
				wg.Wait()

				if count := jumpCount(t, player); count != constants.PlayerMaxJumps {
					t.Fatalf("jump count = %d, want %d", count, constants.PlayerMaxJumps)
				}
				tt.check(t, player)
			}
		})
	}
}

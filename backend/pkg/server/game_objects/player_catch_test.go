package game_objects

import (
	"fmt"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// isCatching reports the state key clients see.
func isCatching(t *testing.T, player *PlayerGameObject) bool {
	t.Helper()
	catching, ok := player.GetState()[constants.StateCatching].(bool)
	if !ok {
		t.Fatalf("state has no boolean %q", constants.StateCatching)
	}
	return catching
}

func catchCooldownUntil(t *testing.T, player *PlayerGameObject) float64 {
	t.Helper()
	return stateFloat(t, player.GetState(), constants.StateCatchCooldownUntil)
}

func pressCatch(player *PlayerGameObject, roomObjects []GameObject) *GameObjectHandleEventResult {
	return player.Handle(rightClickEvent(player.GetID(), true), roomObjects)
}

// arrowAt returns an arrow of source that flies to the right at player.
func arrowAt(player, source *PlayerGameObject, clock Clock) *ArrowGameObject {
	x, y, _ := player.Location()
	arrow := NewArrowGameObject("arrow", source, x+1000, y, 1, func(x, y float64) (float64, float64) { return x, y }, clock)
	arrow.SetState(constants.StateX, x)
	arrow.SetState(constants.StateY, y)
	return arrow
}

func isUsed(arrow *ArrowGameObject) bool {
	destroyed, exists := arrow.GetStateValue(constants.StateDestroyed)
	return exists && destroyed.(bool)
}

// newCatchTest returns a player with the given arrows, and another one that shoots at it.
func newCatchTest(t *testing.T, clock Clock, arrows int) (player, shooter *PlayerGameObject) {
	t.Helper()
	player = newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
	player.SetState(constants.StateArrowCount, arrows)
	return player, newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 700, 400)
}

// shootAt makes an arrow of source touch player in a tick at the clock's time.
func shootAt(player, source *PlayerGameObject, clock Clock) (*ArrowGameObject, *GameObjectHandleEventResult) {
	arrow := arrowAt(player, source, clock)
	pinInPlace(player, clock)
	return arrow, player.Handle(tickEvent(), []GameObject{player, arrow})
}

func TestPlayerCatch_Window_CatchesOrDies(t *testing.T) {
	t.Parallel()

	tests := []struct {
		afterMs    int64
		wantCaught bool
	}{
		{afterMs: 0, wantCaught: true},
		{afterMs: 20, wantCaught: true},
		{afterMs: 149, wantCaught: true},
		{afterMs: 150, wantCaught: true},
		{afterMs: 151, wantCaught: false},
		{afterMs: 749, wantCaught: false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%d ms", tt.afterMs), func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player, shooter := newCatchTest(t, clock, 3)
			pressCatch(player, []GameObject{player})
			advanceTo(t, clock, tt.afterMs)

			arrow, result := shootAt(player, shooter, clock)

			if !isUsed(arrow) {
				t.Error("the arrow is still there")
			}
			if !result.StateChanged {
				t.Error("the tick reported no state change")
			}
			if dead := isDead(t, player); dead == tt.wantCaught {
				t.Errorf("dead = %v, want %v", dead, !tt.wantCaught)
			}
			wantArrows := 3
			if tt.wantCaught {
				wantArrows = 4
			}
			if got := arrowCount(t, player); got != wantArrows {
				t.Errorf("%d arrows, want %d", got, wantArrows)
			}
		})
	}
}

// What the player does and where the arrow comes from make no difference to a catch.
func TestPlayerCatch_AnyMovement_Catches(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		prepare func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, objects []GameObject)
		blocks  []GameObject
		arrowDx float64
	}{
		{name: "on the ground", arrowDx: 800, blocks: []GameObject{
			NewBlockGameObject("floor", rectPoints(300, 420, 500, 440)),
		}, prepare: func(t *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, objects []GameObject) {
			t.Helper()
			clock.Advance(20 * time.Millisecond)
			if player.Handle(tickEvent(), objects); !player.onGround {
				t.Fatal("setup: the player is not resting on the floor")
			}
		}},
		{name: "in the air, arrow from the left", arrowDx: 800},
		{name: "in the air, arrow from the right", arrowDx: -800},
		{name: "dashing", arrowDx: 800, prepare: func(_ *testing.T, player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "SPACE", objects)
		}},
		{name: "committed", arrowDx: 800, prepare: func(_ *testing.T, player *PlayerGameObject, _ *simclock.ManualClock, objects []GameObject) {
			pressKey(player, "W", objects)
			pressKey(player, "W", objects)
		}},
		{name: "shot cooldown", arrowDx: 800, prepare: func(_ *testing.T, player *PlayerGameObject, clock *simclock.ManualClock, _ []GameObject) {
			player.SetState(constants.StateShotCooldownUntil, nowMs(clock)+1000)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player, shooter := newCatchTest(t, clock, 1)
			objects := append([]GameObject{player}, tt.blocks...)
			if tt.prepare != nil {
				tt.prepare(t, player, clock, objects)
			}
			pressCatch(player, objects)
			arrow := arrowAt(player, shooter, clock)
			arrow.SetState(constants.StateDx, tt.arrowDx)
			player.Handle(tickEvent(), append(objects, arrow))

			if !isUsed(arrow) || isDead(t, player) || arrowCount(t, player) != 2 {
				t.Errorf("arrow used = %v, dead = %v, %d arrows, want it caught", isUsed(arrow), isDead(t, player), arrowCount(t, player))
			}
		})
	}
}

func TestPlayerCatch_OwnArrow_PassesThrough(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player, _ := newCatchTest(t, clock, 3)
	pressCatch(player, []GameObject{player})
	arrow, _ := shootAt(player, player, clock)
	if isUsed(arrow) || isDead(t, player) || arrowCount(t, player) != 3 {
		t.Errorf("arrow used = %v, dead = %v, %d arrows, want no effect", isUsed(arrow), isDead(t, player), arrowCount(t, player))
	}
}

// A long tick can carry an arrow through the player, and into a wall behind it.
func TestPlayerCatch_ArrowPassedInOneTick_IsCaught(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player, shooter := newCatchTest(t, clock, 3)
	pressCatch(player, []GameObject{player})
	clock.Advance(100 * time.Millisecond)
	arrow := arrowAt(player, shooter, clock)
	arrow.SetState(constants.StateX, 350.0)
	arrow.recordMove([]flightLeg{{line: geo.NewLine(arrow.position(), geo.NewPoint(450, 400))}})
	arrow.SetState(constants.StateX, 450.0)
	arrow.SetState(constants.StateArrowGrounded, true)
	pinInPlace(player, clock)
	player.Handle(tickEvent(), []GameObject{player, arrow})

	if !isUsed(arrow) || isDead(t, player) || arrowCount(t, player) != 4 {
		t.Errorf("arrow used = %v, dead = %v, %d arrows, want it caught", isUsed(arrow), isDead(t, player), arrowCount(t, player))
	}
}

func TestPlayerCatch_FullQuiver_SavesWithoutGain(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		arrows, shot int
		want         int
	}{
		{name: "full", arrows: 4, shot: 1, want: 4},
		{name: "two arrows, room for one", arrows: 3, shot: 2, want: 4},
		{name: "two arrows, room for both", arrows: 0, shot: 2, want: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player, shooter := newCatchTest(t, clock, tt.arrows)
			objects := []GameObject{player}
			for range tt.shot {
				objects = append(objects, arrowAt(player, shooter, clock))
			}
			pressCatch(player, objects)
			player.Handle(tickEvent(), objects)

			for _, obj := range objects[1:] {
				if !isUsed(obj.(*ArrowGameObject)) {
					t.Error("an arrow was not caught")
				}
			}
			if isDead(t, player) {
				t.Error("the player died")
			}
			if got := arrowCount(t, player); got != tt.want {
				t.Errorf("%d arrows, want %d", got, tt.want)
			}
		})
	}
}

func TestPlayerCatch_Cooldown_OnlyAfterMiss(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		// caughtMs is when an arrow arrives, or -1 for a miss
		caughtMs int64
		pressMs  int64
		// ticked says whether the room ticks between the presses
		ticked     bool
		wantOpened bool
	}{
		{name: "miss, at 140 ms", caughtMs: -1, pressMs: 140, ticked: true},
		{name: "miss, at 151 ms", caughtMs: -1, pressMs: 151, ticked: true},
		{name: "miss, at 749 ms", caughtMs: -1, pressMs: 749, ticked: true},
		{name: "miss, at 749 ms without ticks", caughtMs: -1, pressMs: 749},
		{name: "miss, at 750 ms", caughtMs: -1, pressMs: 750, ticked: true, wantOpened: true},
		{name: "miss, at 750 ms without ticks", caughtMs: -1, pressMs: 750, wantOpened: true},
		{name: "catch, at 140 ms", caughtMs: 100, pressMs: 140, ticked: true},
		{name: "catch, at 151 ms", caughtMs: 100, pressMs: 151, ticked: true, wantOpened: true},
		{name: "catch, at 151 ms without ticks", caughtMs: 100, pressMs: 151, wantOpened: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player, shooter := newCatchTest(t, clock, 3)
			objects := []GameObject{player}
			if !pressCatch(player, objects).StateChanged || !isCatching(t, player) {
				t.Fatal("the first press opened no window")
			}
			wantUntil := 750.0
			if got := catchCooldownUntil(t, player); got != wantUntil {
				t.Errorf("ccd = %v after the press, want %v", got, wantUntil)
			}
			if tt.caughtMs >= 0 {
				advanceTo(t, clock, tt.caughtMs)
				shootAt(player, shooter, clock)
				wantUntil = float64(tt.caughtMs)
				if got := catchCooldownUntil(t, player); got != wantUntil {
					t.Errorf("ccd = %v after the catch, want %v", got, wantUntil)
				}
			}
			advanceTo(t, clock, tt.pressMs)
			if tt.ticked {
				player.Handle(tickEvent(), objects)
			}

			result := pressCatch(player, objects)
			if result.StateChanged != tt.wantOpened {
				t.Errorf("the second press reported changed = %v, want %v", result.StateChanged, tt.wantOpened)
			}
			if tt.wantOpened {
				wantUntil = float64(tt.pressMs + 750)
			}
			if got := catchCooldownUntil(t, player); got != wantUntil {
				t.Errorf("ccd = %v after the second press, want %v", got, wantUntil)
			}
			// A press that extended the first window would keep it open here
			windowStart := int64(0)
			if tt.wantOpened {
				windowStart = tt.pressMs
			}
			clock.Advance(15 * time.Millisecond)
			wantOpen := nowMs(clock) <= float64(windowStart+150)
			if got := isCatching(t, player); got != wantOpen {
				t.Errorf("window open = %v at %v ms, want %v", got, nowMs(clock), wantOpen)
			}
		})
	}
}

// A pinned player's tick reports a change only on account of the window.
func TestPlayerCatch_WindowEnd_ReportsStateChange(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player, _ := newCatchTest(t, clock, 3)
	objects := []GameObject{player}
	pressCatch(player, objects)
	for _, tick := range []struct {
		atMs        int64
		wantChanged bool
	}{{150, false}, {160, true}, {180, false}} {
		advanceTo(t, clock, tick.atMs)
		pinInPlace(player, clock)
		if result := player.Handle(tickEvent(), objects); result.StateChanged != tick.wantChanged {
			t.Errorf("tick at %d ms reported changed = %v, want %v", tick.atMs, result.StateChanged, tick.wantChanged)
		}
	}
}

func TestPlayerCatch_PressWhileDrawing_OnlyCancels(t *testing.T) {
	t.Parallel()

	for _, afterMs := range []int64{0, 20, 150} {
		t.Run(fmt.Sprintf("arrow after %d ms", afterMs), func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player, shooter := newCatchTest(t, clock, 3)
			objects := []GameObject{player}
			pressShot(player, objects)
			pressCatch(player, objects)
			if isShooting(t, player) || isCatching(t, player) {
				t.Errorf("shooting = %v and catching = %v after the press, want neither", isShooting(t, player), isCatching(t, player))
			}
			if got := catchCooldownUntil(t, player); got != 0 {
				t.Errorf("ccd = %v, want 0 (no cooldown)", got)
			}
			advanceTo(t, clock, afterMs)
			shootAt(player, shooter, clock)
			if !isDead(t, player) {
				t.Error("the player lived, want the arrow to kill it")
			}
		})
	}
}

func TestPlayerCatch_ShotEndsWindow(t *testing.T) {
	t.Parallel()

	start := func(t *testing.T) (*simclock.ManualClock, *PlayerGameObject, *PlayerGameObject) {
		t.Helper()
		clock := simclock.NewManualClock()
		player, shooter := newCatchTest(t, clock, 3)
		objects := []GameObject{player}
		pressCatch(player, objects)
		advanceTo(t, clock, 40)
		pressShot(player, objects)
		if !isShooting(t, player) || isCatching(t, player) {
			t.Fatalf("shooting = %v and catching = %v after the left press, want only shooting", isShooting(t, player), isCatching(t, player))
		}
		return clock, player, shooter
	}

	t.Run("an arrow kills", func(t *testing.T) {
		t.Parallel()
		clock, player, shooter := start(t)
		shootAt(player, shooter, clock)
		if !isDead(t, player) {
			t.Error("the player lived, want the arrow to kill it")
		}
	})
	t.Run("the right release keeps the shot", func(t *testing.T) {
		t.Parallel()
		clock, player, _ := start(t)
		objects := []GameObject{player}
		advanceTo(t, clock, 80)
		if player.Handle(rightClickEvent(player.GetID(), false), objects); !isShooting(t, player) {
			t.Error("the right release ended the shot")
		}
	})
	t.Run("the cooldown still applies", func(t *testing.T) {
		t.Parallel()
		clock, player, _ := start(t)
		objects := []GameObject{player}
		releaseShot(player, objects)
		for _, press := range []struct {
			atMs int64
			want bool
		}{{100, false}, {749, false}, {750, true}} {
			advanceTo(t, clock, press.atMs)
			if pressCatch(player, objects); isCatching(t, player) != press.want {
				t.Errorf("catching = %v after a press at %d ms, want %v", !press.want, press.atMs, press.want)
			}
		}
	})
	t.Run("a dropped left press keeps the window", func(t *testing.T) {
		t.Parallel()
		clock := simclock.NewManualClock()
		player, _ := newCatchTest(t, clock, 0)
		pressCatch(player, []GameObject{player})
		if pressShot(player, []GameObject{player}); !isCatching(t, player) {
			t.Error("a left press without arrows ended the window")
		}
	})
}

func TestPlayerCatch_Respawn_Clears(t *testing.T) {
	t.Parallel()

	assertClear := func(t *testing.T, player *PlayerGameObject, clock Clock) {
		t.Helper()
		if isCatching(t, player) {
			t.Error("the catch window is open")
		}
		if got := catchCooldownUntil(t, player); got > nowMs(clock) {
			t.Errorf("ccd = %v at %v, want no cooldown", got, nowMs(clock))
		}
		if pressCatch(player, []GameObject{player}); !isCatching(t, player) {
			t.Error("a press opened no window")
		}
	}

	for _, respawnSec := range []float64{0, 0.1, constants.PlayerRespawnTimeSec} {
		t.Run(fmt.Sprintf("killed in a cooldown, respawn after %v s", respawnSec), func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, respawnSec, 400, 400)
			objects := []GameObject{player}
			pressCatch(player, objects)
			advanceTo(t, clock, 200)
			shootAt(player, newTestPlayer(t, clock, 0, 700, 400), clock)
			clock.Advance(time.Duration(respawnSec * float64(time.Second)))
			player.Handle(tickEvent(), objects)
			if isDead(t, player) {
				t.Fatal("setup: the player did not respawn")
			}
			assertClear(t, player, clock)
		})
	}
	t.Run("killed in a window", func(t *testing.T) {
		t.Parallel()
		clock := simclock.NewManualClock()
		player := newTestPlayer(t, clock, 0, 400, 400)
		pressCatch(player, []GameObject{player})
		killTestPlayer(t, player)
		assertClear(t, player, clock)
	})
	t.Run("reset in a window", func(t *testing.T) {
		t.Parallel()
		clock := simclock.NewManualClock()
		player, _ := newCatchTest(t, clock, 3)
		pressCatch(player, []GameObject{player})
		clock.Advance(20 * time.Millisecond)
		player.Reset(400, 400)
		assertClear(t, player, clock)
	})
}

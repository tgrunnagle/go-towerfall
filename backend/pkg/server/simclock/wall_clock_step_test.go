package simclock_test

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
)

// fakeHost is a machine whose wall clock can be set apart from the time that passes.
type fakeHost struct {
	wall    time.Time
	elapsed time.Duration
}

func newFakeHost() *fakeHost {
	return &fakeHost{wall: time.Date(2026, time.December, 14, 12, 0, 0, 0, time.UTC)}
}

// clock returns a WallClock made now, on this host. Make one per host.
func (h *fakeHost) clock() simclock.WallClock {
	return simclock.NewWallClockFrom(
		func() time.Time { return h.wall },
		func(time.Time) time.Duration { return h.elapsed },
	)
}

// pass lets real time pass, which both of the host's clocks follow.
func (h *fakeHost) pass(d time.Duration) {
	h.wall = h.wall.Add(d)
	h.elapsed += d
}

// stepBack sets the host's wall clock back, as a time sync does.
func (h *fakeHost) stepBack(d time.Duration) {
	h.wall = h.wall.Add(-d)
}

// stepSizes are the steps back each test plays through: none, for comparison, the one
// seen in Docker, and one far longer than any cooldown.
var stepSizes = []time.Duration{0, 2 * time.Second, time.Hour}

func TestWallClockNow_HostClockStepsBack_KeepsAdvancing(t *testing.T) {
	t.Parallel()

	host := newFakeHost()
	clock := host.clock()
	start := clock.Now()
	if !start.Equal(host.wall) {
		t.Errorf("a new clock reads %v, want the host's wall clock, %v", start, host.wall)
	}

	host.pass(300 * time.Millisecond)
	host.stepBack(2 * time.Second)
	if got := clock.Now().UnixMilli() - start.UnixMilli(); got != 300 {
		t.Errorf("the clock moved %d ms over 300 ms with a step back, want 300", got)
	}
	host.pass(50 * time.Millisecond)
	if got := clock.Now().UnixMilli() - start.UnixMilli(); got != 350 {
		t.Errorf("the clock moved %d ms over 350 ms with a step back, want 350", got)
	}
}

// player is a player on a host's WallClock, with the calls the tests make.
type player struct {
	*game_objects.PlayerGameObject
}

func spawnPlayer(host *fakeHost) player {
	return player{game_objects.NewPlayerGameObject(
		"player-1", "Player 1", "token-1",
		func() (float64, float64) { return 400, 100 },
		func(x, y float64) (float64, float64) { return x, y },
		host.clock(),
	)}
}

func (p player) handle(event game_objects.EventType, data map[string]interface{}) *game_objects.GameObjectHandleEventResult {
	data["playerId"] = p.GetID()
	return p.Handle(game_objects.NewGameEvent("room-1", event, data, 1, nil), []game_objects.GameObject{p.PlayerGameObject})
}

// click presses or releases a mouse button with the pointer to the right of the player.
func (p player) click(button int, isDown bool) *game_objects.GameObjectHandleEventResult {
	return p.handle(game_objects.EventPlayerClickInput, map[string]interface{}{
		"button": button, "isDown": isDown, "x": 700.0, "y": 100.0,
	})
}

func (p player) pressDash() {
	p.handle(game_objects.EventPlayerKeyInput, map[string]interface{}{"key": "SPACE", "isDown": true})
}

func (p player) value(t *testing.T, key string) interface{} {
	t.Helper()
	value, exists := p.GetStateValue(key)
	if !exists {
		t.Fatalf("player has no state %q", key)
	}
	return value
}

func TestPlayerDraw_HostClockStepsBackAfterSpawn_Starts(t *testing.T) {
	t.Parallel()
	for _, step := range stepSizes {
		t.Run(step.String(), func(t *testing.T) {
			t.Parallel()
			host := newFakeHost()
			p := spawnPlayer(host)
			host.pass(100 * time.Millisecond)
			host.stepBack(step)

			p.click(0, true)
			if p.value(t, constants.StateShooting) != true {
				t.Error("the draw was dropped")
			}
		})
	}
}

func TestPlayerShot_HostClockStepsBackDuringDraw_KeepsPower(t *testing.T) {
	t.Parallel()
	for _, step := range stepSizes {
		t.Run(step.String(), func(t *testing.T) {
			t.Parallel()
			host := newFakeHost()
			p := spawnPlayer(host)
			p.click(0, true)
			host.pass(300 * time.Millisecond)
			host.stepBack(step)
			host.pass(100 * time.Millisecond)

			result := p.click(0, false)
			if len(result.RaisedEvents) != 1 {
				t.Fatalf("the release raised %d events, want the arrow's creation", len(result.RaisedEvents))
			}
			arrow := result.RaisedEvents[0].Data["object"].(*game_objects.ArrowGameObject)
			dx, _ := arrow.GetStateValue(constants.StateDx)
			// 400 ms is half a charge, halfway between 300 and 800 px/s
			if math.Abs(dx.(float64)-550) > 1e-9 {
				t.Errorf("the arrow left at %v px/s, want 550", dx)
			}
		})
	}
}

func TestPlayerCooldowns_HostClockStepsBack_KeepLength(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		press    func(p player)
		key      string // of the state that holds the cooldown's end
		cooldown time.Duration
	}{
		{name: "dash", press: player.pressDash, key: constants.StateDashCooldownUntil, cooldown: 500 * time.Millisecond},
		{name: "catch", press: func(p player) { p.click(2, true) }, key: constants.StateCatchCooldownUntil, cooldown: 750 * time.Millisecond},
	}
	for _, tt := range tests {
		for _, step := range stepSizes {
			t.Run(tt.name+", "+step.String(), func(t *testing.T) {
				t.Parallel()
				host := newFakeHost()
				p := spawnPlayer(host)
				atSpawn := p.value(t, tt.key)

				host.stepBack(step)
				tt.press(p)
				first := p.value(t, tt.key)
				if first == atSpawn {
					t.Fatal("the first press was dropped")
				}

				host.pass(tt.cooldown - time.Millisecond)
				host.stepBack(step)
				tt.press(p)
				if got := p.value(t, tt.key); got != first {
					t.Errorf("a press 1 ms before the cooldown's end started another: %v, then %v", first, got)
				}

				host.pass(time.Millisecond)
				tt.press(p)
				if got := p.value(t, tt.key); got == first {
					t.Error("a press at the cooldown's end was dropped")
				}
			})
		}
	}
}

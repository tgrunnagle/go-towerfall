package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
)

const testTickInterval = 20 * time.Millisecond

// newManualClockRoom builds a room on a manual clock with two players, "killer" and "victim".
func newManualClockRoom(t *testing.T, trainingOptions *TrainingOptions, opts ...RoomOption) (*GameRoom, *simclock.ManualClock) {
	t.Helper()
	clock := simclock.NewManualClock()
	opts = append([]RoomOption{WithClock(clock)}, opts...)
	room, err := NewGameRoomWithTrainingConfig("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", nil, trainingOptions, opts...)
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	for _, id := range []string{"killer", "victim"} {
		if !room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token"}) {
			t.Fatalf("Failed to add player %s", id)
		}
	}
	return room, clock
}

func roomPlayer(t *testing.T, room *GameRoom, id string) *game_objects.PlayerGameObject {
	t.Helper()
	obj, exists := room.ObjectManager.GetObject(id)
	if !exists || obj == nil {
		t.Fatalf("player %s not in room", id)
	}
	return obj.(*game_objects.PlayerGameObject)
}

func roomTick(room *GameRoom) *game_objects.GameEvent {
	return game_objects.NewGameEvent(room.ID, game_objects.EventGameTick, nil, 1, nil)
}

func playerXY(t *testing.T, player *game_objects.PlayerGameObject) (float64, float64) {
	t.Helper()
	x, _ := player.GetStateValue(constants.StateX)
	y, _ := player.GetStateValue(constants.StateY)
	return x.(float64), y.(float64)
}

func playerDead(t *testing.T, player *game_objects.PlayerGameObject) bool {
	t.Helper()
	dead, _ := player.GetStateValue(constants.StateDead)
	return dead.(bool)
}

// placeArrowOnVictim moves the victim to the middle of the room, clear of every
// spawn location, and places a flying arrow shot by the killer on top of it, so
// the next tick kills the victim.
func placeArrowOnVictim(t *testing.T, room *GameRoom, killer, victim *game_objects.PlayerGameObject) {
	t.Helper()
	const victimX, victimY = 400.0, 200.0
	victim.SetState(constants.StateX, victimX)
	victim.SetState(constants.StateY, victimY)
	arrow := game_objects.NewArrowGameObject("arrow-on-victim", killer, victimX+100, victimY, 0.5, room.Map.WrapPosition, room.Clock())
	arrow.SetState(constants.StateX, victimX)
	arrow.SetState(constants.StateY, victimY)
	room.addObject(arrow)
}

func isRespawnLocation(room *GameRoom, x, y float64) bool {
	for _, loc := range room.Map.(*game_maps.BaseMap).RespawnLocations {
		if loc.X == x && loc.Y == y {
			return true
		}
	}
	return false
}

func TestIsTrainingComplete_ManualClock_UsesSimTime(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	room, err := NewGameRoomWithTrainingConfig("test-id", "test-room", "PASSWORD", "ABCD", "meta/default.json", nil, &TrainingOptions{
		Enabled:            true,
		MaxGameDurationSec: 60,
	}, WithClock(clock))
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}

	steps := []struct {
		name         string
		advance      time.Duration
		sleep        time.Duration
		wantElapsed  float64
		wantComplete bool
	}{
		{name: "at start", wantElapsed: 0, wantComplete: false},
		{name: "real time passes, sim clock does not", sleep: 50 * time.Millisecond, wantElapsed: 0, wantComplete: false},
		{name: "just short of the limit", advance: 59*time.Second + 999*time.Millisecond, wantElapsed: 59.999, wantComplete: false},
		{name: "at the limit", advance: time.Millisecond, wantElapsed: 60, wantComplete: true},
		{name: "past the limit", advance: time.Second, wantElapsed: 61, wantComplete: true},
	}

	for _, step := range steps {
		time.Sleep(step.sleep)
		clock.Advance(step.advance)
		if got := room.GetTrainingElapsedSeconds(); math.Abs(got-step.wantElapsed) > 1e-9 {
			t.Errorf("%s: GetTrainingElapsedSeconds() = %v, want %v", step.name, got, step.wantElapsed)
		}
		if got := room.IsTrainingComplete(); got != step.wantComplete {
			t.Errorf("%s: IsTrainingComplete() = %v, want %v", step.name, got, step.wantComplete)
		}
	}
}

func TestGameRoomReset_PendingRespawn_Cleared(t *testing.T) {
	t.Parallel()

	room, clock := newManualClockRoom(t, nil)
	killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")

	placeArrowOnVictim(t, room, killer, victim)
	room.Handle([]*game_objects.GameEvent{roomTick(room)})
	if !playerDead(t, victim) || !victim.RespawnPending() {
		t.Fatalf("victim dead=%v respawnPending=%v after the arrow hit, want a dead player waiting to respawn", playerDead(t, victim), victim.RespawnPending())
	}

	room.Reset()
	if playerDead(t, victim) {
		t.Fatal("victim still dead after Reset")
	}
	if victim.RespawnPending() {
		t.Fatal("respawn still pending after Reset")
	}

	// Tick 20 ms at a time to 6 s, past the old 5 s deadline. The player falls to
	// the floor and rests there; a second respawn would teleport them back up.
	prevX, prevY := playerXY(t, victim)
	for elapsed := testTickInterval; elapsed <= 6*time.Second; elapsed += testTickInterval {
		clock.Advance(testTickInterval)
		room.Handle([]*game_objects.GameEvent{roomTick(room)})
		if playerDead(t, victim) {
			t.Fatalf("victim died at %v after Reset", elapsed)
		}
		x, y := playerXY(t, victim)
		if elapsed >= 4*time.Second && (math.Abs(x-prevX) > 5 || math.Abs(y-prevY) > 5) {
			t.Fatalf("victim moved from (%v, %v) to (%v, %v) at %v after Reset, want them resting on the floor", prevX, prevY, x, y, elapsed)
		}
		prevX, prevY = x, y
	}
	if victim.RespawnPending() {
		t.Error("respawn pending after ticking past the old deadline")
	}
}

func TestPlayerRespawn_ZeroRespawnTime_AliveSameTick(t *testing.T) {
	t.Parallel()

	room, _ := newManualClockRoom(t, &TrainingOptions{Enabled: true, DisableRespawnTimer: true})
	if room.GetRespawnTimeSec() != 0 {
		t.Fatalf("room respawn time = %v, want 0", room.GetRespawnTimeSec())
	}
	killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
	placeArrowOnVictim(t, room, killer, victim)

	// processEvent is the server's tick path: it handles the tick and records kills and deaths.
	NewServer().processEvent(room, roomTick(room))

	// The clock has not moved, so the victim's current state is the state that tick produced.
	state := victim.GetState()
	if state[constants.StateDead].(bool) {
		t.Fatal("victim dead after the tick that killed them, want alive with instant respawn")
	}
	if x, y := state[constants.StateX].(float64), state[constants.StateY].(float64); !isRespawnLocation(room, x, y) {
		t.Errorf("victim at (%v, %v), want a respawn location", x, y)
	}
	if victim.RespawnPending() {
		t.Error("respawn pending with a respawn time of 0")
	}
	victimStats, _ := room.GetPlayerStats("victim")
	killerStats, _ := room.GetPlayerStats("killer")
	if victimStats.Deaths != 1 || killerStats.Kills != 1 {
		t.Errorf("victim deaths = %d, killer kills = %d, want exactly one of each", victimStats.Deaths, killerStats.Kills)
	}
}

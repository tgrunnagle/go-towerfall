package game_objects

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

const (
	testSpawnX = 100.0
	testSpawnY = 300.0
)

// killTestPlayer moves player away from the spawn point, drains its health and kills it.
func killTestPlayer(t *testing.T, player *PlayerGameObject) {
	t.Helper()
	player.SetState(constants.StateX, 400.0)
	player.SetState(constants.StateY, 100.0)
	player.SetState(constants.StateHealth, 0)
	player.handleDeath()
}

func isDead(t *testing.T, player *PlayerGameObject) bool {
	t.Helper()
	dead, exists := player.GetStateValue(constants.StateDead)
	if !exists {
		t.Fatal("player has no dead state")
	}
	return dead.(bool)
}

func assertRespawned(t *testing.T, player *PlayerGameObject) {
	t.Helper()
	if isDead(t, player) {
		t.Fatal("player is dead, want alive")
	}
	x, _ := player.GetStateValue(constants.StateX)
	y, _ := player.GetStateValue(constants.StateY)
	if x.(float64) != testSpawnX || y.(float64) != testSpawnY {
		t.Errorf("player at (%v, %v), want respawn location (%v, %v)", x, y, testSpawnX, testSpawnY)
	}
	if health, _ := player.GetStateValue(constants.StateHealth); health != constants.PlayerStartingHealth {
		t.Errorf("player health = %v, want %v", health, constants.PlayerStartingHealth)
	}
	if player.RespawnPending() {
		t.Error("respawn still pending after the player respawned")
	}
}

func TestPlayerRespawn_ManualClock_RespawnsOnFirstTickAtDeadline(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, 5.0, testSpawnX, testSpawnY)
	roomObjects := map[string]GameObject{player.GetID(): player}

	killTestPlayer(t, player)
	if !player.RespawnPending() {
		t.Fatal("no respawn pending after death")
	}

	clock.Advance(4900 * time.Millisecond)
	if result := player.Handle(tickEvent(), roomObjects); result.StateChanged {
		t.Error("tick before the deadline reported a state change")
	}
	if !isDead(t, player) {
		t.Fatal("player respawned 4.9 s after death, want still dead until 5 s")
	}

	clock.Advance(100 * time.Millisecond)
	if result := player.Handle(tickEvent(), roomObjects); !result.StateChanged {
		t.Error("respawning tick did not report a state change")
	}
	assertRespawned(t, player)
}

func TestPlayerRespawn_NoTick_StaysDead(t *testing.T) {
	t.Parallel()

	// A wall clock with a short respawn time: real time passes well beyond the
	// deadline, but only a game tick may respawn the player.
	player := newTestPlayer(t, simclock.NewWallClock(), 0.02, testSpawnX, testSpawnY)

	killTestPlayer(t, player)
	time.Sleep(100 * time.Millisecond)
	if !isDead(t, player) {
		t.Fatal("player respawned without a game tick")
	}

	player.Handle(tickEvent(), map[string]GameObject{player.GetID(): player})
	assertRespawned(t, player)
}

func TestPlayerRespawn_NonTickEvents_DoNotRespawn(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	player := newTestPlayer(t, clock, 5.0, testSpawnX, testSpawnY)
	roomObjects := map[string]GameObject{player.GetID(): player}

	killTestPlayer(t, player)
	clock.Advance(10 * time.Second)

	keyEvent := NewGameEvent("room-1", EventPlayerKeyInput, map[string]interface{}{
		"playerId": player.GetID(),
		"key":      "D",
		"isDown":   true,
	}, 1, nil)
	for _, event := range []*GameEvent{keyEvent, clickEvent(player.GetID(), true, 600, 400)} {
		if result := player.Handle(event, roomObjects); result.StateChanged {
			t.Errorf("%s event changed a dead player's state", event.EventType)
		}
		if !isDead(t, player) {
			t.Fatalf("%s event respawned the player, want only a game tick to", event.EventType)
		}
	}

	player.Handle(tickEvent(), roomObjects)
	assertRespawned(t, player)
}

func TestPlayerRespawn_ConcurrentTicks_RespawnsOnce(t *testing.T) {
	t.Parallel()

	const tickCount = 50

	clock := simclock.NewManualClock()
	var respawnLocationCalls atomic.Int32
	player := NewPlayerGameObjectWithRespawnTime(
		"player-1",
		"Player 1",
		"token-1",
		func() (float64, float64) {
			respawnLocationCalls.Add(1)
			return testSpawnX, testSpawnY
		},
		func(x, y float64) (float64, float64) { return x, y },
		5.0,
		clock,
	)
	roomObjects := map[string]GameObject{player.GetID(): player}

	killTestPlayer(t, player)
	clock.Advance(5*time.Second + time.Millisecond)
	callsBefore := respawnLocationCalls.Load()

	// Release all ticks at once, as overlapping tick goroutines do in a wall-clock room.
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range tickCount {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			player.Handle(tickEvent(), roomObjects)
		}()
	}
	close(start)
	wg.Wait()

	// Every respawn picks a respawn location, so the call count is the respawn count.
	if got := respawnLocationCalls.Load() - callsBefore; got != 1 {
		t.Errorf("player respawned %d times across %d concurrent ticks, want 1", got, tickCount)
	}
	if isDead(t, player) {
		t.Error("player still dead after concurrent ticks past the deadline")
	}
	if player.RespawnPending() {
		t.Error("respawn still pending after concurrent ticks past the deadline")
	}
}

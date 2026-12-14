package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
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
	arrow := game_objects.NewArrowGameObject("arrow-on-"+victim.GetID(), killer, victimX+100, victimY, 0.5, room.Map.WrapPosition, room.Clock())
	arrow.SetState(constants.StateX, victimX)
	arrow.SetState(constants.StateY, victimY)
	room.addObject(arrow)
}

func isRespawnLocation(room *GameRoom, x, y float64) bool {
	for _, loc := range room.Map.GetRespawnLocations() {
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

	// Two rooms with the same seed: in one the victim dies before Reset, in the
	// control room nobody does. Reset draws the same spawn locations in both, so
	// from then on the rooms must stay identical. A stale respawn in the first
	// room would draw another spawn location and move the victim, and they would
	// diverge at the old deadline.
	room, clock := newManualClockRoom(t, nil, WithSeed(7))
	control, controlClock := newManualClockRoom(t, nil, WithSeed(7))
	killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")

	placeArrowOnVictim(t, room, killer, victim)
	room.Handle([]*game_objects.GameEvent{roomTick(room)})
	control.Handle([]*game_objects.GameEvent{roomTick(control)})
	if !playerDead(t, victim) || !victim.RespawnPending() {
		t.Fatalf("victim dead=%v respawnPending=%v after the arrow hit, want a dead player waiting to respawn", playerDead(t, victim), victim.RespawnPending())
	}

	room.Reset()
	control.Reset()
	if playerDead(t, victim) {
		t.Fatal("victim still dead after Reset")
	}
	if victim.RespawnPending() {
		t.Fatal("respawn still pending after Reset")
	}

	// Tick 20 ms at a time to 6 s, past the old 5 s deadline.
	for elapsed := testTickInterval; elapsed <= 6*time.Second; elapsed += testTickInterval {
		clock.Advance(testTickInterval)
		controlClock.Advance(testTickInterval)
		room.Handle([]*game_objects.GameEvent{roomTick(room)})
		control.Handle([]*game_objects.GameEvent{roomTick(control)})
		for _, id := range []string{"killer", "victim"} {
			if got, want := snapshotPlayer(t, room, id), snapshotPlayer(t, control, id); got != want {
				t.Fatalf("%v after Reset: player %s = %+v, want %+v as in the room where nobody died", elapsed, id, got, want)
			}
		}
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

// scriptedInputs returns the input events for tick, for player IDs "killer" and
// "victim". The killer first takes a point-blank shot (the caller starts both
// players on one point, so it kills the victim, who respawns 5 s later); then both
// run, jump and shoot at each other on a 150-tick cycle.
func scriptedInputs(roomID string, tick int) []*game_objects.GameEvent {
	key := func(playerID, key string, isDown bool) *game_objects.GameEvent {
		return game_objects.NewGameEvent(roomID, game_objects.EventPlayerKeyInput, map[string]interface{}{
			"playerId": playerID, "key": key, "isDown": isDown,
		}, 1, nil)
	}
	click := func(playerID string, isDown bool, x, y float64) *game_objects.GameEvent {
		return game_objects.NewGameEvent(roomID, game_objects.EventPlayerClickInput, map[string]interface{}{
			"playerId": playerID, "isDown": isDown, "button": 0, "x": x, "y": y,
		}, 1, nil)
	}

	switch tick {
	case 20:
		return []*game_objects.GameEvent{click("killer", true, 400, 300)}
	case 40:
		return []*game_objects.GameEvent{click("killer", false, 400, 300)}
	}
	if tick < 60 {
		return nil
	}

	switch (tick - 60) % 150 {
	case 0:
		return []*game_objects.GameEvent{key("killer", "D", true), key("victim", "A", true)}
	case 10:
		return []*game_objects.GameEvent{key("killer", "W", true)}
	case 25:
		return []*game_objects.GameEvent{click("killer", true, 700, 300)}
	case 50:
		return []*game_objects.GameEvent{click("killer", false, 700, 500)}
	case 60:
		return []*game_objects.GameEvent{click("victim", true, 100, 300), key("victim", "W", true)}
	case 90:
		return []*game_objects.GameEvent{click("victim", false, 100, 500)}
	case 100:
		return []*game_objects.GameEvent{key("killer", "D", false), key("killer", "A", true)}
	case 120:
		return []*game_objects.GameEvent{key("victim", "A", false), key("victim", "D", true), key("killer", "A", false)}
	case 140:
		return []*game_objects.GameEvent{key("victim", "D", false)}
	}
	return nil
}

// playerSnapshot is the per-player state two rooms are compared on.
type playerSnapshot struct {
	X, Y, Dx, Dy  float64
	ArrowCount    int
	Dead          bool
	Kills, Deaths int
}

func snapshotPlayer(t *testing.T, room *GameRoom, id string) playerSnapshot {
	t.Helper()
	state := roomPlayer(t, room, id).GetState()
	stats, _ := room.GetPlayerStats(id)
	return playerSnapshot{
		X:          state[constants.StateX].(float64),
		Y:          state[constants.StateY].(float64),
		Dx:         state[constants.StateDx].(float64),
		Dy:         state[constants.StateDy].(float64),
		ArrowCount: state[constants.StateArrowCount].(int),
		Dead:       state[constants.StateDead].(bool),
		Kills:      stats.Kills,
		Deaths:     stats.Deaths,
	}
}

func TestGameRoom_SameSeedSameInputs_IdenticalTrajectories(t *testing.T) {
	t.Parallel()

	const ticks = 500
	server := NewServer()
	roomA, clockA := newManualClockRoom(t, nil, WithSeed(42))
	roomB, clockB := newManualClockRoom(t, nil, WithSeed(42))
	for _, room := range []*GameRoom{roomA, roomB} {
		x, y := playerXY(t, roomPlayer(t, room, "killer"))
		placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	}

	arrowsFired, victimRespawned := false, false
	for tick := range ticks {
		for _, run := range []struct {
			room  *GameRoom
			clock *simclock.ManualClock
		}{{roomA, clockA}, {roomB, clockB}} {
			run.clock.Advance(testTickInterval)
			for _, input := range scriptedInputs(run.room.ID, tick) {
				server.processEvent(run.room, input)
			}
			server.processEvent(run.room, roomTick(run.room))
		}

		for _, id := range []string{"killer", "victim"} {
			a, b := snapshotPlayer(t, roomA, id), snapshotPlayer(t, roomB, id)
			if a != b {
				t.Fatalf("tick %d: player %s diverged:\nroom A: %+v\nroom B: %+v", tick, id, a, b)
			}
			if a.ArrowCount < constants.PlayerStartingArrows {
				arrowsFired = true
			}
			if id == "victim" && a.Deaths > 0 && !a.Dead {
				victimRespawned = true
			}
		}
	}

	// The scripted game must exercise shooting, a kill and a respawn, or the
	// comparison above proves little.
	killer, victim := snapshotPlayer(t, roomA, "killer"), snapshotPlayer(t, roomA, "victim")
	if !arrowsFired || killer.Kills == 0 || victim.Deaths == 0 || !victimRespawned {
		t.Errorf("scripted game too quiet: arrows fired %v, killer kills %d, victim deaths %d, victim respawned %v",
			arrowsFired, killer.Kills, victim.Deaths, victimRespawned)
	}
}

func TestGameRoom_DifferentSeeds_VarySpawn(t *testing.T) {
	t.Parallel()

	firstSpawn := func(seed int64) (float64, float64) {
		t.Helper()
		room, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", WithSeed(seed))
		if err != nil {
			t.Fatalf("Failed to create room: %v", err)
		}
		if len(room.Map.GetRespawnLocations()) < 2 {
			t.Fatalf("map has %d respawn locations, want more than one", len(room.Map.GetRespawnLocations()))
		}
		room.AddPlayer("player", &ConnectedPlayer{ID: "player", Name: "player", Token: "token"})
		return playerXY(t, roomPlayer(t, room, "player"))
	}

	differing := 0
	for i := range int64(10) {
		ax, ay := firstSpawn(i)
		bx, by := firstSpawn(i + 1000)
		if ax != bx || ay != by {
			differing++
		}
		// The same seed always gives the same spawn.
		if cx, cy := firstSpawn(i); cx != ax || cy != ay {
			t.Errorf("seed %d spawned the first player at (%v, %v) and then (%v, %v)", i, ax, ay, cx, cy)
		}
	}
	if differing == 0 {
		t.Error("ten pairs of different seeds all spawned the first player at the same location")
	}
}

func TestNewGameRoom_DefaultConstructors_UseWallClock(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		build func() (*GameRoom, error)
	}{
		{name: "NewGameRoom", build: func() (*GameRoom, error) {
			return NewGameRoom("id", "room", "PASSWORD", "ABCD", "meta/default.json")
		}},
		{name: "NewGameRoomWithTickConfig", build: func() (*GameRoom, error) {
			return NewGameRoomWithTickConfig("id", "room", "PASSWORD", "ABCD", "meta/default.json", &TickConfig{TickMultiplier: 2})
		}},
		{name: "NewGameRoomWithTrainingConfig", build: func() (*GameRoom, error) {
			return NewGameRoomWithTrainingConfig("id", "room", "PASSWORD", "ABCD", "meta/default.json", nil, &TrainingOptions{Enabled: true})
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, err := tt.build()
			if err != nil {
				t.Fatalf("Failed to create room: %v", err)
			}
			if _, ok := room.Clock().(simclock.WallClock); !ok {
				t.Errorf("room clock is %T, want simclock.WallClock", room.Clock())
			}
		})
	}
}

func TestNewGameRoom_NilClock_ReturnsError(t *testing.T) {
	t.Parallel()

	if _, err := NewGameRoom("id", "room", "PASSWORD", "ABCD", "meta/default.json", WithClock(nil)); err == nil {
		t.Error("NewGameRoom with a nil clock returned no error")
	}
}

func TestGameRoomHandle_ManualClock_ShotArrowUsesRoomClock(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	room, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", WithClock(clock))
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	room.AddPlayer("shooter", &ConnectedPlayer{ID: "shooter", Name: "shooter", Token: "shooter-token"})
	shooter := roomPlayer(t, room, "shooter")
	shooter.SetState(constants.StateX, 400.0)
	shooter.SetState(constants.StateY, 200.0)

	click := func(isDown bool) *game_objects.GameEvent {
		return game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
			"playerId": "shooter", "isDown": isDown, "button": 0, "x": 600.0, "y": 200.0,
		}, 1, nil)
	}
	room.Handle([]*game_objects.GameEvent{click(true)})
	clock.Advance(time.Second)
	room.Handle([]*game_objects.GameEvent{click(false)})

	var arrow game_objects.GameObject
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if obj.GetObjectType() == constants.ObjectTypeArrow {
			arrow = obj
		}
	}
	if arrow == nil {
		t.Fatal("releasing the shot through room.Handle created no arrow")
	}
	arrowX := func() float64 {
		x, _ := arrow.GetStateValue(constants.StateX)
		return x.(float64)
	}

	// With the room clock still, a tick does not move the arrow.
	startX := arrowX()
	room.Handle([]*game_objects.GameEvent{roomTick(room)})
	if got := arrowX(); got != startX {
		t.Fatalf("arrow moved from x=%v to x=%v on a tick with the room clock still", startX, got)
	}

	// After 20 ms of room clock, it moves by its velocity times 0.02 s.
	dx, _ := arrow.GetStateValue(constants.StateDx)
	want := dx.(float64) * testTickInterval.Seconds()
	clock.Advance(testTickInterval)
	room.Handle([]*game_objects.GameEvent{roomTick(room)})
	if moved := arrowX() - startX; math.Abs(moved-want) > 1e-9 {
		t.Errorf("arrow moved %v px over 20 ms of room clock, want %v", moved, want)
	}
}

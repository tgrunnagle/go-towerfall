package server

import (
	"fmt"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
)

const (
	// A player that stands on the ground of the flat test map
	groundY = 540.0
	// The fastest fall, in px/s, and how far it goes in one tick
	fastestFall     = constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	fastestFallTick = 12.0
	jumpPxPerSec    = constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
	walkPxPerSec    = constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
	// How far apart the centres of two players that touch are
	contactPx = 2 * constants.PlayerRadius
	// The velocity of a stomper after its stomp
	bounceDy = -400.0
)

// stompPlayer is where a player is, and how it moves, at the last check before a stomp.
type stompPlayer struct {
	id           string
	x, y, dx, dy float64
}

// startStomp puts the players in their places, lets the room check them there, and sets
// them moving. Players that are not in the room yet join it, in the order given.
func startStomp(t *testing.T, room *GameRoom, players ...stompPlayer) {
	t.Helper()
	for _, p := range players {
		if obj, _ := room.ObjectManager.GetObject(p.id); obj == nil {
			joinAt(t, room, p.id, p.x, p.y)
		}
		placePlayer(room, roomPlayer(t, room, p.id), p.x, p.y)
	}
	// No time has passed, so this tick moves nobody
	applyEvent(room, roomTick(room))
	for _, p := range players {
		player := roomPlayer(t, room, p.id)
		player.SetState(constants.StateDx, p.dx)
		player.SetState(constants.StateDy, p.dy)
	}
}

// newStompRoom builds a room on a manual clock where nobody has joined yet, and returns
// it with a function that runs one tick of it.
func newStompRoom(t *testing.T, options *TrainingOptions) (*GameRoom, func() *HandleEventResult) {
	t.Helper()
	room, clock := newManualClockRoom(t, options)
	room.RemovePlayer("killer")
	room.RemovePlayer("victim")
	return room, func() *HandleEventResult {
		clock.Advance(testTickInterval)
		return applyEvent(room, roomTick(room))
	}
}

func storedFloat(t *testing.T, player *game_objects.PlayerGameObject, key string) float64 {
	t.Helper()
	value, ok := player.GetStateValue(key)
	if !ok {
		t.Fatalf("player %s has no state %q", player.GetID(), key)
	}
	return value.(float64)
}

func assertVelocity(t *testing.T, room *GameRoom, id string, wantDx, wantDy float64) {
	t.Helper()
	player := roomPlayer(t, room, id)
	if dx, dy := storedFloat(t, player, constants.StateDx), storedFloat(t, player, constants.StateDy); dx != wantDx || dy != wantDy {
		t.Errorf("velocity of %s = (%v, %v), want (%v, %v)", id, dx, dy, wantDx, wantDy)
	}
}

// deathsIn returns the killer of each player that died in a tick, and fails the test if
// one died twice.
func deathsIn(t *testing.T, result *HandleEventResult) map[string]string {
	t.Helper()
	killers := make(map[string]string)
	for _, event := range result.Events {
		if event.EventType != game_objects.EventPlayerDied {
			continue
		}
		victim := event.Data["objectID"].(string)
		if _, twice := killers[victim]; twice {
			t.Errorf("%s died twice in one tick", victim)
		}
		killers[victim] = event.Data["killerID"].(string)
	}
	return killers
}

// stompStats returns the statistics of a player that did nothing but kill by stomping.
func stompStats(kills int) PlayerStats {
	return PlayerStats{Kills: kills, ActionCounts: game_objects.ActionCounts{StompKills: kills}}
}

var stompRespawns = []struct {
	name    string
	options *TrainingOptions
}{
	{name: "respawn after 5 s"},
	{name: "instant respawn", options: &TrainingOptions{Enabled: true, DisableRespawnTimer: true}},
}

func TestPlayerStomp_FromAbove_KillsAndBounces(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		dx, dy float64
	}{
		{name: "fastest fall", dy: fastestFall},
		{name: "moving sideways", dx: 120, dy: fastestFall},
		{name: "just above the slowest fall that stomps", dx: -120, dy: 101},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, tick := newStompRoom(t, nil)
			startStomp(t, room,
				stompPlayer{id: "stomper", x: openX, y: groundY - 41, dx: tt.dx, dy: tt.dy},
				stompPlayer{id: "victim", x: openX, y: groundY})

			result := tick()

			if deaths := deathsIn(t, result); len(deaths) != 1 || deaths["victim"] != "stomper" {
				t.Errorf("deaths = %v, want the victim killed by the stomper", deaths)
			}
			assertStats(t, room, "stomper", stompStats(1))
			assertStats(t, room, "victim", PlayerStats{Deaths: 1})
			if !playerDead(t, roomPlayer(t, room, "victim")) || playerDead(t, roomPlayer(t, room, "stomper")) {
				t.Error("want the victim dead and the stomper alive")
			}
			assertVelocity(t, room, "stomper", tt.dx, bounceDy)
			for _, id := range []string{"stomper", "victim"} {
				if result.UpdatedObjects[id] == nil {
					t.Errorf("%s is not among the updated objects", id)
				}
			}
			for _, event := range result.Events {
				if event.EventType == game_objects.EventPlayerDied && (event.Data["x"] != openX || event.Data["y"] != groundY) {
					t.Errorf("died at (%v, %v), want (%v, %v)", event.Data["x"], event.Data["y"], openX, groundY)
				}
			}
		})
	}
}

func TestPlayerStomp_OtherContacts_NobodyDies(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		a, b stompPlayer
	}{
		{name: "side by side on the ground",
			a: stompPlayer{x: 400, y: groundY}, b: stompPlayer{x: 440, y: groundY}},
		{name: "walk through each other",
			a: stompPlayer{x: 375, y: groundY, dx: walkPxPerSec}, b: stompPlayer{x: 425, y: groundY, dx: -walkPxPerSec}},
		{name: "rise into a standing one",
			a: stompPlayer{x: 400, y: 200}, b: stompPlayer{x: 400, y: 245, dy: -jumpPxPerSec}},
		{name: "both rise, the lower one faster",
			a: stompPlayer{x: 400, y: 300, dy: -200}, b: stompPlayer{x: 400, y: 342, dy: -jumpPxPerSec}},
		{name: "fall together at the same speed",
			a: stompPlayer{x: 400, y: 100, dy: 300}, b: stompPlayer{x: 400, y: 141, dy: 300}},
		// From here the rounding of their positions brings them closer by 1e-14 px
		{name: "touch and fall together at the same speed",
			a: stompPlayer{x: 400, y: 122.3, dy: 300}, b: stompPlayer{x: 400, y: 162.3, dy: 300}},
		{name: "fall slower than 5 m/s",
			a: stompPlayer{x: 400, y: groundY - 41, dy: 99}, b: stompPlayer{x: 400, y: groundY}},
		{name: "fall slower than 5 m/s onto a rising one",
			a: stompPlayer{x: 400, y: 200, dy: 90}, b: stompPlayer{x: 400, y: 245, dy: -jumpPxPerSec}},
		{name: "fall while overlapping already",
			a: stompPlayer{x: 400, y: groundY - 39, dy: fastestFall}, b: stompPlayer{x: 400, y: groundY}},
		{name: "fall past at the side",
			a: stompPlayer{x: 441, y: 200, dy: fastestFall}, b: stompPlayer{x: 400, y: 241}},
		{name: "fall while moving apart",
			a: stompPlayer{x: 370, y: 200, dx: -walkPxPerSec, dy: 101}, b: stompPlayer{x: 400, y: 230}},
		// The straight line from one edge to the other passes over b
		{name: "cross the room's edge",
			a: stompPlayer{x: 835, y: 180, dx: walkPxPerSec, dy: fastestFall}, b: stompPlayer{x: 400, y: 218}},
	}
	for _, tt := range tests {
		for _, aFirst := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, a joins first %v", tt.name, aFirst), func(t *testing.T) {
				t.Parallel()
				room, tick := newStompRoom(t, nil)
				players := []stompPlayer{tt.a, tt.b}
				players[0].id, players[1].id = "a", "b"
				if !aFirst {
					players[0], players[1] = players[1], players[0]
				}
				startStomp(t, room, players...)
				for n := range 5 {
					if deaths := deathsIn(t, tick()); len(deaths) != 0 {
						t.Fatalf("deaths in tick %d = %v, want none", n, deaths)
					}
				}
			})
		}
	}
}

// playFall resets the room, puts a stomper that falls at the fastest speed gap px before
// its contact with victim, offset px to the side, and returns their stats after 4 ticks.
func playFall(t *testing.T, room *GameRoom, tick func() *HandleEventResult, victim stompPlayer, offset, gap float64, stomperFirst bool) (stomperStats, victimStats PlayerStats) {
	t.Helper()
	room.Reset()
	contactHeight := math.Sqrt(contactPx*contactPx - offset*offset)
	stomper := stompPlayer{id: "stomper", x: victim.x + offset, y: victim.y - contactHeight - gap, dy: fastestFall}
	if stomperFirst {
		startStomp(t, room, stomper, victim)
	} else {
		startStomp(t, room, victim, stomper)
	}
	for range 4 {
		tick()
	}
	stats := room.GetAllPlayerStats()
	return *stats["stomper"], *stats["victim"]
}

func TestPlayerStomp_OffCentreAndOrder_SameResult(t *testing.T) {
	t.Parallel()
	victims := []struct {
		name   string
		player stompPlayer
	}{
		{name: "standing", player: stompPlayer{id: "victim", x: openX, y: groundY}},
		{name: "rising", player: stompPlayer{id: "victim", x: openX, y: 300, dy: -jumpPxPerSec}},
	}
	for _, offset := range []float64{0, 14, 20, 27, 30, -14, -20, -27, -30} {
		wantKills := 1
		if math.Abs(offset) == 30 {
			wantKills = 0
		}
		for _, victim := range victims {
			for _, stomperFirst := range []bool{true, false} {
				t.Run(fmt.Sprintf("%v px, %s, stomper joins first %v", offset, victim.name, stomperFirst), func(t *testing.T) {
					t.Parallel()
					room, tick := newStompRoom(t, nil)
					// How far the two close in on each other in a tick
					travel := fastestFallTick - victim.player.dy*testTickInterval.Seconds()
					for gap := 0.1; gap <= travel+0.1; gap += 0.5 {
						stomperStats, victimStats := playFall(t, room, tick, victim.player, offset, gap, stomperFirst)
						if stomperStats != stompStats(wantKills) || victimStats != (PlayerStats{Deaths: wantKills}) {
							t.Errorf("%v px before contact: stomper %+v, victim %+v, want %d kills", gap, stomperStats, victimStats, wantKills)
						}
					}
				})
			}
		}
	}
}

// unevenClock moves on by 0 to 4 steps on each read, as a wall clock does while the players
// of a room handle a tick one after another.
type unevenClock struct {
	*simclock.ManualClock
	step  time.Duration
	reads int
}

func (c *unevenClock) Now() time.Time {
	c.reads++
	c.Advance(time.Duration(c.reads*c.reads%7) * c.step)
	return c.ManualClock.Now()
}

func TestPlayerStomp_FallTogetherOnUnevenClock_NobodyDies(t *testing.T) {
	t.Parallel()
	clocks := []struct {
		name         string
		tick, step   time.Duration
		ticksToTouch int
	}{
		{name: "default ticks", tick: testTickInterval, step: time.Microsecond, ticksToTouch: 4},
		// Gravity adds too little speed in so short a tick to cover reads that are this far apart
		{name: "shortest ticks, slow reads", tick: MinTickInterval, step: 500 * time.Microsecond, ticksToTouch: 80},
	}
	for _, tt := range clocks {
		for _, dy := range []float64{300, fastestFall} {
			for _, upperFirst := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s, %v px/s, upper joins first %v", tt.name, dy, upperFirst), func(t *testing.T) {
					t.Parallel()
					for reads := range 14 {
						clock := &unevenClock{ManualClock: simclock.NewManualClock(), step: tt.step, reads: reads}
						room, _ := newManualClockRoom(t, nil, WithClock(clock))
						// They close in on each other sideways, and touch with the upper one 32 px higher
						players := []stompPlayer{
							{id: "killer", x: 380, y: 120, dy: dy},
							{id: "victim", x: 440, y: 152, dx: -walkPxPerSec, dy: dy},
						}
						if !upperFirst {
							players[0].id, players[1].id = "victim", "killer"
						}
						startStomp(t, room, players...)
						for range 2 * tt.ticksToTouch {
							clock.Advance(tt.tick)
							if deaths := deathsIn(t, applyEvent(room, roomTick(room))); len(deaths) != 0 {
								t.Fatalf("from read %d: deaths = %v, want none", reads, deaths)
							}
						}
					}
				})
			}
		}
	}
}

func TestPlayerStomp_FallTogetherWithInputs_NobodyDies(t *testing.T) {
	t.Parallel()
	for _, dy := range []float64{150, 300, 450, fastestFall} {
		for _, upperFirst := range []bool{true, false} {
			for _, low := range []bool{false, true} {
				t.Run(fmt.Sprintf("%v px/s, upper joins first %v, low gravity %v", dy, upperFirst, low), func(t *testing.T) {
					t.Parallel()
					room, clock := newManualClockRoom(t, nil)
					if low {
						startLowGravityIn(t, room, clock)
					}
					// The lower one walks in, and they touch with the upper one 32 px higher
					players := []stompPlayer{
						{id: "killer", x: 380, y: 120, dy: dy},
						{id: "victim", x: 440, y: 152, dx: -walkPxPerSec, dy: dy},
					}
					if !upperFirst {
						players[0].id, players[1].id = "victim", "killer"
					}
					startStomp(t, room, players...)
					for n := range 10 {
						// The input splits the tick of the upper one, which then falls a little further
						clock.Advance(testTickInterval / 2)
						releaseKey(room, players[0].id, "D")
						clock.Advance(testTickInterval / 2)
						if deaths := deathsIn(t, applyEvent(room, roomTick(room))); len(deaths) != 0 {
							t.Fatalf("deaths in tick %d = %v, want none", n, deaths)
						}
					}
				})
			}
		}
	}
}

func TestPlayerStomp_FallingVictim_SlightlyFasterStomps(t *testing.T) {
	t.Parallel()
	tests := []struct {
		dy, apart float64 // of the stomper; the victim falls at 300 px/s
	}{
		{dy: 350, apart: 40.5},
		{dy: 310, apart: 40.1},
	}
	for _, tt := range tests {
		for _, stomperFirst := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v px/s, stomper joins first %v", tt.dy, stomperFirst), func(t *testing.T) {
				t.Parallel()
				room, tick := newStompRoom(t, nil)
				players := []stompPlayer{
					{id: "stomper", x: openX, y: openY - tt.apart, dy: tt.dy},
					{id: "victim", x: openX, y: openY, dy: 300},
				}
				if !stomperFirst {
					players[0], players[1] = players[1], players[0]
				}
				startStomp(t, room, players...)
				if deaths := deathsIn(t, tick()); len(deaths) != 1 || deaths["victim"] != "stomper" {
					t.Errorf("deaths = %v, want the victim killed by the stomper", deaths)
				}
			})
		}
	}
}

func TestPlayerStomp_LongTick_SlowFallStillStomps(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	startStomp(t, room,
		stompPlayer{id: "killer", x: openX, y: groundY - 60, dy: 101},
		stompPlayer{id: "victim", x: openX, y: groundY})
	clock.Advance(400 * time.Millisecond)
	if deaths := deathsIn(t, applyEvent(room, roomTick(room))); len(deaths) != 1 || deaths["victim"] != "killer" {
		t.Errorf("deaths = %v, want the victim stomped", deaths)
	}
}

func TestPlayerStomp_InputBetweenTicks_StompsAtTheTick(t *testing.T) {
	t.Parallel()
	for _, gap := range []float64{1, 3, 6, 9, 11.5} {
		t.Run(fmt.Sprintf("%v px before contact", gap), func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			startStomp(t, room,
				stompPlayer{id: "killer", x: openX, y: groundY - contactPx - gap, dy: fastestFall},
				stompPlayer{id: "victim", x: openX, y: groundY})

			// The input moves the stomper, past the contact or not, and checks nobody
			clock.Advance(testTickInterval / 2)
			if deaths := deathsIn(t, pressKey(room, "killer", "D")); len(deaths) != 0 {
				t.Errorf("deaths on the key press = %v, want none before the tick", deaths)
			}
			clock.Advance(testTickInterval / 2)
			if deaths := deathsIn(t, applyEvent(room, roomTick(room))); len(deaths) != 1 || deaths["victim"] != "killer" {
				t.Errorf("deaths in the tick = %v, want the victim stomped", deaths)
			}
		})
	}
}

func sendKey(room *GameRoom, id, key string, isDown bool) *HandleEventResult {
	return applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerKeyInput,
		map[string]interface{}{"playerId": id, "key": key, "isDown": isDown}, 1, nil))
}

func pressKey(room *GameRoom, id, key string) *HandleEventResult {
	return sendKey(room, id, key, true)
}

func releaseKey(room *GameRoom, id, key string) {
	sendKey(room, id, key, false)
}

// jump makes a player that has not joined yet join at (x, y) and jump n times there.
func jump(t *testing.T, room *GameRoom, id string, x, y float64, n int) {
	t.Helper()
	joinAt(t, room, id, x, y)
	for range n {
		pressKey(room, id, "W")
		releaseKey(room, id, "W")
	}
}

// dash starts a dash of the player towards the held keys, or along its aim with none.
func dash(room *GameRoom, id string, held ...string) {
	for _, key := range held {
		pressKey(room, id, key)
	}
	pressKey(room, id, "SPACE")
	for _, key := range held {
		releaseKey(room, id, key)
	}
}

// assertAir checks whether a player dashes, and how many air moves it has made.
func assertAir(t *testing.T, room *GameRoom, id string, wantDashing bool, wantMoves int) {
	t.Helper()
	state := roomPlayer(t, room, id).GetState()
	if state[constants.StateDashing] != wantDashing {
		t.Fatalf("%s dashing = %v, want %v", id, state[constants.StateDashing], wantDashing)
	}
	if state[constants.StateJumpCount] != wantMoves {
		t.Fatalf("%s has made %v air moves, want %d", id, state[constants.StateJumpCount], wantMoves)
	}
}

func TestPlayerStomp_CountsAsLanding(t *testing.T) {
	t.Parallel()
	victim := stompPlayer{id: "victim", x: openX, y: openY}
	// fall starts a fall onto the victim after some jumps
	fall := func(jumps int, dx float64) func(*testing.T, *GameRoom) {
		return func(t *testing.T, room *GameRoom) {
			t.Helper()
			jump(t, room, "stomper", openX, openY-41, jumps)
			startStomp(t, room, stompPlayer{id: "stomper", x: openX, y: openY - 41, dx: dx, dy: fastestFall}, victim)
			assertAir(t, room, "stomper", false, jumps)
		}
	}
	// dashDown starts a dash down and to the right onto the victim after some jumps
	dashDown := func(jumps int) func(*testing.T, *GameRoom) {
		return func(t *testing.T, room *GameRoom) {
			t.Helper()
			jump(t, room, "stomper", openX-25, openY-35, jumps)
			startStomp(t, room, stompPlayer{id: "stomper", x: openX - 25, y: openY - 35}, victim)
			dash(room, "stomper", "S", "D")
			assertAir(t, room, "stomper", true, jumps+1)
		}
	}
	tests := []struct {
		name   string
		start  func(*testing.T, *GameRoom)
		held   string // at the stomp
		wantDx float64
	}{
		{name: "committed, D held", start: fall(2, -50), held: "D", wantDx: walkPxPerSec},
		{name: "committed, A held", start: fall(2, 50), held: "A", wantDx: -walkPxPerSec},
		{name: "committed, no key held", start: fall(2, 50), wantDx: 0},
		{name: "one air move made", start: fall(1, 50), wantDx: 50},
		{name: "dash, D held", start: dashDown(0), held: "D", wantDx: walkPxPerSec},
		{name: "dash, no key held", start: dashDown(0), wantDx: 0},
		{name: "dash as the second air move, D held", start: dashDown(1), held: "D", wantDx: walkPxPerSec},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, tick := newStompRoom(t, nil)
			tt.start(t, room)
			if tt.held != "" {
				pressKey(room, "stomper", tt.held)
			}

			if deaths := deathsIn(t, tick()); deaths["victim"] != "stomper" {
				t.Fatalf("deaths = %v, want the victim stomped", deaths)
			}

			assertVelocity(t, room, "stomper", tt.wantDx, bounceDy)
			assertAir(t, room, "stomper", false, 0)
			// The stomper can steer again
			releaseKey(room, "stomper", "A")
			releaseKey(room, "stomper", "D")
			pressKey(room, "stomper", "A")
			assertVelocity(t, room, "stomper", -walkPxPerSec, bounceDy)
		})
	}
}

func TestPlayerStomp_CatchWindowOpen_DoesNotSave(t *testing.T) {
	t.Parallel()
	room, tick := newStompRoom(t, nil)
	startStomp(t, room,
		stompPlayer{id: "victim", x: openX, y: openY},
		stompPlayer{id: "stomper", x: openX, y: openY - 41, dy: fastestFall})
	applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput,
		map[string]interface{}{"playerId": "victim", "x": openX, "y": openY, "isDown": true, "button": 2}, 1, nil))
	victim := roomPlayer(t, room, "victim")
	if catching := victim.GetState()[constants.StateCatching]; catching != true {
		t.Fatalf("catching = %v before the stomp, want true", catching)
	}

	if deaths := deathsIn(t, tick()); len(deaths) != 1 || deaths["victim"] != "stomper" {
		t.Errorf("deaths = %v, want the victim killed by the stomper", deaths)
	}
	if catching := victim.GetState()[constants.StateCatching]; catching != false {
		t.Errorf("catching = %v after the death, want false", catching)
	}
}

func TestPlayerStomp_DashingOrCommittedVictim_Dies(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		jumps int
		dash  bool
	}{
		{name: "committed", jumps: 2},
		{name: "dashing", dash: true},
		{name: "dashing and committed", jumps: 1, dash: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, tick := newStompRoom(t, nil)
			jump(t, room, "victim", openX, openY, tt.jumps)
			startStomp(t, room,
				stompPlayer{id: "victim", x: openX, y: openY},
				stompPlayer{id: "stomper", x: openX, y: openY - 41, dy: fastestFall})
			moves := tt.jumps
			if tt.dash {
				dash(room, "victim") // up, along its aim
				moves++
			}
			assertAir(t, room, "victim", tt.dash, moves)

			if deaths := deathsIn(t, tick()); len(deaths) != 1 || deaths["victim"] != "stomper" {
				t.Errorf("deaths = %v, want the victim killed by the stomper", deaths)
			}
		})
	}
}

func TestPlayerStomp_StomperDies_NoBounce(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// The stomper falls onto the victim. An arrow or a third player gets it
		arrow      bool
		wantDeaths map[string]string
	}{
		{name: "by an arrow", arrow: true, wantDeaths: map[string]string{"stomper": "third"}},
		// Both stomps are found before either is applied
		{name: "by a stomp", wantDeaths: map[string]string{"stomper": "third", "victim": "stomper"}},
	}
	for _, tt := range tests {
		for _, respawn := range stompRespawns {
			t.Run(tt.name+", "+respawn.name, func(t *testing.T) {
				t.Parallel()
				room, tick := newStompRoom(t, respawn.options)
				third := stompPlayer{id: "third", x: openX, y: openY - 84, dy: fastestFall}
				if tt.arrow {
					third = stompPlayer{id: "third", x: openX - 200, y: openY}
				}
				// Falls half as fast as the third player, which reaches it in the same tick
				stomper := stompPlayer{id: "stomper", x: openX, y: openY - 41, dy: fastestFall / 2}
				startStomp(t, room, third, stomper, stompPlayer{id: "victim", x: openX, y: openY})
				if tt.arrow {
					placeArrow(room, "arrow", roomPlayer(t, room, "third"), stomper.x, stomper.y, false)
				}

				deaths := deathsIn(t, tick())

				if len(deaths) != len(tt.wantDeaths) {
					t.Errorf("deaths = %v, want %v", deaths, tt.wantDeaths)
				}
				for victim, killer := range tt.wantDeaths {
					if deaths[victim] != killer {
						t.Errorf("%s killed by %q, want %q", victim, deaths[victim], killer)
					}
				}
				assertVelocity(t, room, "stomper", 0, 0)
				if got, want := playerDead(t, roomPlayer(t, room, "stomper")), respawn.options == nil; got != want {
					t.Errorf("stomper dead = %v, want %v", got, want)
				}
				if !tt.arrow {
					assertVelocity(t, room, "third", 0, bounceDy)
				}
			})
		}
	}
}

func TestPlayerStomp_TwoVictims_OneBounce(t *testing.T) {
	t.Parallel()
	room, tick := newStompRoom(t, nil)
	startStomp(t, room,
		stompPlayer{id: "left", x: openX - 20, y: openY},
		stompPlayer{id: "stomper", x: openX, y: openY - 36, dx: 50, dy: fastestFall},
		stompPlayer{id: "right", x: openX + 20, y: openY})

	if deaths := deathsIn(t, tick()); len(deaths) != 2 || deaths["left"] != "stomper" || deaths["right"] != "stomper" {
		t.Errorf("deaths = %v, want both killed by the stomper", deaths)
	}
	assertStats(t, room, "stomper", stompStats(2))
	assertVelocity(t, room, "stomper", 50, bounceDy)

	// The bounce goes on under gravity alone: no second one follows
	if deaths := deathsIn(t, tick()); len(deaths) != 0 {
		t.Errorf("deaths in the next tick = %v, want none", deaths)
	}
	assertVelocity(t, room, "stomper", 50, bounceDy+constants.PlayerGravityMetersPerSec2*constants.PxPerMeter*testTickInterval.Seconds())
}

func TestPlayerStomp_OneDeathOneArrow(t *testing.T) {
	t.Parallel()
	first := stompPlayer{id: "first", x: openX - 15, y: openY - 40, dy: fastestFall}
	second := stompPlayer{id: "second", x: openX + 15, y: openY - 40, dy: fastestFall}
	tests := []struct {
		name       string
		stompers   []stompPlayer
		arrow      bool // of second, reaches the victim in the same tick
		arrows     int  // the victim has before
		wantArrows int
		wantDrop   int
		wantKiller string
	}{
		{name: "one stomper", stompers: []stompPlayer{first}, arrows: 3, wantArrows: 2, wantDrop: 1, wantKiller: "first"},
		{name: "one stomper, last arrow", stompers: []stompPlayer{first}, arrows: 1, wantArrows: 0, wantDrop: 1, wantKiller: "first"},
		{name: "one stomper, no arrow", stompers: []stompPlayer{first}, arrows: 0, wantArrows: 0, wantDrop: 0, wantKiller: "first"},
		{name: "two stompers", stompers: []stompPlayer{first, second}, arrows: 3, wantArrows: 2, wantDrop: 1, wantKiller: "first"},
		{name: "two stompers, other order", stompers: []stompPlayer{second, first}, arrows: 3, wantArrows: 2, wantDrop: 1, wantKiller: "second"},
		{name: "arrow, no arrow left", stompers: []stompPlayer{first}, arrow: true, arrows: 0, wantArrows: 0, wantDrop: 0, wantKiller: "shooter"},
		// The arrow comes first and is used up, so the victim keeps its count
		{name: "arrow and stomper", stompers: []stompPlayer{first}, arrow: true, arrows: 3, wantArrows: 3, wantDrop: 1, wantKiller: "shooter"},
	}
	for _, tt := range tests {
		for _, respawn := range stompRespawns {
			t.Run(tt.name+", "+respawn.name, func(t *testing.T) {
				t.Parallel()
				room, tick := newStompRoom(t, respawn.options)
				startStomp(t, room, append([]stompPlayer{
					{id: "shooter", x: openX - 200, y: openY},
					{id: "victim", x: openX, y: openY},
				}, tt.stompers...)...)
				victim := roomPlayer(t, room, "victim")
				victim.SetState(constants.StateArrowCount, tt.arrows)
				if tt.arrow {
					placeArrow(room, "arrow", roomPlayer(t, room, "shooter"), openX, openY, false)
				}

				deaths := deathsIn(t, tick())

				if len(deaths) != 1 || deaths["victim"] != tt.wantKiller {
					t.Errorf("deaths = %v, want the victim killed by %s", deaths, tt.wantKiller)
				}
				assertStats(t, room, "victim", PlayerStats{Deaths: 1})
				wantStats := stompStats(1)
				if tt.arrow {
					wantStats = PlayerStats{Kills: 1}
				}
				assertStats(t, room, tt.wantKiller, wantStats)
				wantArrows := tt.wantArrows
				if !playerDead(t, victim) {
					wantArrows = constants.PlayerStartingArrows
				}
				if got := storedArrowCount(t, victim); got != wantArrows {
					t.Errorf("victim has %d arrows, want %d", got, wantArrows)
				}
				if flying, dropped := usableArrows(room); flying != 0 || dropped != tt.wantDrop {
					t.Errorf("%d arrows flying and %d dropped, want 0 and %d", flying, dropped, tt.wantDrop)
				}
				if tt.arrow {
					return
				}
				for _, stomper := range tt.stompers {
					assertVelocity(t, room, stomper.id, 0, bounceDy)
				}
				// Where the victim died, also when it has respawned somewhere else
				for _, obj := range room.ObjectManager.GetAllObjects() {
					if obj.GetObjectType() != constants.ObjectTypeArrow {
						continue
					}
					x, _ := obj.GetStateValue(constants.StateX)
					y, _ := obj.GetStateValue(constants.StateY)
					if x != openX || y != openY {
						t.Errorf("dropped arrow at (%v, %v), want (%v, %v)", x, y, openX, openY)
					}
				}
			})
		}
	}
}

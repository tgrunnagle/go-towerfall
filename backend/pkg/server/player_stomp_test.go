package server

import (
	"fmt"
	"math"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
)

const (
	// A player that stands on the ground of the default map
	groundY = 540.0
	// The fastest fall, in px/s, and how far it goes in one tick
	fastestFall     = constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	fastestFallTick = 12.0
	jumpPxPerSec    = constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
	walkPxPerSec    = constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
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
			assertStats(t, room, "stomper", PlayerStats{Kills: 1})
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
		// The straight line from one edge to the other passes over b
		{name: "cross the room's edge",
			a: stompPlayer{x: 835, y: 180, dx: walkPxPerSec, dy: fastestFall}, b: stompPlayer{x: 400, y: 218}},
	}
	for _, tt := range tests {
		for _, aFirst := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, a joins first %v", tt.name, aFirst), func(t *testing.T) {
				t.Parallel()
				room, tick := newStompRoom(t, nil)
				tt.a.id, tt.b.id = "a", "b"
				players := []stompPlayer{tt.a, tt.b}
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

func TestPlayerStomp_OffCentreAndOrder_SameResult(t *testing.T) {
	t.Parallel()
	victims := []struct {
		name  string
		y, dy float64
	}{
		{name: "standing", y: groundY},
		{name: "rising", y: 300, dy: -jumpPxPerSec},
	}
	for _, offset := range []float64{0, 14, 20, 27, 30} {
		for _, victim := range victims {
			for _, stomperFirst := range []bool{true, false} {
				t.Run(fmt.Sprintf("%v px, %s, stomper joins first %v", offset, victim.name, stomperFirst), func(t *testing.T) {
					t.Parallel()
					room, tick := newStompRoom(t, nil)
					// How far above the victim the stomper is when they touch
					contact := math.Sqrt(1600 - offset*offset)
					// How far they close in on each other in a tick
					travel := fastestFallTick - victim.dy*testTickInterval.Seconds()
					for _, side := range []float64{-1, 1} {
						for gap := 0.1; gap <= travel+0.1; gap += 0.5 {
							room.Reset()
							players := []stompPlayer{
								{id: "stomper", x: openX + side*offset, y: victim.y - contact - gap, dy: fastestFall},
								{id: "victim", x: openX, y: victim.y, dy: victim.dy},
							}
							if !stomperFirst {
								players[0], players[1] = players[1], players[0]
							}
							startStomp(t, room, players...)
							for range 4 {
								tick()
							}
							want := 1
							if offset == 30 {
								want = 0
							}
							stomper, _ := room.GetPlayerStats("stomper")
							victim, _ := room.GetPlayerStats("victim")
							if stomper.Kills != want || stomper.Deaths != 0 || victim.Deaths != want || victim.Kills != 0 {
								t.Errorf("side %v, %v px before contact: stomper %+v, victim %+v, want %d kills", side, gap, *stomper, *victim, want)
							}
						}
					}
				})
			}
		}
	}
}

func TestPlayerStomp_CountsAsLanding(t *testing.T) {
	t.Parallel()
	press := func(room *GameRoom, key string, isDown bool) {
		applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerKeyInput,
			map[string]interface{}{"playerId": "stomper", "key": key, "isDown": isDown}, 1, nil))
	}
	tests := []struct {
		name string
		// before are the keys pressed before the stomper gets its place, held those that
		// stay down at the stomp. A dash goes down and to the right.
		before []string
		held   string
		dash   bool
		dx     float64 // of a stomper that does not dash
		wantDx float64
	}{
		{name: "committed, D held", before: []string{"W", "W"}, held: "D", dx: -50, wantDx: walkPxPerSec},
		{name: "committed, A held", before: []string{"W", "W"}, held: "A", dx: 50, wantDx: -walkPxPerSec},
		{name: "committed, no key held", before: []string{"W", "W"}, dx: 50, wantDx: 0},
		{name: "one air move made", before: []string{"W"}, dx: 50, wantDx: 50},
		{name: "dash, D held", dash: true, held: "D", wantDx: walkPxPerSec},
		{name: "dash, no key held", dash: true, wantDx: 0},
		{name: "dash as the second air move, D held", before: []string{"W"}, dash: true, held: "D", wantDx: walkPxPerSec},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, tick := newStompRoom(t, nil)
			// In a dash the stomper comes in from the upper left, so that it lands in the first tick
			start := stompPlayer{id: "stomper", x: openX, y: openY - 41, dx: tt.dx, dy: fastestFall}
			if tt.dash {
				start.x, start.y = openX-25, openY-35
			}
			joinAt(t, room, "stomper", start.x, start.y)
			for _, key := range tt.before {
				press(room, key, true)
				press(room, key, false)
			}
			startStomp(t, room, start, stompPlayer{id: "victim", x: openX, y: openY})
			if tt.dash {
				press(room, "S", true)
				press(room, "D", true)
				press(room, "SPACE", true)
				press(room, "S", false)
				press(room, "D", false)
			}
			if tt.held != "" {
				press(room, tt.held, true)
			}
			stomper := roomPlayer(t, room, "stomper")
			if !tt.dash {
				stomper.SetState(constants.StateDx, tt.dx)
			} else if dashing := stomper.GetState()[constants.StateDashing]; dashing != true {
				t.Fatalf("dashing = %v before the stomp, want true", dashing)
			}
			wantMoves := len(tt.before)
			if tt.dash {
				wantMoves++
			}
			if moves, _ := stomper.GetStateValue(constants.StateJumpCount); moves != wantMoves {
				t.Fatalf("air moves before the stomp = %v, want %d", moves, wantMoves)
			}

			if deaths := deathsIn(t, tick()); deaths["victim"] != "stomper" {
				t.Fatalf("deaths = %v, want the victim stomped", deaths)
			}

			assertVelocity(t, room, "stomper", tt.wantDx, bounceDy)
			if moves, _ := stomper.GetStateValue(constants.StateJumpCount); moves != 0 {
				t.Errorf("air moves after the stomp = %v, want 0", moves)
			}
			if dashing := stomper.GetState()[constants.StateDashing]; dashing != false {
				t.Errorf("dashing = %v after the stomp, want false", dashing)
			}
			// The stomper can steer again
			press(room, "A", false)
			press(room, "D", false)
			press(room, "A", true)
			assertVelocity(t, room, "stomper", -walkPxPerSec, bounceDy)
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
	assertStats(t, room, "stomper", PlayerStats{Kills: 2})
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
				assertStats(t, room, tt.wantKiller, PlayerStats{Kills: 1})
				if got := storedArrowCount(t, victim); got != tt.wantArrows {
					t.Errorf("victim has %d arrows, want %d", got, tt.wantArrows)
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

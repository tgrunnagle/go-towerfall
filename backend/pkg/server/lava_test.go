package server

import (
	"fmt"
	"math"
	"reflect"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// When the lava begins to rise and when the round ends, after its start.
const (
	lavaStart = 40 * time.Second
	lavaEnd   = 60 * time.Second
)

// lavaTest plays a match with sudden death.
type lavaTest struct {
	*matchTest
	// playingAt is when the current round began to be played, after its countdown
	playingAt time.Time
}

func newLavaTest(t *testing.T, opts ...RoomOption) *lavaTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, append([]RoomOption{WithRounds(3), WithSuddenDeath()}, opts...)...)
	m := &lavaTest{matchTest: &matchTest{t: t, room: room, clock: clock}}
	m.startPlaying(1)
	return m
}

// startPlaying ticks through the countdown of a round that begins now, and takes the time from
// then on.
func (m *lavaTest) startPlaying(round int) {
	m.t.Helper()
	m.tick(0)
	m.assertPhase(types.MatchPhaseCountdown, round)
	m.tick(roundCountdown)
	m.assertPhase(types.MatchPhasePlaying, round)
	m.playingAt = m.clock.Now()
}

// elapsed is how long the round has been played.
func (m *lavaTest) elapsed() time.Duration {
	return m.clock.Now().Sub(m.playingAt)
}

// update ticks the room d later and returns what the server sends for that, or nil.
func (m *lavaTest) update(d time.Duration) *types.GameUpdate {
	m.clock.Advance(d)
	return eventUpdate(m.room, roomTick(m.room))
}

// hold keeps a player in the air, at rest at (x, y), until the next tick.
func (m *lavaTest) hold(id string, x, y float64) {
	m.t.Helper()
	placePlayer(m.room, roomPlayer(m.t, m.room, id), x, y)
}

// surfaceY is where the surface of the lava is after the time since the round began: at 640
// after 40 s, and 34 px higher each second.
func surfaceY(elapsed time.Duration) float64 {
	return 640 - 34*(elapsed-lavaStart).Seconds()
}

// deathEventsOf returns the data of the deaths in an update, by the victim's ID.
func deathEventsOf(update *types.GameUpdate) map[string]map[string]interface{} {
	deaths := map[string]map[string]interface{}{}
	if update == nil {
		return deaths
	}
	for _, event := range update.Events {
		if event.Type == game_objects.EventPlayerDied {
			deaths[event.Data["objectID"].(string)] = event.Data
		}
	}
	return deaths
}

func TestLava_LowerPlayerDies_HigherWins(t *testing.T) {
	t.Parallel()
	m := newLavaTest(t)
	m.clock.Advance(lavaStart)
	const lowerY, higherY = groundY, 300.0
	for {
		m.hold("victim", 200, lowerY)
		m.hold("killer", 600, higherY)
		update := m.update(testTickInterval)
		passed := surfaceY(m.elapsed()) < lowerY
		deaths := deathEventsOf(update)
		if !passed {
			if len(deaths) != 0 {
				t.Fatalf("deaths %v after %v, with the surface at %v", deaths, m.elapsed(), surfaceY(m.elapsed()))
			}
			m.assertPhase(types.MatchPhasePlaying, 1)
			continue
		}
		// The first tick after the surface passed its centre, 100 px up
		if len(deaths) != 1 || deaths["victim"]["cause"] != "lava" || deaths["victim"]["killerID"] != "" {
			t.Errorf("deaths %v after %v, want the one of the victim in the lava", deaths, m.elapsed())
		}
		break
	}
	m.assertDead("victim", true)
	m.assertDead("killer", false)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 1})

	// Nobody dies in it once the round is over
	m.hold("killer", 600, groundY)
	m.tick(testTickInterval)
	m.assertDead("killer", false)
}

func TestLava_EveryMap_RoundEndsInTime(t *testing.T) {
	t.Parallel()
	mapTypes, err := game_maps.GetValidMapTypes()
	if err != nil || len(mapTypes) == 0 {
		t.Fatalf("maps %v, error %v", mapTypes, err)
	}
	for _, mapType := range mapTypes {
		for _, tick := range []time.Duration{20 * time.Millisecond, 200 * time.Millisecond} {
			t.Run(fmt.Sprintf("%s, ticks of %v", mapType, tick), func(t *testing.T) {
				t.Parallel()
				clock := simclock.NewManualClock()
				room, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", game_maps.MapType("meta/"+mapType+".json"),
					WithClock(clock), WithSeed(1), WithRounds(3), WithSuddenDeath())
				if err != nil {
					t.Fatal(err)
				}
				m := &lavaTest{matchTest: &matchTest{t: t, room: room, clock: clock}}
				m.join("killer")
				m.join("victim")
				m.startPlaying(1)

				died := 0
				for m.room.match.phase == types.MatchPhasePlaying && m.elapsed() < lavaEnd {
					deaths := deathEventsOf(m.update(tick))
					if len(deaths) > 0 && m.elapsed() < lavaStart {
						t.Fatalf("deaths %v after %v", deaths, m.elapsed())
					}
					died += len(deaths)
					for id, death := range deaths {
						if death["cause"] != "lava" {
							t.Errorf("%s died of %v, want the lava", id, death["cause"])
						}
					}
				}
				m.assertPhase(types.MatchPhaseRoundOver, 1)
				if m.elapsed() < lavaStart {
					t.Errorf("the round ended after %v, before the lava rose", m.elapsed())
				}
				// The time limit alone would end it too
				if died == 0 {
					t.Error("the round ended with nobody dead in the lava")
				}
			})
		}
	}
}

func TestLava_SameTick_Draw(t *testing.T) {
	t.Parallel()
	m := newLavaTest(t)
	m.clock.Advance(lavaStart + 5*time.Second) // the surface is at 470
	// 2 px apart, and the surface rises by 6.8 px in this tick
	m.hold("killer", 200, 466)
	m.hold("victim", 600, 468)
	deaths := deathEventsOf(m.update(200 * time.Millisecond))
	if len(deaths) != 2 {
		t.Errorf("deaths %v, want both", deaths)
	}
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("")
	m.assertWins(map[string]int{})
}

// The tick that brings the surface to a player on the ground also has it killed by another one.
func TestLava_KillInTheSameTick_Counts(t *testing.T) {
	t.Parallel()
	// The surface is just below the centre of a player on the ground at first, and above it a tick later
	const before = 42940 * time.Millisecond
	tests := []struct {
		name string
		// setUp sets up the kill for the tick that ends at before + testTickInterval
		setUp func(m *lavaTest)
	}{
		{name: "stomp", setUp: func(m *lavaTest) {
			m.clock.Advance(before)
			startStomp(m.t, m.room,
				stompPlayer{id: "killer", x: openX, y: groundY - 41, dy: fastestFall},
				stompPlayer{id: "victim", x: openX, y: groundY})
		}},
		{name: "blast", setUp: func(m *lavaTest) {
			m.clock.Advance(before)
			m.hold("killer", 600, 100)
			m.hold("victim", openX+50, groundY)
			dropBombArrow(m.t, m.room)
		}},
		{name: "hot potato", setUp: func(m *lavaTest) {
			const fuse = time.Duration(constants.HotPotatoFuseSec * float64(time.Second))
			m.clock.Advance(before + testTickInterval - fuse)
			m.hold("killer", 200, 100)
			m.hold("victim", 600, 100)
			giveRoomPotato(m, "killer", 200, 100)
			m.hold("victim", 210, 100)
			m.hold("killer", 200, 100)
			m.tick(0) // passes it on
			m.clock.Advance(before - m.elapsed())
			m.hold("killer", 200, 100)
			m.hold("victim", 600, groundY)
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newLavaTest(t)
			tt.setUp(m)
			m.assertDead("victim", false)

			deaths := deathEventsOf(m.update(testTickInterval))
			if surface := surfaceY(m.elapsed()); surface >= groundY {
				t.Fatalf("the surface is at %v, want it above the victim", surface)
			}
			if len(deaths) != 1 || deaths["victim"]["killerID"] != "killer" {
				t.Fatalf("deaths %v, want the killer to kill the victim", deaths)
			}
			if cause, exists := deaths["victim"]["cause"]; exists {
				t.Errorf("the cause is %v, want none", cause)
			}
			m.assertWinner("killer")
			if stats, _ := m.room.GetPlayerStats("killer"); stats.Kills != 1 || stats.Deaths != 0 {
				t.Errorf("stats of the killer %+v, want one kill", *stats)
			}
		})
	}
}

// giveRoomPotato lets a player at (x, y) take a hot potato from the room, without time passing.
func giveRoomPotato(m *lavaTest, id string, x, y float64) {
	m.t.Helper()
	item := game_objects.NewItemGameObject("potato", constants.ItemKindHotPotato, x, y)
	m.room.addObject(item)
	m.tick(0)
	if potatoEnd(m.t, m.room, id) == 0 {
		m.t.Fatalf("%s has no hot potato", id)
	}
}

func TestLava_Shield_SavesOnce(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// y is where the victim is after the first touch
		y        float64
		wantDead bool
	}{
		{name: "still below the surface", y: 500, wantDead: true},
		{name: "above it again", y: 100, wantDead: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newLavaTest(t)
			giveShield(t, m.room, "victim")
			m.clock.Advance(lavaStart + 5*time.Second) // the surface is at 470
			m.hold("killer", 600, 100)
			m.hold("victim", 200, 500)

			update := m.update(testTickInterval)
			if pops := popsIn(update); len(pops) != 1 || pops[0]["objectID"] != "victim" {
				t.Fatalf("pops %v, want the victim's shield", pops)
			}
			assertShield(t, m.room, "victim", false)

			popped := m.elapsed()
			for m.elapsed() < popped+shieldGrace {
				m.hold("killer", 600, 100)
				m.hold("victim", 200, tt.y)
				if deaths := deathEventsOf(m.update(testTickInterval)); len(deaths) != 0 {
					t.Fatalf("deaths %v, %v after the pop", deaths, m.elapsed()-popped)
				}
			}
			m.hold("killer", 600, 100)
			m.hold("victim", 200, tt.y)
			m.tick(testTickInterval)
			m.assertDead("victim", tt.wantDead)
			m.assertDead("killer", false)
		})
	}

	t.Run("after a fall through the bottom", func(t *testing.T) {
		t.Parallel()
		m := newLavaTest(t)
		giveShield(t, m.room, "victim")
		m.clock.Advance(lavaStart)
		m.hold("killer", 600, 100)
		m.fall("victim", 635)
		if pops := popsIn(m.update(testTickInterval)); len(pops) != 1 {
			t.Fatalf("%d pops, want 1", len(pops))
		}
		// It is at the top, above the lava, so the one fall does not kill it after the grace
		m.hold("victim", 200, 100)
		m.hold("killer", 600, 100)
		m.clock.Advance(shieldGrace)
		m.hold("victim", 200, 100)
		m.hold("killer", 600, 100)
		m.tick(testTickInterval)
		m.assertDead("victim", false)
	})
}

// fall puts a player at y below the ground of the flat test map, beside which the room is open
// down to its edge, falling at full speed.
func (m *lavaTest) fall(id string, y float64) {
	m.t.Helper()
	m.hold(id, 400, y)
	roomPlayer(m.t, m.room, id).SetState(constants.StateDy, float64(fastestFall))
}

func TestLava_FallThroughBottom_Dies(t *testing.T) {
	t.Parallel()
	// When the player crosses the lower edge, within the tick that ends then
	for _, tick := range []time.Duration{20 * time.Millisecond, 200 * time.Millisecond} {
		for _, tt := range []struct {
			name     string
			at       time.Duration
			wantDead bool
		}{
			{name: "just before the lava", at: lavaStart - time.Millisecond, wantDead: false},
			{name: "in the first tick of the lava", at: lavaStart, wantDead: true},
			{name: "in a first tick that begins before the lava", at: lavaStart + tick/2, wantDead: true},
			{name: "while it rises", at: lavaStart + 10*time.Second, wantDead: true},
			{name: "near the end", at: lavaEnd - time.Second, wantDead: true},
		} {
			for _, way := range []string{"in a tick", "with a key"} {
				t.Run(fmt.Sprintf("%s, %s, ticks of %v", tt.name, way, tick), func(t *testing.T) {
					t.Parallel()
					m := newLavaTest(t)
					m.clock.Advance(tt.at - tick)
					// One moment before the lower edge, so that the whole fall is inside the tick
					m.fall("victim", 639)
					m.hold("killer", 600, -30)
					m.clock.Advance(tick)
					if way == "with a key" {
						pressKey(m.room, "victim", "D")
					}
					deaths := deathEventsOf(m.update(0))
					if _, y := playerXY(t, roomPlayer(t, m.room, "victim")); y >= 0 {
						t.Fatalf("the victim is at y %v, want it wrapped to the top", y)
					}
					if got := deaths["victim"] != nil; got != tt.wantDead {
						t.Errorf("died = %v, want %v", got, tt.wantDead)
					}
					m.assertDead("victim", tt.wantDead)
					m.assertDead("killer", false)

					// A fall from before the lava is not held against it later either
					if !tt.wantDead {
						m.hold("victim", 200, 100)
						m.hold("killer", 600, 100)
						m.tick(tick)
						m.assertDead("victim", false)
					}
				})
			}
		}
	}
}

func TestLava_Death_CountsNoKill(t *testing.T) {
	t.Parallel()
	recorder := &siemRecorder{}
	m := newLavaTest(t, withSIEMEvents(newSIEMEvents(recorder.provider())))
	m.clock.Advance(lavaStart + 5*time.Second)
	m.hold("killer", 600, 100)
	m.hold("victim", 200, 500)
	recorder.take()
	update := m.update(testTickInterval)

	assertStats(t, m.room, "victim", PlayerStats{Deaths: 1})
	assertStats(t, m.room, "killer", PlayerStats{})
	recorder.assertEvents(t, siemEvent{"towerfall.player.died", map[string]any{
		"room.id": "room-id", "room.mode": "match", "player.id": "victim", "cause": "other",
	}})
	x, y := playerXY(t, roomPlayer(t, m.room, "victim"))
	want := map[string]interface{}{"objectID": "victim", "killerID": "", "cause": "lava", "x": x, "y": y}
	if got := deathEventsOf(update)["victim"]; !reflect.DeepEqual(got, want) {
		t.Errorf("death %v, want %v", got, want)
	}
	// As any death does, it leaves an arrow
	if flying, landed := usableArrows(m.room); flying+landed != 1 {
		t.Errorf("%d arrows, want the one the victim dropped", flying+landed)
	}

	// Other deaths name no cause
	m = newLavaTest(t)
	m.shoot("killer", "victim")
	if death := deathEventsOf(m.update(0))["victim"]; death == nil || death["killerID"] != "killer" {
		t.Errorf("death %v, want a kill", death)
	} else if cause, exists := death["cause"]; exists {
		t.Errorf("the cause of a kill is %v, want none", cause)
	}
}

func TestLava_OnlyWithSuddenDeath(t *testing.T) {
	t.Parallel()

	t.Run("without it", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithRounds(3))
		m := &lavaTest{matchTest: &matchTest{t: t, room: room, clock: clock}}
		m.startPlaying(1)
		for m.elapsed() < lavaEnd {
			// Below where the surface would be from 43 s on
			m.hold("killer", 200, groundY)
			m.hold("victim", 600, groundY)
			m.assertPhase(types.MatchPhasePlaying, 1)
			update := m.update(testTickInterval)
			if len(deathEventsOf(update)) != 0 || (update != nil && update.Match.Lava != nil) {
				t.Fatalf("update %+v after %v, want no death and no lava", update, m.elapsed())
			}
		}
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.assertWinner("")
	})

	t.Run("in free play", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithSuddenDeath())
		clock.Advance(lavaEnd)
		applyEvent(room, roomTick(room))
		if info := room.matchInfo(); info != nil || playerDead(t, roomPlayer(t, room, "victim")) {
			t.Errorf("match %+v, want no match and nobody dead", info)
		}
	})

	t.Run("sent while playing only", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithRounds(3), WithSuddenDeath())
		m := &lavaTest{matchTest: &matchTest{t: t, room: room, clock: clock}}
		assertLava := func(want *types.LavaInfo) {
			t.Helper()
			if got := room.matchInfo().Lava; !reflect.DeepEqual(got, want) {
				t.Errorf("lava %+v in phase %s, want %+v", got, room.match.phase, want)
			}
		}
		assertLava(nil)
		m.tick(5 * time.Second)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		assertLava(nil)
		m.tick(roundCountdown)
		// From the end of the countdown, at 6.8 s
		assertLava(&types.LavaInfo{StartMs: 46_800, EndMs: 66_800, FromY: 640, ToY: -40})
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		assertLava(nil)
		m.tick(roundOverTime)
		assertLava(nil)
		m.tick(roundCountdown)
		assertLava(&types.LavaInfo{StartMs: 51_600, EndMs: 71_600, FromY: 640, ToY: -40})
	})
}

func TestLava_Items_NoneAppear(t *testing.T) {
	t.Parallel()
	m := newLavaTest(t, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(39*time.Second))
	// An item that came before the lava stays in it, as do arrows
	m.tick(39 * time.Second)
	item := onlyItem(t, m.room)
	m.clock.Advance(lavaEnd - time.Second - testTickInterval - m.elapsed())
	placeArrow(m.room, "landed", roomPlayer(t, m.room, "killer"), openX, groundY, true)
	m.hold("killer", 200, -35)
	m.hold("victim", 600, -35)
	m.tick(testTickInterval)
	m.assertPhase(types.MatchPhasePlaying, 1)
	if got := onlyItem(t, m.room); got != item {
		t.Errorf("item %v, want the one that lay there", got)
	}
	storedArrow(t, m.room, "landed")

	// The next round has items again
	m.tick(time.Second) // over: both die in the last tick
	m.clock.Advance(roundOverTime)
	m.startPlaying(2)
	m.tick(39 * time.Second)
	onlyItem(t, m.room)

	// One that is due when the lava begins to rise
	m = newLavaTest(t, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(lavaStart))
	high := func() {
		m.hold("killer", 200, -35)
		m.hold("victim", 600, -35)
	}
	none := func() {
		t.Helper()
		if items := roomItems(m.room); len(items) != 0 {
			t.Fatalf("%d items after %v", len(items), m.elapsed())
		}
	}
	for m.elapsed() < lavaEnd {
		high()
		m.tick(100 * time.Millisecond)
		none()
	}
	// Nor does the one that was due appear during the result
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.tick(roundOverTime - time.Millisecond)
	none()

	// The one left alone after the lava rose gets items while it waits
	m = newLavaTest(t, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(lavaStart))
	m.clock.Advance(lavaStart)
	high()
	m.tick(0)
	none()
	m.room.RemovePlayer("victim")
	m.tick(matchOverTime)
	m.assertPhase(types.MatchPhaseWaiting, 0)
	m.tick(lavaStart)
	onlyItem(t, m.room)
}

// The surface that kills moves along the line that clients draw.
func TestLava_Surface_MatchesWhatIsSent(t *testing.T) {
	t.Parallel()
	for _, after := range []time.Duration{time.Second, 7 * time.Second, 13 * time.Second, 19 * time.Second} {
		for _, below := range []bool{false, true} {
			m := newLavaTest(t)
			lava := m.room.matchInfo().Lava
			m.clock.Advance(lavaStart + after)
			part := float64(m.room.SimTimeMs()-lava.StartMs) / float64(lava.EndMs-lava.StartMs)
			y := lava.FromY + part*(lava.ToY-lava.FromY)
			if math.Abs(y-surfaceY(lavaStart+after)) > 1e-6 {
				t.Errorf("the lava sent is at %v after %v, want %v", y, after, surfaceY(lavaStart+after))
			}
			if below {
				y++
			} else {
				y--
			}
			m.hold("killer", 600, -39)
			m.hold("victim", 400, y)
			m.tick(0)
			if got := playerDead(t, roomPlayer(t, m.room, "victim")); got != below {
				t.Errorf("a player at %v, %v after the lava began: dead = %v, want %v", y, after, got, below)
			}
		}
	}
}

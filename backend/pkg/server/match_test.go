package server

import (
	"fmt"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// matchTest plays a match room on a manual clock, with the players "killer" and "victim"
// and any that a test adds.
type matchTest struct {
	t     *testing.T
	room  *GameRoom
	clock *simclock.ManualClock
	// arrows counts the arrows placed so far, for their IDs
	arrows int
}

// newMatchTest returns a match whose first round has just started.
func newMatchTest(t *testing.T, roundsToWin int, otherPlayers ...string) *matchTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, WithRounds(roundsToWin))
	m := &matchTest{t: t, room: room, clock: clock}
	for _, id := range otherPlayers {
		m.join(id)
	}
	m.assertPhase(types.MatchPhaseWaiting, 0)
	m.tick(0)
	m.assertPhase(types.MatchPhasePlaying, 1)
	return m
}

func (m *matchTest) join(id string) {
	m.t.Helper()
	if !m.room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token"}) {
		m.t.Fatalf("Failed to add player %s", id)
	}
}

// tick moves the clock by d and applies one game tick.
func (m *matchTest) tick(d time.Duration) {
	m.clock.Advance(d)
	applyEvent(m.room, roomTick(m.room))
}

// shoot puts an arrow in flight on victim, so that the next tick kills it.
func (m *matchTest) shoot(killer, victim string) {
	m.t.Helper()
	m.arrows++
	target := roomPlayer(m.t, m.room, victim)
	// Clear of the others, so that the arrow meets nobody else
	placePlayer(m.room, target, 300+20*float64(m.arrows%10), 200)
	x, y := playerXY(m.t, target)
	placeArrow(m.room, fmt.Sprintf("shot-%d", m.arrows), roomPlayer(m.t, m.room, killer), x, y, false)
}

// kill makes killer shoot victim in the tick it applies.
func (m *matchTest) kill(killer, victim string) {
	m.t.Helper()
	m.shoot(killer, victim)
	m.tick(0)
	m.assertDead(victim, true)
}

func (m *matchTest) assertPhase(phase types.MatchPhase, round int) {
	m.t.Helper()
	if got := m.room.match; got.phase != phase || got.round != round {
		m.t.Fatalf("phase %s in round %d, want %s in round %d", got.phase, got.round, phase, round)
	}
}

func (m *matchTest) assertWinner(id string) {
	m.t.Helper()
	if got := m.room.match; got.winnerID != id || got.winnerName != id {
		m.t.Errorf("winner %q named %q, want %q", got.winnerID, got.winnerName, id)
	}
}

func (m *matchTest) assertWins(want map[string]int) {
	m.t.Helper()
	if got := m.room.match.wins; !reflect.DeepEqual(got, want) {
		m.t.Errorf("wins = %v, want %v", got, want)
	}
}

func (m *matchTest) assertDead(id string, want bool) {
	m.t.Helper()
	if got := playerDead(m.t, roomPlayer(m.t, m.room, id)); got != want {
		m.t.Errorf("%s dead = %v, want %v", id, got, want)
	}
}

// assertPlaced checks that the players have just been placed: alive at a spawn location
// with all their arrows, and with no arrow left in the room.
func (m *matchTest) assertPlaced(ids ...string) {
	m.t.Helper()
	for _, id := range ids {
		m.assertDead(id, false)
		playerSpawn(m.t, m.room, id)
		if got := storedArrowCount(m.t, roomPlayer(m.t, m.room, id)); got != constants.PlayerStartingArrows {
			m.t.Errorf("%s has %d arrows, want %d", id, got, constants.PlayerStartingArrows)
		}
	}
	if flying, grounded := usableArrows(m.room); flying+grounded != 0 {
		m.t.Errorf("%d arrows on the map, want none", flying+grounded)
	}
}

func TestMatch_RoundWon_ScoresAndRestarts(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	m.assertPlaced("killer", "victim")

	m.kill("killer", "victim") // the victim drops an arrow
	placeArrow(m.room, "late", roomPlayer(t, m.room, "killer"), openX, openY, true)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 1})
	roomPlayer(t, m.room, "killer").SetState(constants.StateArrowCount, 1)

	m.tick(roundOverTime - time.Millisecond)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertDead("victim", true)

	m.tick(time.Millisecond)
	m.assertPhase(types.MatchPhasePlaying, 2)
	m.assertPlaced("killer", "victim")
	m.assertWinner("")
	m.assertWins(map[string]int{"killer": 1})
}

func TestMatch_LastRoundWon_StartsNewMatch(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	m.kill("killer", "victim")
	m.tick(roundOverTime)
	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhaseMatchOver, 2)
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 2})
	// They add up over the match
	assertStats(t, m.room, "killer", PlayerStats{Kills: 2})
	assertStats(t, m.room, "victim", PlayerStats{Deaths: 2})

	m.tick(matchOverTime - time.Millisecond)
	m.assertPhase(types.MatchPhaseMatchOver, 2)

	m.tick(time.Millisecond)
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.assertPlaced("killer", "victim")
	m.assertWinner("")
	m.assertWins(map[string]int{})
	assertStats(t, m.room, "killer", PlayerStats{})
	assertStats(t, m.room, "victim", PlayerStats{})
}

func TestMatch_Draw_NobodyScores(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		end  func(m *matchTest)
	}{
		{
			name: "both die in one tick",
			end: func(m *matchTest) {
				m.shoot("killer", "victim")
				m.shoot("victim", "killer")
				m.tick(0)
				m.assertDead("killer", true)
				m.assertDead("victim", true)
			},
		},
		{
			name: "time runs out",
			end: func(m *matchTest) {
				m.tick(roundTimeLimit - time.Millisecond)
				m.assertPhase(types.MatchPhasePlaying, 1)
				m.tick(time.Millisecond)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newMatchTest(t, 2)
			tt.end(m)
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			m.assertWinner("")
			m.assertWins(map[string]int{})

			m.tick(roundOverTime)
			m.assertPhase(types.MatchPhasePlaying, 2)
			m.assertPlaced("killer", "victim")
		})
	}
}

func TestMatch_ThreePlayers_LastOneStanding(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2, "third")

	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.tick(2 * constants.PlayerRespawnTimeSec * time.Second)
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.assertDead("victim", true)
	m.assertWins(map[string]int{})

	m.kill("third", "killer")
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("third")
	m.assertWins(map[string]int{"third": 1})

	m.tick(roundOverTime)
	m.assertPlaced("killer", "victim", "third")
}

func TestMatch_JoinMidRound_WaitsForNextRound(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	m.tick(time.Second)
	m.join("third")
	m.assertDead("third", true)
	m.tick(constants.PlayerRespawnTimeSec * time.Second)
	m.assertDead("third", true)
	m.assertPhase(types.MatchPhasePlaying, 1)

	// Were the third alive, the round would go on
	m.kill("killer", "victim")
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 1})
	m.join("fourth")
	m.assertDead("fourth", true)

	m.tick(roundOverTime)
	m.assertPhase(types.MatchPhasePlaying, 2)
	m.assertPlaced("killer", "victim", "third", "fourth")
}

func TestMatch_PlayerLeaves_EndsOrWaits(t *testing.T) {
	t.Parallel()

	t.Run("one of three", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name       string
			leaver     string // after the victim died
			wantPhase  types.MatchPhase
			wantWinner string
		}{
			{name: "two still live", leaver: "", wantPhase: types.MatchPhasePlaying},
			{name: "a dead one leaves", leaver: "victim", wantPhase: types.MatchPhasePlaying},
			{name: "a living one leaves", leaver: "third", wantPhase: types.MatchPhaseRoundOver, wantWinner: "killer"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				m := newMatchTest(t, 2, "third")
				m.kill("killer", "victim")
				if tt.leaver != "" {
					m.room.RemovePlayer(tt.leaver)
				}
				m.tick(testTickInterval)
				m.assertPhase(tt.wantPhase, 1)
				m.assertWinner(tt.wantWinner)
			})
		}
	})

	t.Run("one of two", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name    string
			prepare func(m *matchTest)
			leaver  string
			stays   string
		}{
			{name: "both alive", prepare: func(*matchTest) {}, leaver: "victim", stays: "killer"},
			{
				name:    "between rounds, the one that lost stays",
				prepare: func(m *matchTest) { m.kill("killer", "victim") },
				leaver:  "killer",
				stays:   "victim",
			},
			{
				name: "in the round, the dead one stays",
				prepare: func(m *matchTest) {
					// Alone, the killer has won the round only at the end of a tick
					roomPlayer(m.t, m.room, "victim").StartDead()
				},
				leaver: "killer",
				stays:  "victim",
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				m := newMatchTest(t, 2)
				tt.prepare(m)
				m.room.RemovePlayer(tt.leaver)
				// At once: who joins now does not bring the match back
				m.assertPhase(types.MatchPhaseMatchOver, 1)
				m.assertWinner(tt.stays)
				m.join("again")
				m.tick(testTickInterval)
				m.assertPhase(types.MatchPhaseMatchOver, 1)
				m.room.RemovePlayer("again")
				m.assertWinner(tt.stays)

				m.tick(matchOverTime)
				m.assertPhase(types.MatchPhaseWaiting, 0)
				m.assertPlaced(tt.stays)
				m.assertWinner("")
				m.assertWins(map[string]int{})

				m.join("next")
				m.assertDead("next", false)
				m.tick(testTickInterval)
				m.assertPhase(types.MatchPhasePlaying, 1)
			})
		}
	})

	t.Run("the winner, after the match", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.kill("killer", "victim")
		m.room.RemovePlayer("killer")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertWinner("killer")
	})

	t.Run("everybody", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.room.RemovePlayer("killer")
		m.room.RemovePlayer("victim")
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseWaiting, 0)
	})
}

func TestMatch_KillAfterRound_DoesNotScore(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		phase       types.MatchPhase
		roundsToWin int
	}{
		{phase: types.MatchPhaseRoundOver, roundsToWin: 2},
		{phase: types.MatchPhaseMatchOver, roundsToWin: 1},
	} {
		t.Run(string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m := newMatchTest(t, tt.roundsToWin)
			m.kill("killer", "victim")
			m.assertPhase(tt.phase, 1)

			m.clock.Advance(testTickInterval)
			m.kill("victim", "killer")
			m.assertPhase(tt.phase, 1)
			m.assertWinner("killer")
			m.assertWins(map[string]int{"killer": 1})
		})
	}
}

// A player alone in the room can still be hit by an arrow of one who left.
func TestMatch_DeathWhileWaiting_Respawns(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(2))
	m := &matchTest{t: t, room: room, clock: clock}
	m.shoot("killer", "victim")
	room.RemovePlayer("killer")
	m.tick(0)
	m.assertPhase(types.MatchPhaseWaiting, 0)
	m.assertDead("victim", true)

	m.tick(constants.PlayerRespawnTimeSec*time.Second - time.Millisecond)
	m.assertDead("victim", true)
	m.tick(time.Millisecond)
	m.assertDead("victim", false)
}

// Every round, two players who cannot miss each other shoot at once while others join and
// leave: the round is a draw if nobody else lived, and has one winner at most.
func TestMatch_ConcurrentTicks_ScoreOnce(t *testing.T) {
	t.Parallel()
	const rounds, workersPerKind = 60, 8
	m := newMatchTest(t, MaxRoundsToWin)
	room := m.room

	totalWins := func() int {
		total := 0
		for _, wins := range room.match.wins {
			total += wins
		}
		return total
	}
	for i := range rounds {
		round, winsBefore := room.match.round, totalWins()
		bothDie := i%2 == 0
		m.shoot("killer", "victim")
		if bothDie {
			m.shoot("victim", "killer")
		}
		m.clock.Advance(testTickInterval)

		var applied atomic.Int32
		runConcurrently(3*workersPerKind, func(worker int) {
			switch worker % 3 {
			case 0:
				applyEvent(room, roomTick(room))
				applied.Add(1)
			case 1:
				// Dead until the next round, so it changes no result
				id := fmt.Sprintf("joined-%d-%d", i, worker)
				room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id})
				room.RemovePlayer(id)
			case 2:
				fullUpdate(room)
			}
		})
		if applied.Load() != workersPerKind {
			t.Fatalf("%d ticks applied, want %d", applied.Load(), workersPerKind)
		}

		wantWins := 1
		if bothDie {
			wantWins = 0
		}
		if got := totalWins() - winsBefore; got != wantWins {
			t.Fatalf("round %d of the test gave %d wins, want %d", i, got, wantWins)
		}
		if bothDie {
			m.assertWinner("")
			m.assertPhase(types.MatchPhaseRoundOver, round)
		} else {
			m.assertWinner("killer")
		}

		// Arrows of the round that are still in flight or about to leave a bow
		placeArrow(room, fmt.Sprintf("left-%d", i), roomPlayer(t, room, "killer"), openX, openY, false)
		applyEvent(room, leftClick(room.ID, "killer", true))
		m.clock.Advance(matchOverTime)
		runConcurrently(2*workersPerKind, func(worker int) {
			if worker%2 == 0 {
				applyEvent(room, roomTick(room))
			} else {
				applyEvent(room, leftClick(room.ID, "killer", false))
			}
		})
		if room.match.phase != types.MatchPhasePlaying {
			t.Fatalf("phase %s, want the next round", room.match.phase)
		}
		m.assertPlaced("killer", "victim")
	}
}
